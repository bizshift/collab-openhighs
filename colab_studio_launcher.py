"""Open-Higgsfield Studio v6 for Google Colab: LTX-2.5 video, images, voice, LLM API, MCP and agent access.

GENERATED FILE. Edit studio_src/ (server.py, worker.py, ui.html) and run `python studio_src/build.py`.

How it runs
  python colab_studio_launcher.py           supervisor: keeps the web server and public link alive
  python colab_studio_launcher.py --serve   the web server and GPU worker (started by the supervisor)
  python colab_studio_launcher.py --stop    stop everything, including the public link

The supervisor owns the Cloudflare tunnel, so a server crash or a re-run of the launch cell keeps the same URL.
"""

import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

STUDIO_VERSION = "6.0.0"
PORT = int(os.environ.get("STUDIO_PORT", "7860"))
BASE_DIR = Path(os.environ.get("STUDIO_DIR") or ("/content/ltx_studio" if Path("/content").exists() else "./ltx_studio")).resolve()
PUBLIC_URL_FILE = BASE_DIR / "public_url.txt"
TUNNEL_FILE = BASE_DIR / "tunnel.json"
KEY_FILE = BASE_DIR / "access_key.txt"
BASE_DIR.mkdir(parents=True, exist_ok=True)


def get_access_key() -> str:
    """One key per Colab runtime. Set the STUDIO_KEY secret to keep the same key between runtimes."""
    env = os.environ.get("STUDIO_KEY", "").strip()
    if env:
        if len(env) < 12:
            raise SystemExit("STUDIO_KEY is too short: use at least 12 characters.")
        KEY_FILE.write_text(env, encoding="utf-8")
        return env
    if KEY_FILE.exists():
        saved = KEY_FILE.read_text(encoding="utf-8").strip()
        if saved:
            return saved
    key = secrets.token_urlsafe(18)
    KEY_FILE.write_text(key, encoding="utf-8")
    return key


# ---------------------------------------------------------------------------
# 1. Supervisor: one server process + one tunnel, both restarted when they fail
# ---------------------------------------------------------------------------
def _slog(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] [SUPERVISOR] {msg}", flush=True)


def _proc_alive(pid, needle: str) -> bool:
    """True only if that pid is still the program we started (pids get reused)."""
    import psutil
    try:
        p = psutil.Process(int(pid))
        return p.status() != psutil.STATUS_ZOMBIE and needle in " ".join(p.cmdline())
    except (psutil.Error, TypeError, ValueError):
        return False


def _kill(pid, needle: str) -> None:
    import psutil
    if _proc_alive(pid, needle):
        try:
            p = psutil.Process(int(pid))
            p.terminate()
            try:
                p.wait(8)
            except psutil.TimeoutExpired:
                p.kill()
                p.wait(5)
        except psutil.Error:
            pass


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _http_ok(url: str, timeout: float = 8) -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "studio-health/1"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def _dns_ready(host: str) -> bool:
    """Ask Cloudflare DNS over HTTPS. A normal lookup made too early gets 'not found' cached, which is
    exactly what makes a brand-new link look broken for minutes."""
    try:
        req = urllib.request.Request(
            f"https://cloudflare-dns.com/dns-query?name={host}&type=A",
            headers={"Accept": "application/dns-json", "User-Agent": "studio-health/1"},
        )
        with urllib.request.urlopen(req, timeout=6) as r:
            return bool(json.loads(r.read()).get("Answer"))
    except Exception:
        return False


def find_free_port(start: int = PORT, limit: int = 20) -> int:
    for p in range(start, start + limit):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError(f"No free port in {start}-{start + limit}")


def _cloudflared_path() -> str:
    found = shutil.which("cloudflared")
    if found:
        return found
    target = Path("/usr/local/bin/cloudflared")
    tmp = target.with_suffix(".part")  # a half-finished download must never look like a working binary
    urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", str(tmp))
    os.chmod(tmp, 0o755)
    tmp.replace(target)
    return str(target)


def _start_tunnel(port: int, protocol: str) -> dict:
    token = os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "").strip()
    fixed_url = os.environ.get("CLOUDFLARE_PUBLIC_URL", "").strip().rstrip("/")
    metrics = find_free_port(20241)
    cf_log = BASE_DIR / "cloudflared.log"
    cmd = [_cloudflared_path(), "tunnel", "--no-autoupdate", "--protocol", protocol, "--metrics", f"127.0.0.1:{metrics}"]
    env = dict(os.environ)
    if token:
        env["TUNNEL_TOKEN"] = token  # by environment, so the token is not visible in the process list
        cmd.append("run")
    else:
        cmd += ["--url", f"http://127.0.0.1:{port}"]
    with open(cf_log, "w", encoding="utf-8") as f:
        # Output goes to a file: an unread pipe fills up and freezes the tunnel.
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    info = {"pid": proc.pid, "port": port, "protocol": protocol, "metrics": metrics, "named": bool(token), "url": None, "started": time.time()}
    if token:
        info["url"] = fixed_url or None
        if not fixed_url:
            _slog("CLOUDFLARE_TUNNEL_TOKEN is set but CLOUDFLARE_PUBLIC_URL is not: add it so the link can be shown and checked.")
    deadline = time.time() + 40
    while time.time() < deadline and not info["url"] and proc.poll() is None:
        m = re.search(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com", cf_log.read_text(encoding="utf-8", errors="ignore"))
        if m:
            info["url"] = m.group(0)
            break
        time.sleep(0.3)
    if not info["url"] and not token:
        _slog("Tunnel did not start: " + cf_log.read_text(encoding="utf-8", errors="ignore")[-400:].strip())
        _kill(proc.pid, "cloudflared")
        return {}
    TUNNEL_FILE.write_text(json.dumps(info), encoding="utf-8")
    return info


def _wait_public(url: str, seconds: float = 75) -> bool:
    """Only announce a link after it really answers from the internet."""
    deadline = time.time() + seconds
    host = url.split("//", 1)[-1].split("/")[0]
    while time.time() < deadline and not _dns_ready(host):
        time.sleep(1.0)
    while time.time() < deadline:
        if _http_ok(url + "/healthz"):
            return True
        time.sleep(1.5)
    return False


def supervise() -> None:
    sup_file, srv_file = BASE_DIR / "supervisor.pid", BASE_DIR / "server.pid"
    me = Path(__file__).name
    for f in (sup_file, srv_file):
        if f.exists():
            old = f.read_text().strip()
            if old != str(os.getpid()):
                _kill(old, me)
    sup_file.write_text(str(os.getpid()))
    PUBLIC_URL_FILE.unlink(missing_ok=True)
    get_access_key()

    # Reuse a tunnel that is still running, so re-running the launch cell keeps the same link.
    tun = _read_json(TUNNEL_FILE)
    want_named = bool(os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "").strip())
    if not (tun and _proc_alive(tun.get("pid"), "cloudflared") and tun.get("named") == want_named):
        if tun:
            _kill(tun.get("pid"), "cloudflared")
        tun = {}
    port = tun.get("port") or find_free_port(PORT)
    server = None
    child_env = {**os.environ, "STUDIO_PORT": str(port), "STUDIO_DIR": str(BASE_DIR)}

    def stop(*_a):
        if server and server.poll() is None:
            server.terminate()
        sup_file.unlink(missing_ok=True)
        os._exit(0)

    signal.signal(signal.SIGTERM, stop)
    protocols = [os.environ.get("STUDIO_TUNNEL_PROTOCOL", "").strip() or "http2", "quic"]
    server_fail = tunnel_fail = tunnel_starts = crashes = 0
    server_born = 0.0
    next_tunnel_try = 0.0
    local = f"http://127.0.0.1:{port}/healthz"
    while True:
        # --- web server ---
        if server is None or server.poll() is not None:
            if server is not None:
                crashes = crashes + 1 if time.time() - server_born < 120 else 1
                why = "killed, most likely out of RAM" if server.returncode in (-9, 137) else f"exit code {server.returncode}"
                delay = min(60, 2 ** crashes)
                _slog(f"Server stopped ({why}). Restarting in {delay}s; the public link stays the same.")
                time.sleep(delay)
            server = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--serve"], env=child_env)
            srv_file.write_text(str(server.pid))
            server_born, server_fail = time.time(), 0
            while time.time() - server_born < 150 and server.poll() is None and not _http_ok(local, 3):
                time.sleep(0.5)
            if server.poll() is not None:
                continue
            _slog(f"Server ready on port {port} after {time.time() - server_born:.0f}s")
        elif _http_ok(local, 15):
            server_fail = 0
        else:
            server_fail += 1
            if server_fail >= 6:  # about 3 minutes without an answer: really stuck, not just busy loading
                _slog("Server has stopped answering. Restarting it.")
                server.kill()
                server.wait()
                continue

        # --- tunnel ---
        alive = bool(tun) and _proc_alive(tun.get("pid"), "cloudflared")
        if alive and _http_ok(f"http://127.0.0.1:{tun['metrics']}/ready", 5):
            tunnel_fail = 0
        elif alive:
            tunnel_fail += 1  # cloudflared reconnects by itself and keeps its URL, so give it time
        if (not alive or tunnel_fail >= 12) and time.time() >= next_tunnel_try:
            if tun:
                _slog("Tunnel is down. Opening a new one." + ("" if tun.get("named") else " The link will change."))
                _kill(tun.get("pid"), "cloudflared")
            PUBLIC_URL_FILE.unlink(missing_ok=True)
            tun = _start_tunnel(port, protocols[tunnel_starts % 2])
            tunnel_starts += 1
            tunnel_fail = 0
            next_tunnel_try = time.time() + min(300, 15 * tunnel_starts)  # do not hammer the free service
        if tun.get("url") and not PUBLIC_URL_FILE.exists():
            checked = _wait_public(tun["url"])
            PUBLIC_URL_FILE.write_text(tun["url"], encoding="utf-8")
            _slog(f"Public link {'verified' if checked else 'open but NOT verified yet'}: {tun['url']} ({tun['protocol']})")
        for _ in range(15):  # check health every 15 s, but notice a crash within a second
            if server.poll() is not None:
                break
            time.sleep(1)


def stop_all() -> None:
    me = Path(__file__).name
    for name in ("supervisor.pid", "server.pid"):
        f = BASE_DIR / name
        if f.exists():
            _kill(f.read_text().strip(), me)
            f.unlink(missing_ok=True)
    _kill(_read_json(TUNNEL_FILE).get("pid"), "cloudflared")
    for f in (TUNNEL_FILE, PUBLIC_URL_FILE):
        f.unlink(missing_ok=True)
    print("Studio stopped.")


def launch(wait: float = 180):
    """Start the supervisor in the background and return the public URL (used by the notebook and deploy script)."""
    log = open(BASE_DIR / "daemon.log", "w", encoding="utf-8")
    PUBLIC_URL_FILE.unlink(missing_ok=True)
    proc = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve())], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.time() + wait
    while time.time() < deadline and proc.poll() is None:
        if PUBLIC_URL_FILE.exists():
            url = PUBLIC_URL_FILE.read_text(encoding="utf-8").strip()
            if url:
                print(f"STUDIO LIVE AT:  {url}/#key={get_access_key()}", flush=True)
                return url
        time.sleep(0.5)
    print((BASE_DIR / "daemon.log").read_text(encoding="utf-8", errors="ignore")[-2000:], flush=True)
    return None


if __name__ == "__main__" and "--serve" not in sys.argv:
    if "--stop" in sys.argv:
        stop_all()
    else:
        supervise()
    sys.exit(0)

# ---------------------------------------------------------------------------
# 2. Web server and GPU worker (everything below runs only in the --serve process)
# ---------------------------------------------------------------------------
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # progress is reported in the studio log instead

import asyncio
import base64
import gc
import hashlib
import hmac
import html
import importlib.util
import inspect
import io
import queue
import threading
import urllib.parse
import uuid
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from urllib.parse import parse_qs, quote


def ensure_deps():
    pkgs = {"fastapi": "fastapi", "uvicorn": "uvicorn", "psutil": "psutil", "PIL": "pillow", "edge_tts": "edge-tts", "deep_translator": "deep-translator"}
    missing = [pip for mod, pip in pkgs.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print(f"Installing: {', '.join(missing)}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


ensure_deps()

import edge_tts
import psutil
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from PIL import Image
from pydantic import BaseModel, Field, ValidationError, field_validator
from starlette.concurrency import run_in_threadpool
from starlette.middleware.gzip import GZipMiddleware

VIDEOS_DIR = BASE_DIR / "videos"
SEGMENTS_DIR = BASE_DIR / "segments"
IMAGES_DIR = BASE_DIR / "images"
AUDIO_DIR = BASE_DIR / "audio"
UPLOADS_DIR = BASE_DIR / "uploads"
THUMBS_DIR = BASE_DIR / "thumbs"
EMBED_DIR = BASE_DIR / "cache" / "embeds"
STATE_FILE = BASE_DIR / "state.json"
LOG_FILE = BASE_DIR / "ecosystem.log"
UI_FILE = BASE_DIR / "ui.html"
WORKER_FILE = BASE_DIR / "worker.py"
for _d in (VIDEOS_DIR, SEGMENTS_DIR, IMAGES_DIR, AUDIO_DIR, UPLOADS_DIR, THUMBS_DIR, EMBED_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DEFAULT_VIDEO_MODEL = "unsloth/LTX-2.5-FP8"
DEFAULT_IMAGE_MODEL = "black-forest-labs/FLUX.1-schnell"
DEFAULT_LLM_MODEL = "Qwen/Qwen2.5-Coder-14B-Instruct"
ACCESS_KEY = get_access_key()
AUTH_ON = os.environ.get("STUDIO_AUTH", "1").strip().lower() not in ("0", "false", "no", "off")

# ---------------------------------------------------------------------------
# 3. Catalogs and director presets
# ---------------------------------------------------------------------------
RESOLUTION_MATRIX = {
    "16:9": {
        "480p": {"stage1": (512, 768), "two_stage": False, "crop": None, "label": "768×512"},
        "540p": {"stage1": (544, 960), "two_stage": False, "crop": None, "label": "960×544"},
        "720p": {"stage1": (704, 1280), "two_stage": False, "crop": None, "label": "1280×704"},
        "1080p": {"stage1": (544, 960), "two_stage": True, "crop": (1080, 1920), "label": "1920×1080"},
    },
    "9:16": {
        "480p": {"stage1": (768, 512), "two_stage": False, "crop": None, "label": "512×768"},
        "540p": {"stage1": (960, 544), "two_stage": False, "crop": None, "label": "544×960"},
        "720p": {"stage1": (1280, 704), "two_stage": False, "crop": None, "label": "704×1280"},
        "1080p": {"stage1": (960, 544), "two_stage": True, "crop": (1920, 1080), "label": "1080×1920"},
    },
    "1:1": {
        "480p": {"stage1": (512, 512), "two_stage": False, "crop": None, "label": "512×512"},
        "540p": {"stage1": (576, 576), "two_stage": False, "crop": None, "label": "576×576"},
        "720p": {"stage1": (768, 768), "two_stage": False, "crop": None, "label": "768×768"},
        "1080p": {"stage1": (512, 512), "two_stage": True, "crop": None, "label": "1024×1024"},
    },
}

CAMERA_MOTIONS = {
    "none": {"label": "Static Lock", "prompt": ""},
    "dolly_in": {"label": "Dolly In", "prompt": "Smooth slow cinematic dolly-in camera pushing toward the subject."},
    "dolly_out": {"label": "Dolly Out", "prompt": "Dramatic slow dolly-out pullback revealing the vast scale of the scene."},
    "orbit_360": {"label": "Orbit 360°", "prompt": "Dynamic 360-degree orbital camera sweep circling tightly around the center of action."},
    "fpv_drone": {"label": "FPV Drone", "prompt": "High-speed banking FPV drone shot weaving dynamically through the environment."},
    "crash_zoom": {"label": "Crash Zoom", "prompt": "Sudden kinetic crash zoom locking onto the focal point with dramatic motion."},
    "handheld": {"label": "Handheld", "prompt": "Gritty cinema handheld tracking shot with realistic micro-shake and urgency."},
    "crane_up": {"label": "Crane Up", "prompt": "Sweeping crane shot ascending high above the scene to reveal the horizon."},
    "hero_low": {"label": "Hero Low-Angle", "prompt": "Low-angle heroic upward tilt emphasizing towering silhouettes and power."},
    "bullet_time": {"label": "Bullet Time", "prompt": "Ultra-slow-motion bullet-time arc gliding around frozen debris and energy sparks."},
    "whip_pan": {"label": "Whip Pan", "prompt": "Fast energetic whip-pan camera transition snapping across the action."},
    "dutch_tilt": {"label": "Dutch Tilt", "prompt": "Dramatic canted Dutch-angle cinematography heightening kinetic tension."},
}

VISUAL_STYLES = {
    "none": {"label": "Natural Raw", "prompt": ""},
    "comic_realism": {"label": "Comic Realism", "prompt": "Hyper-detailed comic book realism, crisp metallic reflections, dramatic rim lighting, 8k."},
    "imax_70mm": {"label": "IMAX 70mm", "prompt": "Large-format blockbuster cinematography, immense detail, rich dynamic range, full-frame picture."},
    "cyberpunk": {"label": "Cyberpunk Neon", "prompt": "Rain-slicked cyberpunk neon aesthetic, cyan and magenta reflections, atmospheric haze."},
    "anamorphic": {"label": "Anamorphic Sci-Fi", "prompt": "Widescreen anamorphic cinema lens, subtle blue horizontal flares, shallow depth of field."},
    "dark_fantasy": {"label": "Dark Fantasy", "prompt": "Moody dark fantasy atmosphere, dramatic chiaroscuro shadows, glowing embers and mist."},
    "anime": {"label": "Anime Sakuga", "prompt": "Theatrical high-budget anime sakuga animation, dynamic impact frames, luminous energy."},
    "noir": {"label": "Neo-Noir", "prompt": "High-contrast neo-noir lighting, deep shadows, specular rain highlights."},
}

LIGHTING_PRESETS = {
    "none": {"label": "Auto Lighting", "prompt": ""},
    "volumetric": {"label": "Volumetric Rim", "prompt": "Intense volumetric god-rays and dramatic backlit rim lighting."},
    "golden_hour": {"label": "Golden Hour", "prompt": "Warm low-angle golden hour sunlight with long cinematic shadows."},
    "storm_flash": {"label": "Storm Lightning", "prompt": "Dark storm clouds illuminated by blinding white lightning flashes."},
    "neon_wet": {"label": "Neon Reflections", "prompt": "Electric neon signage reflecting across wet reflective surfaces."},
    "studio_dramatic": {"label": "Studio Key", "prompt": "High-contrast theatrical key lighting with crisp specular highlights."},
}

LENS_PRESETS = {
    "none": {"label": "Auto Lens", "prompt": ""},
    "16mm": {"label": "16mm Ultra-Wide", "prompt": "Shot on 16mm ultra-wide cinema lens with expansive foreground perspective."},
    "24mm": {"label": "24mm Cinema", "prompt": "Shot on 24mm cinema prime lens, crisp depth and environmental framing."},
    "35mm_ana": {"label": "35mm Anamorphic", "prompt": "Shot on 35mm anamorphic lens, oval bokeh and subtle horizontal lens flare."},
    "50mm": {"label": "50mm Master Prime", "prompt": "Shot on 50mm f/1.4 master prime, natural human-eye perspective, creamy bokeh."},
    "85mm": {"label": "85mm Portrait", "prompt": "Shot on 85mm cinema portrait lens, shallow depth of field isolating the subject."},
    "135mm": {"label": "135mm Telephoto", "prompt": "Shot on 135mm telephoto lens with compressed epic background scale."},
    "macro": {"label": "Macro Detail", "prompt": "Extreme macro lens close-up revealing microscopic surface textures and sparks."},
}

COLOR_GRADES = {
    "none": {"label": "Auto Grade", "prompt": ""},
    "teal_orange": {"label": "Teal & Orange", "prompt": "Hollywood teal-and-orange blockbuster color grading."},
    "kodak_2383": {"label": "Kodak 2383 Film", "prompt": "Rich cinema colors with deep blacks, warm highlights and gentle contrast, full-frame picture."},
    "bleach": {"label": "Bleach Bypass", "prompt": "Gritty desaturated bleach-bypass contrast with metallic highlights."},
    "hdr_vivid": {"label": "HDR Vivid", "prompt": "High dynamic range vivid cinema color grade with luminous energy tones."},
    "arctic": {"label": "Cold Arctic", "prompt": "Cool steel-blue arctic color palette with crisp frost highlights."},
    "golden": {"label": "Warm Sunset", "prompt": "Rich amber and gold sunset color grading."},
}

SHOT_FRAMINGS = {
    "none": {"label": "Auto Framing", "prompt": ""},
    "extreme_wide": {"label": "Extreme Wide", "prompt": "Extreme wide establishing shot showcasing monumental scale."},
    "wide": {"label": "Wide Shot", "prompt": "Full-body wide cinematic shot showing subjects and environment."},
    "medium": {"label": "Medium Hero", "prompt": "Medium heroic waist-up framing with commanding presence."},
    "closeup": {"label": "Close-Up", "prompt": "Intimate cinematic close-up capturing fine facial and armor details."},
    "ots": {"label": "Over-the-Shoulder", "prompt": "Dramatic over-the-shoulder face-off framing."},
    "top_down": {"label": "Bird's-Eye Top-Down", "prompt": "Overhead bird's-eye top-down camera perspective."},
}

ATMOSPHERE_FX = {
    "none": {"label": "Clear / Auto", "prompt": ""},
    "rain": {"label": "Heavy Rain", "prompt": "Torrential rain streaks, wet reflective surfaces and splashing droplets."},
    "snow": {"label": "Snowfall", "prompt": "Drifting snowflakes and frosty atmospheric haze."},
    "fog": {"label": "Volumetric Fog", "prompt": "Dense swirling volumetric fog and atmospheric mist."},
    "embers": {"label": "Flying Embers", "prompt": "Glowing fiery embers and sparks drifting through the air."},
    "lightning": {"label": "Lightning Storm", "prompt": "Crackling sky lightning bolts illuminating storm clouds."},
    "dust": {"label": "Floating Dust", "prompt": "Cinematic dust motes suspended in shafts of light."},
}

MOTION_INTENSITY = {
    "subtle": "Subtle, poised movement with stable framing, consistent features and lighting.",
    "balanced": "Smooth natural movement, consistent subject appearance, clothing and lighting.",
    "kinetic": "Dynamic high-energy movement while preserving sharp detail, anatomy and lighting consistency.",
}

# Added to every continued segment. It is the same text each time: asking a segment to "intensify" or "climax"
# makes the model restart or cut the action halfway through a shot.
CONTINUE_NOTE = "The same unbroken shot continues with no cut: the subject and the camera keep moving in the same direction at the same steady speed, with unchanged appearance, lighting and surroundings."

# Film edit. A cut asked for at the join turns into a slow morph, because the new segment starts from moving frames of the
# old shot. So every segment first carries on the current shot and then cuts to the next angle: the join falls inside a
# steady shot, and the model has the subject in view when it cuts, which keeps people and things the same.
EDIT_SHOTS = [
    "Side tracking shot that moves along with the main subject.",
    "Close-up of the main subject from the front, face and details fill the frame.",
    "Low angle close to the ground, looking up at the main subject.",
    "Three-quarter front view at medium distance, the main subject comes toward the camera.",
    "High aerial shot from behind, the main subject moves away into the wide landscape.",
    "Over-the-shoulder view from behind the main subject, showing what lies ahead.",
]
SAME_AFTER_CUT = "The same faces, clothes, colours, light and place as before the cut, and the action goes on in the same direction without a pause. The new shot stays on screen until the end."


def edit_prompt(prompt: str, i: int) -> str:
    """Segment i of a film edit made from one prompt."""
    a, b = EDIT_SHOTS[i % len(EDIT_SHOTS)], EDIT_SHOTS[(i + 1) % len(EDIT_SHOTS)]
    text = prompt.strip()  # said again after the cut: without it the model makes up how many people there are
    return f"{a} {text} Hard cut. {b} {text} {SAME_AFTER_CUT}"


def angle_prompt(before: str, now: str) -> str:
    """A storyboard scene that shows the story from a new angle: the scene before it runs on, then cuts to this one."""
    return f"{before.strip()} Hard cut. {now.strip()} {SAME_AFTER_CUT}"


# A pasted script ("SCENE 1 - ...") becomes one segment per scene. Given the whole script, every segment would try to
# show all scenes at once.
_SCENE_LINE = re.compile(r"(?im)^[ \t*#_>-]*(?:scene|shot)[ \t]*(\d{1,2})\b[ \t*_]*[:.)\u2013\u2014-]*[ \t]*(.*)$")
_SCENE_INLINE = re.compile(r"\bSCENE[ \t]*(\d{1,2})\b[ \t]*[:.)\u2013\u2014-]*[ \t]*()")
_ROLES = {
    "boy": {"son", "boy", "brother"}, "girl": {"daughter", "girl", "sister"},
    "mother": {"mom", "mum", "mother", "mama", "amma"}, "father": {"dad", "father", "papa", "appa"},
}
_GROUPS = {
    "boy": {"children", "kids", "siblings", "family"}, "girl": {"children", "kids", "siblings", "family"},
    "mother": {"parents", "family"}, "father": {"parents", "family"},
}


def split_script(text: str) -> list[str] | None:
    """The scenes of a script, each with the style and only the characters who are in it. None if it is not a script."""
    marks = list(_SCENE_LINE.finditer(text))
    if len(marks) < 2:
        marks = list(_SCENE_INLINE.finditer(text))
    if len(marks) < 2:
        return None
    people, style = [], []
    intro = re.sub(r"(?<![A-Z])\s(?=[A-Z][A-Z ]{2,24}:\s)", "\n", text[: marks[0].start()])  # a script pasted without line breaks
    for line in intro.splitlines():
        line = line.strip(" *#_\t")
        m = re.match(r"([A-Za-z][\w .'-]{0,28}):\s+(.{15,})$", line)
        if m and not re.match(r"(?i)(style|format|setting|mood|music|audio|look|genre|duration|title|aspect)", m[1]):
            people.append((m[1].strip().lower(), m[2].strip()))
        elif line and not line.endswith(":") and not re.match(r"(?i)(maintain|keep|character consistency)\b", line):
            style.append(re.sub(r"(?i)^(create|make|generate)\s+", "", line))
    look = re.sub(r"(?i),?\s*(vertical|horizontal|portrait|landscape)?\s*\d{1,2}:\d{1,2}(\s+(format|aspect ratio|video))?", "", " ".join(style))[:400].strip()
    look, scenes, before = look[:1].upper() + look[1:], [], []
    for i, m in enumerate(marks):
        body = text[m.end(): marks[i + 1].start() if i + 1 < len(marks) else len(text)]
        body = re.sub(r"\s+", " ", body).strip(" *#_") or m[2].strip(" *#_")
        words = set(re.findall(r"[a-z']+", body.lower()))
        here = []
        for name, about in people:
            called = set(re.findall(r"[a-z']+", name))
            role = next((k for k, v in _ROLES.items() if called & v), None)
            if words & called or (role and words & (_ROLES[role] | _GROUPS[role])):
                here.append(about)
        here = here or before  # "they walk on": the people of the scene before
        before = here
        scenes.append(" ".join(x for x in (look, body, *here) if x))
    return [x for x in scenes if x.strip()][:20]


VOICE_CATALOG = [
    {"id": "en-US-AndrewMultilingualNeural", "name": "Andrew (US Male · Cinema Narrator)", "lang": "en"},
    {"id": "en-US-AvaMultilingualNeural", "name": "Ava (US Female · Expressive)", "lang": "en"},
    {"id": "en-US-BrianMultilingualNeural", "name": "Brian (US Male · Deep Documentary)", "lang": "en"},
    {"id": "en-GB-SoniaNeural", "name": "Sonia (UK Female · Crisp)", "lang": "en"},
    {"id": "en-GB-RyanNeural", "name": "Ryan (UK Male · Dramatic)", "lang": "en"},
    {"id": "hi-IN-MadhurNeural", "name": "Madhur (Hindi Male)", "lang": "hi"},
    {"id": "hi-IN-SwaraNeural", "name": "Swara (Hindi Female)", "lang": "hi"},
    {"id": "ta-IN-PallaviNeural", "name": "Pallavi (Tamil Female)", "lang": "ta"},
    {"id": "ta-IN-ValluvarNeural", "name": "Valluvar (Tamil Male)", "lang": "ta"},
    {"id": "te-IN-ShrutiNeural", "name": "Shruti (Telugu Female)", "lang": "te"},
    {"id": "te-IN-MohanNeural", "name": "Mohan (Telugu Male)", "lang": "te"},
    {"id": "ml-IN-SobhanaNeural", "name": "Sobhana (Malayalam Female)", "lang": "ml"},
    {"id": "ml-IN-MidhunNeural", "name": "Midhun (Malayalam Male)", "lang": "ml"},
    {"id": "kn-IN-SapnaNeural", "name": "Sapna (Kannada Female)", "lang": "kn"},
    {"id": "kn-IN-GaganNeural", "name": "Gagan (Kannada Male)", "lang": "kn"},
    {"id": "es-ES-AlvaroNeural", "name": "Alvaro (Spanish Male)", "lang": "es"},
    {"id": "es-MX-DaliaNeural", "name": "Dalia (Spanish Female)", "lang": "es"},
    {"id": "fr-FR-HenriNeural", "name": "Henri (French Male)", "lang": "fr"},
    {"id": "ja-JP-KeitaNeural", "name": "Keita (Japanese Male)", "lang": "ja"},
    {"id": "ja-JP-NanamiNeural", "name": "Nanami (Japanese Female)", "lang": "ja"},
    {"id": "de-DE-ConradNeural", "name": "Conrad (German Male)", "lang": "de"},
    {"id": "pt-BR-AntonioNeural", "name": "Antonio (Portuguese BR Male)", "lang": "pt"},
    {"id": "ko-KR-InJoonNeural", "name": "InJoon (Korean Male)", "lang": "ko"},
    {"id": "ar-SA-HamedNeural", "name": "Hamed (Arabic Male)", "lang": "ar"},
    {"id": "zh-CN-YunxiNeural", "name": "Yunxi (Chinese Male)", "lang": "zh-CN"},
]

MODEL_CATALOG = [
    {"id": "ltx25-bf16", "category": "video", "name": "LTX-2.5 Distilled (BF16 / FP8 Auto)", "repo_id": "unsloth/LTX-2.5-FP8", "size": "~62 GB", "note": "Primary audio+video model. Auto-uses full BF16 on A100 and native FP8 on L4/H100."},
    {"id": "ltx25-uncensored", "category": "video", "name": "LTX-2.5 Uncensored v1.1 (FP8)", "repo_id": "ChrisColeTech/LTX-2.5-uncensored-v1.1-FP8", "size": "~19 GB", "note": "Uncensored LTX-2.5 community fine-tune."},
    {"id": "ltx25-int8", "category": "video", "name": "LTX-2.5 INT8-ConvRot", "repo_id": "unsloth/LTX-2.5-FP8", "size": "25.1 GB", "allow_patterns": ["LTX-2.5-INT8-ConvRot.safetensors"], "note": "High-accuracy Hadamard-rotated 8-bit weights."},
    {"id": "flux-schnell", "category": "image", "name": "FLUX.1-schnell (4-step Photoreal)", "repo_id": "black-forest-labs/FLUX.1-schnell", "size": "~24 GB", "note": "Ultra-fast 4-step high-resolution image generation (great for I2V start frames)."},
    {"id": "z-image-turbo", "category": "image", "name": "Z-Image-Turbo (Fast Open Image)", "repo_id": "Tongyi-MAI/Z-Image-Turbo", "size": "~12 GB", "note": "Fast, sharp open-weights text-to-image model."},
    {"id": "deepseek-v4-flash-uncensored", "category": "llm", "name": "DeepSeek-V4.1-Flash Uncensored (Abliterated)", "repo_id": "OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored", "size": "MoE / 4-bit", "note": "Uncensored DeepSeek V4.1 Flash — refusal-abliterated for unrestricted chat, reasoning & coding."},
    {"id": "qwen25-coder-14b", "category": "llm", "name": "Qwen2.5-Coder-14B-Instruct (Default chat and code)", "repo_id": "Qwen/Qwen2.5-Coder-14B-Instruct", "size": "~30 GB", "note": "Apache 2.0 coding model that fits an A100 in full and an L4 in 4-bit."},
    {"id": "deepseek-r1-14b", "category": "llm", "name": "DeepSeek-R1-Distill-Qwen-14B (Reasoning)", "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", "size": "~30 GB", "note": "The DeepSeek model that fits on Colab. Thinks step by step before it answers."},
    {"id": "qwen3-coder-30b", "category": "llm", "name": "Qwen3-Coder-30B-A3B-Instruct (needs 70 GB of GPU memory)", "repo_id": "Qwen/Qwen3-Coder-30B-A3B-Instruct", "size": "~60 GB", "note": "Mixture-of-experts model that cannot be shrunk to 4-bit here, so it does not fit a 40 GB GPU."},
    {"id": "glm-45-air", "category": "llm", "name": "GLM-4.5-Air (Agentic Tool-Calling Coding)", "repo_id": "zai-org/GLM-4.5-Air", "size": "MoE / 4-bit", "note": "Built for autonomous coding agents, terminal execution & long-horizon repo edits."},
    {"id": "qwen25-coder-32b", "category": "llm", "name": "Qwen2.5-Coder-32B-Instruct (Dense Coding)", "repo_id": "Qwen/Qwen2.5-Coder-32B-Instruct", "size": "~65 GB (4-bit: 18 GB)", "note": "Rock-solid dense 32B coding model for A100 80GB."},
    {"id": "deepseek-r1-32b", "category": "llm", "name": "DeepSeek-R1-Distill-Qwen-32B (Reasoning)", "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", "size": "~65 GB (4-bit: 18 GB)", "note": "Strong chain-of-thought reasoning & architecture planning."},
    {"id": "qwen25-32b-ablit", "category": "llm", "name": "Qwen2.5-32B-Instruct-Abliterated (Uncensored)", "repo_id": "huihui-ai/Qwen2.5-32B-Instruct-abliterated", "size": "~65 GB (4-bit: 18 GB)", "note": "32B uncensored model — runs smoothly on A100 80GB."},
    {"id": "whisper-v3-turbo", "category": "voice", "name": "Whisper Large-v3-Turbo (GPU Dubbing STT)", "repo_id": "openai/whisper-large-v3-turbo", "size": "1.6 GB", "note": "Fast multilingual speech-to-text for auto video dubbing."},
    {"id": "chatterbox-tts", "category": "voice", "name": "Chatterbox TTS (resemble-ai/chatterbox)", "repo_id": "ResembleAI/chatterbox", "size": "~2.1 GB", "note": "Top open-source ElevenLabs alternative: 5s zero-shot voice cloning + emotion exaggeration control."},
    {"id": "kokoro-82m", "category": "voice", "name": "Kokoro-82M (hexgrad/kokoro)", "repo_id": "hexgrad/Kokoro-82M", "size": "320 MB", "note": "Ultra-fast, lightweight studio TTS for narration & low-latency speech."},
    {"id": "f5-tts", "category": "voice", "name": "F5-TTS (SWivid/F5-TTS)", "repo_id": "SWivid/F5-TTS", "size": "1.3 GB", "note": "Diffusion flow-matching zero-shot voice cloning & expressive acting."},
    {"id": "lora-sdr-hdr", "category": "lora", "name": "LTX-2.5 IC-LoRA: SDR to HDR", "repo_id": "Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR", "size": "~1.2 GB", "note": "Official Lightricks HDR cinema color-grade LoRA."},
    {"id": "lora-layout", "category": "lora", "name": "LTX-2.5 IC-LoRA: Layout-to-Render", "repo_id": "Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render", "size": "~1.2 GB", "note": "Official Lightricks layout-guided render LoRA."},
    {"id": "lora-ingredients", "category": "lora", "name": "LTX-2.5 IC-LoRA: Ingredients", "repo_id": "Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients", "size": "~1.2 GB", "note": "Official Lightricks multi-ingredient consistency LoRA."},
]

PROMPT_TEMPLATES = [
    {
        "title": "Superior Iron Man vs God Emperor Doom (Battleworld)",
        "prompt": (
            "Superior Iron Man in his sleek white and chrome liquid-metal Endo-Sym armor with glowing blue eyes "
            "and repulsors, facing off against God Emperor Doom in white-and-gold regal armor with a flowing white "
            "cape and glowing green cosmic energy in his hands. They stand on a shattered, floating island of "
            "Battleworld during a multiversal incursion, dark stormy skies cracking with white light behind them. "
            "Intense energy blasts colliding in the center."
        ),
        "audio": "Thunderous cosmic energy hum, crackling blue plasma repulsors, deep sub-bass shockwave, roaring storm winds.",
        "camera": "dolly_in",
        "style": "comic_realism",
        "lighting": "storm_flash",
        "motion": "balanced",
        "segments": 3,
    },
    {
        "title": "Cyberpunk Rain Chase (Tokyo Highway Long Take)",
        "prompt": (
            "A matte-black futuristic superbike weaving at high speed through neon-drenched Tokyo highway traffic "
            "in a torrential downpour, glowing cyan tires carving through standing water, towering holographic ads."
        ),
        "audio": "Screaming electric turbine whine, heavy rain pelting asphalt, pulsing cyberpunk synth bass.",
        "camera": "fpv_drone",
        "style": "cyberpunk",
        "lighting": "neon_wet",
        "motion": "kinetic",
        "segments": 4,
    },
    {
        "title": "Titan Mech Hangar Awakening",
        "prompt": (
            "A colossal weathered titanium mech powering up inside a cavernous underground hangar, massive hydraulic "
            "clamps releasing in plumes of pressurized steam, amber warning strobes sweeping steel catwalks."
        ),
        "audio": "Massive hydraulic steam hiss, deep titanium servos engaging, echoing industrial klaxon.",
        "camera": "hero_low",
        "style": "imax_70mm",
        "lighting": "volumetric",
        "motion": "balanced",
        "segments": 3,
    },
    {
        "title": "Interstellar Singularity Horizon",
        "prompt": (
            "A lone explorer spacecraft approaching a gargantuan spinning black hole surrounded by a luminous golden "
            "accretion disk, gravitational lensing bending starlight across sleek hull plating."
        ),
        "audio": "Deep resonant pipe-organ sub-bass drone, subtle cockpit radio telemetry clicks, cosmic awe.",
        "camera": "dolly_in",
        "style": "anamorphic",
        "lighting": "volumetric",
        "motion": "subtle",
        "segments": 5,
    },
]

DEFAULT_WORKER_CODE = r'''"""Hot-reloadable Media Worker v6 — single clip, multi-segment long video, extend, image and warm-up.
Updated live via POST /api/admin/update-worker with ZERO runtime restart!
"""

import gc
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image


class JobCancelled(Exception):
    """Raised from inside a denoising step so Cancel takes effect within one step."""


def _check_cancel(ctx: dict, job_id: str):
    # The status is copied out first: log_job() takes the same lock, so calling it while
    # holding state_lock would deadlock the whole server.
    with ctx["state_lock"]:
        cancelled = ctx["STATE"]["jobs"][job_id]["status"] == "cancelled"
    if cancelled:
        raise JobCancelled()


def _finish_error(ctx: dict, job_id: str, exc: Exception):
    if isinstance(exc, JobCancelled):
        ctx["log_job"](job_id, "Cancelled by user.", phase="cancelled")
        return
    import traceback
    hint = ctx["explain_error"](exc)
    ctx["log_job"](job_id, f"FAILED: {hint}", phase="failed", level="error")
    ctx["log_job"](job_id, traceback.format_exc()[-1800:], level="debug")
    with ctx["state_lock"]:
        ctx["STATE"]["jobs"][job_id].update({"status": "failed", "error": hint})
        ctx["save_state"](ctx["STATE"])


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _avail_ram_gb() -> float:
    import psutil
    return psutil.virtual_memory().available / (1024**3)


def _free_vram_gb() -> float:
    return torch.cuda.mem_get_info(0)[0] / (1024**3) if torch.cuda.is_available() else 0.0


def _fit_image(img: Image.Image, w: int, h: int) -> Image.Image:
    """Centre-crop to the target aspect, then resize (a plain resize stretches the subject)."""
    from PIL import ImageOps
    return ImageOps.fit(img, (w, h), Image.LANCZOS)


def _hub_dir() -> Path:
    home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface")
    return Path(os.environ.get("HF_HUB_CACHE") or home / "hub")


def _tree_gb(p: Path) -> float:
    return sum(f.lstat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink()) / 1e9


def _missing_parts(repo: Path) -> bool:
    """True when a model split into numbered files (model-00003-of-00104.safetensors) lacks some of them.
    When the disk fills up, Hugging Face deletes the half-written file but keeps the finished parts."""
    sets: dict = {}
    for f in repo.glob("snapshots/**/*-of-*"):
        m = re.match(r"(.+)-\d+-of-(\d+)(\..+)$", f.name)
        if m and f.exists():
            sets.setdefault((f.parent, *m.groups()), set()).add(f.name)
    return any(len(have) < int(key[2]) for key, have in sets.items())


def _sweep_shared(hub: Path, idle_s: float) -> None:
    """Newer Hugging Face versions keep the files of all models in one shared folder, so deleting a model's own folder
    frees nothing. This removes shared files that no model refers to any more, with the library's own checks."""
    try:
        from huggingface_hub.utils import _shared_blobs as sb
        for blob in sb.unreferenced_shared_blobs(hub):
            if time.time() - blob.stat().st_mtime > idle_s:
                sb.sweep_shared_blob(blob, cache_dir=hub)
    except (ImportError, AttributeError, TypeError, OSError):
        pass  # an older or newer library without this folder


def _held_files() -> list[tuple[float, str, str]]:
    """Deleted files this process still has open: (GB, handle, old path). Linux keeps their space until they are closed."""
    out = []
    for fd in Path("/proc/self/fd").glob("*") if Path("/proc/self/fd").exists() else ():
        try:
            target = os.readlink(fd)
            if target.endswith(" (deleted)"):
                out.append((os.stat(fd).st_blocks * 512 / 1e9, str(fd), target[: -len(" (deleted)")]))
        except OSError:
            continue
    return out


def disk_report(top: int = 6) -> str:
    """What fills the disk, largest first. For the log, when a clean-up was not enough."""
    home, items = Path.home(), []
    roots = [_hub_dir(), _hub_dir().parent / "xet", home / ".cache", Path("/content"), Path("/tmp"), Path("/root")]
    for root in dict.fromkeys(roots):
        if not os.access(root, os.R_OK | os.X_OK):
            continue
        for d in root.iterdir():
            if d.is_dir() and not d.is_symlink() and d not in roots and d not in (_hub_dir().parent,):
                items.append((_tree_gb(d), str(d)))
    items += [(gb, f"{path} (deleted, still open)") for gb, _, path in _held_files()]
    return ", ".join(f"{path} {gb:.1f} GB" for gb, path in sorted(items, reverse=True)[:top] if gb > 0.5)


def free_disk(want_gb: float, where: Path, finished=(), log=lambda m: None, idle_s: float = 120) -> float:
    """Make room by clearing downloads that never finished. Returns the GB free afterwards.

    Finished models and everything in the gallery are never touched. A download written to within idle_s is still running.
    """
    free = lambda: shutil.disk_usage(where).free / 1e9
    hub = _hub_dir()
    if free() >= want_gb or not hub.exists():
        return free()
    before = free()
    _sweep_shared(hub, idle_s)
    if free() - before > 0.1:
        log(f"Low disk: removed files that no model uses, {free() - before:.0f} GB freed")
    stuck = []
    for repo in hub.glob("models--*"):
        blobs = [f for f in (repo / "blobs").glob("*") if f.is_file()]
        parts = [f for f in blobs if f.name.endswith(".incomplete")]
        known = repo.name[len("models--"):].replace("--", "/") in finished
        if blobs and (parts or (not known and _missing_parts(repo))) and time.time() - max(f.stat().st_mtime for f in blobs) > idle_s:
            stuck.append((sum(f.stat().st_size for f in blobs), repo, parts))
    for size, repo, parts in sorted(stuck, key=lambda x: x[0], reverse=True):
        if free() >= want_gb:
            break
        name, before = repo.name[len("models--"):].replace("--", "/"), free()
        if name in finished:
            for f in parts:
                f.unlink(missing_ok=True)
        else:
            shutil.rmtree(repo, ignore_errors=True)
            _sweep_shared(hub, idle_s)
        log(f"Low disk: removed the unfinished download of {name}, {max(0.0, free() - before):.0f} GB freed")
    # A failed download can leave deleted part files open. Emptying them gives the space back. Only part files of the
    # model folder: a finished model may still be in use after its file was deleted.
    if free() < want_gb:
        before, hub_path = free(), str(hub.resolve())
        for _, fd, path in _held_files():
            if path.endswith(".incomplete") and path.startswith((hub_path, str(hub))):
                try:
                    os.truncate(fd, 0)
                except OSError:
                    pass
        if free() - before > 0.1:
            log(f"Low disk: closed leftovers of failed downloads, {free() - before:.0f} GB freed")
    if free() < min(want_gb, 20):
        log(f"Only {free():.1f} GB of disk is free. Largest folders: {disk_report()}")
    return free()


def run_job(job_id: str, ctx: dict):
    STATE = ctx["STATE"]
    state_lock = ctx["state_lock"]
    save_state = ctx["save_state"]
    log_job = ctx["log_job"]
    unload_llm = ctx["unload_llm"]

    with state_lock:
        job = STATE["jobs"][job_id]
        if job["status"] == "cancelled":
            return
        job["status"] = "running"
        job["started_at"] = datetime.now(timezone.utc).isoformat()
        save_state(STATE)
        finished = {*STATE.get("downloaded_models", []), ctx["DEFAULT_VIDEO_MODEL"], job.get("model_repo")}

    left = free_disk(20, ctx["VIDEOS_DIR"], finished, lambda m: log_job(job_id, m, level="warn"))
    if left < 1.5:
        raise RuntimeError(f"Only {left:.1f} GB of disk is free, too little to save a video. Delete old videos or an unused model, then retry.")

    unload_llm()

    if job.get("job_type") == "image":
        ctx["CACHE"].clear()  # the image model needs the memory the warm video engine holds
        _free()
        _run_image_job(job_id, job, ctx)
    else:
        _run_video_job(job_id, job, ctx)


def _run_image_job(job_id: str, job: dict, ctx: dict):
    from diffusers import DiffusionPipeline

    STATE = ctx["STATE"]
    state_lock = ctx["state_lock"]
    save_state = ctx["save_state"]
    log_job = ctx["log_job"]
    IMAGES_DIR = ctx["IMAGES_DIR"]
    get_vram_gb = ctx["get_vram_gb"]

    model_id = job.get("model_repo") or "black-forest-labs/FLUX.1-schnell"
    prompt = job["composed_prompt"]
    width = int(job.get("width", 1024))
    height = int(job.get("height", 576))
    steps = int(job.get("num_steps", 4))
    guidance = float(job.get("guidance_scale", 0.0))
    seed = int(job.get("seed", 42))
    t0 = time.time()
    pipe = None

    try:
        log_job(job_id, f"Loading image model {model_id}...", phase="load_dit", progress=15)
        pipe = DiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)
        if get_vram_gb() >= 35.0:
            pipe.to("cuda")
        else:
            pipe.enable_model_cpu_offload()

        log_job(job_id, f"Generating {width}×{height} image ({steps} steps)...", phase="stage1", progress=45)
        gen = torch.Generator("cuda").manual_seed(seed)
        kwargs = dict(prompt=prompt, width=width, height=height, num_inference_steps=steps, generator=gen)
        if guidance > 0:
            kwargs["guidance_scale"] = guidance
        if "callback_on_step_end" in inspect.signature(pipe.__call__).parameters:
            def _cb(_p, step, _ts, kw):
                _check_cancel(ctx, job_id)
                ctx["step"](job_id, f"Step {step + 1}/{steps}", 45 + int(45 * (step + 1) / max(1, steps)))
                return kw
            kwargs["callback_on_step_end"] = _cb
        img = pipe(**kwargs).images[0]
        _check_cancel(ctx, job_id)

        ts_slug = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        filename = f"img_{ts_slug}_{job_id[:6]}.png"
        out_path = IMAGES_DIR / filename
        img.save(out_path)

        elapsed = round(time.time() - t0, 1)
        size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
        meta = {
            "id": job_id,
            "media_type": "image",
            "filename": filename,
            "url": f"/images/{filename}",
            "prompt": job["prompt"],
            "model_repo": model_id,
            "resolution": f"{img.width}×{img.height}",
            "steps": steps,
            "seed": seed,
            "size_mb": size_mb,
            "elapsed_s": elapsed,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with state_lock:
            STATE["jobs"][job_id].update({"status": "completed", "phase": "done", "progress": 100, "elapsed_s": elapsed, "media": meta})
            STATE["images"].insert(0, meta)
            save_state(STATE)
        log_job(job_id, f"DONE! {filename} ({img.width}×{img.height}) in {elapsed}s", phase="done", progress=100)
    except Exception as exc:
        _finish_error(ctx, job_id, exc)
    finally:
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _frame_to_pil(frame_arr: np.ndarray) -> Image.Image:
    if frame_arr.dtype != np.uint8:
        arr = np.clip(frame_arr * 255.0 if frame_arr.max() <= 1.5 else frame_arr, 0, 255).round().astype(np.uint8)
    else:
        arr = frame_arr
    return Image.fromarray(arr).convert("RGB")


ENGINE_REV = 3  # raise it when the way the engine is set up changes: a loaded engine is then replaced
ENC_V = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "18", "-video_track_timescale", "12288"]
ENC_A = ["-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k"]


def _ffmpeg(args: list, what: str):
    ff = subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *map(str, args)], capture_output=True, text=True)
    if ff.returncode != 0:
        raise RuntimeError(f"FFmpeg {what} failed: {ff.stderr[-500:]}")


def _to_uint8(frames: np.ndarray) -> np.ndarray:
    return frames if frames.dtype == np.uint8 else np.clip(frames * 255.0, 0, 255).round().astype(np.uint8)


def _finish_frames(video, ref: np.ndarray | None) -> np.ndarray:
    """Decoded video to uint8 (frames, height, width, 3). ref: the previous segment's end, which this one repeats.
    Both hold the same moment, so any colour difference is drift. It is removed here, before it adds up."""
    if isinstance(video, np.ndarray):
        chunk = lambda i, k: _to_uint8(video[i : i + k]).astype(np.float32)
        mean = lambda x: x.mean((0, 1, 2))
        done = lambda x: np.clip(x, 0, 255).round().astype(np.uint8)
    else:  # (frames, 3, height, width), 0..1. Converting on the GPU is far quicker than in RAM
        chunk = lambda i, k: (video[i : i + k].float() * 255.0).permute(0, 2, 3, 1)
        mean = lambda x: x.mean((0, 1, 2)).cpu().numpy()
        done = lambda x: x.clamp(0, 255).round().to(torch.uint8).cpu().numpy()
    shift = None
    if ref is not None:
        new = np.mean([mean(chunk(i, 1)) for i in range(len(ref))], axis=0)
        shift = np.clip(ref.mean((0, 1, 2)) - new, -8, 8).astype(np.float32)
        if not isinstance(video, np.ndarray):
            shift = torch.from_numpy(shift).to(video.device)
    parts = []
    for i in range(0, len(video), 16):
        x = chunk(i, 16)
        parts.append(done(x if shift is None else x + shift))
    return np.concatenate(parts)


def _write_video(frames: np.ndarray, dst: Path, fps: int):
    """Encode frames once, straight from memory. Sound is added when the whole film is joined."""
    h, w = frames.shape[1:3]
    err = dst.with_suffix(".log")
    with open(err, "wb") as ef:
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", *ENC_V, str(dst)],
            stdin=subprocess.PIPE, stderr=ef,
        )
        try:
            for i in range(0, len(frames), 16):
                ff.stdin.write(_to_uint8(frames[i : i + 16]).tobytes())
        except BrokenPipeError:
            pass  # the return code below carries the reason
        finally:
            try:
                ff.stdin.close()
            except OSError:
                pass
        code = ff.wait()
    msg = err.read_text(encoding="utf-8", errors="ignore")[-500:]
    err.unlink(missing_ok=True)
    if code != 0:
        raise RuntimeError(f"FFmpeg segment encode failed: {msg}")


def _read_tail(path: Path, count: int, fps: int, w: int, h: int) -> np.ndarray:
    """The last `count` frames of a clip, trimmed to the 8n+1 frames the video model needs."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-sseof", str(-(count / fps + 2.0)), "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True,
    ).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    keep = (min(len(f), count) - 1) // 8 * 8 + 1
    if keep < 1:
        raise RuntimeError("Could not read the end of the video being extended.")
    return f[-keep:].copy()


def _read_audio(path: Path, sr: int) -> np.ndarray:
    if not _has_audio(path):
        return np.zeros((2, 0), np.float32)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).T.copy()


class _Soundtrack:
    """One continuous stereo track. Continued segments overlap the previous one and are cross-faded there."""

    def __init__(self, sr: int):
        self.sr = sr
        self.data = np.zeros((2, 0), np.float32)

    def add(self, clip: np.ndarray, overlap_s: float, keep_s: float):
        clip = np.asarray(clip, np.float32)
        clip = np.repeat(clip.reshape(1, -1), 2, 0) if clip.ndim == 1 or clip.shape[0] == 1 else clip[:2]
        ov, keep = round(overlap_s * self.sr), round(keep_s * self.sr)
        clip = clip[:, : ov + keep]
        clip = np.pad(clip, ((0, 0), (0, ov + keep - clip.shape[1])))
        fade = min(ov, round(0.4 * self.sr), self.data.shape[1])
        if fade:
            t = np.linspace(0, 1, fade, dtype=np.float32)
            # Both sides hold the same sound here, so a plain linear fade keeps the level steady.
            self.data[:, -fade:] = self.data[:, -fade:] * (1 - t) + clip[:, ov - fade : ov] * t
        elif self.data.shape[1]:
            n = min(round(0.02 * self.sr), self.data.shape[1], keep)  # a cut: soften the edges so it does not click
            t = np.linspace(0, 1, n, dtype=np.float32)
            self.data[:, -n:] *= 1 - t
            clip = clip.copy()
            clip[:, ov : ov + n] *= t
        self.data = np.concatenate([self.data, clip[:, ov:]], axis=1)


def _has_audio(path: Path) -> bool:
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return bool(pr.stdout.strip())


def _normalize_clip(src: Path, dst: Path, w: int, h: int, fps: int):
    """Re-encode a source video to exactly match the new segments, so they can be joined cleanly. Picture only."""
    vf = f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps}"
    _ffmpeg(["-i", src, "-an", "-vf", vf, *ENC_V, dst], "normalise")


def _is_oom(exc: BaseException) -> bool:
    return "OutOfMemory" in type(exc).__name__ or "out of memory" in str(exc).lower()


def _swap_in(mod):
    """Copy a model to the GPU and keep its RAM copy. The returned function frees the GPU at once: nothing is copied back."""
    tensors = [*mod.parameters(), *mod.buffers()]
    ram = [t.data for t in tensors]

    def undo():
        for t, d in zip(tensors, ram):
            t.data = d

    try:
        for t in tensors:
            t.data = t.data.to("cuda", non_blocking=True)
    except Exception:
        undo()
        raise
    return undo


def _pin(mod):
    """Locked RAM copies several times faster to the GPU. Optional, so a failure is fine."""
    try:
        for t in [*mod.parameters(), *mod.buffers()]:
            t.data = t.data.pin_memory()
    except RuntimeError:
        pass


class _GpuKeeper:
    """For GPUs that hold most, but not all, of the video model (A100 40 GB).

    Group offload copies all 48 blocks from RAM for every step, and that copy takes longer than the maths. The keeper
    leaves as many blocks as fit on the GPU and streams only the rest. Every block also stays in locked RAM, so dropping
    some to make room (for the decoder or a larger picture) costs nothing, and the next step loads them again.
    """

    MARGIN_GB = 1.5

    def _guess(self, tokens: int) -> float:
        return self.rest_gb + 2 * self.block_gb + 0.5 + 0.25 * tokens / 1000

    def __init__(self, transformer, log=lambda m: None):
        self.log = log
        self.top = transformer._diffusers_hook.get_hook("group_offloading").group
        self.groups = [b._diffusers_hook.get_hook("group_offloading").group for b in transformer.transformer_blocks]
        n = len(self.groups)
        size = lambda ts: sum(t.numel() * t.element_size() for t in ts) / 1024**3
        self.block_gb = max(size(b.parameters()) for b in transformer.transformer_blocks)
        self.rest_gb = max(0.0, size(transformer.parameters()) - self.block_gb * n)
        # Streamed blocks are spread out, so each can load while its neighbours compute. The order is fixed:
        # changing the count then moves only the difference.
        self.order = sorted(range(n), key=lambda i: int(format(i, "010b")[::-1], 2))
        self.kept: set[int] = set()
        self.margin = self.MARGIN_GB
        self.need: dict = {}  # working memory per picture size, measured
        self._on = [g.onload_ for g in self.groups]
        self._off = [g.offload_ for g in self.groups]
        for i, g in enumerate(self.groups):
            g.onload_ = lambda i=i: self._onload(i)
            g.offload_ = lambda i=i: None if i in self.kept else self._off[i]()
        self.transformer, self.inner = transformer, transformer.forward
        self.forward = self._forward
        transformer.forward = self.forward

    def loaded(self, i: int) -> bool:
        return next(self.groups[i].modules[0].parameters()).device.type != "cpu"

    def _onload(self, i: int):
        if i in self.kept and self.loaded(i):
            # diffusers relies on this wait to finish the copy of the block before this one.
            self.groups[i].stream.synchronize()
        else:
            self._on[i]()

    def free_gb(self) -> float:
        cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        return (torch.cuda.mem_get_info(0)[0] + cached) / 1024**3

    def _drop(self, idx):
        idx = [i for i in idx if self.loaded(i)]
        if idx:
            self.groups[idx[0]].stream.synchronize()
            for i in idx:
                self._off[i]()
            torch.cuda.empty_cache()

    def make_room(self, gb: float):
        short = gb - self.free_gb()
        if short > 0:
            here = [i for i in self.order if self.loaded(i)]
            self._drop(here[: int(short / self.block_gb) + 1])

    def release(self):
        self._drop(self.order)

    def _plan(self, key, tokens: int):
        need = self.need.get(key) or self._guess(tokens)
        room = self.free_gb() + self.block_gb * sum(self.loaded(i) for i in self.order) - need - self.margin
        n = max(0, min(len(self.order), int(room / self.block_gb)))
        kept = set(self.order[len(self.order) - n :])
        self._drop([i for i in self.order if i not in kept])
        self.kept = kept

    def _forward(self, *args, **kwargs):
        hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        key = tuple(hs.shape)
        for attempt in range(3):
            self._plan(key, hs.shape[0] * hs.shape[1])
            settled = all(self.loaded(i) for i in self.kept)
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            try:
                out = self.inner(*args, **kwargs)
            except Exception as exc:
                if attempt == 2 or not _is_oom(exc):
                    raise
                out = None
            # diffusers puts its own forward back after the first call, when it starts to load blocks ahead.
            if self.transformer.forward is not self.forward:
                self.inner, self.transformer.forward = self.transformer.forward, self.forward
            if out is not None:
                if settled:
                    self.need[key] = (torch.cuda.max_memory_allocated() - base) / 1024**3
                return out
            # The exception is gone here, so the tensors of the failed try are free as well.
            # The larger margin stays, or every later step would fail once before it works.
            self.margin += 2.0
            self.release()
            self.top.offload_()
            _free()
            self.log("GPU memory was tight: keeping fewer blocks on the GPU and repeating this step.")


# How the VAE may split a picture: whole, or (tile, step) in pixels. The library default (512, 448) overlaps too little:
# it leaves faint dark lines, and in a long film every segment starts from the one before, so the lines add up.
TILES = (None, (1024, 768), (768, 576), (512, 384))


def _seamless(vae, first_decode: int):
    """Encode and decode the picture whole when memory allows, else in the largest tiles that fit. Remembers what fits."""
    fits: dict = {}
    vae.studio_need = {}  # GB of room each picture size really used

    def wrap(attr: str, first: int):
        orig = getattr(vae, attr)

        def call(x, *args, **kwargs):
            key = (attr, tuple(x.shape))
            level = fits.get(key, first)
            while True:
                if TILES[level] is None:
                    vae.disable_tiling()
                else:
                    tile, step = TILES[level]
                    vae.enable_tiling(tile_sample_min_height=tile, tile_sample_min_width=tile, tile_sample_stride_height=step, tile_sample_stride_width=step)
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                try:
                    out = orig(x, *args, **kwargs)
                    fits[key] = level
                    vae.studio_need[key] = (torch.cuda.max_memory_allocated() - base) / 1024**3 + 3.0
                    vae.studio_tiles = "whole picture" if TILES[level] is None else f"{TILES[level][0]} px tiles"
                    return out
                except Exception as exc:
                    if not _is_oom(exc) or level + 1 >= len(TILES):
                        raise
                level += 1
                _free()

        setattr(vae, attr, call)

    wrap("encode", 0)
    wrap("decode", first_decode)


def _wrap_lazy_cuda_decode(pipe, step_fn, keeper: _GpuKeeper | None = None):
    """Keep the VAEs and the vocoder in RAM and put each on the GPU only for its own call."""
    def _move(x, dev):
        if isinstance(x, torch.Tensor):
            return x.to(dev)
        if isinstance(x, tuple):
            return tuple(_move(i, dev) for i in x)
        if isinstance(x, list):
            return [_move(i, dev) for i in x]
        if isinstance(x, dict):
            return {k: _move(v, dev) for k, v in x.items()}
        if hasattr(x, "sample") and isinstance(x.sample, torch.Tensor):
            x.sample = x.sample.to(dev)
            return x
        return x

    def _wrap_method(mod, attr, label, room_gb, output_to_cpu=False):
        orig = getattr(mod, attr)

        def once(args, kwargs):
            undo = _swap_in(mod)
            try:
                out = orig(*_move(args, "cuda"), **_move(kwargs, "cuda"))
                return _move(out, "cpu") if output_to_cpu else out
            finally:
                undo()

        def wrapped(*args, **kwargs):
            if label:
                step_fn(label)
            if keeper:
                # The first time at a picture size all the room is given, so the largest tiles are tried.
                keeper.make_room(room_gb if attr not in ("encode", "decode") or mod is not pipe.vae else mod.studio_need.get((attr, tuple(args[0].shape)), 99))
                try:
                    return once(args, kwargs)
                except Exception as exc:
                    if not _is_oom(exc):
                        raise
                keeper.release()
            _free()
            try:
                return once(args, kwargs)
            finally:
                _free()

        setattr(mod, attr, wrapped)

    for mod in (pipe.vae, pipe.audio_vae, pipe.vocoder):
        mod.to("cpu")
    if keeper:
        for mod in (pipe.connectors, pipe.vae, pipe.audio_vae, pipe.vocoder):
            _pin(mod)
        _wrap_method(pipe.connectors, "forward", None, 8)
    _wrap_method(pipe.vae, "encode", "Reading the start frames", 8)
    _wrap_method(pipe.vae, "decode", "Decoding video frames", 16, output_to_cpu=keeper is None)
    _wrap_method(pipe.audio_vae, "decode", "Decoding sound", 4, output_to_cpu=True)
    _wrap_method(pipe.vocoder, "forward", "Decoding 48 kHz stereo sound", 4, output_to_cpu=True)


def _run_video_job(job_id: str, job: dict, ctx: dict):
    import os
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    STATE = ctx["STATE"]
    state_lock = ctx["state_lock"]
    save_state = ctx["save_state"]
    log_job = ctx["log_job"]
    VIDEOS_DIR = ctx["VIDEOS_DIR"]
    SEGMENTS_DIR = ctx["SEGMENTS_DIR"]
    RESOLUTION_MATRIX = ctx["RESOLUTION_MATRIX"]
    get_vram_gb = ctx["get_vram_gb"]
    get_compute_cap = ctx["get_compute_cap"]
    supports_hw_fp8 = ctx["supports_hw_fp8"]

    from accelerate import init_empty_weights
    from diffusers import (
        LTX2ConditionPipeline,
        LTX2ImageToVideoPipeline,
        LTX2LatentUpsamplePipeline,
        LTX2Pipeline,
        LTX2VideoTransformer3DModel,
    )
    from diffusers.pipelines.ltx2.latent_upsampler import LTX2LatentUpsamplerModel
    from diffusers.pipelines.ltx2.pipeline_ltx2_condition import LTX2VideoCondition
    from diffusers.pipelines.ltx2.utils import (
        DEFAULT_NEGATIVE_PROMPT,
        DISTILLED_SIGMA_VALUES,
        STAGE_2_DISTILLED_SIGMA_VALUES,
    )
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from torchao.prototype.safetensors.safetensors_support import unflatten_tensor_state_dict

    MODEL_ID = job.get("model_repo") or ctx["DEFAULT_VIDEO_MODEL"]
    neg_prompt = (job.get("negative_prompt") or "").strip() or DEFAULT_NEGATIVE_PROMPT
    aspect = job.get("aspect_ratio", "16:9")
    preset_key = job["preset"]
    # Safe fallback for hot-reload compatibility when 540p is requested on an already-running server
    fallback_540 = {
        "16:9": {"stage1": (544, 960), "two_stage": False, "crop": None, "label": "960×544"},
        "9:16": {"stage1": (960, 544), "two_stage": False, "crop": None, "label": "544×960"},
        "1:1": {"stage1": (576, 576), "two_stage": False, "crop": None, "label": "576×576"},
    }
    spec = RESOLUTION_MATRIX.get(aspect, {}).get(preset_key) or fallback_540[aspect]
    height, width = spec["stage1"]
    two_stage = spec["two_stage"]
    crop_hw = spec["crop"]
    default_frames = int(job["num_frames"])
    frame_rate = float(job.get("fps", 24))
    base_seed = int(job["seed"])
    req_steps = int(job.get("num_steps", 8))
    guidance = float(job.get("guidance_scale", 1.0))
    mode = job.get("mode", "t2v")
    image_path = job.get("image_path")
    prepend_video_path = job.get("prepend_video_path")
    lora_repo = (job.get("lora_repo") or "").strip()
    lora_scale = float(job.get("lora_scale", 0.8))

    # CRITICAL QUALITY FIX: Distilled LTX-2.5 checkpoints (unsloth/LTX-2.5-FP8, uncensored v1.1 FP8)
    # MUST run with DISTILLED_SIGMA_VALUES (8-step) + STAGE_2_DISTILLED_SIGMA_VALUES (3-step)!
    # Passing 28 linear steps into a distilled model causes blurry/sloppy/distorted video & 4x slower renders.
    is_distilled = ("LTX-2.5-FP8" in MODEL_ID) or ("uncensored" in MODEL_ID.lower()) or ("distilled" in MODEL_ID.lower())
    custom_steps_override = bool(job.get("allow_custom_steps", False))
    use_distilled_schedule = is_distilled and (not custom_steps_override or req_steps == 8)
    if is_distilled and req_steps != 8 and use_distilled_schedule:
        log_job(job_id, f"Auto-corrected steps from {req_steps} -> official 8+3 distilled sigma schedule (prevents sloppy output on distilled LTX-2.5!).")
    effective_cfg = 1.0 if use_distilled_schedule else guidance
    use_cfg = effective_cfg > 1.01

    beats = job.get("segment_beats") or [
        {
            "prompt": job["composed_prompt"],
            "transition": "i2v" if (mode == "i2v" and image_path) else "t2v",
            "num_frames": default_frames,
        }
    ]
    total_segs = len(beats)

    fast_gpu = get_vram_gb() >= 45.0
    use_fp8 = supports_hw_fp8() and MODEL_ID == "unsloth/LTX-2.5-FP8"
    keep_gpu = not fast_gpu and not use_fp8 and get_vram_gb() >= 30.0  # A100 40 GB: most of the model fits
    cc = get_compute_cap()
    CACHE = ctx["CACHE"]          # survives between jobs: keeps loaded weights warm
    HOLDER = ctx["DECODE_HOLDER"]  # lets the warm pipeline report to whichever job is running
    step = ctx["step"]
    warmup = job.get("job_type") == "warmup"
    HOLDER["fn"] = lambda m: step(job_id, m)
    HOLDER["log"] = lambda m: log_job(job_id, m, level="warn")

    t0 = time.time()
    timings: dict[str, float] = {}
    pipe_enc = t2v_pipe = i2v_pipe = transformer = latent_upsampler = upsample_pipe = None
    keeper = writer = enc_undo = None
    ok = False

    try:
        _free()
        est_sec = round(sum(int(b.get("num_frames", default_frames)) for b in beats) / frame_rate, 1)
        what = "Warm-up" if warmup else (f"Long film, {total_segs} segments, ~{est_sec}s" if total_segs > 1 else f"{mode.upper()} clip, ~{est_sec}s")
        log_job(
            job_id,
            f"Start: {what} | {aspect} {spec['label']} @ {int(frame_rate)}fps | "
            f"{'8+3 distilled' if use_distilled_schedule else str(req_steps) + ' steps'}, CFG {effective_cfg} | "
            f"{'FP8' if use_fp8 else 'BF16'}, {'all on GPU' if fast_gpu else 'most blocks on GPU' if keep_gpu else 'block offload'} (cc {cc[0]}.{cc[1]})",
            phase="encode",
            progress=4,
        )

        pipe_key = (MODEL_ID, use_fp8, lora_repo, lora_scale if lora_repo else 0, ENGINE_REV)
        if CACHE.get("pipe_key") not in (None, pipe_key):
            log_job(job_id, "Model or LoRA changed: releasing the previous engine.")
            CACHE.clear()
            _free()

        # --- Phase 1: prompt embeddings. Cached on disk, so repeats skip the 12B text encoder ---
        t1 = time.time()
        embed_dir = ctx["EMBED_DIR"]

        def embed_path(p_txt: str) -> Path:
            raw = json.dumps([MODEL_ID, p_txt, neg_prompt if use_cfg else None])
            return embed_dir / (hashlib.sha256(raw.encode()).hexdigest()[:32] + ".pt")

        embeds: dict[str, tuple] = {}
        for p_txt in {b["prompt"] for b in beats}:
            f = embed_path(p_txt)
            if f.exists():
                try:
                    embeds[p_txt] = torch.load(f, map_location="cpu", weights_only=True)
                    f.touch()
                except Exception:
                    f.unlink(missing_ok=True)
        todo = [p for p in dict.fromkeys(b["prompt"] for b in beats) if p not in embeds]
        if embeds:
            log_job(job_id, f"Reusing {len(embeds)} cached prompt embedding(s).")
        if todo and not use_cfg:
            # Reading the 22 GB text model takes about a minute, so one pass also covers the videos waiting in the queue.
            with state_lock:
                waiting = [j for j in STATE["jobs"].values() if j["status"] == "queued" and j.get("segment_beats")
                           and (j.get("model_repo") or ctx["DEFAULT_VIDEO_MODEL"]) == MODEL_ID and float(j.get("guidance_scale") or 1.0) <= 1.0]
                ahead = list(dict.fromkeys(b["prompt"] for j in waiting for b in j["segment_beats"]))
            ahead = [p for p in ahead if p not in embeds and p not in todo and not embed_path(p).exists()][:30]
            if ahead:
                log_job(job_id, f"Also reading {len(ahead)} prompt(s) of videos waiting in the queue")
                todo += ahead
        if todo:
            # Only keep the video engine loaded next to the text encoder when it truly fits.
            have_enc = CACHE.get("enc_model") == MODEL_ID
            if "t2v" in CACHE and (_free_vram_gb() < 28.0 if fast_gpu else not have_enc and _avail_ram_gb() < 26.0):
                log_job(job_id, "Not enough memory to keep the engine warm while encoding: releasing it.")
                CACHE.clear()
                _free()
            if CACHE.get("enc_model") == MODEL_ID:
                pipe_enc = CACHE["enc"]
            else:
                log_job(job_id, f"Phase 1/4: loading text encoder for {len(todo)} prompt(s)", phase="encode", progress=8)
                pipe_enc = LTX2Pipeline.from_pretrained(
                    MODEL_ID,
                    transformer=None, vae=None, audio_vae=None, vocoder=None, connectors=None,
                    duration_head=None, prompt_enhancer=None, processor=None,
                    dtype=torch.bfloat16,
                )
            if fast_gpu:
                pipe_enc.text_encoder.to("cuda")
            elif keep_gpu:
                if "keeper" in CACHE:
                    CACHE["keeper"].release()
                enc_undo = _swap_in(pipe_enc.text_encoder)
            else:
                pipe_enc.enable_sequential_cpu_offload()
            with torch.no_grad():
                for idx, p_txt in enumerate(todo):
                    _check_cancel(ctx, job_id)
                    step(job_id, f"Encoding prompt {idx + 1}/{len(todo)}", 10 + int(12 * (idx + 1) / len(todo)))
                    out = pipe_enc.encode_prompt(
                        prompt=p_txt,
                        negative_prompt=neg_prompt if use_cfg else None,
                        do_classifier_free_guidance=use_cfg,
                    )
                    embeds[p_txt] = tuple(t.cpu() if t is not None else None for t in out)
                    try:
                        torch.save(embeds[p_txt], embed_path(p_txt))
                    except Exception as se:
                        log_job(job_id, f"Could not cache prompt embedding: {se}", level="warn")
            if fast_gpu and _avail_ram_gb() > 40.0:
                pipe_enc.text_encoder.to("cpu")
                CACHE["enc"], CACHE["enc_model"] = pipe_enc, MODEL_ID
            elif keep_gpu:
                enc_undo()
                enc_undo = None
                # Not before the engine is loaded: loading it needs the RAM.
                if "t2v" in CACHE and _avail_ram_gb() > 14.0:
                    CACHE["enc"], CACHE["enc_model"] = pipe_enc, MODEL_ID
            pipe_enc = None
            _free()
        encoded_beats = [embeds[b["prompt"]] for b in beats]
        timings["encode"] = time.time() - t1
        _check_cancel(ctx, job_id)

        # --- Phase 2: video engine. Loaded once, then reused by later jobs ---
        t1 = time.time()
        if "t2v" in CACHE:
            log_job(job_id, "Phase 2/4: engine already warm, skipping model load.", phase="load_dit", progress=34)
            t2v_pipe, i2v_pipe = CACHE["t2v"], CACHE["i2v"]
        else:
            if use_fp8:
                log_job(job_id, "Phase 2/4: loading LTX-2.5 FP8 transformer (19 GB)", phase="load_dit", progress=26)
                fp8_path = hf_hub_download(MODEL_ID, "LTX-2.5-FP8.safetensors")
                tensors = {}
                with safe_open(fp8_path, framework="pt", device="cpu") as f:
                    metadata = f.metadata()
                    for k in f.keys():
                        tensors[k] = f.get_tensor(k)
                res = unflatten_tensor_state_dict(tensors, metadata)
                state_dict = {}
                for part in (res if isinstance(res, tuple) else (res,)):
                    if isinstance(part, dict):
                        state_dict.update(part)
                state_dict = {(k[len("unsloth_root::"):] if k.startswith("unsloth_root::") else k): v for k, v in state_dict.items()}
                del tensors, res
                gc.collect()
                config = json.loads(Path(hf_hub_download(MODEL_ID, "transformer/config.json")).read_text(encoding="utf-8"))
                with init_empty_weights():
                    transformer = LTX2VideoTransformer3DModel.from_config(config)
                transformer.load_state_dict(state_dict, strict=True, assign=True)
                del state_dict
                gc.collect()
                t2v_pipe = LTX2Pipeline.from_pretrained(
                    MODEL_ID, text_encoder=None, transformer=transformer,
                    duration_head=None, prompt_enhancer=None, processor=None, dtype=torch.bfloat16,
                )
            else:
                log_job(job_id, f"Phase 2/4: loading full BF16 transformer from {MODEL_ID}", phase="load_dit", progress=26)
                t2v_pipe = LTX2Pipeline.from_pretrained(
                    MODEL_ID, text_encoder=None,
                    duration_head=None, prompt_enhancer=None, processor=None, dtype=torch.bfloat16,
                )
            _check_cancel(ctx, job_id)

            if lora_repo:
                try:
                    log_job(job_id, f"Fusing LoRA {lora_repo} (scale {lora_scale})", progress=33)
                    t2v_pipe.load_lora_weights(lora_repo)
                    t2v_pipe.fuse_lora(lora_scale=lora_scale)
                except Exception as le:
                    log_job(job_id, f"LoRA could not be applied, rendering WITHOUT it: {le}", level="warn")

            _seamless(t2v_pipe.vae, 0 if get_vram_gb() >= 30.0 else 3)
            if not keep_gpu:
                t2v_pipe.connectors.to("cuda")
            if fast_gpu:
                t2v_pipe.transformer.to("cuda")
                t2v_pipe.vae.to("cuda")
                t2v_pipe.audio_vae.to("cuda")
                t2v_pipe.vocoder.to("cuda")
            else:
                # Stream DiT blocks from RAM and keep the VAEs on CPU until they decode.
                t2v_pipe.transformer.enable_group_offload(
                    onload_device=torch.device("cuda"), offload_device=torch.device("cpu"),
                    offload_type="block_level", num_blocks_per_group=1, use_stream=True,
                )
                if keep_gpu:
                    CACHE["keeper"] = _GpuKeeper(t2v_pipe.transformer, lambda m: HOLDER["log"](m))
                _wrap_lazy_cuda_decode(t2v_pipe, lambda m: HOLDER["fn"](m), CACHE.get("keeper"))

            # The I2V pipeline shares every component, so chaining segments costs no extra memory.
            i2v_sig = inspect.signature(LTX2ImageToVideoPipeline.__init__).parameters
            i2v_pipe = LTX2ImageToVideoPipeline(**{k: v for k, v in t2v_pipe.components.items() if k in i2v_sig})
            CACHE.update({"t2v": t2v_pipe, "i2v": i2v_pipe, "pipe_key": pipe_key})

        keeper = CACHE.get("keeper")
        if "cond" not in CACHE:
            cond_sig = inspect.signature(LTX2ConditionPipeline.__init__).parameters
            parts = {k: v for k, v in t2v_pipe.components.items() if k in cond_sig}
            CACHE["cond"] = LTX2ConditionPipeline(**parts)  # shares the loaded weights
        cond_pipe = CACHE["cond"]

        if two_stage:
            if "upsampler" not in CACHE:
                CACHE["upsampler"] = LTX2LatentUpsamplerModel.from_pretrained(MODEL_ID, subfolder="latent_upsampler", dtype=torch.bfloat16)
                if fast_gpu:
                    CACHE["upsampler"].to("cuda")
            latent_upsampler = CACHE["upsampler"]
            upsample_pipe = LTX2LatentUpsamplePipeline(vae=t2v_pipe.vae, latent_upsampler=latent_upsampler)
        timings["load"] = time.time() - t1

        if warmup:
            ok = True
            elapsed = round(time.time() - t0, 1)
            with state_lock:
                STATE["jobs"][job_id].update({"status": "completed", "phase": "done", "progress": 100, "elapsed_s": elapsed})
                save_state(STATE)
            log_job(job_id, f"Engine warm and ready in {elapsed}s.", phase="done", progress=100)
            return

        # --- Phase 3: render segments one at a time, straight to disk ---
        log_job(job_id, "Phase 3/4: rendering", phase="stage1", progress=36)
        segment_files: list[Path] = []
        anchor_pil: Image.Image | None = None
        if image_path and Path(image_path).exists():
            anchor_pil = Image.open(image_path).convert("RGB")

        total_out_frames = 0
        full_h, full_w = (height * 2, width * 2) if two_stage else (height, width)
        out_h, out_w = crop_hw if (two_stage and crop_hw) else (full_h, full_w)
        # A continued segment is given the real end of the previous one, so direction, speed and sound carry on.
        # One still frame can not show motion, which made subjects reverse or stall at every join.
        ctx_len = 25 if height * width <= 960 * 544 and not two_stage else (17 if get_vram_gb() >= 35.0 else 9)
        ctx_frames: np.ndarray | None = None
        prev_audio_lat = None
        audio_sr = int(t2v_pipe.vocoder.config.output_sampling_rate)
        step_kwargs = {"sigmas": DISTILLED_SIGMA_VALUES} if use_distilled_schedule else {"num_inference_steps": req_steps}
        s1_total = len(DISTILLED_SIGMA_VALUES) if use_distilled_schedule else req_steps
        s2_total = len(STAGE_2_DISTILLED_SIGMA_VALUES)
        track = _Soundtrack(audio_sr)

        if prepend_video_path:
            if not Path(prepend_video_path).exists():
                raise RuntimeError("The video being extended was deleted before the render finished.")
            step(job_id, "Matching the original video to the new segments", 36)
            norm_src = SEGMENTS_DIR / f"{job_id}_prepend.mp4"
            _normalize_clip(Path(prepend_video_path), norm_src, out_w, out_h, int(frame_rate))
            segment_files.append(norm_src)
            tail = _read_tail(norm_src, ctx_len, int(frame_rate), out_w, out_h)
            py, px = full_h - out_h, full_w - out_w
            ctx_frames = np.pad(tail, ((0, 0), (py // 2, py - py // 2), (px // 2, px - px // 2), (0, 0)), mode="edge")
            pr = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(norm_src)], capture_output=True, text=True)
            src_frames = int(pr.stdout.strip().strip(","))
            track.add(_read_audio(Path(prepend_video_path), audio_sr), 0.0, src_frames / frame_rate)
            total_out_frames = src_frames

        for _pipe in (t2v_pipe, i2v_pipe, cond_pipe):
            _pipe._callback_tensor_inputs = ["latents", "prompt_embeds", "negative_prompt_embeds", "audio_latents"]

        def make_cb(label: str, tot: int, p0: int, p1: int, lead=None, keep: dict | None = None):
            """lead: sound latents of the previous segment's end, held in place while the rest is generated."""
            def _cb(_p, i, _ts, kw):
                _check_cancel(ctx, job_id)
                a = kw.pop("audio_latents")
                if lead is not None:
                    sigma = float(_p.scheduler.sigmas[i + 1])
                    ref = lead.to(device=a.device, dtype=a.dtype)
                    # In place: the pipelines do not take audio latents back from a callback.
                    a[:, : ref.shape[1]] = (1 - sigma) * ref + sigma * torch.randn_like(ref)
                if keep is not None and i + 1 >= tot:
                    keep["t"] = time.time()
                    keep["audio"] = a.detach().float().cpu().clone()
                shown = min(i + 1, tot)
                step(job_id, f"{label}: step {shown}/{tot}", min(93, p0 + int((shown / max(1, tot)) * (p1 - p0))))
                return kw
            return _cb

        def save_segment(seg_frames, dst: Path, number: int):
            _write_video(seg_frames, dst, int(frame_rate))
            with state_lock:
                j = STATE["jobs"][job_id]
                j.setdefault("completed_segments", []).append(f"/segments/{dst.name}")
                j["segments_done"], j["segments_total"] = number, total_segs
                save_state(STATE)

        writer = ThreadPoolExecutor(max_workers=1)
        writing: list = []
        for seg_idx, (beat, emb_tuple) in enumerate(zip(beats, encoded_beats)):
            _check_cancel(ctx, job_id)
            t_seg = time.time()
            pe, pm, ne, nm = emb_tuple
            seg_frames_req = ((int(beat.get("num_frames", default_frames)) - 1) // 8) * 8 + 1
            transition = beat.get("transition", "chain" if seg_idx > 0 else ("i2v" if anchor_pil is not None else "t2v"))
            continues = transition == "chain" and ctx_frames is not None
            use_i2v_now = not continues and transition in ("chain", "i2v") and anchor_pil is not None
            active_pipe = cond_pipe if continues else i2v_pipe if use_i2v_now else t2v_pipe
            lead_n = len(ctx_frames) if continues else 0
            if continues:
                seg_frames_req += lead_n - 1  # the repeated part is cut off again, so the film keeps its planned length
            keep: dict = {}
            lead_audio = None
            if continues and prev_audio_lat is not None:
                per_frame = prev_audio_lat.shape[1] / prev_audio_frames
                lead_audio = prev_audio_lat[:, -max(1, round(lead_n * per_frame)):]

            seg_p_base = 36 + int((seg_idx / total_segs) * 56)
            seg_p_span = max(4, int(56 / total_segs))
            seg_tag = f"Segment {seg_idx + 1}/{total_segs}"

            generator = torch.Generator("cuda").manual_seed(base_seed if beat.get("same_seed") else base_seed + seg_idx * 37)
            shared = dict(
                prompt_embeds=pe.to("cuda"),
                prompt_attention_mask=pm.to("cuda"),
                num_frames=seg_frames_req,
                frame_rate=frame_rate,
                guidance_scale=effective_cfg,
                audio_guidance_scale=effective_cfg,
                stg_scale=0.0 if use_distilled_schedule else 1.0,
                audio_stg_scale=0.0 if use_distilled_schedule else 1.0,
                modality_scale=1.0 if use_distilled_schedule else 3.0,
                audio_modality_scale=1.0 if use_distilled_schedule else 3.0,
                generator=generator,
                return_dict=False,
            )
            if use_cfg and ne is not None:
                shared["negative_prompt_embeds"] = ne.to("cuda")
                shared["negative_prompt_attention_mask"] = nm.to("cuda")
            if use_i2v_now:
                target_w, target_h = (width * 2, height * 2) if two_stage else (width, height)
                shared["image"] = _fit_image(anchor_pil, target_w, target_h)
            if continues:
                shared["conditions"] = [LTX2VideoCondition(frames=ctx_frames, index=0, strength=1.0)]
            shared["callback_on_step_end_tensor_inputs"] = ["latents", "audio_latents"]

            log_job(job_id, f"{seg_tag}: {f'continuing from the last {lead_n} frames' if continues else 'from the start image' if use_i2v_now else 'text to video'}, {width}×{height}, {seg_frames_req} frames", phase="stage1", progress=seg_p_base)
            if two_stage:
                s1_lat, aud_lat = active_pipe(
                    height=height, width=width, output_type="latent",
                    callback_on_step_end=make_cb(f"{seg_tag}, stage 1", s1_total, seg_p_base, seg_p_base + int(seg_p_span * 0.50), lead_audio),
                    **step_kwargs, **shared,
                )
                _free()

                with state_lock:
                    STATE["jobs"][job_id]["phase"] = "upscale"
                step(job_id, f"{seg_tag}: 2× upscale to {width * 2}×{height * 2}", seg_p_base + int(seg_p_span * 0.56))
                if keeper:
                    keeper.make_room(12)
                undo = [] if fast_gpu else [_swap_in(latent_upsampler), _swap_in(t2v_pipe.vae)]
                up_lat = upsample_pipe(latents=s1_lat, output_type="latent", return_dict=False)[0]
                del s1_lat
                for u in undo:
                    u()
                _free()

                with state_lock:
                    STATE["jobs"][job_id]["phase"] = "stage2"
                video, audio = active_pipe(
                    height=full_h, width=full_w,  # not taken from the latents: the default would be 512×768
                    sigmas=STAGE_2_DISTILLED_SIGMA_VALUES,
                    latents=up_lat,
                    audio_latents=aud_lat,
                    noise_scale=STAGE_2_DISTILLED_SIGMA_VALUES[0],
                    output_type="pt",
                    callback_on_step_end=make_cb(f"{seg_tag}, stage 2", s2_total, seg_p_base + int(seg_p_span * 0.64), seg_p_base + seg_p_span, lead_audio, keep),
                    **shared,
                )
                del up_lat, aud_lat
            else:
                video, audio = active_pipe(
                    height=height, width=width, output_type="pt",
                    callback_on_step_end=make_cb(seg_tag, s1_total, seg_p_base, seg_p_base + seg_p_span, lead_audio, keep),
                    **step_kwargs, **shared,
                )

            t_steps = keep.get("t", t_seg)
            frames = _finish_frames(video[0], ctx_frames if continues else None)
            # Kept uncropped: a cropped frame would be enlarged again, a slow zoom that builds up over a long film.
            ctx_frames = frames[-ctx_len:].copy()
            prev_audio_lat, prev_audio_frames = keep.get("audio"), len(frames)
            sound = audio[0].float().cpu().numpy()
            track.add(sound, lead_n / frame_rate, (len(frames) - lead_n) / frame_rate)
            frames = frames[lead_n:]
            fh, fw = frames.shape[1:3]
            y0, x0 = (fh - out_h) // 2, (fw - out_w) // 2
            frames = frames[:, y0 : y0 + out_h, x0 : x0 + out_w]
            total_out_frames += len(frames)

            # The file is written while the next segment renders. At most two wait, to limit the RAM they hold.
            while len(writing) > 1:
                writing.pop(0).result()
            web_seg = SEGMENTS_DIR / f"{job_id}_s{seg_idx:03d}.mp4"
            segment_files.append(web_seg)
            writing.append(writer.submit(save_segment, frames, web_seg, seg_idx + 1))

            del video, audio, frames, sound, shared
            _free()
            on_gpu = f", {len(keeper.kept)}/{len(keeper.groups)} blocks kept on GPU" if keeper else ""
            log_job(job_id, f"{seg_tag}: done in {time.time() - t_seg:.0f}s (steps {t_steps - t_seg:.0f}s, decode {time.time() - t_steps:.0f}s, {getattr(t2v_pipe.vae, 'studio_tiles', 'tiled')}{on_gpu})")

        for w in writing:
            w.result()

        # --- Phase 4: join segments. Video is copied, not re-encoded, so this takes seconds ---
        _check_cancel(ctx, job_id)
        t1 = time.time()
        ts_slug = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        tag_mode = f"long{len(segment_files)}x" if len(segment_files) > 1 else mode
        filename = f"ltx25_{tag_mode}_{aspect.replace(':', 'x')}_{preset_key}_{ts_slug}_{job_id[:6]}.mp4"
        output_path = VIDEOS_DIR / filename

        log_job(job_id, f"Phase 4/4: joining {len(segment_files)} part(s) and adding sound", phase="mux", progress=95)
        sound_raw = SEGMENTS_DIR / f"{job_id}_sound.f32"
        sound_raw.write_bytes(np.clip(track.data, -1, 1).T.astype("<f4").tobytes())
        concat_txt = SEGMENTS_DIR / f"{job_id}_concat.txt"
        concat_txt.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in segment_files), encoding="utf-8")
        join_args = ["-f", "concat", "-safe", "0", "-i", concat_txt, "-f", "f32le", "-ar", audio_sr, "-ac", 2, "-i", sound_raw, "-map", "0:v:0", "-map", "1:a:0"]
        try:
            _ffmpeg([*join_args, "-c:v", "copy", *ENC_A, "-movflags", "+faststart", output_path], "join")
        except RuntimeError as je:
            log_job(job_id, f"Fast join failed, re-encoding instead: {je}", level="warn")
            _ffmpeg([*join_args, *ENC_V, *ENC_A, "-movflags", "+faststart", output_path], "join")
        timings["join"] = time.time() - t1

        duration_s = round(total_out_frames / frame_rate, 1)
        try:
            pr = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(output_path)],
                capture_output=True, text=True,
            )
            if pr.returncode == 0 and pr.stdout.strip():
                duration_s = round(float(pr.stdout.strip()), 1)
        except Exception:
            pass

        elapsed = round(time.time() - t0, 1)
        size_mb = round(output_path.stat().st_size / (1024 * 1024), 2)

        video_meta = {
            "id": job_id,
            "media_type": "video",
            "is_long": total_segs > 1 or bool(prepend_video_path),
            "num_segments": total_segs,
            "duration_s": duration_s,
            "filename": filename,
            "url": f"/videos/{filename}",
            "prompt": job["prompt"],
            "negative_prompt": job.get("negative_prompt", ""),
            "audio_prompt": job.get("audio_prompt", ""),
            "camera_motion": job.get("camera_motion", "none"),
            "style": job.get("style", "none"),
            "lighting": job.get("lighting", "none"),
            "motion": job.get("motion", "balanced"),
            "lora_repo": lora_repo,
            "model_repo": MODEL_ID,
            "mode": tag_mode,
            "aspect_ratio": aspect,
            "preset": preset_key,
            "resolution": f"{out_w}×{out_h}",
            "num_frames": total_out_frames,
            "num_steps": s1_total,
            "guidance_scale": effective_cfg,
            "fps": int(frame_rate),
            "seed": base_seed,
            "size_mb": size_mb,
            "elapsed_s": elapsed,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with state_lock:
            STATE["jobs"][job_id].update({"status": "completed", "phase": "done", "progress": 100, "elapsed_s": elapsed, "video": video_meta, "media": video_meta, "completed_segments": []})
            STATE["videos"].insert(0, video_meta)
            save_state(STATE)
        ok = True
        spent = ", ".join(f"{k} {v:.0f}s" for k, v in timings.items())
        log_job(job_id, f"DONE: {filename} | {out_w}×{out_h}, {duration_s}s, {size_mb} MB | {elapsed}s total ({spent})", phase="done", progress=100)
    except Exception as exc:
        _finish_error(ctx, job_id, exc)
    finally:
        if writer:
            writer.shutdown(wait=True, cancel_futures=True)
        if enc_undo:
            enc_undo()
        if keeper and ok:
            keeper.release()  # chat, image and voice jobs need the GPU too, and loading again takes seconds
        keeper = None
        if not ok:
            # After an error or a mid-step cancel, offload hooks can be half-applied: reload cleanly next time.
            CACHE.clear()
        pipe_enc = t2v_pipe = i2v_pipe = transformer = latent_upsampler = upsample_pipe = None
        for leftover in SEGMENTS_DIR.glob(f"*{job_id}*"):
            leftover.unlink(missing_ok=True)
        _free()
'''

DEFAULT_UI_HTML = r"""<!DOCTYPE html>
<html lang="en" class="dark">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>OpenHiggsfield Studio</title>
<meta name="theme-color" content="#060606" />
<link rel="icon" href="/favicon.ico" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet" media="print" onload="this.media='all'" />
<style>
  :root {
    --bg: #060606;
    --surface: #0d0e10;
    --surface-2: #141619;
    --surface-glass: rgba(16, 17, 20, 0.88);
    --popover: rgba(18, 19, 23, 0.96);
    --border: rgba(255, 255, 255, 0.075);
    --border-hi: rgba(255, 255, 255, 0.16);
    --text: #f4f7fb;
    --muted: #9aa2ad;
    --lime: #d5ff47;
    --lime-hover: #e1ff75;
    --lime-dim: rgba(213, 255, 71, 0.11);
    --mint: #8ef4c5;
    --amber: #ffd56a;
    --danger: #ff8080;
    --font-display: "Space Grotesk", sans-serif;
    --font-sans: "Plus Jakarta Sans", -apple-system, sans-serif;
    --font-mono: "JetBrains Mono", ui-monospace, monospace;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  ::-webkit-scrollbar { width: 5px; height: 5px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.14); border-radius: 99px; }
  ::-webkit-scrollbar-thumb:hover { background: var(--lime); }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--font-sans);
    height: 100dvh;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    position: relative;
  }
  /* Subtle cinema ambient light */
  body::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    background:
      radial-gradient(ellipse 55% 28% at 50% 102%, rgba(213, 255, 71, 0.075), transparent 70%),
      radial-gradient(ellipse 45% 24% at 50% -6%, rgba(213, 255, 71, 0.045), transparent 65%);
    z-index: 0;
  }

  /* --- Top workspace bar --- */
  header.topbar {
    height: 52px;
    flex-shrink: 0;
    position: relative;
    z-index: 40;
    background: rgba(9, 10, 11, 0.92);
    backdrop-filter: blur(18px);
    border-bottom: 1px solid var(--border);
    padding: 0 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .brand {
    display: flex; align-items: center; gap: 9px;
    font-family: var(--font-display); font-size: 15px; font-weight: 700; letter-spacing: -0.02em;
    cursor: pointer; user-select: none;
  }
  .brand-mark {
    width: 26px; height: 26px; border-radius: 7px;
    background: var(--lime); color: #060606;
    display: grid; place-items: center; font-weight: 900; font-size: 14px;
    box-shadow: 0 0 18px rgba(213, 255, 71, 0.28);
  }
  .brand span.accent { color: var(--lime); }

  nav.main-nav {
    display: flex; align-items: center; gap: 3px;
    background: rgba(255,255,255,0.035);
    border: 1px solid var(--border);
    padding: 3px; border-radius: 12px;
    overflow-x: auto;
  }
  nav.main-nav button {
    background: transparent; border: none; color: var(--muted);
    font-family: var(--font-sans); font-size: 12px; font-weight: 600;
    padding: 6px 12px; border-radius: 9px; cursor: pointer;
    display: flex; align-items: center; gap: 6px; white-space: nowrap;
    transition: color 0.15s, background 0.15s;
  }
  nav.main-nav button:hover { color: var(--text); background: rgba(255,255,255,0.04); }
  nav.main-nav button.active {
    background: rgba(255,255,255,0.1); color: #fff;
    box-shadow: inset 0 0 0 1px rgba(255,255,255,0.09);
  }
  nav.main-nav button.active .dot { background: var(--lime); box-shadow: 0 0 8px var(--lime); }
  .dot { width: 6px; height: 6px; border-radius: 99px; background: rgba(255,255,255,0.22); }

  .top-actions { display: flex; align-items: center; gap: 10px; }
  .search-pill {
    display: flex; align-items: center; gap: 7px;
    background: rgba(255,255,255,0.035); border: 1px solid var(--border);
    border-radius: 999px; padding: 5px 12px; width: 210px;
  }
  .search-pill input {
    background: transparent; border: none; color: var(--text);
    font-size: 12px; width: 100%; outline: none;
  }
  .zoom-wrap { display: flex; align-items: center; gap: 6px; color: var(--muted); font-size: 11px; }
  .zoom-wrap input[type="range"] { width: 72px; accent-color: var(--lime); cursor: pointer; }

  .gpu-chip {
    position: relative;
    font-family: var(--font-mono); font-size: 11px;
    padding: 5px 11px; border-radius: 999px;
    background: rgba(142, 244, 197, 0.08);
    border: 1px solid rgba(142, 244, 197, 0.28);
    color: var(--mint); cursor: pointer;
    display: flex; align-items: center; gap: 7px; white-space: nowrap;
  }
  .gpu-chip .pulse {
    width: 7px; height: 7px; border-radius: 99px; background: var(--mint);
    box-shadow: 0 0 8px var(--mint);
  }
  .icon-btn {
    background: rgba(255,255,255,0.045); border: 1px solid var(--border);
    color: var(--text); border-radius: 9px; padding: 5px 10px;
    font-family: var(--font-mono); font-size: 11px; cursor: pointer;
    transition: border-color 0.15s;
  }
  .icon-btn:hover { border-color: var(--lime); color: var(--lime); }

  /* --- Views --- */
  .view { flex: 1; min-height: 0; display: none; position: relative; z-index: 1; }
  .view.active { display: flex; flex-direction: column; }

  /* --- VIEW 1: FULL-BLEED STUDIO GALLERY + FLOATING COMMAND DOCK --- */
  .gallery-scroll {
    flex: 1; overflow-y: auto;
    padding: 18px 22px 230px;
  }
  .filter-bar {
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    margin-bottom: 16px; flex-wrap: wrap;
  }
  .filter-pills { display: flex; gap: 6px; flex-wrap: wrap; }
  .fpill {
    background: rgba(255,255,255,0.035); border: 1px solid var(--border);
    color: var(--muted); border-radius: 999px; padding: 5px 13px;
    font-size: 11.5px; font-weight: 600; cursor: pointer; transition: all 0.15s;
  }
  .fpill:hover { color: #fff; border-color: var(--border-hi); }
  .fpill.active { background: var(--lime); color: #060606; border-color: var(--lime); font-weight: 700; }

  .media-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(var(--tile-size, 310px), 1fr));
    gap: 14px;
  }
  .tile {
    position: relative;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    overflow: hidden;
    aspect-ratio: 16 / 10;
    cursor: pointer;
    transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
  }
  .tile:hover {
    transform: translateY(-2px);
    border-color: rgba(213, 255, 71, 0.55);
    box-shadow: 0 14px 34px rgba(0, 0, 0, 0.6);
  }
  .tile video, .tile img {
    width: 100%; height: 100%; object-fit: cover; display: block; background: #050505;
  }
  .tile-badges {
    position: absolute; top: 10px; left: 10px; right: 10px;
    display: flex; justify-content: space-between; align-items: center; pointer-events: none;
  }
  .tbadge {
    font-family: var(--font-mono); font-size: 10px; font-weight: 700;
    padding: 3px 8px; border-radius: 999px;
    background: rgba(6, 6, 6, 0.78); backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.12); color: #fff;
  }
  .tbadge.long { background: rgba(213, 255, 71, 0.92); color: #060606; border-color: var(--lime); }
  .tile-overlay {
    position: absolute; inset: auto 0 0 0;
    padding: 28px 12px 11px;
    background: linear-gradient(180deg, transparent, rgba(0,0,0,0.88) 55%);
    opacity: 0; transition: opacity 0.18s;
    display: flex; flex-direction: column; gap: 7px;
  }
  .tile:hover .tile-overlay { opacity: 1; }
  .tile-overlay p {
    font-size: 11.5px; color: #e2e7ef;
    display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
  }
  .tile-Quick { display: flex; gap: 5px; flex-wrap: wrap; }
  .qbtn {
    background: rgba(255,255,255,0.12); backdrop-filter: blur(8px);
    border: 1px solid rgba(255,255,255,0.16); color: #fff;
    border-radius: 7px; padding: 3px 8px; font-size: 10.5px; font-weight: 600;
    cursor: pointer; text-decoration: none;
  }
  .qbtn:hover { background: var(--lime); color: #060606; border-color: var(--lime); }

  /* Active Job Tile inside Grid */
  .tile.rendering {
    border-color: rgba(213, 255, 71, 0.5);
    background: radial-gradient(circle at 50% 30%, rgba(213,255,71,0.11), #0b0c0e 70%);
    display: flex; flex-direction: column; justify-content: space-between; padding: 16px;
    cursor: default;
  }
  .prog-bar { height: 5px; background: rgba(255,255,255,0.08); border-radius: 99px; overflow: hidden; margin: 8px 0; }
  .prog-bar > div { height: 100%; background: linear-gradient(90deg, var(--lime), var(--mint)); transition: width 0.3s; }

  /* Showcase Empty State */
  .hero-empty {
    max-width: 1060px; margin: 18px auto 0;
  }
  .hero-banner {
    border-radius: 22px;
    padding: 28px 30px;
    background:
      radial-gradient(ellipse 65% 85% at 90% 10%, rgba(213,255,71,0.14), transparent 60%),
      linear-gradient(180deg, rgba(22,23,27,0.9), rgba(12,13,15,0.94));
    border: 1px solid rgba(213,255,71,0.22);
    margin-bottom: 18px;
  }
  .hero-banner h1 {
    font-family: var(--font-display); font-size: 28px; font-weight: 700; letter-spacing: -0.03em;
    margin: 8px 0 6px;
  }
  .preset-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(235px, 1fr)); gap: 12px; }
  .pcard {
    background: var(--surface); border: 1px solid var(--border); border-radius: 15px;
    padding: 15px; cursor: pointer; transition: all 0.16s;
    display: flex; flex-direction: column; justify-content: space-between; gap: 10px;
  }
  .pcard:hover { border-color: var(--lime); transform: translateY(-2px); background: var(--surface-2); }

  /* --- ICONIC FLOATING BOTTOM COMMAND DOCK --- */
  .dock-shell {
    position: fixed;
    left: 50%; bottom: 16px;
    transform: translateX(-50%);
    width: min(980px, calc(100vw - 28px));
    z-index: 35;
    display: flex; flex-direction: column; gap: 8px;
  }
  /* Inline Long-Video Timeline Drawer above Dock */
  .timeline-strip {
    background: var(--popover);
    backdrop-filter: blur(24px);
    border: 1px solid rgba(213, 255, 71, 0.28);
    border-radius: 18px;
    padding: 12px 14px;
    box-shadow: 0 18px 48px rgba(0,0,0,0.75);
    display: none;
    flex-direction: column; gap: 9px;
  }
  .timeline-strip.open { display: flex; }
  .beat-track {
    display: flex; gap: 8px; overflow-x: auto; padding-bottom: 4px;
  }
  .beat-chip {
    min-width: 215px; max-width: 240px;
    background: rgba(255,255,255,0.035); border: 1px solid var(--border);
    border-radius: 12px; padding: 9px 10px; flex-shrink: 0;
    display: flex; flex-direction: column; gap: 5px;
  }
  .beat-chip.active { border-color: var(--lime); background: var(--lime-dim); }
  .beat-chip input {
    background: rgba(0,0,0,0.45); border: 1px solid var(--border); color: #fff;
    border-radius: 7px; padding: 5px 7px; font-size: 11px; width: 100%; outline: none;
  }

  /* Popover Panels above Command Dock */
  .dock-popover {
    background: var(--popover);
    backdrop-filter: blur(26px);
    border: 1px solid var(--border-hi);
    border-radius: 20px;
    padding: 16px 18px;
    box-shadow: 0 24px 60px rgba(0,0,0,0.85);
    display: none;
    max-height: 54vh;
    overflow-y: auto;
  }
  .dock-popover.open { display: block; }

  .dock-row {
    display: flex; align-items: stretch; gap: 10px;
  }
  /* Left vertical mode switcher pill */
  .mode-rail {
    background: var(--surface-glass);
    backdrop-filter: blur(22px);
    border: 1px solid var(--border-hi);
    border-radius: 20px;
    padding: 5px;
    display: flex; flex-direction: column; justify-content: space-between; gap: 4px;
    width: 68px; flex-shrink: 0;
    box-shadow: 0 18px 44px rgba(0,0,0,0.7);
  }
  .mode-rail button {
    flex: 1; background: transparent; border: none; color: var(--muted);
    border-radius: 14px; cursor: pointer;
    display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 3px;
    font-size: 10px; font-weight: 700; padding: 6px 2px; transition: all 0.15s;
  }
  .mode-rail button:hover { color: #fff; background: rgba(255,255,255,0.05); }
  .mode-rail button.active {
    background: rgba(255,255,255,0.11); color: var(--lime);
    box-shadow: inset 0 0 0 1px rgba(213,255,71,0.32);
  }

  .command-box {
    flex: 1;
    background: var(--surface-glass);
    backdrop-filter: blur(24px);
    border: 1px solid var(--border-hi);
    border-radius: 24px;
    padding: 12px 14px;
    display: flex; align-items: center; gap: 12px;
    box-shadow: 0 20px 55px rgba(0,0,0,0.78), 0 0 40px rgba(213,255,71,0.05);
  }
  .cmd-main { flex: 1; display: flex; flex-direction: column; gap: 9px; min-width: 0; }
  .cmd-input-row { display: flex; align-items: flex-start; gap: 10px; }
  .attach-btn {
    width: 36px; height: 36px; border-radius: 11px; flex-shrink: 0;
    background: rgba(255,255,255,0.05); border: 1px solid var(--border);
    color: var(--muted); display: grid; place-items: center; cursor: pointer;
    overflow: hidden; position: relative; transition: border-color 0.15s;
  }
  .attach-btn:hover { border-color: var(--lime); color: var(--lime); }
  .attach-btn img { width: 100%; height: 100%; object-fit: cover; }

  .cmd-textarea {
    flex: 1; background: transparent; border: none; color: var(--text);
    font-family: var(--font-sans); font-size: 14px; line-height: 1.45;
    resize: none; height: 42px; max-height: 110px; outline: none;
  }
  .cmd-textarea::placeholder { color: rgba(164, 171, 180, 0.65); }

  .cmd-pills { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .cpill {
    background: rgba(255,255,255,0.045);
    border: 1px solid var(--border);
    color: #d9e0ea;
    border-radius: 999px;
    padding: 5px 11px;
    font-size: 11.5px; font-weight: 600;
    cursor: pointer;
    display: inline-flex; align-items: center; gap: 6px;
    transition: all 0.14s;
  }
  .cpill:hover { border-color: var(--border-hi); background: rgba(255,255,255,0.08); color: #fff; }
  .cpill.active, .cpill.highlight {
    border-color: rgba(213,255,71,0.5);
    background: var(--lime-dim);
    color: var(--lime);
  }

  /* Rounded-square Lime Generate Button */
  .generate-cta {
    width: 118px; height: 84px; flex-shrink: 0;
    background: var(--lime);
    color: #060606;
    border: none;
    border-radius: 18px;
    cursor: pointer;
    display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 3px;
    font-family: var(--font-display);
    transition: transform 0.14s ease, background 0.14s ease, box-shadow 0.14s ease;
    box-shadow: 0 10px 28px rgba(213, 255, 71, 0.28);
  }
  .generate-cta:hover {
    background: var(--lime-hover);
    transform: translateY(-1px) scale(1.01);
    box-shadow: 0 14px 34px rgba(213, 255, 71, 0.4);
  }
  .generate-cta:disabled { opacity: 0.45; cursor: not-allowed; transform: none; }
  .generate-cta .g-title { font-size: 15px; font-weight: 700; letter-spacing: -0.02em; }
  .generate-cta .g-sub { font-family: var(--font-mono); font-size: 9.5px; font-weight: 700; opacity: 0.78; text-transform: uppercase; }

  /* Popover interior controls */
  .pop-header {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 12px; padding-bottom: 8px; border-bottom: 1px solid var(--border);
  }
  .pop-title { font-family: var(--font-display); font-size: 13px; font-weight: 700; color: #fff; }
  .chip-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(138px, 1fr)); gap: 6px; }
  .vchip {
    background: rgba(255,255,255,0.03); border: 1px solid var(--border);
    border-radius: 10px; padding: 8px 10px; color: #d0d7e2;
    font-size: 11.5px; font-weight: 600; cursor: pointer; text-align: left;
    display: flex; align-items: center; gap: 7px; transition: all 0.13s;
  }
  .vchip:hover { border-color: var(--border-hi); color: #fff; }
  .vchip.active { background: var(--lime-dim); border-color: var(--lime); color: var(--lime); }

  .dur-grid { display: grid; grid-template-columns: repeat(7, 1fr); gap: 6px; margin: 8px 0 12px; }
  .dur-btn {
    background: rgba(255,255,255,0.03); border: 1px solid var(--border);
    border-radius: 10px; padding: 9px 4px; text-align: center; cursor: pointer;
    color: var(--text); font-family: var(--font-mono); font-size: 12px; font-weight: 700;
  }
  .dur-btn span { display: block; font-size: 9.5px; color: var(--muted); font-weight: 400; margin-top: 2px; }
  .dur-btn.active { background: var(--lime); color: #060606; border-color: var(--lime); }
  .dur-btn.active span { color: rgba(6,6,6,0.75); font-weight: 600; }

  /* Secondary Full Pages */
  .page-wrap { flex: 1; overflow-y: auto; padding: 24px; max-width: 1280px; width: 100%; margin: 0 auto; }
  .panel-card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 18px; padding: 20px; margin-bottom: 16px;
  }
  .sec-head {
    font-family: var(--font-mono); font-size: 10.5px; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted);
    margin-bottom: 10px; display: flex; justify-content: space-between; align-items: center;
  }
  select, input[type="text"], input[type="number"], input[type="password"], textarea.std {
    width: 100%; background: #070809; color: var(--text);
    border: 1px solid var(--border); border-radius: 10px;
    padding: 9px 11px; font-family: var(--font-sans); font-size: 12.5px; outline: none;
  }
  select:focus, input:focus, textarea.std:focus { border-color: rgba(213,255,71,0.5); }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
  .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; }
  .btn-lime {
    background: var(--lime); color: #060606; border: none; border-radius: 10px;
    padding: 9px 18px; font-family: var(--font-display); font-size: 13px; font-weight: 700;
    cursor: pointer; transition: background 0.14s;
  }
  .btn-lime:hover { background: var(--lime-hover); }
  .btn-sec {
    background: rgba(255,255,255,0.05); color: var(--text); border: 1px solid var(--border);
    border-radius: 10px; padding: 8px 13px; font-size: 12px; font-weight: 600; cursor: pointer;
    text-decoration: none; display: inline-flex; align-items: center; gap: 6px;
  }
  .btn-sec:hover { border-color: var(--lime); color: var(--lime); }

  /* Theater Lightbox Modal */
  .lightbox {
    position: fixed; inset: 0; z-index: 80;
    background: rgba(3, 3, 4, 0.92); backdrop-filter: blur(20px);
    display: none; align-items: center; justify-content: center; padding: 24px;
  }
  .lightbox.open { display: flex; }
  .lb-inner {
    width: min(1160px, 96vw); max-height: 92vh;
    background: var(--surface); border: 1px solid var(--border-hi);
    border-radius: 22px; overflow: hidden;
    display: grid; grid-template-columns: 1fr 330px;
    box-shadow: 0 30px 90px rgba(0,0,0,0.9);
  }
  @media (max-width: 920px) { .lb-inner { grid-template-columns: 1fr; overflow-y: auto; } }
  .lb-stage { background: #000; display: flex; align-items: center; justify-content: center; min-height: 420px; }
  .lb-stage video, .lb-stage img { width: 100%; max-height: 82vh; object-fit: contain; }
  .lb-meta { padding: 20px; display: flex; flex-direction: column; justify-content: space-between; gap: 14px; overflow-y: auto; }

  pre.console {
    background: #050507; border: 1px solid var(--border); border-radius: 10px;
    padding: 11px; font-family: var(--font-mono); font-size: 11px; color: #a9b2be;
    max-height: 220px; overflow-y: auto; white-space: pre-wrap;
  }
  .chat-feed {
    background: #07080a; border: 1px solid var(--border); border-radius: 14px;
    padding: 14px; height: 420px; overflow-y: auto;
    display: flex; flex-direction: column; gap: 10px; margin-bottom: 10px;
  }
  .bubble { padding: 10px 13px; border-radius: 12px; font-size: 13px; line-height: 1.55; white-space: pre-wrap; max-width: 86%; }
  .bubble.user { background: var(--lime-dim); border: 1px solid rgba(213,255,71,0.3); align-self: flex-end; }
  .bubble.assistant { background: var(--surface-2); border: 1px solid var(--border); align-self: flex-start; }

  .toast-floater {
    position: fixed; top: 64px; right: 20px; z-index: 90;
    background: #111317; border: 1px solid var(--lime); color: var(--lime);
    padding: 9px 15px; border-radius: 12px; font-size: 12px; font-weight: 600;
    box-shadow: 0 12px 30px rgba(0,0,0,0.7); display: none;
  }

  /* --- v6 additions --- */
  button, a, input, select, textarea { font-family: inherit; }
  :focus-visible { outline: 2px solid var(--lime); outline-offset: 2px; }
  .cmd-textarea:focus-visible, .search-pill input:focus-visible { outline: none; }
  .command-box:focus-within { border-color: rgba(213,255,71,0.45); }
  .ic { width: 15px; height: 15px; flex-shrink: 0; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }
  [hidden] { display: none !important; }
  .net-bar { position: relative; z-index: 41; background: #3a2a06; color: var(--amber); font-size: 12.5px; padding: 7px 16px; text-align: center; }
  .gpu-chip.off { color: var(--amber); border-color: rgba(255,213,106,0.35); background: rgba(255,213,106,0.08); }
  .gpu-chip.off .pulse { background: var(--amber); box-shadow: none; }
  .tile-play { position: absolute; inset: 0; margin: auto; width: 46px; height: 46px; border-radius: 99px; background: rgba(6,6,6,0.6); border: 1px solid rgba(255,255,255,0.25); display: grid; place-items: center; color: #fff; pointer-events: none; transition: opacity 0.15s; }
  .tile:hover .tile-play { opacity: 0; }
  .tile video.hover { position: absolute; inset: 0; }
  .tile:focus-visible .tile-overlay, .tile:focus-within .tile-overlay { opacity: 1; }
  .chat-feed:empty::before { content: attr(data-empty); color: var(--muted); font-size: 13px; }
  @media (hover: none) { .tile-overlay { opacity: 1; } .tile-play { display: none; } }

  .jobs { display: flex; flex-direction: column; gap: 8px; margin-bottom: 16px; }
  .job { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 12px 14px; }
  .job.running { border-color: rgba(213,255,71,0.4); }
  .job.failed { border-color: rgba(255,128,128,0.4); }
  .job-top { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .job-title { flex: 1; min-width: 0; font-size: 13px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .job-state { font-family: var(--font-mono); font-size: 11px; color: var(--muted); white-space: nowrap; font-variant-numeric: tabular-nums; }
  .job.running .job-state { color: var(--lime); }
  .job.failed .job-state, .job-err { color: var(--danger); }
  .job-line { font-size: 12px; color: var(--muted); }
  .job-err { font-size: 12.5px; margin-top: 7px; line-height: 1.5; }
  .job .prog-bar { margin: 9px 0 7px; }
  .job pre.console { margin-top: 10px; max-height: 180px; }
  .job-btns { display: flex; gap: 6px; flex-shrink: 0; }
  .btn-sm { background: rgba(255,255,255,0.05); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 5px 10px; font-size: 11.5px; font-weight: 600; cursor: pointer; text-decoration: none; }
  .btn-sm:hover { border-color: var(--border-hi); background: rgba(255,255,255,0.09); }

  .log-tools { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }
  .log-tools select { width: auto; } .log-tools input[type="text"] { flex: 1; min-width: 160px; width: auto; }
  .log-tools label { display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); }
  .logs { background: #050507; border: 1px solid var(--border); border-radius: 10px; height: min(56vh, 560px); overflow-y: auto; font-family: var(--font-mono); font-size: 11.5px; line-height: 1.6; padding: 8px 0; }
  .lr { display: grid; grid-template-columns: 68px 50px 104px 1fr; gap: 8px; padding: 1px 12px; color: #b6bfcb; }
  .lr:hover { background: rgba(255,255,255,0.03); }
  .lr > :nth-child(1), .lr > :nth-child(3) { color: #6f7884; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .lr > :last-child { white-space: pre-wrap; overflow-wrap: anywhere; }
  .lr.warn > :nth-child(2), .lr.warn > :last-child { color: var(--amber); }
  .lr.error > :nth-child(2), .lr.error > :last-child { color: var(--danger); }
  .lr.debug { opacity: 0.6; }

  .code-row { position: relative; margin-bottom: 14px; }
  .code-row pre { background: #050507; border: 1px solid var(--border); border-radius: 10px; padding: 11px 76px 11px 12px; font-family: var(--font-mono); font-size: 12px; line-height: 1.55; color: #cdd5df; white-space: pre-wrap; overflow-wrap: anywhere; }
  .code-row button { position: absolute; top: 7px; right: 7px; }
  .h3 { font-size: 14px; font-weight: 700; margin-bottom: 5px; }
  .sub { font-size: 12.5px; color: var(--muted); line-height: 1.55; margin-bottom: 9px; max-width: 70ch; }
  .note { font-size: 12.5px; line-height: 1.55; color: var(--amber); background: rgba(255,213,106,0.07); border-radius: 10px; padding: 10px 12px; margin-bottom: 14px; }

  .gate { position: fixed; inset: 0; z-index: 100; background: var(--bg); display: grid; place-items: center; padding: 20px; }
  .gate form { width: min(400px, 100%); display: flex; flex-direction: column; gap: 12px; }
  .gate h1 { font-family: var(--font-display); font-size: 22px; }
  .toast-floater.bad { border-color: var(--danger); color: var(--danger); }
  .toast-floater { max-width: min(440px, calc(100vw - 40px)); line-height: 1.45; }
  .bubble .cursor { display: inline-block; width: 7px; height: 14px; background: var(--lime); vertical-align: -2px; }
  .bubble { overflow-wrap: anywhere; }
  .page-btns { display: flex; gap: 8px; margin-top: 10px; }
  .page-inner { width: min(1280px, 94vw); height: 88vh; display: flex; flex-direction: column; background: var(--surface-2); border: 1px solid var(--border); border-radius: 14px; overflow: hidden; }
  .page-bar { display: flex; justify-content: space-between; align-items: center; padding: 10px 14px; font-size: 13px; }
  .page-inner iframe { flex: 1; border: 0; background: #fff; }

  @media (max-width: 1180px) { .zoom-wrap { display: none; } .search-pill { width: 150px; } nav.main-nav .dot { display: none; } }
  @media (max-width: 860px) {
    header.topbar { height: auto; flex-wrap: wrap; padding: 8px 12px; gap: 8px; }
    header.topbar > div:first-child { flex: 1 1 100%; } nav.main-nav { flex: 1; }
    .brand > div:last-child { display: none; }
    .top-actions { width: 100%; } .search-pill { display: none; } .gpu-chip { flex: 1; justify-content: center; }
    .grid-2, .grid-3 { grid-template-columns: 1fr; }
    .page-wrap { padding: 14px; } .gallery-scroll { padding: 14px 12px 260px; }
    .dock-shell { bottom: 8px; width: calc(100vw - 16px); }
    .mode-rail { flex-direction: row; width: 100%; } .dock-row { flex-direction: column; gap: 6px; } .mode-rail button { flex-direction: row; min-height: 36px; }
    .command-box { flex-direction: column; align-items: stretch; border-radius: 18px; }
    .generate-cta { width: 100%; height: 48px; flex-direction: row; gap: 9px; }
    .cmd-pills { flex-wrap: nowrap; overflow-x: auto; } .cpill { flex-shrink: 0; }
    .dur-grid { grid-template-columns: repeat(4, 1fr); }
    .sb-row, .stack { grid-template-columns: 1fr !important; }
    .lr { grid-template-columns: 60px 1fr; } .lr > :nth-child(2), .lr > :nth-child(3) { display: none; }
    .lb-stage { min-height: 200px; } .hero-banner { padding: 20px; } .hero-banner h1 { font-size: 22px; }
    .timeline-strip .beat-track { display: none; }
  }
  @media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
</head>
<body>

<div class="toast-floater" id="toastBox" role="status"></div>

<div class="gate" id="gate" hidden>
  <form onsubmit="event.preventDefault();unlock()">
    <h1>Enter the access key</h1>
    <p class="sub" style="margin:0;">The notebook prints it under the Launch cell. Opening the full link from the notebook fills it in for you.</p>
    <input id="gateKey" type="password" autocomplete="current-password" aria-label="Access key" />
    <div class="job-err" id="gateErr" style="margin:0;" hidden></div>
    <button class="btn-lime" type="submit">Open studio</button>
  </form>
</div>

<!-- TOP WORKSPACE HEADER -->
<header class="topbar">
  <div style="display:flex;align-items:center;gap:14px;min-width:0;">
    <div class="brand" onclick="switchTab('studio')">
      <div class="brand-mark">H.</div>
      <div>Open<span class="accent">Higgsfield</span></div>
    </div>

    <nav class="main-nav">
      <button id="tabBtn_studio" class="active" onclick="switchTab('studio')"><span class="dot"></span>Studio</button>
      <button id="tabBtn_long" onclick="switchTab('long')"><span class="dot"></span>Director</button>
      <button id="tabBtn_code" onclick="switchTab('code')"><span class="dot"></span>Chat</button>
      <button id="tabBtn_voice" onclick="switchTab('voice')"><span class="dot"></span>Voice</button>
      <button id="tabBtn_models" onclick="switchTab('models')"><span class="dot"></span>Models</button>
      <button id="tabBtn_agents" onclick="switchTab('agents')"><span class="dot"></span>Agents</button>
      <button id="tabBtn_system" onclick="switchTab('system')"><span class="dot"></span>System</button>
    </nav>
  </div>

  <div class="top-actions">
    <div class="search-pill">
      <svg class="ic" viewBox="0 0 24 24" style="color:var(--muted)"><circle cx="11" cy="11" r="7"/><path d="m20 20-4-4"/></svg>
      <input id="searchBox" type="text" placeholder="Search creations..." oninput="renderGallery()" aria-label="Search creations" />
    </div>
    <div class="zoom-wrap" title="Gallery tile size">
      <input type="range" min="220" max="460" value="310" oninput="document.documentElement.style.setProperty('--tile-size', this.value+'px')" />
    </div>
    <button class="gpu-chip" id="gpuChip" onclick="switchTab('system')" title="GPU details and logs">
      <span class="pulse"></span>
      <span id="gpuHeaderTxt">Connecting...</span>
    </button>
    <button class="icon-btn" onclick="copyPublicUrl()" title="Full access: anyone with this link can use your GPU">Copy link</button>
  </div>
</header>
<div class="net-bar" id="netBar" role="status" hidden></div>

<!-- ===================================================================== -->
<!-- TAB 1: FULL-BLEED STUDIO + FLOATING COMMAND DOCK      -->
<!-- ===================================================================== -->
<section id="view_studio" class="view active">
  <div class="gallery-scroll">
    <div class="filter-bar">
      <div class="filter-pills">
        <button class="fpill active" data-f="all" onclick="setFilter('all')">All Creations (<span id="cntAll">0</span>)</button>
        <button class="fpill" data-f="video" onclick="setFilter('video')">Videos</button>
        <button class="fpill" data-f="long" onclick="setFilter('long')">Long films</button>
        <button class="fpill" data-f="image" onclick="setFilter('image')">Images</button>
        <button class="fpill" data-f="dubbed" onclick="setFilter('dubbed')">Dubbed</button>
      </div>
      <div style="display:flex;gap:10px;align-items:center;font-size:12px;color:var(--muted);"><span id="activeQueueBanner"></span><button class="btn-sm" id="warmBtn" onclick="warmUp()" title="Load the video model now, so the first render starts sooner" hidden>Warm up engine</button></div>
    </div>

    <!-- Showcase Empty Banner (auto-hides once user has media, or stays toggleable) -->
    <div class="hero-empty" id="emptyHero">
      <div class="hero-banner">
        <h1>Describe a shot to begin</h1>
        <p style="color:var(--muted);font-size:13.5px;max-width:64ch;line-height:1.55;">
          Every clip comes with matching sound. Go up to 100 seconds by adding segments: each one carries on the motion and sound of the one before.
        </p>
      </div>
      <div class="h3" style="margin-bottom:10px;">Or start from an example</div>
      <div class="preset-cards" id="starterCards"></div>
    </div>

    <div class="jobs" id="jobList" style="margin-top:16px;"></div>
    <div class="media-grid" id="mediaGrid"></div>
  </div>

  <!-- FLOATING BOTTOM COMMAND DOCK -->
  <div class="dock-shell">

    <!-- Inline Multi-Beat Long Video Preview Strip (when Long mode or >1 segment active) -->
    <div class="timeline-strip" id="inlineTimeline">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <div style="display:flex;align-items:center;gap:8px;">
          <span class="tbadge long" id="longBadgeTxt">3 segments</span>
          <span id="beatHint" style="font-size:11.5px;color:var(--muted);">Each segment carries on the motion and sound</span>
        </div>
        <div style="display:flex;gap:6px;align-items:center;">
          <button class="qbtn" onclick="setSegments(numSegments - 1)">Remove segment</button>
          <button class="qbtn" onclick="setSegments(numSegments + 1)">Add segment</button>
          <button class="qbtn" onclick="switchTab('long')">Write each scene</button>
          <button class="qbtn" onclick="setSegments(1)">Single clip</button>
        </div>
      </div>
      <div class="beat-track" id="inlineBeatTrack"></div>
    </div>

    <!-- POPOVER 1: MODEL & LORA -->
    <div class="dock-popover" id="pop_model">
      <div class="pop-header">
        <span class="pop-title">Model and LoRA</span>
        <button class="qbtn" onclick="closePops()">Done</button>
      </div>
      <div class="grid-2">
        <div>
          <div class="sec-head"><span>Base Checkpoint</span></div>
          <select id="modelSelect" onchange="syncDockLabels()">
            <option value="unsloth/LTX-2.5-FP8">LTX-2.5 Distilled (A100 BF16 / L4 FP8 Auto)</option>
            <option value="ChrisColeTech/LTX-2.5-uncensored-v1.1-FP8">LTX-2.5 Uncensored v1.1 (FP8)</option>
            <option value="black-forest-labs/FLUX.1-schnell">FLUX.1-schnell (4-Step Photoreal Image)</option>
            <option value="Tongyi-MAI/Z-Image-Turbo">Z-Image-Turbo (Fast Open Image)</option>
          </select>
        </div>
        <div>
          <div class="sec-head"><span>Official LTX-2.5 IC-LoRA</span><span>Scale: <b id="loraVal">0.8</b></span></div>
          <select id="loraSelect" onchange="syncDockLabels()">
            <option value="">None</option>
            <option value="Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR">IC-LoRA: SDR to HDR Cinema Grade</option>
            <option value="Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render">IC-LoRA: Layout-to-Render</option>
            <option value="Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients">IC-LoRA: Ingredients Consistency</option>
          </select>
          <input id="loraScale" type="range" min="0" max="1.5" step="0.1" value="0.8" style="width:100%;accent-color:var(--lime);margin-top:6px;" oninput="document.getElementById('loraVal').textContent=this.value" />
        </div>
      </div>
    </div>

    <!-- POPOVER 2: DURATION & LONG VIDEO CHAINING -->
    <div class="dock-popover" id="pop_duration">
      <div class="pop-header">
        <span class="pop-title">Length</span>
        <button class="qbtn" onclick="closePops()">Done</button>
      </div>
      <div class="sec-head"><span>Total length</span><span id="durExplain">1 segment · Single pass</span></div>
      <div class="dur-grid" id="durGrid">
        <button type="button" class="dur-btn active" data-seg="1" onclick="setSegments(1)"><b></b><span>1 seg</span></button>
        <button type="button" class="dur-btn" data-seg="2" onclick="setSegments(2)"><b></b><span>2 segs</span></button>
        <button type="button" class="dur-btn" data-seg="3" onclick="setSegments(3)"><b></b><span>3 segs</span></button>
        <button type="button" class="dur-btn" data-seg="5" onclick="setSegments(5)"><b></b><span>5 segs</span></button>
        <button type="button" class="dur-btn" data-seg="8" onclick="setSegments(8)"><b></b><span>8 segs</span></button>
        <button type="button" class="dur-btn" data-seg="11" onclick="setSegments(11)"><b></b><span>11 segs</span></button>
        <button type="button" class="dur-btn" data-seg="15" onclick="setSegments(15)"><b></b><span>15 segs</span></button>
      </div>
      <div class="grid-3">
        <div>
          <div class="sec-head"><span>Frames Per Segment</span></div>
          <select id="framesSelect" onchange="syncDockLabels()">
            <option value="49">49 frames (~2.0s / seg)</option>
            <option value="73">73 frames (~3.0s / seg)</option>
            <option value="97">97 frames (~4.0s / seg)</option>
            <option value="121" selected>121 frames (~5.0s / seg, recommended)</option>
            <option value="161">161 frames (~6.7s / seg)</option>
          </select>
        </div>
        <div>
          <div class="sec-head"><span>Custom Segments (1–20)</span></div>
          <input id="customSegInput" type="number" min="1" max="20" value="1" onchange="setSegments(parseInt(this.value,10)||1)" />
        </div>
        <div>
          <div class="sec-head"><span>Between segments</span></div>
          <select id="autoEvolveSelect" onchange="syncDockLabels()">
            <option value="1" selected>Keep one continuous shot</option>
            <option value="edit">Film edit: new camera angle each segment</option>
            <option value="0">Use my exact prompt every segment</option>
          </select>
        </div>
      </div>
    </div>

    <!-- POPOVER 3: FORMAT, ASPECT RATIO & RESOLUTION -->
    <div class="dock-popover" id="pop_format">
      <div class="pop-header">
        <span class="pop-title">Aspect Ratio, Resolution &amp; Frame Rate</span>
        <button class="qbtn" onclick="closePops()">Done</button>
      </div>
      <div class="grid-3">
        <div>
          <div class="sec-head"><span>Aspect Ratio</span></div>
          <select id="ratioSelect" onchange="syncDockLabels()">
            <option value="16:9" selected>16:9 Widescreen Cinema</option>
            <option value="9:16">9:16 Vertical Reels / Shorts</option>
            <option value="1:1">1:1 Square Format</option>
          </select>
        </div>
        <div>
          <div class="sec-head"><span>Resolution Tier</span></div>
          <select id="presetSelect" onchange="syncDockLabels()">
            <option value="540p" selected>540p LTX-Desktop Fast (960×544 · Recommended)</option>
            <option value="720p">720p HD Single-Stage (1280×704)</option>
            <option value="1080p">1080p Two-Stage (8+3 Distilled · Zero-OOM)</option>
            <option value="480p">480p Ultra-Fast Draft (768×512)</option>
          </select>
        </div>
        <div>
          <div class="sec-head"><span>Frame Rate</span></div>
          <select id="fpsSelect" onchange="syncDockLabels()">
            <option value="24" selected>24 fps (Cinema Standard)</option>
            <option value="30">30 fps (Broadcast Smooth)</option>
            <option value="16">16 fps ( Stylized / Fast)</option>
          </select>
        </div>
      </div>
    </div>

    <!-- POPOVER 4: CAMERA CHOREOGRAPHY, STYLE, LENS & GRADE -->
    <div class="dock-popover" id="pop_camera">
      <div class="pop-header">
        <span class="pop-title">Camera and look</span>
        <button class="qbtn" onclick="closePops()">Done</button>
      </div>
      <div class="sec-head"><span>Camera Choreography</span></div>
      <div class="chip-grid" id="camGrid" style="margin-bottom:14px;"></div>

      <div class="sec-head"><span>Visual Aesthetic</span></div>
      <div class="chip-grid" id="styleGrid" style="margin-bottom:14px;"></div>

      <div class="grid-4">
        <div><div class="sec-head"><span>Cinema Lens</span></div><select id="lensSel"></select></div>
        <div><div class="sec-head"><span>Shot Framing</span></div><select id="frameSel"></select></div>
        <div><div class="sec-head"><span>Lighting</span></div><select id="lightSel"></select></div>
        <div><div class="sec-head"><span>Color Grade</span></div><select id="gradeSel"></select></div>
        <div><div class="sec-head"><span>Atmosphere FX</span></div><select id="atmoSel"></select></div>
        <div>
          <div class="sec-head"><span>Motion Pace</span></div>
          <select id="motSel">
            <option value="subtle">Subtle</option>
            <option value="balanced" selected>Balanced</option>
            <option value="kinetic">Explosive Kinetic</option>
          </select>
        </div>
      </div>
    </div>

    <!-- POPOVER 5: STEPS, CFG, AUDIO SFX & SEED -->
    <div class="dock-popover" id="pop_engine">
      <div class="pop-header">
        <span class="pop-title">Sound, seed and quality</span>
        <button class="qbtn" onclick="closePops()">Done</button>
      </div>
      <div class="grid-3" style="margin-bottom:10px;">
        <div>
          <div class="sec-head"><span>Steps</span><b id="stVal">8</b></div>
          <input id="stepsSlider" type="range" min="4" max="50" value="8" style="width:100%;accent-color:var(--lime);" oninput="document.getElementById('stVal').textContent=this.value;syncDockLabels()" />
          <label style="display:flex;align-items:center;gap:6px;font-size:10.5px;color:var(--muted);margin-top:5px;cursor:pointer;">
            <input id="customStepsChk" type="checkbox" style="accent-color:var(--lime);" onchange="syncDockLabels()" />
            <span>Use my own steps and CFG (only for non-distilled models)</span>
          </label>
        </div>
        <div>
          <div class="sec-head"><span>Guidance (CFG)</span><b id="cfVal">1.0</b></div>
          <input id="cfgSlider" type="range" min="1" max="7" step="0.5" value="1" style="width:100%;accent-color:var(--lime);" oninput="document.getElementById('cfVal').textContent=parseFloat(this.value).toFixed(1);syncDockLabels()" />
        </div>
        <div class="grid-2">
          <div>
            <div class="sec-head"><span>Seed</span></div>
            <input id="seedInput" type="number" value="42" />
          </div>
          <div>
            <div class="sec-head"><span>Batch</span></div>
            <select id="varSelect"><option value="1">×1</option><option value="2">×2 Seeds</option><option value="4">×4 Seeds</option></select>
          </div>
        </div>
      </div>
      <div class="grid-2">
        <div>
          <div class="sec-head"><span>Sound and music</span></div>
          <input id="audioInput" type="text" placeholder="Thunderous energy hum, rain on metal, orchestral swell..." />
          <div style="display:flex;gap:5px;flex-wrap:wrap;margin-top:6px;">
            <button class="qbtn" onclick="setSfx('Thunderous cosmic energy hum, crackling plasma, deep sub-bass shockwave')">Sci-fi</button>
            <button class="qbtn" onclick="setSfx('Heavy torrential rain, rolling thunder, wet city reflections')">Storm</button>
            <button class="qbtn" onclick="setSfx('Epic orchestral brass & war drums, Hans Zimmer cinema tension')">Orchestral score</button>
            <button class="qbtn" onclick="setSfx('')">Clear</button>
          </div>
        </div>
        <div>
          <div class="sec-head"><span>Avoid (works when CFG is above 1.0)</span></div>
          <input id="negInput" type="text" placeholder="blurry, distorted, morphing, watermark, shaky..." />
        </div>
      </div>
    </div>

    <!-- MAIN COMMAND BAR ROW -->
    <div class="dock-row">
      <div class="mode-rail">
        <button id="mBtn_video" class="active" onclick="setDockMode('t2v')"><svg class="ic" viewBox="0 0 24 24"><rect x="3" y="6" width="12" height="12" rx="2"/><path d="m15 11 6-4v10l-6-4z"/></svg><span>Clip</span></button>
        <button id="mBtn_long" onclick="setDockMode('long')"><svg class="ic" viewBox="0 0 24 24"><rect x="3" y="5" width="18" height="14" rx="2"/><path d="M8 5v14M16 5v14M3 12h18"/></svg><span>Film</span></button>
        <button id="mBtn_image" onclick="setDockMode('image')"><svg class="ic" viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="1.6"/><path d="m4 18 5-5 4 4 3-3 4 4"/></svg><span>Image</span></button>
      </div>

      <div class="command-box">
        <div class="cmd-main">
          <div class="cmd-input-row">
            <button type="button" class="attach-btn" onclick="attachClick()" id="attachBtn" title="Add a start frame" aria-label="Add a start frame">
              <svg class="ic" id="attachIcon" viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="1.6"/><path d="m4 18 5-5 4 4 3-3 4 4"/></svg>
              <img id="attachThumb" alt="" style="display:none;" />
            </button>
            <input id="refFileInput" type="file" accept="image/*" hidden onchange="onRefUpload(event)" />
            <textarea id="promptInput" class="cmd-textarea" aria-label="Prompt" placeholder="A red fox walks through fresh snow at dawn, breath visible in the cold air"></textarea>
            <button class="qbtn" onclick="enhancePrompt()" title="Expand into rich cinematic prompt" style="flex-shrink:0;">Enhance</button>
          </div>

          <div class="cmd-pills">
            <button class="cpill" onclick="togglePop('pop_model')" id="pillModel">LTX-2.5</button>
            <button class="cpill highlight" onclick="togglePop('pop_duration')" id="pillDuration">5s</button>
            <button class="cpill" onclick="togglePop('pop_format')" id="pillFormat">16:9, 540p</button>
            <button class="cpill" onclick="togglePop('pop_camera')" id="pillCamera">Camera</button>
            <button class="cpill" onclick="togglePop('pop_engine')" id="pillEngine">Sound</button>
          </div>
        </div>

        <button class="generate-cta" id="genCtaBtn" onclick="submitFromDock()">
          <span class="g-title">Generate</span>
          <span class="g-sub" id="genCtaSub"></span>
        </button>
      </div>
    </div>
  </div>
</section>

<!-- ===================================================================== -->
<!-- TAB 2: LONG FILM STORYBOARD DIRECTOR & SEAMLESS VIDEO EXTENDER        -->
<!-- ===================================================================== -->
<section id="view_long" class="view">
  <div class="page-wrap">
    <div class="panel-card" style="border-color:rgba(213,255,71,0.3);background:linear-gradient(135deg,rgba(213,255,71,0.08),var(--surface) 55%);">
      <div class="sec-head"><span>Write a film scene by scene</span><span class="tbadge long" id="sbTotalBadge"></span></div>
      <div class="stack" style="display:grid;grid-template-columns:1fr auto auto;gap:10px;margin-bottom:14px;">
        <input id="sbIdeaInput" type="text" placeholder="Your idea, for example: a lighthouse keeper sees a ship made of light" />
        <select id="sbSceneCount" style="width:140px;">
          <option value="3">3 scenes</option>
          <option value="4" selected>4 scenes</option>
          <option value="5">5 scenes</option>
          <option value="8">8 scenes</option>
          <option value="12">12 scenes</option>
          <option value="15">15 scenes</option>
        </select>
        <button class="btn-lime" onclick="autoWriteStoryboard()">Draft scenes</button>
      </div>

      <div id="sbList" style="display:flex;flex-direction:column;gap:10px;margin-bottom:14px;"></div>

      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
        <button class="btn-sec" onclick="addStoryboardBeat()">Add scene</button>
        <div style="display:flex;gap:10px;align-items:center;">
          <span style="font-size:12px;color:var(--muted);">Format, look and sound come from the Studio tab</span>
          <button class="btn-lime" onclick="renderStoryboardFilm()">Render film</button>
        </div>
      </div>
    </div>

    <div class="panel-card">
      <div class="sec-head"><span>Extend a saved video</span></div>
      <div class="grid-3" style="margin-bottom:10px;">
        <select id="extVideoSel"></select>
        <select id="extSegsSel">
          <option value="1">Add 5 seconds</option>
          <option value="2" selected>Add 10 seconds</option>
          <option value="3">Add 15 seconds</option>
          <option value="5">Add 25 seconds</option>
          <option value="8">Add 40 seconds</option>
        </select>
        <select id="extPresetSel">
          <option value="540p" selected>540p LTX-Desktop Fast (960×544)</option>
          <option value="720p">720p HD</option>
          <option value="1080p">1080p Two-Stage</option>
          <option value="480p">480p Draft</option>
        </select>
      </div>
      <div class="stack" style="display:grid;grid-template-columns:1fr auto;gap:10px;">
        <input id="extPromptInput" type="text" placeholder="What happens next?" />
        <button class="btn-lime" onclick="submitExtendVideo()">Extend video</button>
      </div>
    </div>
  </div>
</section>

<!-- ===================================================================== -->
<!-- TAB 3: CODING AGENT & DEEPSEEK-V4.1-FLASH UNCENSORED API              -->
<!-- ===================================================================== -->
<section id="view_code" class="view">
  <div class="page-wrap">
    <div class="panel-card">
      <div class="sec-head"><span>Language model</span><button class="btn-sec" onclick="switchTab('agents')">Use it in your editor</button></div>
      <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;">
        <select id="llmModelSel" style="max-width:480px;" onchange="renderAgents()">
          <option value="Qwen/Qwen2.5-Coder-14B-Instruct" selected>Qwen2.5-Coder-14B (chat and code, fits every Colab GPU)</option>
          <option value="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B">DeepSeek-R1-Distill 14B (reasoning, fits every Colab GPU)</option>
          <option value="Qwen/Qwen3-Coder-30B-A3B-Instruct">Qwen3-Coder-30B (needs 70 GB of GPU memory)</option>
          <option value="OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored">DeepSeek-V4.1-Flash Uncensored (510 GB, does not fit on Colab)</option>
          <option value="zai-org/GLM-4.5-Air">GLM-4.5-Air (over 200 GB, needs a bigger machine)</option>
          <option value="Qwen/Qwen2.5-Coder-32B-Instruct">Qwen2.5-Coder-32B-Instruct (Dense Flagship Coding)</option>
          <option value="deepseek-ai/DeepSeek-R1-Distill-Qwen-32B">DeepSeek-R1-Distill-Qwen-32B (Deep Reasoning)</option>
          <option value="huihui-ai/Qwen2.5-32B-Instruct-abliterated">Qwen2.5-32B-Instruct-Abliterated (Uncensored 32B)</option>
        </select>
        <span class="tbadge" id="loadedLlmBadge">Not loaded</span>
        <button class="btn-sec" onclick="act(()=>api('/api/llm/unload',{}),'Model unloaded')">Unload from GPU</button>
      </div>
    </div>

    <div class="panel-card">
      <div class="sec-head"><span>Chat</span></div>
      <div class="chat-feed" id="chatFeed" data-empty="Ask for a prompt, a script or code. The first message loads the model, which can take several minutes."></div>
      <div class="stack" style="display:grid;grid-template-columns:1fr auto;gap:10px;">
        <input id="chatMsgIn" type="text" placeholder="Message the model" aria-label="Message" onkeydown="if(event.key==='Enter')sendChatMsg()" />
        <button class="btn-lime" id="chatSendBtn" onclick="sendChatMsg()">Send</button>
      </div>
    </div>
  </div>
</section>

<!-- ===================================================================== -->
<!-- TAB 4: VOICESTUDIO PRO — TTS, 5S CLONING & AUTO VIDEO DUBBING         -->
<!-- ===================================================================== -->
<section id="view_voice" class="view">
  <div class="page-wrap">
    <div class="grid-2">
      <div class="panel-card">
        <div class="sec-head"><span>Text to speech</span></div>
        <div class="grid-2" style="margin-bottom:8px;">
          <select id="voiceSel"></select>
          <input id="ttsRate" type="text" value="+0%" placeholder="Speed (+10%, -10%)" />
        </div>
        <textarea id="ttsText" class="std" style="min-height:90px;margin-bottom:10px;">The lighthouse had been dark for forty years. Tonight, someone lit it.</textarea>
        <button class="btn-lime" onclick="runTts()">Create speech</button>
        <audio id="ttsAudio" controls style="width:100%;margin-top:12px;display:none;"></audio>
      </div>

      <div class="panel-card">
        <div class="sec-head"><span>Clone a voice from a 5-second sample</span></div>
        <div class="grid-2" style="margin-bottom:8px;">
          <input id="cloneFile" type="file" accept="audio/*" onchange="onCloneFile(event)" />
          <div>
            <div class="sec-head" style="margin-bottom:3px;"><span>Emotion (<b id="exVal">0.5</b>)</span></div>
            <input id="exagSlider" type="range" min="0" max="1.5" step="0.1" value="0.5" style="width:100%;accent-color:var(--lime);" oninput="document.getElementById('exVal').textContent=this.value" />
          </div>
        </div>
        <textarea id="cloneText" class="std" style="min-height:90px;margin-bottom:10px;" placeholder="What should the voice say? Only clone a voice you have permission to use."></textarea>
        <button class="btn-lime" id="cloneBtn" onclick="runVoiceClone()">Clone and speak</button>
        <audio id="cloneAudio" controls style="width:100%;margin-top:12px;display:none;"></audio>
      </div>
    </div>

    <div class="panel-card">
      <div class="sec-head"><span>Dub a video into another language</span></div>
      <div class="grid-3" style="margin-bottom:10px;">
        <select id="dubVidSel"></select>
        <select id="dubLangSel">
          <option value="hi">Hindi (hi)</option><option value="ta">Tamil (ta)</option><option value="te">Telugu (te)</option><option value="ml">Malayalam (ml)</option><option value="kn">Kannada (kn)</option><option value="es">Spanish (es)</option>
          <option value="en">English (en)</option><option value="ja">Japanese (ja)</option>
          <option value="fr">French (fr)</option><option value="de">German (de)</option>
          <option value="pt">Portuguese (pt)</option><option value="ko">Korean (ko)</option>
          <option value="ar">Arabic (ar)</option><option value="zh-CN">Chinese (zh-CN)</option>
        </select>
        <select id="dubVoiceSel"></select>
      </div>
      <div class="stack" style="display:grid;grid-template-columns:1fr auto;gap:10px;">
        <input id="dubScriptIn" type="text" placeholder="Script (leave empty to use the speech in the video)" />
        <button class="btn-lime" id="dubBtn" onclick="runVideoDub()">Dub video</button>
      </div>
      <div id="dubStatusTxt" style="margin-top:10px;font-size:12px;color:var(--mint);"></div>
    </div>
  </div>
</section>

<!-- ===================================================================== -->
<!-- TAB 5: MODEL HUB & HUGGING FACE DOWNLOADER                            -->
<!-- ===================================================================== -->
<section id="view_models" class="view">
  <div class="page-wrap">
    <div class="panel-card">
      <div class="sec-head"><span>Download a model or LoRA from Hugging Face</span></div>
      <div class="stack" style="display:grid;grid-template-columns:2fr 1.1fr auto;gap:10px;">
        <input id="customRepoIn" type="text" placeholder="owner/model-name" />
        <input id="hfTokenIn" type="password" placeholder="HF token, for gated models" />
        <button class="btn-lime" onclick="downloadHfModel(document.getElementById('customRepoIn').value, null)">Download</button>
      </div>
      <div id="dlTasksBar" style="display:flex;gap:6px;flex-wrap:wrap;margin-top:10px;"></div>
    </div>

    <div class="panel-card">
      <div class="sec-head">
        <span>Models</span>
        <div style="display:flex;gap:5px;">
          <button class="qbtn" onclick="filterModels('all')">All</button>
          <button class="qbtn" onclick="filterModels('video')">Video</button>
          <button class="qbtn" onclick="filterModels('image')">Image</button>
          <button class="qbtn" onclick="filterModels('llm')">Coding &amp; Uncensored LLMs</button>
          <button class="qbtn" onclick="filterModels('voice')">VoiceStudio</button>
          <button class="qbtn" onclick="filterModels('lora')">LoRAs</button>
        </div>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(310px,1fr));gap:12px;" id="modelCardsGrid"></div>
    </div>
  </div>
</section>

<!-- ===================================================================== -->
<!-- AGENTS                                                                -->
<!-- ===================================================================== -->
<section id="view_agents" class="view">
  <div class="page-wrap" style="max-width:900px;">
    <div class="note">The access key gives full control of this studio. Give it only to agents and people you trust. The address changes when the runtime restarts, unless you set up a permanent one.</div>
    <div class="panel-card" id="agentCards"></div>
  </div>
</section>

<!-- ===================================================================== -->
<!-- TAB 6: SYSTEM TELEMETRY, PERSISTENT LOGS & ZERO-RESTART HOT UPDATE    -->
<!-- ===================================================================== -->
<section id="view_system" class="view">
  <div class="page-wrap">
    <div class="grid-4" style="margin-bottom:16px;">
      <div class="panel-card" style="margin:0;"><div class="sec-head"><span>GPU Hardware</span></div><div style="font-family:var(--font-mono);font-size:15px;font-weight:700;" id="sysGpu">--</div><div style="font-size:11.5px;color:var(--mint);margin-top:4px;" id="sysPrec">--</div></div>
      <div class="panel-card" style="margin:0;"><div class="sec-head"><span>GPU VRAM</span></div><div style="font-family:var(--font-mono);font-size:16px;font-weight:700;" id="sysVram">--</div><div class="prog-bar"><div id="sysVramBar"></div></div></div>
      <div class="panel-card" style="margin:0;"><div class="sec-head"><span>System RAM</span></div><div style="font-family:var(--font-mono);font-size:16px;font-weight:700;" id="sysRam">--</div><div class="prog-bar"><div id="sysRamBar"></div></div></div>
      <div class="panel-card" style="margin:0;"><div class="sec-head"><span>Colab Disk</span></div><div style="font-family:var(--font-mono);font-size:16px;font-weight:700;" id="sysDisk">--</div><div style="font-size:11px;color:var(--muted);margin-top:4px;">Kept until the runtime is deleted</div><button class="btn-sm" style="margin-top:6px;" onclick="freeDisk()">Clear unfinished downloads</button></div>
    </div>

    <div class="panel-card">
      <div class="sec-head"><span>Logs</span>
        <div style="display:flex;gap:8px;"><a class="btn-sec" href="/api/logs/download" download>Download logs</a><a class="btn-sec" href="/api/state/export" download>Export history</a></div>
      </div>
      <div class="log-tools">
        <select id="logLevel" onchange="renderLogs(true)" aria-label="Level"><option value="debug">Everything</option><option value="info" selected>Info and above</option><option value="warn">Warnings and errors</option><option value="error">Errors only</option></select>
        <input id="logSearch" type="text" placeholder="Search logs" aria-label="Search logs" oninput="renderLogs(true)" />
        <label><input id="logFollow" type="checkbox" checked style="accent-color:var(--lime);" /> Follow</label>
        <button class="btn-sec" onclick="copyLogs()">Copy shown</button>
      </div>
      <div class="logs" id="logBox" tabindex="0" aria-label="Log lines"></div>
    </div>

    <div class="panel-card">
      <div class="sec-head"><span>Replace the page or render code without restarting</span></div>
      <div style="display:grid;grid-template-columns:260px auto;gap:10px;margin-bottom:10px;">
        <select id="hotTargetSel"><option value="ui">ui.html (this page)</option><option value="worker">worker.py (render engine)</option></select>
        <button class="btn-lime" onclick="applyHotUpdate()">Apply</button>
      </div>
      <textarea id="hotContentTxt" class="std" style="min-height:220px;font-family:var(--font-mono);font-size:11px;" placeholder="Paste the full new file"></textarea>
      <div id="hotResultTxt" style="margin-top:8px;font-size:12px;color:var(--mint);"></div>
    </div>
  </div>
</section>

<!-- THEATER LIGHTBOX MODAL -->
<div class="lightbox" id="pageBox" role="dialog" aria-modal="true" aria-label="Page preview" onclick="if(event.target===this)closePage()">
  <div class="page-inner">
    <div class="page-bar"><span>Page preview</span><button class="btn-sm" id="pageClose" onclick="closePage()">Close</button></div>
    <iframe id="pageFrame" title="Page written by the model" sandbox="allow-scripts"></iframe>
  </div>
</div>
<div class="lightbox" id="lightbox" role="dialog" aria-modal="true" aria-label="Preview" onclick="if(event.target===this)closeLightbox()">
  <div class="lb-inner">
    <div class="lb-stage">
      <video id="lbVideo" controls loop playsinline style="display:none;"></video>
      <img id="lbImage" style="display:none;" />
    </div>
    <div class="lb-meta">
      <div style="display:flex;flex-direction:column;gap:12px;">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <span class="tbadge long" id="lbBadge">1080P</span>
          <button class="qbtn" onclick="closeLightbox()">Close</button>
        </div>
        <div style="font-size:12.5px;color:#e5eaf2;line-height:1.55;max-height:160px;overflow-y:auto;" id="lbPrompt"></div>
        <div style="font-family:var(--font-mono);font-size:11px;color:var(--muted);" id="lbStats"></div>

        <!-- Inline Quick Extend inside Lightbox! -->
        <div class="panel-card" id="lbExtendBox" style="padding:12px;margin:4px 0 0;background:#090a0c;">
          <div class="sec-head" style="margin-bottom:6px;"><span>Extend this video</span></div>
          <input id="lbExtPrompt" type="text" placeholder="What happens next?" style="margin-bottom:7px;" />
          <div style="display:grid;grid-template-columns:1fr auto;gap:6px;">
            <select id="lbExtSegs">
              <option value="1">+5s</option>
              <option value="2" selected>+10s</option>
              <option value="3">+15s</option>
              <option value="5">+25s</option>
            </select>
            <button class="btn-lime" style="padding:7px 12px;font-size:12px;" onclick="extendFromLightbox()">Extend</button>
          </div>
        </div>
      </div>

      <div style="display:flex;flex-direction:column;gap:7px;">
        <div class="grid-2">
          <button class="btn-sec" onclick="captureLightboxFrame()">Use this frame</button>
          <button class="btn-sec" onclick="remixLightboxItem()">Reuse settings</button>
        </div>
        <div class="grid-2">
          <button class="btn-sec" id="lbDubBtn" onclick="dubLightboxVideo()">Dub</button>
          <a class="btn-lime" id="lbDownloadBtn" href="#" download style="text-align:center;text-decoration:none;">Download</a>
        </div>
        <button class="btn-sec" style="justify-content:center;" onclick="shareLightbox()">Copy share link (this file only)</button>
        <button class="btn-sec" style="color:var(--danger);justify-content:center;" id="lbDelBtn" onclick="deleteLightboxItem()">Delete</button>
      </div>
    </div>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const store = {
  get(k, d) { try { return JSON.parse(localStorage.getItem("studio_" + k)) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem("studio_" + k, JSON.stringify(v)); } catch {} },
};

let S = { videos:[], images:[], audio:[], jobs:[], templates:[], cams:{}, styles:{}, voices:[], catalog:[], modelFilter:"all", rev:"", telemetry:{} };
let dockMode = "t2v"; // t2v | long | image
let numSegments = 1, selCam = "none", selStyle = "none";
let startFrameB64 = null, cloneAudioB64 = null, galleryFilter = "all", currentLbItem = null;
let pubUrl = location.origin, booted = false, chatMsgs = [], chatId = null, curTab = "studio";
let key = store.get("key", "");
let openLogs = new Set(), hiddenJobs = new Set(store.get("hiddenJobs", [])), jobWaiters = {};
let logs = [], logLast = 0, lastSig = {};
let storyboardBeats = [
  { prompt:"Wide shot of a lonely lighthouse on a cliff at dusk, waves breaking far below.", camera_motion:"crane_up", audio_prompt:"Wind and distant surf.", transition:"t2v", num_frames:121 },
  { prompt:"Inside the lamp room, an old keeper wipes the glass and stops, staring out to sea.", camera_motion:"dolly_in", audio_prompt:"Creaking wood, a clock ticking.", transition:"cut", num_frames:121 },
  { prompt:"A ship made entirely of pale light glides out of the fog toward the rocks.", camera_motion:"none", audio_prompt:"Low choir, water against a hull.", transition:"cut", num_frames:121 },
];

/* --- Requests --- */
async function api(path, body, method) {
  const opt = { method: method || (body ? "POST" : "GET"), headers: {} };
  if (key) opt.headers["Authorization"] = "Bearer " + key;
  if (body) { opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
  let r;
  try { r = await fetch(path, opt); } catch { throw Object.assign(new Error("The studio cannot be reached."), { offline: true }); }
  if (r.status === 401) { showGate(); throw new Error("Access key needed."); }
  if ((r.headers.get("content-type") || "").includes("json")) {
    const d = await r.json();
    if (!r.ok) {
      const m = Array.isArray(d.detail) ? d.detail.map(e => `${(e.loc || []).slice(1).join(".")}: ${e.msg}`).join("; ") : d.detail;
      throw new Error(m || `Request failed (${r.status})`);
    }
    return d;
  }
  if (!r.ok) throw Object.assign(new Error(`The studio link answered ${r.status}.`), { offline: r.status >= 502 });
  return r;
}
async function act(fn, ok) {
  try { const d = await fn(); if (ok) toast(ok); return d ?? true; } catch (e) { toast(e.message, true); return null; }
}
async function busy(btn, fn) { btn.disabled = true; try { return await act(fn); } finally { btn.disabled = false; } }

function showGate(err) {
  $("gate").hidden = false;
  $("gateErr").hidden = !err; $("gateErr").textContent = err || "";
  if (document.activeElement?.id !== "gateKey") $("gateKey").focus();
}
async function login(k) {
  const r = await fetch("/api/login", { method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({ key: k }) });
  if (!r.ok) return false;
  key = k; store.set("key", k); return true;
}
async function unlock() {
  const k = $("gateKey").value.trim();
  try {
    if (await login(k)) { $("gate").hidden = true; poll(true); } else showGate("That key does not match. Copy it again from the notebook.");
  } catch { showGate("The studio cannot be reached. Try again in a moment."); }
}

async function freeDisk() {
  const d = await act(() => api("/api/storage/cleanup", {}));
  if (d) toast(d.freed_gb >= 0.1 ? `${d.freed_gb} GB freed, ${d.free_gb} GB free now` : `Nothing to clear. ${d.free_gb} GB free`);
}
function toast(msg, bad) {
  const b = $("toastBox");
  b.textContent = msg; b.className = "toast-floater" + (bad ? " bad" : ""); b.style.display = "block";
  clearTimeout(window._tTimer);
  window._tTimer = setTimeout(() => b.style.display = "none", bad ? 7000 : 2900);
}
async function copyText(t, msg) {
  try { await navigator.clipboard.writeText(t); }
  catch { const a = document.createElement("textarea"); a.value = t; document.body.append(a); a.select(); document.execCommand("copy"); a.remove(); }
  toast(msg);
}

function switchTab(tab) {
  curTab = tab;
  ["studio","long","code","voice","models","agents","system"].forEach(k => {
    $("view_"+k).classList.toggle("active", k === tab);
    $("tabBtn_"+k).classList.toggle("active", k === tab);
  });
  $("tabBtn_"+tab).scrollIntoView({ block: "nearest", inline: "center" });
  closePops();
  if (tab === "models") loadModelsHub();
  if (tab === "long") renderStoryboardEditor();
  if (tab === "agents") renderAgents();
  if (tab === "system") { renderLogs(true); poll(true); }
}
function togglePop(id) { const el = $(id), was = el.classList.contains("open"); closePops(); if (!was) el.classList.add("open"); }
function closePops() { document.querySelectorAll(".dock-popover").forEach(el => el.classList.remove("open")); }

/* --- Command dock --- */
const secs = (n = numSegments) => Math.round((+$("framesSelect").value || 121) * n / (+$("fpsSelect").value || 24));

function markMode() { for (const [id, m] of [["video","t2v"],["long","long"],["image","image"]]) $("mBtn_"+id).classList.toggle("active", dockMode === m); }
function setDockMode(m) {
  dockMode = m;
  const ms = $("modelSelect"), isImg = /FLUX|Z-Image/.test(ms.value);
  if (m === "image" && !isImg) { ms.value = "black-forest-labs/FLUX.1-schnell"; setSteps(4); }
  if (m !== "image" && isImg) { ms.value = "unsloth/LTX-2.5-FP8"; setSteps(8); }
  if (m === "long" && numSegments < 2) numSegments = 3;
  if (m === "t2v") numSegments = 1;
  markMode(); syncDockLabels();
}
function setSteps(n) { $("stepsSlider").value = n; $("stVal").textContent = n; }
// The same rule as split_script() on the server: a script gets one segment per scene.
const scenesIn = t => { const l = (t.match(/^[ \t*#_>-]*(?:scene|shot)[ \t]*\d{1,2}\b/gim) || []).length; const n = l > 1 ? l : (t.match(/\bSCENE[ \t]*\d{1,2}\b/g) || []).length; return n > 1 ? Math.min(20, n) : 0; };
let scriptScenes = 0;
function checkScript() {
  const n = dockMode === "image" ? 0 : scenesIn($("promptInput").value);
  if (n === scriptScenes) return;
  scriptScenes = n;
  if (n) { setSegments(n); toast(`Script found: ${n} scenes, one segment each`); } else setSegments(1);
}
function setSegments(n) {
  numSegments = Math.max(1, Math.min(20, n || 1));
  if (dockMode !== "image") dockMode = numSegments > 1 ? "long" : "t2v";
  markMode(); syncDockLabels();
}
function onModelChange() {
  const isImg = /FLUX|Z-Image/.test($("modelSelect").value);
  if (isImg !== (dockMode === "image")) { dockMode = isImg ? "image" : (numSegments > 1 ? "long" : "t2v"); markMode(); }
  if (isImg) setSteps($("modelSelect").value.includes("Z-Image") ? 9 : 4); else if (+$("stepsSlider").value < 8) setSteps(8);
  syncDockLabels();
}
function syncDockLabels() {
  $("beatHint").textContent = scriptScenes ? "From your script: every scene is its own shot" : $("autoEvolveSelect").value === "edit" ? "The camera cuts to a new angle in each segment" : "Each segment carries on the motion and sound";
  const ms = $("modelSelect"), img = dockMode === "image", total = secs(), preset = $("presetSelect").value, ratio = $("ratioSelect").value;
  $("pillModel").textContent = (ms.options[ms.selectedIndex]?.text.split("(")[0].trim() || "Model") + ($("loraSelect").value && !img ? " + LoRA" : "");
  $("pillDuration").hidden = img;
  $("pillDuration").textContent = numSegments > 1 ? `${total}s, ${numSegments} segments` : `${total}s`;
  $("durExplain").textContent = numSegments > 1 ? `${numSegments} joined segments, about ${total}s` : `1 segment, about ${total}s`;
  $("customSegInput").value = numSegments;
  document.querySelectorAll("#durGrid .dur-btn").forEach(b => {
    b.classList.toggle("active", +b.dataset.seg === numSegments);
    b.querySelector("b").textContent = secs(+b.dataset.seg) + "s";
  });
  $("inlineTimeline").classList.toggle("open", dockMode === "long");
  $("longBadgeTxt").textContent = `${numSegments} segments, about ${total}s`;
  $("inlineBeatTrack").innerHTML = dockMode !== "long" ? "" : Array.from({ length: numSegments }, (_, i) => `
    <div class="beat-chip" style="min-width:104px;padding:6px 9px;gap:2px;">
      <span style="font-family:var(--font-mono);font-size:10.5px;color:var(--lime);">${secs(i)}–${secs(i + 1)}s</span>
      <span style="font-size:11px;color:var(--muted);">${scriptScenes ? `Scene ${i + 1}` : i ? ($("autoEvolveSelect").value === "edit" ? "New angle" : "Continues") : startFrameB64 ? "Your image" : "Opening"}</span>
    </div>`).join("");
  $("pillFormat").textContent = img ? ratio : `${ratio}, ${preset}`;
  const look = [S.cams[selCam], S.styles[selStyle]].filter((v, i) => v && (i ? selStyle : selCam) !== "none").map(v => v.label);
  $("pillCamera").textContent = look.join(", ") || "Camera and look";
  $("pillCamera").classList.toggle("highlight", look.length > 0);
  $("pillEngine").textContent = img ? `${$("stepsSlider").value} steps` : $("audioInput").value.trim() ? "Sound set" : "Sound and seed";
  $("genCtaSub").textContent = img ? ratio : `${preset}, ${total}s`;
  saveDock();
}
const DOCK = ["modelSelect","loraSelect","loraScale","framesSelect","autoEvolveSelect","ratioSelect","presetSelect","fpsSelect","lensSel","frameSel","lightSel","gradeSel","atmoSel","motSel","stepsSlider","cfgSlider","seedInput","varSelect","audioInput","negInput","promptInput"];
function saveDock() { if (booted) store.set("dock", { v: Object.fromEntries(DOCK.map(i => [i, $(i).value])), custom: $("customStepsChk").checked, dockMode, numSegments, selCam, selStyle }); }
function restoreDock() {
  const d = store.get("dock"); if (!d) return;
  for (const [i, v] of Object.entries(d.v || {})) {
    const el = $(i); if (!el) continue;
    if (el.tagName !== "SELECT" || [...el.options].some(o => o.value === v)) el.value = v;
  }
  $("customStepsChk").checked = !!d.custom; dockMode = d.dockMode || "t2v"; numSegments = d.numSegments || 1;
  selCam = S.cams[d.selCam] ? d.selCam : "none"; selStyle = S.styles[d.selStyle] ? d.selStyle : "none";
  $("stVal").textContent = $("stepsSlider").value; $("cfVal").textContent = (+$("cfgSlider").value).toFixed(1); $("loraVal").textContent = $("loraScale").value;
  growPrompt();
}
function growPrompt() { if (booted) checkScript(); const t = $("promptInput"); t.style.height = "42px"; t.style.height = Math.min(110, t.scrollHeight) + "px"; }

function setStartFrame(src, msg) {
  startFrameB64 = src;
  $("attachThumb").src = src || ""; $("attachThumb").style.display = src ? "block" : "none"; $("attachIcon").style.display = src ? "none" : "block";
  $("attachBtn").title = src ? "Remove the start frame" : "Add a start frame"; $("attachBtn").setAttribute("aria-label", $("attachBtn").title);
  if (src && dockMode === "image") setDockMode("t2v"); else syncDockLabels();
  if (msg) toast(msg);
}
function attachClick() { startFrameB64 ? setStartFrame(null, "Start frame removed") : $("refFileInput").click(); }
/* Shrink before upload: a 12 MP phone photo is many times larger than the video needs. */
async function shrink(blob) {
  const bmp = await createImageBitmap(blob), k = Math.min(1, 1920 / Math.max(bmp.width, bmp.height));
  const c = document.createElement("canvas"); c.width = Math.round(bmp.width * k); c.height = Math.round(bmp.height * k);
  c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.94);
}
async function onRefUpload(ev) {
  const f = ev.target.files[0]; ev.target.value = ""; if (!f) return;
  try { setStartFrame(await shrink(f), "Start frame added"); } catch { toast("That file is not an image this browser can read.", true); }
}
async function sendImgUrlToI2V(url) { await act(async () => setStartFrame(await shrink(await (await api(url)).blob()), "Image set as the start frame")); }

function setSfx(t) { $("audioInput").value = t; syncDockLabels(); }
function renderDirectorChips() {
  const chips = (table, sel, v) => Object.entries(table).map(([k, x]) => `<button class="vchip ${k === sel ? "active" : ""}" onclick="${v}='${k}';renderDirectorChips();syncDockLabels()">${esc(x.label)}</button>`).join("");
  $("camGrid").innerHTML = chips(S.cams, selCam, "selCam"); $("styleGrid").innerHTML = chips(S.styles, selStyle, "selStyle");
}
function renderStarterCards() {
  $("starterCards").innerHTML = S.templates.map((t, i) => `
    <button class="pcard" style="text-align:left;color:inherit;" onclick="loadTemplate(${i})">
      <div><div style="font-size:14px;font-weight:700;margin-bottom:5px;">${esc(t.title)}</div>
      <p style="font-size:12px;color:var(--muted);line-height:1.5;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden;">${esc(t.prompt)}</p></div>
      <span style="font-size:11.5px;color:var(--muted);">${secs(t.segments || 1)}s, ${esc(S.cams[t.camera]?.label || "")}</span>
    </button>`).join("");
}
function loadTemplate(i) {
  const t = S.templates[i];
  $("promptInput").value = t.prompt; $("audioInput").value = t.audio || "";
  selCam = t.camera || "none"; selStyle = t.style || "none";
  $("lightSel").value = t.lighting || "none"; $("motSel").value = t.motion || "balanced";
  if (dockMode === "image") setDockMode("t2v");
  setSegments(t.segments || 1); renderDirectorChips(); growPrompt(); $("promptInput").focus();
}
async function enhancePrompt() {
  const p = $("promptInput").value.trim(); if (!p) return toast("Write a prompt first.");
  await act(async () => { $("promptInput").value = (await api("/api/enhance-prompt", { prompt: p })).enhanced_prompt; growPrompt(); saveDock(); });
}
const look = () => ({ camera_motion: selCam, style: selStyle, lighting: $("lightSel").value, lens: $("lensSel").value, color_grade: $("gradeSel").value, framing: $("frameSel").value, atmosphere: $("atmoSel").value, motion: $("motSel").value });
const settings = () => ({
  ...look(), audio_prompt: $("audioInput").value.trim(), negative_prompt: $("negInput").value.trim(), lora_repo: $("loraSelect").value, lora_scale: +$("loraScale").value,
  model_repo: /FLUX|Z-Image/.test($("modelSelect").value) ? "unsloth/LTX-2.5-FP8" : $("modelSelect").value,
  aspect_ratio: $("ratioSelect").value, preset: $("presetSelect").value, fps: +$("fpsSelect").value, seed: Math.max(0, parseInt($("seedInput").value, 10) || 0),
  num_steps: $("customStepsChk").checked ? +$("stepsSlider").value : 8, allow_custom_steps: $("customStepsChk").checked, guidance_scale: +$("cfgSlider").value, image_base64: startFrameB64,
});
async function submitFromDock() {
  const prompt = $("promptInput").value.trim();
  if (!prompt) { $("promptInput").focus(); return toast("Write a prompt first."); }
  closePops();
  await busy($("genCtaBtn"), async () => {
    if (dockMode === "image") {
      const [width, height] = { "16:9": [1280, 720], "9:16": [720, 1280], "1:1": [1024, 1024] }[$("ratioSelect").value];
      await api("/api/generate-image", { prompt, model_repo: $("modelSelect").value, style: selStyle, lighting: $("lightSel").value, width, height, num_steps: Math.min(40, +$("stepsSlider").value), seed: settings().seed });
    } else {
      await api("/api/generate", { ...settings(), prompt, num_frames: +$("framesSelect").value, num_segments: numSegments, flow: $("autoEvolveSelect").value === "edit" ? "edit" : "continuous", auto_evolve_camera: $("autoEvolveSelect").value !== "0", variations: +$("varSelect").value });
    }
    toast("Added to the queue"); document.querySelector(".gallery-scroll").scrollTo({ top: 0, behavior: "smooth" }); poll(true);
  });
}
function warmUp() { act(async () => { await api("/api/warmup", {}); poll(true); }, "Loading the video engine"); }

/* --- Jobs --- */
const KIND = { video: "Video", image: "Image", dub: "Dub", clone: "Voice clone", transcribe: "Transcript", warmup: "Engine" };
const dur = s => s < 60 ? `${Math.round(s)}s` : s < 3600 ? `${Math.floor(s / 60)}m ${Math.round(s % 60)}s` : `${Math.floor(s / 3600)}h ${Math.round(s % 3600 / 60)}m`;

function setHtml(id, html) { if (lastSig[id] !== html) { lastSig[id] = html; $(id).innerHTML = html; return true; } }  // touch the page only when something changed
function renderJobs() {
  const active = S.jobs.filter(j => j.status === "running" || j.status === "queued").sort((a, b) => (a.status === "queued") - (b.status === "queued") || a.created_at.localeCompare(b.created_at));
  const failed = S.jobs.filter(j => j.status === "failed" && !hiddenJobs.has(j.id)).slice(0, 5);
  setHtml("jobList", [...active, ...failed].map(j => {
    const run = j.status === "running", bad = j.status === "failed";
    const state = run ? `${j.progress}%${j.eta_s ? ", about " + dur(j.eta_s) + " left" : ""}` : bad ? "Failed" : "Queued";
    return `<div class="job ${j.status}">
      <div class="job-top"><span class="tbadge">${KIND[j.job_type] || "Job"}</span><span class="job-title">${esc(j.prompt)}</span><span class="job-state">${state}</span>
        <span class="job-btns"><button class="btn-sm" onclick="toggleJobLog('${j.id}')">${openLogs.has(j.id) ? "Hide log" : "Log"}</button>
        ${bad ? `<button class="btn-sm" onclick="retryJob('${j.id}')">Retry</button><button class="btn-sm" onclick="hideJob('${j.id}')">Dismiss</button>` : `<button class="btn-sm" onclick="cancelJob('${j.id}')">Cancel</button>`}</span></div>
      ${run ? `<div class="prog-bar"><div style="width:${j.progress}%"></div></div><div class="job-line">${esc(j.status_line)}</div>` : ""}
      ${bad ? `<div class="job-err">${esc(j.error)}</div>` : ""}
      ${openLogs.has(j.id) ? `<pre class="console">${esc(logs.filter(l => l.job === j.id.slice(0, 6)).map(l => `${l.ts.slice(11)}  ${l.msg}`).join("\n") || "No log lines yet.")}</pre>` : ""}
    </div>`;
  }).join(""));
  const running = active.find(j => j.status === "running");
  $("activeQueueBanner").textContent = active.length ? (active.length > 1 ? `${active.length - (running ? 1 : 0)} waiting` : "") : S.telemetry.engine_warm ? "Engine ready" : "Idle";
  $("warmBtn").hidden = !!(active.length || S.telemetry.engine_warm || !S.telemetry.cuda_available);
  document.title = running ? `${running.progress}% OpenHiggsfield Studio` : "OpenHiggsfield Studio";
  for (const j of S.jobs) if (jobWaiters[j.id] && !["queued","running"].includes(j.status)) { jobWaiters[j.id](j); delete jobWaiters[j.id]; }
}
const waitJob = id => new Promise((ok, no) => jobWaiters[id] = j => j.status === "completed" ? ok(j) : no(new Error(j.error || "Cancelled")));
function toggleJobLog(id) { openLogs.has(id) ? openLogs.delete(id) : openLogs.add(id); renderJobs(); }
function hideJob(id) { hiddenJobs.add(id); store.set("hiddenJobs", [...hiddenJobs].slice(-60)); renderAll(); }
function cancelJob(id) { act(async () => { await api(`/api/jobs/${id}/cancel`, {}); poll(true); }, "Cancelling"); }
function retryJob(id) { act(async () => { await api(`/api/jobs/${id}/retry`, {}); hideJob(id); poll(true); }, "Added to the queue"); }

/* --- Gallery --- */
function setFilter(f) { galleryFilter = f; document.querySelectorAll(".filter-pills .fpill").forEach(b => b.classList.toggle("active", b.dataset.f === f)); renderGallery(); }
const isLong = m => m.is_long || (m.num_segments || 1) > 1;
function renderGallery() {
  const q = $("searchBox").value.trim().toLowerCase();
  const all = [...S.videos.map(v => ({ ...v, media_type: "video" })), ...S.images.map(i => ({ ...i, media_type: "image" }))].sort((a, b) => (b.created_at || "").localeCompare(a.created_at || ""));
  $("cntAll").textContent = all.length;
  $("emptyHero").style.display = all.length || $("jobList").children.length ? "none" : "block";
  const f = galleryFilter;
  const list = all.filter(m => (f === "all" || (f === "long" ? isLong(m) : f === "dubbed" ? m.is_dubbed : m.media_type === f)) && (!q || (m.prompt + m.filename).toLowerCase().includes(q)));
  setHtml("mediaGrid", list.map(m => {
    const vid = m.media_type === "video", a = `'${m.id}','${m.media_type}'`;
    return `<div class="tile" tabindex="0" role="button" aria-label="${esc(m.prompt.slice(0, 80))}" onclick="openLightbox(${a})" onkeydown="if(event.key==='Enter'&&event.target===this)openLightbox(${a})" ${vid ? `onmouseenter="hoverPlay(this,'${esc(m.url)}')" onmouseleave="hoverStop(this)"` : ""}>
      <img loading="lazy" decoding="async" alt="" src="/thumbs/${encodeURIComponent(m.filename)}.jpg" />
      ${vid ? `<span class="tile-play"><svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><path d="M7 4v16l13-8z"/></svg></span>` : ""}
      <div class="tile-badges"><span class="tbadge">${vid ? (m.duration_s || Math.round((m.num_frames || 0) / (m.fps || 24))) + "s" : "Image"}</span><span class="tbadge">${esc(m.resolution)}</span></div>
      <div class="tile-overlay"><p>${esc(m.prompt)}</p>
        <div class="tile-Quick" onclick="event.stopPropagation()">
          ${vid ? `<button class="qbtn" onclick="quickExtend('${esc(m.filename)}')">Extend</button>` : `<button class="qbtn" onclick="sendImgUrlToI2V('${esc(m.url)}')">Animate</button>`}
          <a class="qbtn" href="${esc(m.url)}?download=1" download="${esc(m.filename)}">Download</a>
        </div></div></div>`;
  }).join("") || (all.length ? `<p class="sub">Nothing matches.</p>` : ""));
}
/* A video is fetched only after the pointer rests on its tile, never just by showing the gallery. */
function hoverPlay(t, url) { t._h = setTimeout(() => { const v = document.createElement("video"); Object.assign(v, { muted: true, loop: true, playsInline: true, src: url, className: "hover" }); t.querySelector("img").after(v); v.play().catch(() => {}); }, 250); }
function hoverStop(t) { clearTimeout(t._h); const v = t.querySelector("video"); if (v) { v.pause(); v.removeAttribute("src"); v.load(); v.remove(); } }
function quickExtend(filename) { switchTab("long"); $("extVideoSel").value = filename; $("extPromptInput").focus(); }

/* --- Lightbox --- */
function openLightbox(id, type) {
  const m = (type === "image" ? S.images : S.videos).find(x => x.id === id); if (!m) return;
  currentLbItem = { ...m, media_type: type };
  const v = $("lbVideo"), im = $("lbImage"), vid = type === "video";
  v.pause(); v.style.display = vid ? "block" : "none"; im.style.display = vid ? "none" : "block";
  if (vid) { v.poster = `/thumbs/${encodeURIComponent(m.filename)}.jpg`; v.src = m.url; v.play().catch(() => {}); } else { v.removeAttribute("src"); im.src = m.url; }
  $("lbExtendBox").style.display = vid ? "block" : "none"; $("lbDubBtn").style.display = vid ? "inline-flex" : "none"; $("lbExtPrompt").value = "";
  $("lbBadge").textContent = `${m.resolution || ""}${m.duration_s ? ", " + m.duration_s + "s" : ""}`;
  $("lbPrompt").textContent = m.prompt || "";
  $("lbStats").textContent = [`${m.size_mb} MB`, `seed ${m.seed}`, m.elapsed_s ? `made in ${dur(m.elapsed_s)}` : ""].filter(Boolean).join(", ");
  $("lbDownloadBtn").href = `${m.url}?download=1`; $("lbDownloadBtn").download = m.filename;
  $("lightbox").classList.add("open");
}
function closeLightbox() { const v = $("lbVideo"); v.pause(); v.removeAttribute("src"); v.load(); $("lightbox").classList.remove("open"); }
function shareLightbox() { if (currentLbItem) copyText(pubUrl + currentLbItem.share, "Share link copied. It opens only this file."); }
function captureLightboxFrame() {
  const el = currentLbItem?.media_type === "image" ? $("lbImage") : $("lbVideo"), w = el.naturalWidth || el.videoWidth;
  if (!w) return toast("Wait for the video to load.");
  const c = document.createElement("canvas"); c.width = w; c.height = el.naturalHeight || el.videoHeight; c.getContext("2d").drawImage(el, 0, 0);
  const src = c.toDataURL("image/png"); closeLightbox(); switchTab("studio"); setStartFrame(src, "Frame set as the start frame");
}
function remixLightboxItem() {
  const m = currentLbItem; if (!m) return;
  $("promptInput").value = m.prompt || ""; $("audioInput").value = m.audio_prompt || ""; if (m.negative_prompt) $("negInput").value = m.negative_prompt;
  selCam = S.cams[m.camera_motion] ? m.camera_motion : "none"; selStyle = S.styles[m.style] ? m.style : "none";
  if (m.preset) $("presetSelect").value = m.preset; if (m.aspect_ratio) $("ratioSelect").value = m.aspect_ratio; $("seedInput").value = m.seed ?? 42;
  if (m.media_type === "image") setDockMode("image"); else { if (dockMode === "image") setDockMode("t2v"); setSegments(m.num_segments || 1); }
  renderDirectorChips(); growPrompt(); closeLightbox(); switchTab("studio");
}
async function extend(filename, prompt, segs, preset, audio) {
  return act(async () => { await api("/api/extend-video", { video_filename: filename, prompt, audio_prompt: audio || "", camera_motion: selCam, style: selStyle, num_segments: segs, preset }); switchTab("studio"); poll(true); }, "Added to the queue");
}
async function extendFromLightbox() {
  const m = currentLbItem, p = $("lbExtPrompt").value.trim() || m.prompt.replace(/^\[Extended[^\]]*\]\s*/, "");
  if (await extend(m.filename, p, +$("lbExtSegs").value, m.preset || "540p", m.audio_prompt)) closeLightbox();
}
function dubLightboxVideo() { const f = currentLbItem.filename; closeLightbox(); switchTab("voice"); $("dubVidSel").value = f; }
async function deleteLightboxItem() {
  if (!currentLbItem || !confirm("Delete this file? This cannot be undone.")) return;
  if (await act(() => api(`/api/media/${currentLbItem.id}`, null, "DELETE"), "Deleted")) { closeLightbox(); poll(true); }
}

/* --- Director --- */
function renderStoryboardEditor() {
  let t = 0;
  $("sbList").innerHTML = storyboardBeats.map((b, i) => {
    const d = (b.num_frames || 121) / 24, from = t; t += d;
    return `<div class="sb-row" style="background:#08090b;border:1px solid var(--border);border-radius:12px;padding:12px 14px;display:grid;grid-template-columns:92px 1fr 150px 160px auto;gap:10px;align-items:center;">
      <div><div style="font-size:12.5px;font-weight:700;">Scene ${i + 1}</div><div style="font-family:var(--font-mono);font-size:11px;color:var(--muted);">${Math.round(from)}–${Math.round(t)}s</div></div>
      <textarea class="std" rows="2" aria-label="Scene ${i + 1}" oninput="storyboardBeats[${i}].prompt=this.value;store.set('beats',storyboardBeats)">${esc(b.prompt)}</textarea>
      <select aria-label="Camera" onchange="storyboardBeats[${i}].camera_motion=this.value;store.set('beats',storyboardBeats)">${Object.entries(S.cams).map(([k, v]) => `<option value="${k}" ${b.camera_motion === k ? "selected" : ""}>${esc(v.label)}</option>`).join("")}</select>
      ${i ? `<select aria-label="Transition" onchange="storyboardBeats[${i}].transition=this.value;store.set('beats',storyboardBeats)"><option value="chain">Continue the shot</option><option value="angle" ${b.transition === "angle" ? "selected" : ""}>New angle, same story</option><option value="cut" ${b.transition === "cut" ? "selected" : ""}>Cut to a new shot</option></select>` : `<span class="sub" style="margin:0;">Opening shot</span>`}
      <button class="btn-sm" onclick="storyboardBeats.splice(${i},1);renderStoryboardEditor()" ${storyboardBeats.length < 2 ? "disabled" : ""}>Remove</button>
    </div>`;
  }).join("");
  $("sbTotalBadge").textContent = `${storyboardBeats.length} scenes, about ${Math.round(t)}s`;
  store.set("beats", storyboardBeats);
}
function addStoryboardBeat() {
  if (storyboardBeats.length >= 20) return toast("A film can have up to 20 scenes.");
  storyboardBeats.push({ prompt: "", camera_motion: "none", audio_prompt: "", transition: "chain", num_frames: 121 }); renderStoryboardEditor(); $("sbList").lastElementChild.querySelector("textarea").focus();
}
async function autoWriteStoryboard() {
  const idea = $("sbIdeaInput").value.trim(); if (!idea) { $("sbIdeaInput").focus(); return toast("Write your idea first."); }
  await act(async () => { storyboardBeats = (await api("/api/storyboard/expand", { idea, num_scenes: +$("sbSceneCount").value })).scenes; renderStoryboardEditor(); });
}
async function renderStoryboardFilm() {
  if (storyboardBeats.some(b => b.prompt.trim().length < 2)) return toast("Every scene needs a description.");
  await act(async () => { await api("/api/generate", { ...settings(), prompt: storyboardBeats[0].prompt, mode: "long", storyboard: storyboardBeats }); switchTab("studio"); poll(true); }, "Added to the queue");
}
async function submitExtendVideo() {
  const f = $("extVideoSel").value, p = $("extPromptInput").value.trim();
  if (!f) return toast("Make a video first."); if (!p) { $("extPromptInput").focus(); return toast("Describe what happens next."); }
  await extend(f, p, +$("extSegsSel").value, $("extPresetSel").value);
}

/* --- Chat (polled, because the free public link holds streamed replies back until they end) --- */
async function sendChatMsg() {
  if (chatId) { await act(() => api(`/api/chat/${chatId}/stop`, {})); return; }
  const inp = $("chatMsgIn"), txt = inp.value.trim(); if (!txt) return;
  inp.value = ""; chatMsgs.push({ role: "user", content: txt });
  const msg = { role: "assistant", content: "", note: "Thinking" };
  const history = chatMsgs.filter(m => m.content && !m.failed).map(({ role, content }) => ({ role, content }));
  chatMsgs.push(msg); renderChatFeed(); $("chatSendBtn").textContent = "Stop";
  try {
    chatId = (await api("/api/chat", { model: $("llmModelSel").value, messages: history, max_tokens: 8192 })).chat_id;
    let since = 0, misses = 0;
    for (;;) {
      await new Promise(r => setTimeout(r, 600));
      let d;
      try { d = await api(`/api/chat/${chatId}?since=${since}`); misses = 0; } catch (e) { if (e.offline && ++misses < 20) continue; throw e; }
      msg.content += d.text; since = d.next;
      msg.note = d.status === "loading" ? "Loading the model. The first time can take several minutes." : "";
      if (d.status === "error") throw new Error(d.error);
      renderChatFeed(d.status !== "done");
      if (d.status === "done") break;
    }
  } catch (e) { msg.failed = true; msg.note = e.message; }
  finally { chatId = null; $("chatSendBtn").textContent = "Send"; renderChatFeed(); }
}
function renderChatFeed(live) {
  const f = $("chatFeed"), end = f.scrollHeight - f.scrollTop - f.clientHeight < 60;
  f.innerHTML = chatMsgs.map((m, i) => `<div class="bubble ${m.role}" ${m.failed ? 'style="border-color:var(--danger)"' : ""}>${esc(m.content)}${m.note ? `<span style="color:var(--muted)">${esc(m.note)}</span>` : ""}${live && i === chatMsgs.length - 1 ? '<span class="cursor"></span>' : ""}${m.role === "assistant" && !(live && i === chatMsgs.length - 1) && pageIn(m.content) ? `<div class="page-btns"><button class="btn-sm" onclick="previewPage(${i})">Preview page</button><button class="btn-sm" onclick="downloadPage(${i})">Download HTML</button></div>` : ""}</div>`).join("");
  if (end) f.scrollTop = f.scrollHeight;
}

// A web page written by the model: the last html code block, or a bare document.
const pageIn = t => {
  const blocks = [...t.matchAll(/```html\s*\n([\s\S]*?)(?:```|$)/gi)].map(m => m[1]).filter(b => /<\w+[\s>]/.test(b));
  return blocks.pop() || (t.match(/<!doctype html[\s\S]*<\/html>/i) || [""])[0];
};
function previewPage(i) {
  // Sandboxed without same-origin: the page can run scripts, but can not read the studio or its access key.
  $("pageFrame").srcdoc = pageIn(chatMsgs[i].content); $("pageBox").classList.add("open"); $("pageClose").focus();
}
function closePage() { $("pageBox").classList.remove("open"); $("pageFrame").removeAttribute("srcdoc"); }
function downloadPage(i) {
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([pageIn(chatMsgs[i].content)], { type: "text/html" }));
  a.download = "page.html"; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

/* --- Voice --- */
function syncVideoDropdowns() {
  const html = S.videos.map(v => `<option value="${esc(v.filename)}">${esc(v.prompt.slice(0, 60))} (${v.duration_s || "?"}s)</option>`).join("") || `<option value="">No saved videos yet</option>`;
  for (const id of ["dubVidSel", "extVideoSel"]) { const v = $(id).value; if (setHtml(id, html) && S.videos.some(x => x.filename === v)) $(id).value = v; }
}
async function playInto(id, res) { const a = $(id); if (a.src) URL.revokeObjectURL(a.src); a.src = URL.createObjectURL(await res.blob()); a.style.display = "block"; a.play().catch(() => {}); }
async function runTts() {
  const input = $("ttsText").value.trim(); if (!input) return toast("Write some text first.");
  await busy(event.target, async () => playInto("ttsAudio", await api("/v1/audio/speech", { input, voice: $("voiceSel").value, rate: $("ttsRate").value.trim() || "+0%" })));
}
function onCloneFile(ev) { const f = ev.target.files[0]; if (!f) return; const r = new FileReader(); r.onload = e => cloneAudioB64 = e.target.result; r.readAsDataURL(f); }
async function runVoiceClone() {
  const text = $("cloneText").value.trim(); if (!text || !cloneAudioB64) return toast("Add a voice sample and some text.");
  await busy($("cloneBtn"), async () => {
    const { job_id } = await api("/api/voice/clone", { text, ref_audio_base64: cloneAudioB64, exaggeration: +$("exagSlider").value });
    toast("Added to the queue"); poll(true); await waitJob(job_id);
    const j = await api("/api/jobs/" + job_id); await playInto("cloneAudio", await api(j.result.url));
  });
}
async function runVideoDub() {
  const f = $("dubVidSel").value; if (!f) return toast("Make a video first.");
  const out = $("dubStatusTxt"); out.textContent = "Working. Progress is on the Studio tab.";
  const ok = await busy($("dubBtn"), async () => {
    const { job_id } = await api("/api/voice/dub", { video_filename: f, target_lang: $("dubLangSel").value, voice: $("dubVoiceSel").value, override_text: $("dubScriptIn").value.trim() });
    poll(true); await waitJob(job_id); const j = await api("/api/jobs/" + job_id); out.textContent = `Dubbed video saved to the gallery: "${j.result.translated}"`;
  });
  if (!ok) out.textContent = "";
}

/* --- Models --- */
function filterModels(c) { S.modelFilter = c; renderModelsGrid(); }
async function loadModelsHub() {
  const d = await act(() => api("/api/models")); if (!d) return;
  S.catalog = d.catalog;
  $("dlTasksBar").innerHTML = d.downloads.map(t => `<span class="tbadge" ${t.status === "failed" ? 'style="color:var(--danger)"' : ""} title="${esc(t.error)}">${esc(t.repo_id)}: ${t.status}${t.error ? ". " + esc(t.error) : ""}</span>`).join("");
  renderModelsGrid();
  clearTimeout(window._mTimer);
  if (curTab === "models" && d.downloads.some(t => /queued|downloading/.test(t.status))) window._mTimer = setTimeout(loadModelsHub, 5000);
}
function renderModelsGrid() {
  $("modelCardsGrid").innerHTML = S.catalog.filter(m => S.modelFilter === "all" || m.category === S.modelFilter).map((m, i) => `
    <div class="pcard" style="cursor:default;transform:none;"><div>
      <div style="display:flex;justify-content:space-between;gap:8px;font-size:11.5px;color:var(--muted);"><span ${m.cached ? 'style="color:var(--mint)"' : ""}>${m.cached ? "Downloaded" : m.category}</span><span>${esc(m.size)}</span></div>
      <div style="font-size:14px;font-weight:700;margin:7px 0 3px;">${esc(m.name)}</div><div style="font-family:var(--font-mono);font-size:10.5px;color:var(--muted);margin-bottom:6px;overflow-wrap:anywhere;">${esc(m.repo_id)}</div>
      <p style="font-size:12px;color:#b8c0cc;line-height:1.5;">${esc(m.note)}</p></div>
      <div style="display:flex;gap:7px;"><button class="btn-sm" onclick="downloadHfModel('${esc(m.repo_id)}', S.catalog.find(x=>x.id==='${m.id}').allow_patterns)">${m.cached ? "Check files" : "Download"}</button>
      ${m.category === "lora" ? `<button class="btn-sm" onclick="$('loraSelect').value='${esc(m.repo_id)}';syncDockLabels();switchTab('studio')">Use this LoRA</button>` : ""}</div></div>`).join("");
}
async function downloadHfModel(repo_id, allow_patterns) {
  if (!repo_id?.trim()) return toast("Enter a model name.");
  if (await act(() => api("/api/models/download", { repo_id: repo_id.trim(), allow_patterns: allow_patterns || null, hf_token: $("hfTokenIn").value.trim() || null }), "Download started")) loadModelsHub();
}

/* --- Agents --- */
const fullLink = () => `${pubUrl}/#key=${key}`;
function renderAgents() {
  const k = key || "ACCESS_KEY", json = o => JSON.stringify(o, null, 2);
  const rows = [
    ["Claude Code", "Run this once in a terminal. Then ask for videos in plain words.", `claude mcp add --transport http studio ${pubUrl}/mcp --header "Authorization: Bearer ${k}"`],
    ["Cursor, Windsurf, VS Code and other MCP apps", "Add this to the app's MCP settings. VS Code calls the outer key \"servers\".", json({ mcpServers: { studio: { type: "http", url: `${pubUrl}/mcp`, headers: { Authorization: `Bearer ${k}` } } } })],
    ["Claude.ai, ChatGPT and apps that only accept an address", "Add it as a custom connector with no sign-in. The key is part of the address, so treat it like a password.", `${pubUrl}/mcp/${k}`],
    ["Any agent with web access", "Paste this into the agent. The guide lists every tool and route.", `Read ${pubUrl}/agents.md, then use the studio with this access key: ${k}`],
    ["Coding agents (OpenAI-compatible model)", "For Cline, Aider, Continue and OpenHands. The model and video rendering share one GPU, so they take turns.", `OPENAI_BASE_URL=${pubUrl}/v1\nOPENAI_API_KEY=${k}\nMODEL=${$("llmModelSel").value}`],
  ];
  setHtml("agentCards", rows.map(([t, s, c], i) => `<div class="h3">${t}</div><p class="sub">${s}</p><div class="code-row"><pre id="ag${i}">${esc(c)}</pre><button class="btn-sm" onclick="copyText($('ag${i}').textContent,'Copied')">Copy</button></div>`).join(""));
}
function copyPublicUrl() { copyText(fullLink(), "Link copied. It gives full access to your studio."); }

/* --- Logs --- */
const RANK = { debug: 0, info: 1, warn: 2, error: 3 };
const shownLogs = () => { const lv = RANK[$("logLevel").value], q = $("logSearch").value.toLowerCase(); return logs.filter(l => RANK[l.level] >= lv && (!q || (l.cat + l.msg).toLowerCase().includes(q))); };
const logRow = l => `<div class="lr ${l.level}"><span title="${l.ts} UTC">${l.ts.slice(11)}</span><span>${l.level}</span><span>${esc(l.cat)}</span><span>${esc(l.msg)}</span></div>`;
function renderLogs() {
  if (curTab !== "system") return;
  const b = $("logBox"), rows = shownLogs().slice(-800);
  if (setHtml("logBox", rows.map(logRow).join("") || `<div class="lr"><span></span><span></span><span></span><span>Nothing matches.</span></div>`) && $("logFollow").checked) b.scrollTop = b.scrollHeight;
}
function copyLogs() { copyText(shownLogs().map(l => `${l.ts} ${l.level.toUpperCase()} [${l.cat}] ${l.msg}`).join("\n"), "Logs copied"); }
async function applyHotUpdate() {
  const ui = $("hotTargetSel").value === "ui", d = await act(() => api(ui ? "/api/admin/update-ui" : "/api/admin/update-worker", { content: $("hotContentTxt").value }));
  $("hotResultTxt").textContent = d ? (ui ? "Applied. Reload the page to see it." : "Applied. The next job uses it.") : "";
}

/* --- Live refresh: one request at a time, slower when idle, paused in a hidden tab --- */
let polling = false, again = false, fails = 0, pollTimer;
async function poll(now) {
  if (polling) { again = again || now; return; }
  clearTimeout(pollTimer); polling = true;
  try {
    if (!booted) await boot();
    const d = await api(`/api/live?rev=${S.rev}&log_after=${logLast}`);
    if (fails) { fails = 0; $("netBar").hidden = true; }
    S.telemetry = d.telemetry; S.jobs = d.jobs; S.rev = d.rev;
    if (d.logs.length) {
      if (d.logs[0].i <= logLast) logs = [];
      logs.push(...d.logs); logs = logs.slice(-3000); logLast = logs[logs.length - 1].i;
    } else if (S.uptime > d.telemetry.uptime_s) { logs = []; logLast = 0; }   // the server restarted, so numbering did too
    S.uptime = d.telemetry.uptime_s;
    if (d.media) { S.videos = d.media.videos; S.images = d.media.images; S.audio = d.media.audio; syncVideoDropdowns(); }
    renderAll();
  } catch (e) {
    if (e.offline) {
      fails++;
      if (fails > 1) { $("netBar").hidden = false; $("netBar").textContent = fails < 20 ? "Connection lost. Renders keep running. Reconnecting..." : "Still offline. If the runtime restarted, open the new link from the notebook."; $("gpuChip").classList.add("off"); $("gpuHeaderTxt").textContent = "Offline"; }
    } else if ($("gate").hidden) console.error(e);
  } finally { polling = false; }
  if (!$("gate").hidden) return;
  const active = S.jobs.some(j => /running|queued/.test(j.status));
  pollTimer = setTimeout(poll, again ? 50 : fails ? Math.min(20000, 1500 * 1.6 ** fails) : document.hidden ? 30000 : active ? 2000 : curTab === "system" ? 4000 : 8000);
  again = false;
}
function renderAll() {
  const t = S.telemetry, bar = (id, a, b) => $(id).style.width = b ? `${Math.min(100, a / b * 100)}%` : "0%";
  const host = location.hostname; pubUrl = /^https:/.test(t.public_url || "") && /^(localhost|127\.|.*googleusercontent\.com$|.*colab.*)/.test(host) ? t.public_url : location.origin;
  $("gpuChip").classList.toggle("off", !t.cuda_available);
  $("gpuHeaderTxt").textContent = t.cuda_available ? `${t.gpu_name.replace("NVIDIA ", "")}, ${t.vram_used_gb}/${Math.round(t.vram_total_gb)} GB` : "No GPU";
  $("sysGpu").textContent = t.gpu_name; $("sysPrec").textContent = `${t.precision_mode}, ${t.gpu_mode}, up ${dur(t.uptime_s)}`;
  $("sysVram").textContent = `${t.vram_used_gb} / ${t.vram_total_gb} GB`; bar("sysVramBar", t.vram_used_gb, t.vram_total_gb);
  $("sysRam").textContent = `${t.ram_used_gb} / ${t.ram_total_gb} GB`; bar("sysRamBar", t.ram_used_gb, t.ram_total_gb);
  $("sysDisk").textContent = `${t.disk_free_gb} GB free`; $("sysDisk").style.color = t.disk_free_gb < 10 ? "#ff6b6b" : "";
  $("loadedLlmBadge").textContent = { ready: `Loaded: ${t.loaded_llm}`, loading: `Loading ${t.llm_model}`, error: "Load failed, see logs" }[t.llm_status] || "Loads on your first message";
  renderJobs(); renderGallery(); renderLogs(); if (curTab === "agents") renderAgents();
}
async function boot() {
  const st = await api("/api/status");
  S.cams = st.camera_motions; S.styles = st.visual_styles; S.templates = st.templates; S.voices = st.voices;
  const fill = (id, o) => $(id).innerHTML = Object.entries(o).map(([k, v]) => `<option value="${k}">${esc(v.label)}</option>`).join("");
  fill("lightSel", st.lighting_presets); fill("lensSel", st.lens_presets); fill("gradeSel", st.color_grades); fill("frameSel", st.shot_framings); fill("atmoSel", st.atmosphere_fx);
  $("voiceSel").innerHTML = $("dubVoiceSel").innerHTML = S.voices.map(v => `<option value="${v.id}">${esc(v.name)}</option>`).join("");
  const pickVoice = () => { const v = S.voices.find(x => x.lang === $("dubLangSel").value); if (v) $("dubVoiceSel").value = v.id; };
  $("dubLangSel").addEventListener("change", pickVoice); pickVoice();
  $("modelSelect").onchange = onModelChange; $("promptInput").oninput = () => { growPrompt(); saveDock(); }; $("audioInput").oninput = syncDockLabels;
  storyboardBeats = store.get("beats", storyboardBeats);
  restoreDock(); booted = true; markMode(); renderDirectorChips(); renderStarterCards(); syncDockLabels(); renderAgents();
}
document.addEventListener("visibilitychange", () => { if (!document.hidden) poll(true); });
addEventListener("online", () => poll(true));
document.addEventListener("keydown", e => {
  if (e.key === "Escape") { closePops(); closePage(); if ($("lightbox").classList.contains("open")) closeLightbox(); }
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && document.activeElement?.id === "promptInput") { e.preventDefault(); submitFromDock(); }
});
document.addEventListener("mousedown", e => { if (!e.target.closest(".dock-shell")) closePops(); });

(async () => {
  const m = location.hash.match(/key=([^&]+)/);
  if (m) { key = decodeURIComponent(m[1]); history.replaceState(null, "", location.pathname); }  // keep the key out of the address bar and screenshots
  if (key) try { if (!await login(key)) key = ""; } catch {}
  poll(true);
})();
</script>
</body>
</html>
"""

# ---------------------------------------------------------------------------
# 4. State and logs
# ---------------------------------------------------------------------------
state_lock = threading.RLock()  # re-entrant: a nested log call must never freeze the server again
gpu_lock = threading.Lock()     # one GPU user at a time: a render, an LLM answer, or a model load
job_queue: "queue.Queue[str]" = queue.Queue()
MEDIA_CACHE: dict = {}          # warm video engine, owned by worker.py
DECODE_HOLDER: dict = {"fn": lambda m: None}
DOWNLOAD_TASKS: dict[str, dict] = {}
LLM = {"status": "idle", "model_id": None, "model": None, "tokenizer": None, "error": None}
BOOT_TS = time.time()
_dirty = threading.Event()
ACTIVE = ("queued", "running")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class LogBus:
    """Numbered, levelled log lines: in memory for fast incremental reads, on disk for keeping."""

    LINE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] (?:([A-Z]+) )?\[([^\]]+)\] (.*)$")

    def __init__(self, path: Path, keep: int = 3000, max_bytes: int = 5_000_000):
        self.path, self.max_bytes, self.n = path, max_bytes, 0
        self.lines: deque = deque(maxlen=keep)
        self.lock = threading.Lock()
        if path.exists():
            with open(path, "rb") as f:
                f.seek(max(0, path.stat().st_size - 200_000))
                for raw in f.read().decode("utf-8", "ignore").splitlines()[-600:]:
                    m = self.LINE.match(raw)
                    if m:
                        ts, lvl, cat, msg = m.groups()
                        self._push(ts, (lvl or "INFO").lower(), cat, msg, cat[4:] if cat.startswith("JOB:") else None)

    def _push(self, ts, level, cat, msg, job):
        self.n += 1
        e = {"i": self.n, "ts": ts, "level": level, "cat": cat, "job": job, "msg": msg}
        self.lines.append(e)
        return e

    def add(self, cat: str, msg: str, level: str = "info", job: str | None = None) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        with self.lock:
            self._push(ts, level, cat, msg, job)
            text = f"[{ts}] {level.upper()} [{cat}] {msg}"
            if level != "debug":
                print(text, flush=True)
            try:
                if self.path.exists() and self.path.stat().st_size > self.max_bytes:
                    self.path.replace(self.path.with_suffix(".log.1"))
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(text + "\n")
            except OSError:
                pass

    def query(self, after: int = 0, level: str = "", q: str = "", job: str = "", tail: int = 200) -> list[dict]:
        rank = {"debug": 0, "info": 1, "warn": 2, "error": 3}
        floor = rank.get(level, 0)
        with self.lock:
            rows = list(self.lines)
        rows = [e for e in rows if e["i"] > after and rank.get(e["level"], 1) >= floor
                and (not q or q.lower() in (e["msg"] + e["cat"]).lower()) and (not job or (e["job"] and job.startswith(e["job"])))]
        return rows[-tail:]


LOGS = LogBus(LOG_FILE)


def append_sys_log(category: str, msg: str, level: str = "info") -> None:
    LOGS.add(category, msg, level)


def load_state() -> dict:
    base = {"jobs": {}, "videos": [], "images": [], "audio": [], "voice_profiles": [], "transcripts": [], "downloaded_models": []}
    for f in (STATE_FILE, STATE_FILE.with_suffix(".bak")):
        try:
            return {**base, **json.loads(f.read_text(encoding="utf-8"))}
        except (OSError, ValueError):
            continue
    return base


def save_state(_st: dict | None = None) -> None:
    """Mark the state as changed. A background thread writes it at most once a second."""
    _dirty.set()


_flush_lock = threading.Lock()  # the writer thread, the worker and requests can all save at the same time


def flush_state() -> None:
    with _flush_lock:
        _dirty.clear()
        with state_lock:
            data = json.dumps(STATE, ensure_ascii=False)
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(data, encoding="utf-8")
        if STATE_FILE.exists():
            shutil.copyfile(STATE_FILE, STATE_FILE.with_suffix(".bak"))
        tmp.replace(STATE_FILE)  # atomic: a crash can never leave a half-written file


def state_writer():
    while True:
        _dirty.wait()
        try:
            flush_state()
        except Exception as exc:
            print(f"state save failed: {exc}", flush=True)
        time.sleep(1.0)


STATE = load_state()
MEDIA_REV = uuid.uuid4().hex[:6]


def media_rev() -> str:
    with state_lock:
        heads = [(len(STATE[k]), STATE[k][0]["id"] if STATE[k] else "") for k in ("videos", "images", "audio")]
    return hashlib.md5((MEDIA_REV + repr(heads)).encode()).hexdigest()[:10]


def probe_media(path: Path) -> dict:
    pr = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,nb_frames,r_frame_rate:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    try:
        d = json.loads(pr.stdout)
        s = d["streams"][0]
        num, den = s["r_frame_rate"].split("/")
        return {"width": s["width"], "height": s["height"], "num_frames": int(s.get("nb_frames") or 0), "fps": round(int(num) / max(1, int(den))), "duration_s": round(float(d["format"]["duration"]), 1)}
    except (ValueError, KeyError, IndexError):
        return {}


def recover_after_restart() -> None:
    """Fail the job that was running, re-queue the waiting ones, and re-list finished files that were lost."""
    with state_lock:
        for j in sorted(STATE["jobs"].values(), key=lambda x: x["created_at"]):
            if j["status"] == "running":
                j.update({"status": "failed", "phase": "failed", "error": "The server restarted during this job (often out of RAM). Try a lower resolution or fewer frames."})
            elif j["status"] == "queued":
                job_queue.put(j["id"])
        known = {v["filename"] for v in STATE["videos"]}
    found = 0
    for f in sorted(VIDEOS_DIR.glob("*.mp4"), key=lambda p: p.stat().st_mtime):
        info = probe_media(f) if f.name not in known else None
        if not info:
            continue
        ratio = info["width"] / info["height"]
        meta = {
            "id": uuid.uuid4().hex[:12], "media_type": "video", "filename": f.name, "url": f"/videos/{f.name}", "prompt": "(recovered video)",
            "is_long": "_long" in f.name, "num_segments": 1, "resolution": f"{info['width']}×{info['height']}", "duration_s": info["duration_s"],
            "num_frames": info["num_frames"], "fps": info["fps"], "seed": 0, "size_mb": round(f.stat().st_size / 1048576, 2), "elapsed_s": 0,
            "aspect_ratio": "16:9" if ratio > 1.2 else "9:16" if ratio < 0.83 else "1:1",
            "created_at": datetime.fromtimestamp(f.stat().st_mtime, timezone.utc).isoformat(),
        }
        with state_lock:
            STATE["videos"].insert(0, meta)
        found += 1
    with state_lock:
        known = {m["filename"] for m in STATE["images"]}
    for f in sorted(IMAGES_DIR.glob("*.png"), key=lambda p: p.stat().st_mtime):
        if f.name in known:
            continue
        try:
            with Image.open(f) as im:
                w, h = im.size
        except OSError:
            continue
        with state_lock:
            STATE["images"].insert(0, {
                "id": uuid.uuid4().hex[:12], "media_type": "image", "filename": f.name, "url": f"/images/{f.name}", "prompt": "(recovered image)", "resolution": f"{w}×{h}",
                "seed": 0, "size_mb": round(f.stat().st_size / 1048576, 2), "elapsed_s": 0, "created_at": datetime.fromtimestamp(f.stat().st_mtime, timezone.utc).isoformat(),
            })
        found += 1
    if found:
        append_sys_log("BOOT", f"Recovered {found} finished file(s) that were missing from the gallery.")
    for f in SEGMENTS_DIR.glob("*"):
        f.unlink(missing_ok=True)
    save_state()


def log_job(job_id: str, msg: str, phase: str | None = None, progress: int | None = None, level: str = "info"):
    LOGS.add(f"JOB:{job_id[:6]}", msg, level, job=job_id[:6])
    with state_lock:
        job = STATE["jobs"].get(job_id)
        if not job:
            return
        job["logs"] = (job["logs"] + [f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {msg}"])[-120:]
        if level != "debug":
            job["status_line"] = msg.splitlines()[0]
        if phase is not None:
            job["phase"] = phase
        if progress is not None:
            _set_progress(job, progress)
        job["updated_at"] = now_iso()
        save_state()


def job_step(job_id: str, msg: str, progress: int | None = None):
    """Live progress only. It updates the job card without adding a log line for every denoising step."""
    with state_lock:
        job = STATE["jobs"].get(job_id)
        if job:
            job["status_line"] = msg
            if progress is not None:
                _set_progress(job, progress)
            job["updated_at"] = now_iso()


def _set_progress(job: dict, pct: int):
    job["progress"] = max(int(pct), job.get("progress", 0)) if job["status"] == "running" else int(pct)
    if job.get("phase") in ("stage1", "stage2", "upscale"):
        first = job.setdefault("_eta0", [time.time(), job["progress"]])
        gained = job["progress"] - first[1]
        if gained >= 3:
            job["eta_s"] = int((time.time() - first[0]) / gained * (100 - job["progress"]))


def explain_error(exc: Exception) -> str:
    """Turn the usual failures into one sentence that says what to do next."""
    t = f"{type(exc).__name__}: {exc}"
    low = t.lower()
    if "out of memory" in low:
        return "The GPU ran out of memory. Use 540p or 480p, or fewer frames per segment, then retry."
    if any(s in low for s in ("gatedrepo", "gated repo", "401 client", "403 client", "access to model")):
        return "Hugging Face refused this model. Accept its licence on huggingface.co, add an HF_TOKEN secret in Colab, and relaunch."
    if "no space left" in low:
        return "The Colab disk is full. Delete old videos or restart the runtime."
    if any(s in low for s in ("connectionerror", "timed out", "name resolution", "max retries")):
        return f"Network problem while downloading. Retry the job. ({t[:160]})"
    return t[:500]


# ---------------------------------------------------------------------------
# 5. GPU worker
# ---------------------------------------------------------------------------
def get_vram_gb() -> float:
    return (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0


def get_compute_cap() -> tuple[int, int]:
    return torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)


def supports_hw_fp8() -> bool:
    return get_compute_cap() >= (8, 9)


def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def unload_llm():
    """Call only while holding gpu_lock."""
    if LLM["model"] is not None:
        append_sys_log("LLM", f"Unloading {LLM['model_id']} to free the GPU.")
    LLM.update({"status": "idle", "model_id": None, "model": None, "tokenizer": None})
    free_gpu()


_worker_mod = {"stamp": None, "mod": None}


def load_worker_module():
    stamp = WORKER_FILE.stat().st_mtime_ns
    if _worker_mod["stamp"] != stamp:
        spec = importlib.util.spec_from_file_location("ltx_hot_worker", str(WORKER_FILE))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _worker_mod.update({"stamp": stamp, "mod": mod})
    return _worker_mod["mod"]


def watch_download(job_id: str, done: threading.Event):
    """First runs download tens of GB: show it, instead of looking frozen."""
    last = shutil.disk_usage(BASE_DIR).used
    start, tick = last, time.time()
    while not done.wait(5):
        used = shutil.disk_usage(BASE_DIR).used
        rate = (used - last) / max(0.1, time.time() - tick) / 1e6
        last, tick = used, time.time()
        with state_lock:
            loading = STATE["jobs"].get(job_id, {}).get("phase") in ("encode", "load_dit")
        if any(t["status"] == "downloading" for t in list(DOWNLOAD_TASKS.values())):
            start = used  # the disk fills up because of another download
        elif loading and rate > 15:
            job_step(job_id, f"Downloading model weights: {(used - start) / 1e9:.1f} GB so far, {rate:.0f} MB/s")


def worker_loop():
    ctx = {
        "STATE": STATE, "state_lock": state_lock, "save_state": save_state, "log_job": log_job, "step": job_step,
        "explain_error": explain_error, "unload_llm": unload_llm, "DEFAULT_VIDEO_MODEL": DEFAULT_VIDEO_MODEL,
        "VIDEOS_DIR": VIDEOS_DIR, "SEGMENTS_DIR": SEGMENTS_DIR, "IMAGES_DIR": IMAGES_DIR, "EMBED_DIR": EMBED_DIR,
        "RESOLUTION_MATRIX": RESOLUTION_MATRIX, "get_vram_gb": get_vram_gb, "get_compute_cap": get_compute_cap,
        "supports_hw_fp8": supports_hw_fp8, "CACHE": MEDIA_CACHE, "DECODE_HOLDER": DECODE_HOLDER,
    }
    while True:
        job_id = job_queue.get()
        done = threading.Event()
        try:
            with state_lock:
                job = STATE["jobs"].get(job_id)
                if not job or job["status"] != "queued":
                    continue
            with gpu_lock:
                with state_lock:
                    if job["status"] != "queued":
                        continue
                    job.update({"status": "running", "started_at": now_iso(), "_t0": time.time()})
                flush_state()  # so a crash during this job is recorded as a failure, not retried forever
                threading.Thread(target=watch_download, args=(job_id, done), daemon=True).start()
                if job["job_type"] in VOICE_JOBS:
                    run_voice_job(job_id, job)
                else:
                    load_worker_module().run_job(job_id, ctx)
        except Exception as exc:
            hint = explain_error(exc)
            log_job(job_id, f"FAILED: {hint}", phase="failed", level="error")
            with state_lock:
                STATE["jobs"][job_id].update({"status": "failed", "error": hint})
            if job["job_type"] not in VOICE_JOBS:  # a failed dub says nothing about the video engine, and reloading it takes minutes
                MEDIA_CACHE.clear()
        finally:
            done.set()
            free_gpu()
            save_state()


def free_disk(want_gb: float, idle_s: float = 120) -> float:
    """Clears unfinished model downloads when space is short. Lives in worker.py, which also uses it before each render."""
    with state_lock:
        finished = {*STATE["downloaded_models"], DEFAULT_VIDEO_MODEL}
    fn = getattr(load_worker_module(), "free_disk", None)
    if fn is None:
        return shutil.disk_usage(BASE_DIR).free / 1e9
    return fn(want_gb, BASE_DIR, finished, lambda m: append_sys_log("DISK", m, "warn"), idle_s)


def _after_failed_download(exc: Exception):
    """A full disk blocks every later render, so the part that was downloaded goes away again."""
    if getattr(exc, "errno", None) == 28 or "no space left" in str(exc).lower():
        free_disk(20, idle_s=0 if not any(t["status"] == "downloading" for t in DOWNLOAD_TASKS.values()) else 120)


def check_model_fits(repo_id: str, token: str | None = None, patterns: list[str] | None = None) -> None:
    """Refuse a download that would fill the disk: a full disk also stops videos from being saved."""
    from fnmatch import fnmatch
    try:
        from huggingface_hub import HfApi
        files = HfApi().model_info(repo_id, files_metadata=True, token=token, timeout=15).siblings
        need = sum(f.size or 0 for f in files if not patterns or any(fnmatch(f.rfilename, p) for p in patterns))
        home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface")
        cache = Path(os.environ.get("HF_HUB_CACHE") or home / "hub")
        have = sum(f.stat().st_size for f in (cache / f"models--{repo_id.replace('/', '--')}" / "blobs").glob("*") if f.is_file())
        free = shutil.disk_usage(cache if cache.exists() else BASE_DIR).free
        if need - have > free - 15e9 and not have:
            free = free_disk((need + 15e9) / 1e9) * 1e9
    except Exception as exc:
        append_sys_log("MODEL_DL", f"Could not check the size of {repo_id}: {type(exc).__name__}", "warn")
        return
    if need - have > free - 15e9:
        raise HTTPException(507, f"{repo_id} is {need / 1e9:.0f} GB, but only {free / 1e9:.0f} GB of disk is free (15 GB is kept for videos). Choose a smaller model.")


def run_model_download(task_id: str, repo_id: str, allow_patterns: list[str] | None, hf_token: str | None):
    from huggingface_hub import snapshot_download

    DOWNLOAD_TASKS[task_id]["status"] = "downloading"
    append_sys_log("MODEL_DL", f"Downloading {repo_id}")
    t0 = time.time()
    try:
        kwargs = {"repo_id": repo_id}
        if allow_patterns:
            kwargs["allow_patterns"] = allow_patterns
        if hf_token:
            kwargs["token"] = hf_token
        local_dir = snapshot_download(**kwargs)
        DOWNLOAD_TASKS[task_id].update({"status": "completed", "local_dir": str(local_dir)})
        with state_lock:
            if repo_id not in STATE["downloaded_models"]:
                STATE["downloaded_models"].append(repo_id)
            save_state()
        append_sys_log("MODEL_DL", f"Finished {repo_id} in {time.time() - t0:.0f}s")
    except Exception as exc:
        DOWNLOAD_TASKS[task_id].update({"status": "failed", "error": explain_error(exc)})
        append_sys_log("MODEL_DL", f"{repo_id} failed: {explain_error(exc)}", "error")
        _after_failed_download(exc)


# ---------------------------------------------------------------------------
# 6. LLM engine
# ---------------------------------------------------------------------------
def _busy_jobs() -> int:
    with state_lock:
        return sum(j["status"] in ACTIVE for j in STATE["jobs"].values())


def llm_weight_gb(model_id: str) -> float:
    """Size of the weights in GB, or 0 when it cannot be looked up."""
    try:
        from huggingface_hub import HfApi
        files = HfApi().model_info(model_id, files_metadata=True, timeout=15).siblings
        return sum(f.size or 0 for f in files if f.rfilename.endswith(".safetensors")) / 1e9
    except Exception:
        return 0.0


def is_moe(model_id: str) -> bool:
    """4-bit loading only shrinks ordinary layers; the experts of these models are stored in another form."""
    try:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True).to_dict()
        return any((c or {}).get(k) for c in (cfg, cfg.get("text_config")) for k in ("num_experts", "num_local_experts", "n_routed_experts"))
    except Exception:
        return False


def _load_llm(model_id: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    try:
        with gpu_lock:
            unload_llm()
            MEDIA_CACHE.clear()
            free_gpu()
            LLM.update({"status": "loading", "model_id": model_id, "error": None})
            append_sys_log("LLM", f"Loading {model_id} (the first time includes the download)")
            t0 = time.time()
            tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            kw = {"device_map": "auto", "trust_remote_code": True}
            weights = llm_weight_gb(model_id)
            if weights and weights + 6 < get_vram_gb():
                kw["torch_dtype"] = torch.bfloat16  # fits as it is: faster and more exact than 4-bit
            elif is_moe(model_id):
                raise RuntimeError(f"This mixture-of-experts model needs about {weights + 6:.0f} GB of GPU memory and cannot be shrunk to 4-bit. Choose {DEFAULT_LLM_MODEL} instead.")
            elif weights or get_vram_gb() < 55.0:
                kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
            else:
                kw["torch_dtype"] = torch.bfloat16
            model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
            LLM.update({"status": "ready", "model": model, "tokenizer": tok})
            append_sys_log("LLM", f"{model_id} ready in {time.time() - t0:.0f}s")
    except Exception as exc:
        LLM.update({"status": "error", "model_id": model_id, "model": None, "tokenizer": None, "error": explain_error(exc)})
        append_sys_log("LLM", f"{model_id} failed to load: {explain_error(exc)}", "error")
        _after_failed_download(exc)


_llm_start = threading.Lock()


def ensure_llm_loaded(model_id: str, wait: float = 75):
    """Loads in the background. The public link drops any request that is silent for ~100s, so a long load
    answers 503 + Retry-After (which OpenAI clients retry) instead of hanging until it is cut off."""
    if LLM["status"] == "ready" and LLM["model_id"] == model_id:
        return LLM["model"], LLM["tokenizer"]
    if _busy_jobs():
        raise HTTPException(409, "The GPU is busy with a render. Wait for it to finish or cancel it, then try again.")
    if LLM["status"] != "loading":
        check_model_fits(model_id, patterns=["*.safetensors", "*.json"])
    with _llm_start:
        if not (LLM["status"] == "loading" and LLM["model_id"] == model_id):
            if LLM["status"] == "loading":
                raise HTTPException(409, f"{LLM['model_id']} is still loading. Try again when it is ready.")
            LLM.update({"status": "loading", "model_id": model_id, "error": None})
            threading.Thread(target=_load_llm, args=(model_id,), daemon=True).start()
    deadline = time.time() + wait
    while time.time() < deadline:
        if LLM["status"] == "ready" and LLM["model_id"] == model_id:
            return LLM["model"], LLM["tokenizer"]
        if LLM["status"] == "error":
            raise HTTPException(500, LLM["error"])
        time.sleep(0.4)
    raise HTTPException(503, f"{model_id} is still loading. Try again in about 30 seconds.", headers={"Retry-After": "30"})


def llm_text_stream(model_id: str, msgs: list[dict], max_tokens: int, temperature: float, tools=None, usage: dict | None = None, stop: threading.Event | None = None):
    """Yield generated text while holding the GPU, so a queued render waits instead of colliding."""
    from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

    if not gpu_lock.acquire(timeout=80):
        raise HTTPException(503, "The GPU is busy. Try again shortly.", headers={"Retry-After": "20"})
    handed_over = False
    stop = stop or threading.Event()
    try:
        model, tok = LLM["model"], LLM["tokenizer"]
        if model is None or LLM["model_id"] != model_id:
            raise HTTPException(503, "The model was unloaded for a render. Try again.", headers={"Retry-After": "20"})
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **({"tools": tools} if tools else {}))
        inputs = tok([text], return_tensors="pt").to(model.device)
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)

        class _Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kw):
                return stop.is_set()

        fail: list = []

        def run():
            try:
                sampling = {"do_sample": True, "temperature": temperature} if temperature > 0.05 else {"do_sample": False}
                with torch.no_grad():
                    out = model.generate(**inputs, max_new_tokens=max_tokens, streamer=streamer, stopping_criteria=StoppingCriteriaList([_Stop()]), **sampling)
                if usage is not None:
                    p = int(inputs["input_ids"].shape[1])
                    usage.update({"prompt_tokens": p, "completion_tokens": int(out.shape[1]) - p, "total_tokens": int(out.shape[1])})
            except Exception as exc:
                fail.append(exc)
                streamer.end()
            finally:
                gpu_lock.release()

        gen = threading.Thread(target=run, daemon=True)
        gen.start()
        handed_over = True
        try:
            yield from streamer
        finally:
            stop.set()  # the reader went away: stop generating and free the GPU
        gen.join(30)  # token counts and errors are only known once generate() has returned
        if fail:
            raise RuntimeError(explain_error(fail[0]))
    finally:
        if not handed_over:
            gpu_lock.release()


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    """Read the two tool-call styles these models write: Hermes JSON and Qwen3-Coder XML."""
    calls = []
    for block in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S):
        name, args = None, {}
        fn = re.search(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", block, re.S)
        if fn:
            name = fn.group(1)
            for k, v in re.findall(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", fn.group(2), re.S):
                try:
                    args[k] = json.loads(v)
                except ValueError:
                    args[k] = v
        else:
            try:
                d = json.loads(block)
                name, args = d["name"], d.get("arguments") or {}
            except (ValueError, KeyError, TypeError):
                continue
        calls.append({"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function", "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
    return (re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip() if calls else text), calls


# ---------------------------------------------------------------------------
# 7. Voice jobs. They run in the queue: Whisper and cloning can outlast the public link's time limit
# ---------------------------------------------------------------------------
VOICE_JOBS = ("dub", "clone", "transcribe")


def _sentences(chunks: list[dict]) -> list[list]:
    """Join timed words into sentences. A pause of a second also ends one."""
    out: list[list] = []
    for c in chunks:
        a, b = c["timestamp"]
        text = c["text"]
        if not text.strip() or a is None:
            continue
        b = b if b is not None else a + 0.4
        if out and a - out[-1][1] < 1.0 and not re.search(r"[.!?\u0964\u3002\uff01\uff1f][\"')\u201d]*$", out[-1][2].rstrip()):
            out[-1][1:] = [b, out[-1][2] + text]
        else:
            out.append([a, b, text])
    return [[a, b, t.strip()] for a, b, t in out]


def _duration(path: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return float(r.stdout.strip() or 0)


def _mix_dub(src: Path, lines: list[tuple], out: Path) -> None:
    """lines: (start_s, end_s, mp3). Each voice line starts where the original did and is sped up or slowed down a little to
    fill the same time. The original sound stays between the lines and is silent under them."""
    total = _duration(src)
    has_sound = bool(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(src)], capture_output=True, text=True).stdout.strip())
    cmd, parts, names = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src)], [], []
    for i, (a, b, mp3) in enumerate(lines):
        nxt = lines[i + 1][0] if i + 1 < len(lines) else total
        cut = "silenceremove=start_periods=1:start_threshold=-45dB,areverse"
        wav = mp3.with_suffix(".trim.wav")  # speech files carry up to a second of silence, which would spoil the timing
        if subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3), "-af", f"{cut},{cut}", str(wav)], capture_output=True).returncode == 0 and _duration(wav) > 0.1:
            mp3 = wav
        length = _duration(mp3)
        speed = max(0.85, length / max(0.3, b - a))  # not slower than 85%: it starts to sound drunk
        if speed > 1.15:  # too long for the original time: use the pause after it, then speak faster
            speed = max(1.0, min(1.6, length / max(0.3, nxt - a - 0.05)))
        cmd += ["-i", str(mp3)]
        parts.append(f"[{i + 1}:a]aresample=48000,atempo={speed:.4f},adelay={int(a * 1000)}:all=1,apad[v{i}]")
        names.append(f"[v{i}]")
    if has_sound:
        mute = "+".join(f"between(t,{max(0, a - 0.05):.2f},{b + 0.05:.2f})" for a, b, _ in lines)
        parts.append(f"[0:a]aresample=48000,volume=0:enable='{mute}',apad[bed]")
        names.append("[bed]")
    parts.append(f"{''.join(names)}amix=inputs={len(names)}:duration=longest:normalize=0,alimiter=limit=0.95[mix]")
    cmd += ["-filter_complex", ";".join(parts), "-map", "0:v:0", "-map", "[mix]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", f"{total:.3f}", "-movflags", "+faststart", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"Mixing failed: {r.stderr[-300:]}")


def _whisper(path: Path, timed: bool = False):
    """The spoken text, or with timed=True the sentences as [start_s, end_s, text]."""
    from transformers import pipeline as hf_pipeline

    unload_llm()
    if get_vram_gb() >= 45.0 and torch.cuda.mem_get_info(0)[0] < 8 * 1024**3:
        MEDIA_CACHE.clear()
        free_gpu()
    asr = hf_pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", device=0 if torch.cuda.is_available() else -1, chunk_length_s=30)
    try:
        if not timed:
            return (asr(str(path), return_timestamps=True).get("text") or "").strip()
        try:
            return _sentences(asr(str(path), return_timestamps="word").get("chunks") or [])
        except Exception:  # some versions can not time single words; whole phrases are good enough
            return _sentences(asr(str(path), return_timestamps=True).get("chunks") or [])
    finally:
        del asr
        free_gpu()


CLONE_SCRIPT = """import sys, json, torchaudio
from chatterbox.tts import ChatterboxTTS
a = json.load(open(sys.argv[1], encoding="utf-8"))
m = ChatterboxTTS.from_pretrained(device=a["device"])
wav = m.generate(a["text"], audio_prompt_path=a["ref"], exaggeration=a["exaggeration"])
torchaudio.save(a["out"], wav.cpu(), m.sr)
"""


def _clone_python(job_id: str) -> str:
    """Chatterbox pins old torch/transformers/diffusers. Installed here it would break LTX-2.5, so it gets its own environment."""
    env = BASE_DIR / "chatterbox_env"
    py = env / "bin" / "python"
    if not (env / ".ready").exists():
        log_job(job_id, "First use: installing the voice-cloning environment (several minutes)", progress=8)
        shutil.rmtree(env, ignore_errors=True)
        uv = shutil.which("uv")
        if not uv:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
            uv = shutil.which("uv") or "uv"
        for cmd in ([uv, "venv", "-q", "--python", "3.11", str(env)], [uv, "pip", "install", "-q", "--python", str(py), "chatterbox-tts", "setuptools<81"]):
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f"Voice-cloning install failed: {r.stderr[-400:]}")
        (env / ".ready").touch()
    return str(py)


def _finish_job(job_id: str, msg: str, **fields):
    with state_lock:
        job = STATE["jobs"][job_id]
        job.update({"status": "completed", "phase": "done", "progress": 100, "elapsed_s": round(time.time() - job.get("_t0", time.time()), 1), **fields})
        save_state()
    log_job(job_id, msg, phase="done", progress=100)


def _add_audio(fname: str, text: str, voice: str) -> dict:
    p = AUDIO_DIR / fname
    meta = {"id": uuid.uuid4().hex[:10], "media_type": "audio", "filename": fname, "url": f"/audio/{fname}", "text": text[:200], "voice": voice, "size_kb": round(p.stat().st_size / 1024, 1), "created_at": now_iso()}
    with state_lock:
        STATE["audio"].insert(0, meta)
        save_state()
    return meta


def _mymemory(text: str, lang: str) -> str:
    url = "https://api.mymemory.translated.net/get?" + urllib.parse.urlencode({"q": text, "langpair": f"Autodetect|{lang}"})
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=20) as r:
        d = json.load(r)
    out = (d.get("responseData") or {}).get("translatedText") or ""
    if str(d.get("responseStatus")) != "200" or not out or "MYMEMORY WARNING" in out:
        raise RuntimeError(str(d.get("responseDetails"))[:120])
    return html.unescape(out)


def translate(job_id: str, text: str, lang: str, fallback: bool) -> str:
    """The free translator rejects bursts from shared Colab addresses, so retry before giving up."""
    from deep_translator import GoogleTranslator
    for wait in (3, 8, 0):
        try:
            return GoogleTranslator(source="auto", target=lang).translate(text) or text
        except Exception as exc:
            err = exc
            time.sleep(wait)
    try:  # a second free service, limited to 500 characters a request
        parts = [""]
        for piece in re.findall(r".{1,450}(?:\s|$)|\S{1,450}", text, re.S):
            parts[-1:] = [parts[-1] + piece] if len(parts[-1]) + len(piece) <= 450 else [parts[-1], piece]
        out = " ".join(_mymemory(x.strip(), lang) for x in parts if x.strip())
        log_job(job_id, "Google Translate refused this Colab address, so MyMemory translated the text")
        return out
    except Exception as exc:
        log_job(job_id, f"MyMemory could not translate either ({type(exc).__name__})", level="warn")
    if fallback:
        log_job(job_id, "The translator is unavailable, so your script is spoken exactly as written.", level="warn")
        return text
    raise RuntimeError(f"The free translation service refused the request ({type(err).__name__}). Retry in a minute, or enter a script already written in the target language.")


def run_voice_job(job_id: str, job: dict):
    def cancelled() -> bool:
        with state_lock:
            return job["status"] == "cancelled"

    if job["job_type"] == "transcribe":
        log_job(job_id, "Transcribing with Whisper", phase="transcribe", progress=20)
        text = _whisper(Path(job["src"]))
        entry = {"id": uuid.uuid4().hex[:8], "filename": job["filename"], "text": text, "created_at": now_iso()}
        with state_lock:
            STATE["transcripts"].insert(0, entry)
        return _finish_job(job_id, f"Transcript ready ({len(text)} characters)", result=entry)

    if job["job_type"] == "clone":
        py = _clone_python(job_id)
        unload_llm()
        if get_vram_gb() >= 45.0:
            MEDIA_CACHE.clear()
            free_gpu()
        log_job(job_id, "Cloning voice", phase="speak", progress=40)
        fname = f"clone_{job_id}.wav"
        args = UPLOADS_DIR / f"clone_{job_id}.json"
        args.write_text(json.dumps({"text": job["text"], "ref": job["src"], "exaggeration": job["exaggeration"], "out": str(AUDIO_DIR / fname), "device": "cuda" if torch.cuda.is_available() else "cpu"}), encoding="utf-8")
        r = subprocess.run([py, "-c", CLONE_SCRIPT, str(args)], capture_output=True, text=True)
        args.unlink(missing_ok=True)
        if r.returncode:
            raise RuntimeError(f"Voice cloning failed: {r.stderr[-400:]}")
        return _finish_job(job_id, "Cloned speech ready", result=_add_audio(fname, job["text"], "cloned"))

    # dub
    src = VIDEOS_DIR / job["video_filename"]
    log_job(job_id, "Listening to the speech with Whisper", phase="transcribe", progress=15)
    script = job["override_text"]
    try:
        heard = _whisper(src, timed=True)
    except Exception as exc:
        if not script:
            raise
        heard = []  # a given script only needs Whisper for its timing
        log_job(job_id, f"The speech could not be timed ({type(exc).__name__}), so the voice starts at the beginning", level="warn")
    if script:  # one block, over the time the original speech takes
        heard = [[heard[0][0], heard[-1][1], script]] if heard else [[0.0, _duration(src), script]]
    if not heard:
        raise RuntimeError("No speech was found in this video. Enter a dubbing script instead.")
    transcript = " ".join(t for _, _, t in heard)
    lines, spoken = [], []
    for n, (a, b, text) in enumerate(heard, 1):
        if cancelled():
            return
        log_job(job_id, f"Line {n} of {len(heard)}: translating to {job['target_lang']} and speaking", phase="translate", progress=30 + int(50 * n / len(heard)))
        words = translate(job_id, text, job["target_lang"], fallback=bool(script))
        mp3 = AUDIO_DIR / f"dub_{job_id}_{n}.mp3"
        asyncio.run(edge_tts.Communicate(words, voice=job["voice"]).save(str(mp3)))
        lines.append((a, b, mp3))
        spoken.append(words)
    translated = " ".join(spoken)
    log_job(job_id, "Mixing the voice into the video", phase="mux", progress=85)
    out = VIDEOS_DIR / f"dubbed_{job['target_lang']}_{job_id[:6]}_{src.name}"
    try:
        _mix_dub(src, lines, out)
    finally:
        for _, _, mp3 in lines:
            mp3.unlink(missing_ok=True)
            mp3.with_suffix(".trim.wav").unlink(missing_ok=True)
    info = probe_media(out)
    with state_lock:
        parent = next((v for v in STATE["videos"] if v["filename"] == src.name), {})
        meta = {**parent, "id": job_id, "media_type": "video", "is_dubbed": True, "filename": out.name, "url": f"/videos/{out.name}",
                "prompt": f"[Dubbed {job['target_lang'].upper()}] {translated}", "duration_s": info.get("duration_s", 0), "resolution": f"{info.get('width', 0)}×{info.get('height', 0)}",
                "size_mb": round(out.stat().st_size / 1048576, 2), "elapsed_s": 0, "created_at": now_iso()}
        STATE["videos"].insert(0, meta)
    _finish_job(job_id, f"Dubbed video ready: {out.name}", media=meta, video=meta, result={"transcript": transcript, "translated": translated, "video": meta})


# ---------------------------------------------------------------------------
# 8. Web app: access key, compression, errors
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_app):
    recover_after_restart()
    threading.Thread(target=state_writer, daemon=True).start()
    threading.Thread(target=worker_loop, daemon=True).start()
    append_sys_log("BOOT", f"Studio v{STUDIO_VERSION} ready: {len(STATE['videos'])} videos, {len(STATE['images'])} images, {job_queue.qsize()} queued")
    if os.environ.get("STUDIO_WARM", "0") == "1" and not _busy_jobs() and torch.cuda.is_available():
        queue_warmup()
    yield
    flush_state()


app = FastAPI(title="Open-Higgsfield Studio", version=STUDIO_VERSION, lifespan=lifespan)

OPEN_PATHS = {"/", "/healthz", "/agents.md", "/llms.txt", "/favicon.ico", "/api/login"}
MEDIA_PREFIXES = ("/videos/", "/images/", "/audio/", "/segments/", "/thumbs/")


def key_ok(candidate: str | None) -> bool:
    return bool(candidate) and hmac.compare_digest(candidate.encode(), ACCESS_KEY.encode())


def sign_path(path: str) -> str:
    """A signature that opens exactly one file, so a shared video link never reveals the studio key."""
    return hmac.new(ACCESS_KEY.encode(), path.encode(), hashlib.sha256).hexdigest()[:32]


def request_key(scope) -> str | None:
    h = {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope["headers"]}
    auth = h.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    if h.get("x-api-key"):
        return h["x-api-key"].strip()
    m = re.search(r"(?:^|;\s*)studio_key=([^;]+)", h.get("cookie", ""))
    if m:
        return m.group(1)
    return (parse_qs(scope.get("query_string", b"").decode("latin1")).get("key") or [None])[0]


class AccessMiddleware:
    """Plain ASGI, so video streaming is not slowed down by per-chunk wrapping."""

    def __init__(self, app):
        self.app = app
        self.gzip = GZipMiddleware(app, minimum_size=800, compresslevel=5)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope["path"]
        media = path.startswith(MEDIA_PREFIXES)
        # Hot updates run code on this machine, so they need the key even when AUTH is off.
        needs_key = (AUTH_ON or path.startswith("/api/admin/")) and path not in OPEN_PATHS and not path.startswith("/mcp/") and scope["method"] != "OPTIONS"
        if needs_key and not key_ok(request_key(scope)):
            sig = (parse_qs(scope.get("query_string", b"").decode("latin1")).get("sig") or [""])[0]
            if not (media and scope["method"] in ("GET", "HEAD") and hmac.compare_digest(sig.encode(), sign_path(path).encode())):
                res = JSONResponse({"detail": "Access key missing or wrong. Use the link printed by the notebook, or send 'Authorization: Bearer <key>'."}, 401, headers={"WWW-Authenticate": "Bearer"})
                return await res(scope, receive, send)
        # Compress text only. MP4 and images are already compressed, and seeking needs their exact bytes.
        await (self.app if media else self.gzip)(scope, receive, send)


app.add_middleware(AccessMiddleware)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(Exception)
async def on_crash(request: Request, exc: Exception):
    append_sys_log("HTTP", f"{request.method} {request.url.path} crashed: {type(exc).__name__}: {exc}", "error")
    return JSONResponse({"detail": explain_error(exc)}, 500)


def public_base(request: Request | None = None) -> str:
    try:
        url = PUBLIC_URL_FILE.read_text(encoding="utf-8").strip()
        if url:
            return url
    except OSError:
        pass
    return str(request.base_url).rstrip("/") if request else f"http://127.0.0.1:{PORT}"


# ---------------------------------------------------------------------------
# 9. Requests
# ---------------------------------------------------------------------------
def _choice(table: dict, what: str):
    def check(v: str) -> str:
        if v not in table:
            raise ValueError(f"unknown {what} '{v}'. Use one of: {', '.join(table)}")
        return v
    return check


def _opts(table: dict) -> str:
    return "One of: " + ", ".join(table)


class StoryboardBeat(BaseModel):
    prompt: str = Field(..., min_length=2)
    camera_motion: str = Field("none", description=_opts(CAMERA_MOTIONS))
    audio_prompt: str = ""
    transition: str = Field("chain", pattern="^(chain|angle|cut|t2v|i2v)$", description="chain carries on the same shot; angle cuts to a new camera angle of the same story; cut starts an unrelated shot")
    num_frames: int = Field(121, ge=25, le=161)

    _cam = field_validator("camera_motion")(_choice(CAMERA_MOTIONS, "camera_motion"))


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=16000, description="What happens in the shot: subject, action, setting. A script with SCENE 1, SCENE 2 ... headings becomes a film with one segment per scene")
    negative_prompt: str = ""
    audio_prompt: str = Field("", description="Sounds and music, generated in sync with the picture")
    camera_motion: str = Field("none", description=_opts(CAMERA_MOTIONS))
    style: str = Field("none", description=_opts(VISUAL_STYLES))
    lighting: str = Field("none", description=_opts(LIGHTING_PRESETS))
    lens: str = Field("none", description=_opts(LENS_PRESETS))
    color_grade: str = Field("none", description=_opts(COLOR_GRADES))
    framing: str = Field("none", description=_opts(SHOT_FRAMINGS))
    atmosphere: str = Field("none", description=_opts(ATMOSPHERE_FX))
    motion: str = Field("balanced", description=_opts(MOTION_INTENSITY))
    lora_repo: str = ""
    lora_scale: float = Field(0.8, ge=0.0, le=2.0)
    model_repo: str = DEFAULT_VIDEO_MODEL
    mode: str = Field("t2v", pattern="^(t2v|i2v|long)$")
    aspect_ratio: str = Field("16:9", pattern="^(16:9|9:16|1:1)$")
    preset: str = Field("540p", pattern="^(480p|540p|720p|1080p)$", description="480p is fastest; 540p is recommended; 1080p is two-stage and slowest")
    num_frames: int = Field(121, ge=25, le=161, description="Frames per segment; 121 is about 5 seconds at 24 fps")
    num_segments: int = Field(1, ge=1, le=20, description="More than 1 makes a longer film: each segment continues the motion and sound of the one before")
    flow: str = Field("continuous", pattern="^(continuous|edit)$", description="How a long film moves on: continuous is one unbroken shot; edit cuts to a new camera angle every segment, like a film, while the story carries on")
    auto_evolve_camera: bool = True
    storyboard: list[StoryboardBeat] | None = Field(None, max_length=20, description="Per-scene prompts. Overrides num_segments")
    num_steps: int = Field(8, ge=4, le=50)
    allow_custom_steps: bool = False
    guidance_scale: float = Field(1.0, ge=1.0, le=7.0)
    fps: int = Field(24, ge=16, le=30)
    seed: int = Field(42, ge=0, le=2147483647)
    variations: int = Field(1, ge=1, le=4)
    image_base64: str | None = Field(None, description="Start frame as base64 or a data URL")
    image_filename: str | None = Field(None, description="Start frame: filename of an image already in the gallery")

    _c1 = field_validator("camera_motion")(_choice(CAMERA_MOTIONS, "camera_motion"))
    _c2 = field_validator("style")(_choice(VISUAL_STYLES, "style"))
    _c3 = field_validator("lighting")(_choice(LIGHTING_PRESETS, "lighting"))
    _c4 = field_validator("lens")(_choice(LENS_PRESETS, "lens"))
    _c5 = field_validator("color_grade")(_choice(COLOR_GRADES, "color_grade"))
    _c6 = field_validator("framing")(_choice(SHOT_FRAMINGS, "framing"))
    _c7 = field_validator("atmosphere")(_choice(ATMOSPHERE_FX, "atmosphere"))
    _c8 = field_validator("motion")(_choice(MOTION_INTENSITY, "motion"))


class ExtendVideoRequest(BaseModel):
    video_filename: str = Field(..., description="Filename from the gallery (list_media)")
    prompt: str = Field(..., min_length=2, max_length=6000, description="What happens next")
    audio_prompt: str = ""
    camera_motion: str = Field("dolly_in", description=_opts(CAMERA_MOTIONS))
    style: str = Field("none", description=_opts(VISUAL_STYLES))
    num_segments: int = Field(2, ge=1, le=15)
    num_frames: int = Field(121, ge=25, le=161)
    preset: str = Field("540p", pattern="^(480p|540p|720p|1080p)$")
    aspect_ratio: str = Field("auto", pattern="^(auto|16:9|9:16|1:1)$", description="auto matches the source video")
    num_steps: int = Field(8, ge=4, le=50)
    guidance_scale: float = Field(1.0, ge=1.0, le=7.0)
    fps: int = Field(24, ge=16, le=30)
    seed: int = Field(42, ge=0, le=2147483647)

    _c1 = field_validator("camera_motion")(_choice(CAMERA_MOTIONS, "camera_motion"))
    _c2 = field_validator("style")(_choice(VISUAL_STYLES, "style"))


class StoryboardExpandRequest(BaseModel):
    idea: str = Field(..., min_length=3)
    num_scenes: int = Field(4, ge=2, le=20)


class GenerateImageRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=6000)
    model_repo: str = Field(DEFAULT_IMAGE_MODEL, description="black-forest-labs/FLUX.1-schnell or Tongyi-MAI/Z-Image-Turbo")
    style: str = Field("none", description=_opts(VISUAL_STYLES))
    lighting: str = Field("none", description=_opts(LIGHTING_PRESETS))
    width: int = Field(1024, ge=512, le=1920)
    height: int = Field(576, ge=512, le=1920)
    num_steps: int = Field(4, ge=1, le=40)
    guidance_scale: float = Field(0.0, ge=0.0, le=10.0)
    seed: int = Field(42, ge=0, le=2147483647)


class ChatMessage(BaseModel):
    role: str
    content: str | list | None = ""  # coding agents send lists of content parts
    tool_calls: list | None = None
    tool_call_id: str | None = None
    name: str | None = None

    def flat(self) -> dict:
        c = self.content
        if isinstance(c, list):
            c = "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") in ("text", "input_text"))
        d = {"role": "system" if self.role == "developer" else self.role, "content": c or ""}
        if self.tool_calls:
            d["tool_calls"] = []
            for t in self.tool_calls:
                fn = dict(t.get("function") or {})
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"] or "{}")  # chat templates expect an object
                    except ValueError:
                        pass
                d["tool_calls"].append({**t, "function": fn})
        for k in ("tool_call_id", "name"):
            if getattr(self, k):
                d[k] = getattr(self, k)
        return d


class ChatCompletionRequest(BaseModel):
    model: str = DEFAULT_LLM_MODEL
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float | None = Field(0.7, ge=0.0, le=2.0)
    max_tokens: int | None = Field(None, ge=1, le=16384)
    max_completion_tokens: int | None = Field(None, ge=1, le=16384)
    stream: bool = False
    tools: list[dict] | None = None
    tool_choice: str | dict | None = None

    def limit(self) -> int:
        return self.max_completion_tokens or self.max_tokens or 2048


class TTSRequest(BaseModel):
    input: str = Field(..., min_length=1, max_length=20000)
    voice: str = "en-US-AndrewMultilingualNeural"
    rate: str = Field("+0%", pattern=r"^[+-]\d{1,3}%$")
    pitch: str = Field("+0Hz", pattern=r"^[+-]\d{1,3}Hz$")
    model: str = "edge-neural"


class DubRequest(BaseModel):
    video_filename: str
    target_lang: str = Field("hi", description="Language code such as hi, es, en, ja, fr, de")
    voice: str = "hi-IN-MadhurNeural"
    override_text: str = Field("", description="Script to speak. Leave empty to transcribe the video")


class VoiceCloneRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    ref_audio_base64: str = Field(..., min_length=10)
    exaggeration: float = Field(0.5, ge=0.0, le=1.5)


class VoiceProfileRequest(BaseModel):
    name: str = Field(..., min_length=1)
    description: str = ""
    base_voice: str = "en-US-AndrewMultilingualNeural"
    rate: str = "+0%"
    pitch: str = "+0Hz"


class TranscribeRequest(BaseModel):
    audio_base64: str = Field(..., min_length=10)
    filename: str = "clip.wav"


class ModelDownloadRequest(BaseModel):
    repo_id: str = Field(..., pattern=r"^[\w.-]+/[\w.-]+$")
    allow_patterns: list[str] | None = None
    hf_token: str | None = None


class HotUpdateRequest(BaseModel):
    content: str = Field(..., min_length=10)


class EnhanceRequest(BaseModel):
    prompt: str = Field(..., min_length=2)


class LoginRequest(BaseModel):
    key: str


class ModelRequest(BaseModel):
    model: str = DEFAULT_LLM_MODEL


# ---------------------------------------------------------------------------
# 10. Studio API
# ---------------------------------------------------------------------------
def get_telemetry() -> dict:
    cuda = torch.cuda.is_available()
    total = round(get_vram_gb(), 2)
    free_b = torch.cuda.mem_get_info(0)[0] if cuda else 0
    cc = get_compute_cap()
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(BASE_DIR)
    return {
        "gpu_name": torch.cuda.get_device_name(0) if cuda else "No GPU",
        "cuda_available": cuda,
        "compute_capability": f"{cc[0]}.{cc[1]}",
        "precision_mode": "FP8" if supports_hw_fp8() else "BF16",
        "fast_gpu_mode": total >= 45.0,
        "gpu_mode": "all on GPU" if total >= 45.0 else "most of the model on GPU" if total >= 30.0 and not supports_hw_fp8() else "streams blocks from RAM",
        "engine_warm": "t2v" in MEDIA_CACHE,
        "loaded_llm": LLM["model_id"] if LLM["status"] == "ready" else None,
        "llm_status": LLM["status"],
        "llm_model": LLM["model_id"],
        "vram_used_gb": round(total - free_b / 1024**3, 1) if cuda else 0.0,
        "vram_total_gb": total,
        "ram_used_gb": round((vm.total - vm.available) / 1024**3, 1),
        "ram_total_gb": round(vm.total / 1024**3, 1),
        "disk_free_gb": round(disk.free / 1024**3, 1),
        "disk_total_gb": round(disk.total / 1024**3, 1),
        "uptime_s": int(time.time() - BOOT_TS),
        "public_url": public_base(),
    }


LIGHT_DROP = {"logs", "segment_beats", "composed_prompt", "image_path", "prepend_video_path", "media", "video", "src", "completed_segments"}


def light_job(j: dict) -> dict:
    return {k: v for k, v in j.items() if k not in LIGHT_DROP and not k.startswith("_")}


def with_share(m: dict) -> dict:
    return {**m, "share": f"{quote(m['url'])}?sig={sign_path(m['url'])}"}


@app.get("/healthz")
def healthz():
    # Takes the lock on purpose: a deadlocked server must fail this check and be restarted.
    if not state_lock.acquire(timeout=8):
        return JSONResponse({"ok": False}, 503)
    state_lock.release()
    return {"ok": True, "version": STUDIO_VERSION}


@app.get("/favicon.ico")
def favicon():
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="8" fill="#d5ff47"/><path d="M12 9v14l11-7z" fill="#060606"/></svg>'
    return Response(svg, media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=604800"})


@app.post("/api/login")
def api_login(req: LoginRequest, request: Request):
    if not key_ok(req.key.strip()):
        raise HTTPException(401, "Wrong access key.")
    res = JSONResponse({"ok": True})
    https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    res.set_cookie("studio_key", req.key.strip(), max_age=7 * 86400, httponly=True, samesite="lax", secure=https)
    return res


@app.get("/api/status")
def api_status():
    with state_lock:
        counts = {f"total_{k}": len(STATE[k]) for k in ("videos", "images", "audio")}
    return {
        "ok": True, "version": STUDIO_VERSION, "hot_reload": True, "long_video": True, "telemetry": get_telemetry(),
        "queue_size": job_queue.qsize(), "active_jobs": _busy_jobs(), **counts,
        "resolution_matrix": RESOLUTION_MATRIX, "camera_motions": CAMERA_MOTIONS, "visual_styles": VISUAL_STYLES,
        "lighting_presets": LIGHTING_PRESETS, "lens_presets": LENS_PRESETS, "color_grades": COLOR_GRADES,
        "shot_framings": SHOT_FRAMINGS, "atmosphere_fx": ATMOSPHERE_FX, "voices": VOICE_CATALOG, "templates": PROMPT_TEMPLATES,
    }


@app.get("/api/live")
def api_live(rev: str = "", log_after: int = -1):
    """Everything the page needs for one refresh, in one small request. Media is sent only when it changed."""
    cur = media_rev()
    with state_lock:
        jobs = [light_job(j) for j in sorted(STATE["jobs"].values(), key=lambda j: j["created_at"], reverse=True)[:25]]
        media = None if rev == cur else {k: [with_share(m) for m in STATE[k]] for k in ("videos", "images", "audio")}
    out = {"telemetry": get_telemetry(), "jobs": jobs, "rev": cur, "media": media}
    if log_after >= 0:
        out["logs"] = LOGS.query(after=log_after, tail=300)
    return out


@app.post("/api/enhance-prompt")
def api_enhance(req: EnhanceRequest):
    p = req.prompt.strip().rstrip(".")
    return {"enhanced_prompt": f"{p}. Captured with blockbuster cinema realism, rich volumetric depth, physically accurate specular reflections, crisp surface micro-textures, fluid natural motion, and immersive spatial 48kHz acoustics."}


@app.post("/api/storyboard/expand")
def api_storyboard_expand(req: StoryboardExpandRequest):
    """Turn one idea into scenes, using a repeating five-shot structure."""
    base = req.idea.strip().rstrip(".")
    arcs = [
        ("Wide Establishing", "crane_up", "chain", "sweeping wide establishing view introducing the world and atmosphere"),
        ("Approaching Action", "dolly_in", "chain", "camera pushing closer as primary subjects engage with rising tension"),
        ("Dynamic Core Sequence", "orbit_360", "chain", "360-degree kinetic orbit around the peak confrontation and energy"),
        ("Close-Up Impact Detail", "crash_zoom", "cut", "intense dramatic close-up capturing expressions, sparks, and texture"),
        ("Epic Pullback Finale", "dolly_out", "chain", "majestic pullback revealing the aftermath across the vast horizon"),
    ]
    scenes = []
    for i in range(req.num_scenes):
        title, cam, trans, cue = arcs[i % len(arcs)]
        scenes.append({"title": f"Scene {i + 1}: {title}", "prompt": f"{base} — {cue}.", "camera_motion": cam, "audio_prompt": "Continuous cinematic score and realistic environmental foley.", "transition": "t2v" if i == 0 else trans, "num_frames": 121})
    return {"scenes": scenes}


def compose_prompt(prompt, camera, style, lighting, motion, audio_prompt, lens="none", color_grade="none", framing="none", atmosphere="none", extra_note="") -> str:
    parts = [prompt.strip(), extra_note.strip()]
    for table, k in ((SHOT_FRAMINGS, framing), (CAMERA_MOTIONS, camera), (LENS_PRESETS, lens), (VISUAL_STYLES, style), (LIGHTING_PRESETS, lighting), (COLOR_GRADES, color_grade), (ATMOSPHERE_FX, atmosphere)):
        parts.append(table.get(k, {}).get("prompt", ""))
    parts.append(MOTION_INTENSITY.get(motion, ""))
    if audio_prompt.strip():
        parts.append(f"Audio: {audio_prompt.strip()}")
    return " ".join(p for p in parts if p)


def snap_frames(n: int) -> int:
    return ((n - 1) // 8) * 8 + 1


def new_job(job_type: str, first_log: str, **fields) -> dict:
    job_id = uuid.uuid4().hex[:12]
    ts = now_iso()
    job = {"id": job_id, "job_type": job_type, "status": "queued", "phase": "queued", "progress": 0, "status_line": "Waiting for the GPU", "logs": [], "video": None, "media": None, "error": None, "created_at": ts, "updated_at": ts, **fields}
    with state_lock:
        STATE["jobs"][job_id] = job
        done = sorted((j for j in STATE["jobs"].values() if j["status"] not in ACTIVE), key=lambda j: j["created_at"])
        for old in done[:-100]:  # keep the last 100 finished jobs, so the state file stays small
            del STATE["jobs"][old["id"]]
    log_job(job_id, first_log)
    with state_lock:
        job["status_line"] = "Waiting for the GPU"
    flush_state()  # saved before the caller gets the id, so a crash can not lose an accepted job
    job_queue.put(job_id)
    return job


def queue_warmup() -> dict:
    with state_lock:
        for j in STATE["jobs"].values():
            if j["job_type"] == "warmup" and j["status"] in ACTIVE:
                return j
    p = "A calm landscape at dawn."
    return new_job("warmup", "Queued: load the video engine before the first render", prompt="Warm up video engine", composed_prompt=p, preset="540p", aspect_ratio="16:9", num_frames=121, num_steps=8, seed=42, mode="t2v", model_repo=DEFAULT_VIDEO_MODEL)


@app.post("/api/warmup")
def api_warmup():
    return {"job_id": queue_warmup()["id"]}


def decode_b64(data: str, limit_mb: int = 40) -> bytes:
    try:
        raw = base64.b64decode(data.split(",", 1)[-1], validate=False)
    except ValueError:
        raise HTTPException(400, "The upload is not valid base64.")
    if len(raw) > limit_mb * 1024 * 1024:
        raise HTTPException(413, f"The upload is larger than {limit_mb} MB.")
    return raw


def save_start_frame(req: GenerateRequest) -> str | None:
    if req.image_filename:
        p = IMAGES_DIR / Path(req.image_filename).name
        if not p.is_file():
            raise HTTPException(404, f"Image not found: {req.image_filename}")
        return str(p)
    if not req.image_base64:
        return None
    from PIL import ImageOps
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(decode_b64(req.image_base64)))).convert("RGB")
    except (OSError, Image.DecompressionBombError):
        raise HTTPException(400, "The start frame is not a readable image.")
    img.thumbnail((2560, 2560))
    p = UPLOADS_DIR / f"ref_{uuid.uuid4().hex[:10]}.png"
    img.save(p)
    return str(p)


@app.post("/api/generate")
def api_generate(req: GenerateRequest):
    image_path = save_start_frame(req)
    look = dict(lens=req.lens, color_grade=req.color_grade, framing=req.framing, atmosphere=req.atmosphere)
    beats = []
    script = None if req.storyboard else split_script(req.prompt)
    if script:
        req = req.model_copy(update={"mode": "long", "num_segments": len(script)})
        # Every scene starts fresh: one that starts from the scene before stays in the old place. The same seed and the full
        # descriptions keep the characters alike.
        for i, scene in enumerate(script):
            beats.append({"same_seed": True, "prompt": compose_prompt(scene, req.camera_motion, req.style, req.lighting, req.motion, req.audio_prompt, **look),
                          "transition": "i2v" if image_path and i == 0 else "t2v", "num_frames": snap_frames(req.num_frames)})
    elif req.storyboard:
        for i, b in enumerate(req.storyboard):
            trans = ("i2v" if image_path else "t2v") if i == 0 else ("t2v" if b.transition in ("cut", "t2v") else "chain")
            cam = b.camera_motion if b.camera_motion != "none" else req.camera_motion
            text = angle_prompt(req.storyboard[i - 1].prompt, b.prompt) if i and b.transition == "angle" else b.prompt
            beats.append({"prompt": compose_prompt(text, cam, req.style, req.lighting, req.motion, b.audio_prompt or req.audio_prompt, extra_note="The same unbroken shot continues without a cut." if trans == "chain" and b.transition != "angle" else "", **look), "transition": trans, "num_frames": snap_frames(b.num_frames)})
    else:
        n = req.num_segments
        for i in range(n):
            edit = req.flow == "edit" and n > 1
            note = CONTINUE_NOTE if i > 0 and req.auto_evolve_camera and not edit else ""
            trans = ("i2v" if image_path else "t2v") if i == 0 else "chain"
            beats.append({"prompt": compose_prompt(edit_prompt(req.prompt, i) if edit else req.prompt, req.camera_motion, req.style, req.lighting, req.motion, req.audio_prompt, extra_note=note, **look), "transition": trans, "num_frames": snap_frames(req.num_frames)})

    est = round(sum(b["num_frames"] for b in beats) / req.fps, 1)
    label = RESOLUTION_MATRIX[req.aspect_ratio][req.preset]["label"]
    keep = req.model_dump(exclude={"image_base64", "image_filename", "storyboard", "variations", "num_segments", "mode", "seed", "num_frames", "model_repo"})
    jobs = [
        new_job(
            "video", f"Queued: {len(beats)} segment(s), ~{est}s, {req.aspect_ratio} {label}, seed {(req.seed + v * 101) % 2147483648}",
            **{**keep, "prompt": req.prompt.strip(), "model_repo": req.model_repo.strip() or DEFAULT_VIDEO_MODEL}, composed_prompt=beats[0]["prompt"], segment_beats=beats, segments_total=len(beats), segments_done=0,
            est_duration_s=est, mode="long" if len(beats) > 1 else ("i2v" if image_path else "t2v"), image_path=image_path,
            num_frames=snap_frames(req.num_frames), seed=(req.seed + v * 101) % 2147483648,
        )
        for v in range(req.variations)
    ]
    return {"job_id": jobs[0]["id"], "job_ids": [j["id"] for j in jobs], "job": light_job(jobs[0])}


@app.post("/api/extend-video")
def api_extend_video(req: ExtendVideoRequest):
    """Continue a saved video from its last frame and return one joined MP4."""
    src = VIDEOS_DIR / Path(req.video_filename).name
    if not src.is_file():
        raise HTTPException(404, f"Video not found: {req.video_filename}")
    aspect = req.aspect_ratio
    if aspect == "auto":
        info = probe_media(src)
        r = info["width"] / info["height"] if info else 1.78
        aspect = "16:9" if r > 1.2 else "9:16" if r < 0.83 else "1:1"
    last_png = UPLOADS_DIR / f"lastframe_{uuid.uuid4().hex[:10]}.png"
    ff = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-sseof", "-0.5", "-i", str(src), "-update", "1", str(last_png)], capture_output=True, text=True)
    if ff.returncode != 0 or not last_png.exists():
        raise HTTPException(500, f"Could not read the last frame: {ff.stderr[-300:]}")
    frames = snap_frames(req.num_frames)
    beats = [{"prompt": compose_prompt(req.prompt, req.camera_motion, req.style, "none", "balanced", req.audio_prompt, extra_note=CONTINUE_NOTE), "transition": "chain", "num_frames": frames} for i in range(req.num_segments)]
    added = round(frames * req.num_segments / req.fps, 1)
    job = new_job(
        "video", f"Queued: extend {src.name} by {added}s in {req.num_segments} segment(s)",
        prompt=f"[Extended +{added}s] {req.prompt.strip()}", audio_prompt=req.audio_prompt.strip(), camera_motion=req.camera_motion, style=req.style,
        model_repo=DEFAULT_VIDEO_MODEL, composed_prompt=beats[0]["prompt"], segment_beats=beats, segments_total=len(beats), segments_done=0, est_duration_s=added,
        mode="long", image_path=str(last_png), prepend_video_path=str(src), aspect_ratio=aspect, preset=req.preset, num_frames=frames,
        num_steps=req.num_steps, guidance_scale=req.guidance_scale, fps=req.fps, seed=req.seed,
    )
    return {"job_id": job["id"], "job": light_job(job)}


@app.post("/api/generate-image")
def api_generate_image(req: GenerateImageRequest):
    w, h = (req.width // 16) * 16, (req.height // 16) * 16
    job = new_job(
        "image", f"Queued: image {w}×{h}, {req.num_steps} steps", prompt=req.prompt.strip(), composed_prompt=compose_prompt(req.prompt, "none", req.style, req.lighting, "none", ""),
        model_repo=req.model_repo.strip() or DEFAULT_IMAGE_MODEL, width=w, height=h, num_steps=req.num_steps, guidance_scale=req.guidance_scale, seed=req.seed,
    )
    return {"job_id": job["id"], "job": light_job(job)}


@app.get("/api/jobs")
def api_jobs():
    with state_lock:
        return {"jobs": [light_job(j) for j in sorted(STATE["jobs"].values(), key=lambda j: j["created_at"], reverse=True)[:40]]}


def get_job_or_404(job_id: str) -> dict:
    job = STATE["jobs"].get(job_id)
    if not job:
        raise HTTPException(404, f"Job not found: {job_id}")
    return job


@app.get("/api/jobs/{job_id}")
def api_job_detail(job_id: str):
    with state_lock:
        return {k: v for k, v in get_job_or_404(job_id).items() if not k.startswith("_")}


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str):
    with state_lock:
        job = get_job_or_404(job_id)
        if job["status"] not in ACTIVE:
            return {"cancelled": False, "status": job["status"]}
        was = job["status"]
        job.update({"status": "cancelled", "phase": "cancelled"})
    log_job(job_id, "Cancelled." if was == "queued" else "Cancel requested: stopping after the current step.")
    return {"cancelled": True, "status": "cancelled"}


@app.post("/api/jobs/{job_id}/retry")
def api_retry_job(job_id: str):
    with state_lock:
        old = get_job_or_404(job_id)
        if old["status"] in ACTIVE:
            raise HTTPException(409, "This job is still active.")
        skip = {"id", "job_type", "status", "phase", "progress", "logs", "video", "media", "error", "created_at", "updated_at", "started_at", "elapsed_s", "eta_s", "status_line", "result", "completed_segments", "segments_done"}
        fields = {k: v for k, v in old.items() if k not in skip and not k.startswith("_")}
        kind = old["job_type"]
    job = new_job(kind, f"Queued: retry of {job_id[:6]}", **fields)
    return {"job_id": job["id"], "job": light_job(job)}


@app.get("/api/models")
def api_models():
    hub = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub"
    cached = {d.name[len("models--"):].replace("--", "/") for d in hub.glob("models--*")} if hub.exists() else set()
    with state_lock:
        have = cached | set(STATE["downloaded_models"])
    return {"catalog": [{**m, "cached": m["repo_id"] in have} for m in MODEL_CATALOG], "cached_repos": sorted(cached), "downloads": list(DOWNLOAD_TASKS.values())[-20:]}


@app.post("/api/storage/cleanup")
def api_storage_cleanup():
    before = shutil.disk_usage(BASE_DIR).free / 1e9
    after = free_disk(1e9)
    return {"freed_gb": round(max(0.0, after - before), 1), "free_gb": round(after, 1)}


@app.post("/api/models/download")
def api_model_download(req: ModelDownloadRequest):
    for t in DOWNLOAD_TASKS.values():
        if t["repo_id"] == req.repo_id and t["status"] in ("queued", "downloading"):
            return {"task_id": t["id"], "task": t}
    check_model_fits(req.repo_id, req.hf_token, req.allow_patterns)
    task_id = uuid.uuid4().hex[:10]
    task = {"id": task_id, "repo_id": req.repo_id, "status": "queued", "created_at": now_iso()}
    DOWNLOAD_TASKS[task_id] = task
    threading.Thread(target=run_model_download, args=(task_id, req.repo_id, req.allow_patterns, req.hf_token), daemon=True).start()
    return {"task_id": task_id, "task": task}


@app.get("/api/logs")
def api_logs(tail: int = 200, after: int = 0, level: str = "", q: str = "", job: str = ""):
    rows = LOGS.query(after, level, q, job, max(1, min(tail, 3000)))
    return {"entries": rows, "lines": [f"[{e['ts']}] {e['level'].upper()} [{e['cat']}] {e['msg']}" for e in rows], "last": LOGS.n, "total": LOGS.n}


@app.get("/api/logs/download")
def api_logs_download():
    if not LOG_FILE.exists():
        raise HTTPException(404, "No log file yet.")
    return FileResponse(LOG_FILE, media_type="text/plain", filename="studio.log")


@app.get("/api/state/export")
def api_export_state():
    with state_lock:
        return Response(json.dumps(STATE, indent=1, ensure_ascii=False), media_type="application/json", headers={"Content-Disposition": 'attachment; filename="studio_state.json"'})


@app.post("/api/admin/update-ui")
def api_update_ui(req: HotUpdateRequest):
    UI_FILE.write_text(req.content, encoding="utf-8")
    append_sys_log("HOT_UPDATE", f"ui.html replaced ({len(req.content)} characters)")
    return {"updated": True, "target": "ui.html", "bytes": len(req.content)}


@app.post("/api/admin/update-worker")
def api_update_worker(req: HotUpdateRequest):
    try:
        compile(req.content, "worker.py", "exec")
    except SyntaxError as exc:
        raise HTTPException(400, f"Not applied: syntax error on line {exc.lineno}: {exc.msg}")
    if "def run_job" not in req.content:
        raise HTTPException(400, "Not applied: worker.py must define run_job(job_id, ctx).")
    WORKER_FILE.write_text(req.content, encoding="utf-8")
    append_sys_log("HOT_UPDATE", f"worker.py replaced ({len(req.content)} characters)", "warn")
    return {"updated": True, "target": "worker.py", "bytes": len(req.content)}


# --- media ---
@app.get("/api/videos")
def api_videos():
    with state_lock:
        return {**{k: [with_share(m) for m in STATE[k]] for k in ("videos", "images", "audio")}, "public_url": public_base()}


@app.delete("/api/media/{media_id}")
@app.delete("/api/videos/{media_id}")
def api_delete_media(media_id: str):
    dirs = {"videos": VIDEOS_DIR, "images": IMAGES_DIR, "audio": AUDIO_DIR}
    with state_lock:
        for kind, folder in dirs.items():
            for i, m in enumerate(STATE[kind]):
                if m["id"] == media_id:
                    STATE[kind].pop(i)
                    save_state()
                    (folder / Path(m["filename"]).name).unlink(missing_ok=True)
                    (THUMBS_DIR / f"{Path(m['filename']).name}.jpg").unlink(missing_ok=True)
                    append_sys_log("MEDIA", f"Deleted {m['filename']}")
                    return {"deleted": True}
    raise HTTPException(404, "Not found")


def send_media(folder: Path, name: str, mime: str, download: int):
    p = folder / Path(name).name
    if not p.is_file():
        raise HTTPException(404, "File not found")
    # Files never change once written, so browsers may keep them. FileResponse handles seeking (Range) itself.
    return FileResponse(p, media_type=mime, filename=p.name, content_disposition_type="attachment" if download else "inline", headers={"Cache-Control": "private, max-age=31536000, immutable"})


@app.api_route("/videos/{filename}", methods=["GET", "HEAD"])
def serve_video(filename: str, download: int = 0):
    return send_media(VIDEOS_DIR, filename, "video/mp4", download)


@app.api_route("/segments/{filename}", methods=["GET", "HEAD"])
def serve_segment(filename: str, download: int = 0):
    return send_media(SEGMENTS_DIR, filename, "video/mp4", download)


@app.api_route("/images/{filename}", methods=["GET", "HEAD"])
def serve_image(filename: str, download: int = 0):
    return send_media(IMAGES_DIR, filename, "image/png", download)


@app.api_route("/audio/{filename}", methods=["GET", "HEAD"])
def serve_audio(filename: str, download: int = 0):
    return send_media(AUDIO_DIR, filename, "audio/wav" if filename.endswith(".wav") else "audio/mpeg", download)


_thumb_lock = threading.Lock()


@app.get("/thumbs/{filename}")
def serve_thumb(filename: str):
    """Small poster for the gallery: tens of KB instead of loading every full video."""
    name = Path(filename).name.removesuffix(".jpg")
    out = THUMBS_DIR / f"{name}.jpg"
    if not out.exists():
        src = next((d / name for d in (VIDEOS_DIR, IMAGES_DIR) if (d / name).is_file()), None)
        if not src:
            raise HTTPException(404, "File not found")
        with _thumb_lock:
            if not out.exists():
                tmp = THUMBS_DIR / f"tmp_{uuid.uuid4().hex[:8]}.jpg"
                seek = ["-ss", "0.5"] if src.parent == VIDEOS_DIR else []
                r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *seek, "-i", str(src), "-frames:v", "1", "-vf", "scale='min(560,iw)':-2", "-q:v", "5", str(tmp)], capture_output=True)
                if r.returncode or not tmp.exists():
                    raise HTTPException(500, "Could not make a thumbnail")
                tmp.replace(out)
    return send_media(THUMBS_DIR, out.name, "image/jpeg", 0)


# --- voice ---
@app.post("/v1/audio/speech")
async def openai_tts(req: TTSRequest):
    fname = f"tts_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.mp3"
    out = AUDIO_DIR / fname
    try:
        await asyncio.wait_for(edge_tts.Communicate(req.input, voice=req.voice, rate=req.rate, pitch=req.pitch).save(str(out)), 85)
    except Exception as exc:
        out.unlink(missing_ok=True)
        raise HTTPException(502, f"Speech service failed: {type(exc).__name__}: {str(exc)[:200]}")
    meta = _add_audio(fname, req.input, req.voice)
    return FileResponse(out, media_type="audio/mpeg", filename=fname, headers={"X-Audio-Url": meta["url"]})


@app.post("/api/voice/clone")
def api_voice_clone(req: VoiceCloneRequest):
    ref = UPLOADS_DIR / f"voice_ref_{uuid.uuid4().hex[:8]}.wav"
    raw = ref.with_suffix(".in")
    raw.write_bytes(decode_b64(req.ref_audio_base64))
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-t", "20", "-ac", "1", str(ref)], capture_output=True)
    raw.unlink(missing_ok=True)
    if r.returncode:
        raise HTTPException(400, "The voice sample is not readable audio.")
    job = new_job("clone", "Queued: voice cloning", prompt=f"Clone voice: {req.text[:80]}", text=req.text, src=str(ref), exaggeration=req.exaggeration)
    return {"job_id": job["id"], "job": light_job(job)}


@app.post("/api/voice/dub")
def api_dub_video(req: DubRequest):
    name = Path(req.video_filename).name
    if not (VIDEOS_DIR / name).is_file():
        raise HTTPException(404, "Source video not found")
    job = new_job("dub", f"Queued: dub {name} into {req.target_lang}", prompt=f"Dub into {req.target_lang}", video_filename=name, target_lang=req.target_lang, voice=req.voice, override_text=req.override_text.strip())
    return {"job_id": job["id"], "job": light_job(job)}


@app.post("/api/voice/transcribe")
def api_transcribe(req: TranscribeRequest):
    p = UPLOADS_DIR / f"stt_{uuid.uuid4().hex[:8]}{Path(req.filename).suffix[:6]}"
    p.write_bytes(decode_b64(req.audio_base64, 80))
    job = new_job("transcribe", "Queued: transcription", prompt=f"Transcribe {Path(req.filename).name}", src=str(p), filename=Path(req.filename).name)
    return {"job_id": job["id"], "job": light_job(job)}


@app.get("/api/voice/profiles")
def api_list_voice_profiles():
    with state_lock:
        return {"profiles": STATE["voice_profiles"], "transcripts": STATE["transcripts"]}


@app.post("/api/voice/profiles")
def api_save_voice_profile(req: VoiceProfileRequest):
    prof = {"id": uuid.uuid4().hex[:8], **req.model_dump(), "created_at": now_iso()}
    with state_lock:
        STATE["voice_profiles"].insert(0, prof)
        save_state()
    return {"saved": True, "profile": prof}


# --- OpenAI-compatible LLM ---
@app.get("/v1/models")
def openai_list_models():
    ids = dict.fromkeys(([LLM["model_id"]] if LLM["model_id"] else []) + [m["repo_id"] for m in MODEL_CATALOG if m["category"] == "llm"])
    return {"object": "list", "data": [{"id": i, "object": "model", "created": int(BOOT_TS), "owned_by": "open-higgsfield-colab"} for i in ids]}


@app.post("/api/llm/load")
def api_llm_load(req: ModelRequest):
    try:
        ensure_llm_loaded(req.model, wait=0)
    except HTTPException as exc:
        if exc.status_code != 503:
            raise
    return {"status": LLM["status"], "model": LLM["model_id"], "error": LLM["error"]}


@app.post("/api/llm/unload")
def api_llm_unload():
    if not gpu_lock.acquire(timeout=5):
        raise HTTPException(409, "The GPU is busy. Try again when it is idle.")
    try:
        unload_llm()
    finally:
        gpu_lock.release()
    return {"unloaded": True}


@app.post("/v1/chat/completions")
def openai_chat_completions(req: ChatCompletionRequest):
    ensure_llm_loaded(req.model)
    msgs = [m.flat() for m in req.messages]
    tools = req.tools if req.tools and req.tool_choice != "none" else None
    cid, created = f"chatcmpl-{uuid.uuid4().hex[:12]}", int(time.time())
    usage: dict = {}
    temp = 0.7 if req.temperature is None else req.temperature
    source = llm_text_stream(req.model, msgs, req.limit(), temp, tools, usage)
    try:
        first = next(source, "")  # surfaces "GPU busy" as a real HTTP status, before the reply has started
    except RuntimeError as exc:
        raise HTTPException(500, str(exc))
    base = {"id": cid, "created": created, "model": req.model}

    def pump(q: "queue.Queue"):
        try:
            for t in source:
                q.put(t)
            q.put(None)
        except Exception as exc:
            q.put(exc)

    def pieces():
        """Text pieces, with '' as a heartbeat every 15s so no proxy sees a silent connection."""
        q: "queue.Queue" = queue.Queue()
        threading.Thread(target=pump, args=(q,), daemon=True).start()
        yield first
        while True:
            try:
                t = q.get(timeout=15)
            except queue.Empty:
                yield ""
                continue
            if t is None:
                return
            if isinstance(t, Exception):
                raise t
            yield t

    def finish() -> str:
        return "length" if usage.get("completion_tokens", 0) >= req.limit() else "stop"

    if req.stream:
        def sse():
            def chunk(delta, fin=None, **extra):
                return "data: " + json.dumps({**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": fin}], **extra}, ensure_ascii=False) + "\n\n"
            yield chunk({"role": "assistant", "content": ""})
            buf = ""
            try:
                for t in pieces():
                    if not t:
                        yield ": keep-alive\n\n"
                    elif tools:
                        buf += t  # tool calls are parsed as a whole at the end
                    else:
                        yield chunk({"content": t})
                fin = finish()
                if tools:
                    text, calls = parse_tool_calls(buf)
                    if text:
                        yield chunk({"content": text})
                    if calls:
                        yield chunk({"tool_calls": [{"index": i, **c} for i, c in enumerate(calls)]})
                        fin = "tool_calls"
                yield chunk({}, fin, usage=usage or None)
            except Exception as exc:
                yield "data: " + json.dumps({"error": {"message": explain_error(exc), "type": "server_error"}}) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    def whole():
        # Leading spaces are valid JSON and keep the connection alive during long answers.
        parts = []
        try:
            for t in pieces():
                parts.append(t)
                if not t:
                    yield " "
            text, calls = parse_tool_calls("".join(parts)) if tools else ("".join(parts), [])
            msg = {"role": "assistant", "content": text or (None if calls else "")}
            if calls:
                msg["tool_calls"] = calls
            yield json.dumps({**base, "object": "chat.completion", "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if calls else finish()}], "usage": usage}, ensure_ascii=False)
        except Exception as exc:
            yield json.dumps({"error": {"message": explain_error(exc), "type": "server_error"}})
    return StreamingResponse(whole(), media_type="application/json")


# The free public link holds back streamed replies until they end, so the page polls its chat instead.
CHATS: dict[str, dict] = {}


def _run_chat(cid: str, req: ChatCompletionRequest):
    c = CHATS[cid]
    try:
        while True:
            try:
                ensure_llm_loaded(req.model, wait=600)
                c["status"] = "generating"
                for t in llm_text_stream(req.model, [m.flat() for m in req.messages], req.limit(), 0.7 if req.temperature is None else req.temperature, stop=c["stop"]):
                    c["text"] += t
                break
            except HTTPException as exc:
                if exc.status_code != 503 or time.time() - c["t0"] > 1800 or c["stop"].is_set():
                    raise
                c["status"] = "loading"
                time.sleep(2)
        c["status"] = "done"
    except HTTPException as exc:
        c.update({"status": "error", "error": exc.detail})
    except Exception as exc:
        c.update({"status": "error", "error": explain_error(exc)})


@app.post("/api/chat")
def api_chat(req: ChatCompletionRequest):
    for k in list(CHATS)[:-20]:
        CHATS.pop(k, None)
    cid = uuid.uuid4().hex[:12]
    CHATS[cid] = {"status": "loading", "text": "", "error": None, "stop": threading.Event(), "t0": time.time()}
    threading.Thread(target=_run_chat, args=(cid, req), daemon=True).start()
    return {"chat_id": cid}


@app.get("/api/chat/{cid}")
def api_chat_poll(cid: str, since: int = 0):
    c = CHATS.get(cid)
    if not c:
        raise HTTPException(404, "Chat not found")
    text = c["text"]
    return {"status": c["status"], "text": text[since:], "next": len(text), "error": c["error"]}


@app.post("/api/chat/{cid}/stop")
def api_chat_stop(cid: str):
    if cid in CHATS:
        CHATS[cid]["stop"].set()
    return {"stopped": True}


# ---------------------------------------------------------------------------
# 11. MCP server (Streamable HTTP, stateless) at /mcp and /mcp/<key>
#     Replies are plain JSON, never SSE, because the free public link holds SSE back.
#     Serves the 2026-07-28 revision and the older ones that start with "initialize".
# ---------------------------------------------------------------------------
MCP_MODERN = "2026-07-28"
MCP_LEGACY = ["2025-11-25", "2025-06-18", "2025-03-26"]
MCP_INFO = {"name": "open-higgsfield-studio", "title": "Open-Higgsfield Studio", "version": STUDIO_VERSION}
MCP_HELP = (
    "Controls a GPU video studio on Google Colab. Jobs are asynchronous: start one with generate_video, extend_video, generate_image or dub_video, "
    "then call get_job with wait_seconds=50 repeatedly until status is completed, failed or cancelled. Finished jobs include download_url. "
    "The GPU runs one job at a time. The first render after start-up also loads the model, which takes several minutes. Use studio_status for GPU and queue state."
)
MCP_TOOLS: dict[str, dict] = {}


def mcp_tool(description: str, schema: dict | type[BaseModel] | None = None, read_only: bool = False, title: str = ""):
    def wrap(fn):
        if isinstance(schema, type):
            s = schema.model_json_schema()
        else:
            props = schema or {}
            s = {"type": "object", "properties": {k: {a: b for a, b in v.items() if a != "required"} for k, v in props.items()}, "additionalProperties": False}
            req = [k for k, v in props.items() if v.get("required")]
            if req:
                s["required"] = req
        MCP_TOOLS[fn.__name__] = {
            "fn": fn,
            "spec": {"name": fn.__name__, "title": title or fn.__name__.replace("_", " ").capitalize(), "description": description, "inputSchema": s, "annotations": {"readOnlyHint": read_only, "destructiveHint": fn.__name__ == "delete_media"}},
        }
        return fn
    return wrap


def _abs(base: str, m: dict) -> dict:
    keep = ("id", "media_type", "filename", "prompt", "text", "resolution", "duration_s", "size_mb", "size_kb", "seed", "created_at", "is_dubbed")
    return {**{k: m[k] for k in keep if k in m}, "download_url": f"{base}{quote(m['url'])}?sig={sign_path(m['url'])}"}


def _job_view(job_id: str, base: str) -> dict:
    with state_lock:
        j = get_job_or_404(job_id)
        out = light_job(j)
        if j.get("media"):
            out["result"] = _abs(base, j["media"])
        elif (j.get("result") or {}).get("url"):
            out["result"] = _abs(base, j["result"])
        if j["status"] == "queued":
            out["jobs_ahead"] = sum(x["status"] == "running" or (x["status"] == "queued" and x["created_at"] < j["created_at"]) for x in STATE["jobs"].values() if x["id"] != job_id)
        out["log_tail"] = [line for line in j["logs"] if "Traceback" not in line][-6:]
    return out


_JOB_ID = {"job_id": {"type": "string", "required": True, "description": "Job id returned when the job was started"}}


@mcp_tool("GPU, memory, disk, queue and engine state, plus the allowed presets.", read_only=True)
def studio_status(a, base):
    with state_lock:
        active = [light_job(j) for j in STATE["jobs"].values() if j["status"] in ACTIVE]
    return {"version": STUDIO_VERSION, "telemetry": get_telemetry(), "active_jobs": active, "resolutions": {r: {k: v["label"] for k, v in t.items()} for r, t in RESOLUTION_MATRIX.items()}}


@mcp_tool("Start a video-with-sound render. One segment is about 5s; use num_segments or storyboard for longer films. Returns a job_id immediately.", GenerateRequest)
def generate_video(a, base):
    r = api_generate(GenerateRequest(**a))
    return {"job_ids": r["job_ids"], "job_id": r["job_id"], "estimated_length_s": r["job"].get("est_duration_s"), "next": "Call get_job with wait_seconds=50 until it finishes."}


@mcp_tool("Continue an existing gallery video from its last frame. The result is one joined video. Returns a job_id.", ExtendVideoRequest)
def extend_video(a, base):
    return {"job_id": api_extend_video(ExtendVideoRequest(**a))["job_id"]}


@mcp_tool("Start a text-to-image job. The image can then be a start frame through generate_video image_filename. Returns a job_id.", GenerateImageRequest)
def generate_image(a, base):
    return {"job_id": api_generate_image(GenerateImageRequest(**a))["job_id"]}


@mcp_tool("Turn one idea into scene prompts for generate_video's storyboard. Instant, no GPU. Edit the scenes before rendering.", StoryboardExpandRequest, read_only=True)
def write_storyboard(a, base):
    return api_storyboard_expand(StoryboardExpandRequest(**a))


@mcp_tool("Job state, progress, ETA, recent log lines and, when finished, the download_url. wait_seconds holds the call until the job ends or the time is up.",
          {**_JOB_ID, "wait_seconds": {"type": "integer", "minimum": 0, "maximum": 55, "default": 0}}, read_only=True)
async def get_job(a, base):
    end = time.time() + max(0, min(55, int(a.get("wait_seconds") or 0)))
    while True:
        v = _job_view(str(a["job_id"]), base)
        if v["status"] not in ACTIVE or time.time() >= end:
            return v
        await asyncio.sleep(1)


@mcp_tool("Recent jobs, newest first.", {"limit": {"type": "integer", "minimum": 1, "maximum": 40, "default": 10}}, read_only=True)
def list_jobs(a, base):
    return {"jobs": api_jobs()["jobs"][: int(a.get("limit") or 10)]}


@mcp_tool("Cancel a queued or running job. A running render stops after its current step.", _JOB_ID)
def cancel_job(a, base):
    return api_cancel_job(str(a["job_id"]))


@mcp_tool("Run a failed, cancelled or finished job again with the same settings. Returns a new job_id.", _JOB_ID)
def retry_job(a, base):
    return {"job_id": api_retry_job(str(a["job_id"]))["job_id"]}


@mcp_tool("Saved videos, images and audio with download links.", {"kind": {"type": "string", "enum": ["videos", "images", "audio", "all"], "default": "all"}, "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20}}, read_only=True)
def list_media(a, base):
    kinds = ("videos", "images", "audio") if a.get("kind", "all") == "all" else (a["kind"],)
    with state_lock:
        return {k: [_abs(base, m) for m in STATE[k][: int(a.get("limit") or 20)]] for k in kinds}


@mcp_tool("Permanently delete one saved video, image or audio file by id.", {"media_id": {"type": "string", "required": True}})
def delete_media(a, base):
    return api_delete_media(str(a["media_id"]))


@mcp_tool("Speak text with a neural voice. Finishes within seconds and returns a download_url.", TTSRequest)
async def text_to_speech(a, base):
    await openai_tts(TTSRequest(**a))
    with state_lock:
        return _abs(base, STATE["audio"][0])


@mcp_tool("Replace a video's speech with a translated voice. Returns a job_id.", DubRequest)
def dub_video(a, base):
    return {"job_id": api_dub_video(DubRequest(**a))["job_id"]}


@mcp_tool("Studio log lines. Use level=error to see only failures.", {"level": {"type": "string", "enum": ["debug", "info", "warn", "error"], "default": "info"}, "job_id": {"type": "string"}, "search": {"type": "string"}, "tail": {"type": "integer", "minimum": 1, "maximum": 300, "default": 60}}, read_only=True)
def get_logs(a, base):
    return {"lines": api_logs(tail=int(a.get("tail") or 60), level=a.get("level", "info"), q=a.get("search", ""), job=a.get("job_id", ""))["lines"]}


@mcp_tool("Models the studio knows, with cache state, and running downloads.", read_only=True)
def list_models(a, base):
    return api_models()


@mcp_tool("Free disk space by removing model downloads that never finished. Finished models and saved media stay.")
def free_disk_space(a, base):
    return api_storage_cleanup()


@mcp_tool("Download a Hugging Face model or LoRA to the Colab disk in the background.", {"repo_id": {"type": "string", "required": True}, "allow_patterns": {"type": "array", "items": {"type": "string"}}})
def download_model(a, base):
    return api_model_download(ModelDownloadRequest(**a))


def _rpc_error(rid, code: int, msg: str, data=None) -> dict:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": msg, **({"data": data} if data else {})}}


async def _call_tool(params: dict, base: str) -> dict:
    tool = MCP_TOOLS[params["name"]]
    args = params.get("arguments") or {}
    try:
        spec = tool["spec"]["inputSchema"]
        missing = [k for k in spec.get("required", []) if k not in args]
        unknown = [k for k in args if k not in spec.get("properties", {})]
        if missing or unknown:
            raise ValueError("; ".join(filter(None, [f"missing: {', '.join(missing)}" if missing else "", f"unknown: {', '.join(unknown)}. Allowed: {', '.join(spec.get('properties', {}))}" if unknown else ""])))
        fn = tool["fn"]
        out = await fn(args, base) if inspect.iscoroutinefunction(fn) else await run_in_threadpool(fn, args, base)
        return {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=1)}], "structuredContent": out, "isError": False}
    except ValidationError as exc:
        text = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
    except HTTPException as exc:
        text = str(exc.detail)
    except Exception as exc:
        append_sys_log("MCP", f"{params['name']} failed: {type(exc).__name__}: {exc}", "warn")
        text = explain_error(exc)
    return {"content": [{"type": "text", "text": f"Error: {text}"}], "isError": True}


async def mcp_handle(msg, headers, base: str) -> tuple[int, dict | None]:
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        return 400, _rpc_error(None, -32600, "Invalid request")
    if "id" not in msg:
        return 202, None
    rid, method, params = msg["id"], msg["method"], msg.get("params") or {}
    meta = params.get("_meta") or {}
    modern = "io.modelcontextprotocol/protocolVersion" in meta
    if modern:
        want = meta["io.modelcontextprotocol/protocolVersion"]
        name = headers.get("mcp-name", "")
        if name.startswith("=?base64?") and name.endswith("?="):
            try:
                name = base64.b64decode(name[9:-2]).decode()
            except ValueError:
                name = ""
        if headers.get("mcp-protocol-version") != want or headers.get("mcp-method") != method or (method == "tools/call" and name != params.get("name")):
            return 400, _rpc_error(rid, -32020, "MCP-Protocol-Version, Mcp-Method and Mcp-Name headers must match the request body")
        if want != MCP_MODERN:
            return 400, _rpc_error(rid, -32022, "Unsupported protocol version", {"supported": [MCP_MODERN, *MCP_LEGACY], "requested": want})

    if method == "initialize" and not modern:
        asked = params.get("protocolVersion")
        result = {"protocolVersion": asked if asked in MCP_LEGACY else MCP_LEGACY[0], "capabilities": {"tools": {}}, "serverInfo": MCP_INFO, "instructions": MCP_HELP}
    elif method == "server/discover":
        result = {"supportedVersions": [MCP_MODERN, *MCP_LEGACY], "capabilities": {"tools": {}}, "instructions": MCP_HELP, "ttlMs": 3600000, "cacheScope": "private"}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": [t["spec"] for t in MCP_TOOLS.values()], **({"ttlMs": 300000, "cacheScope": "private"} if modern else {})}
    elif method == "tools/call":
        if params.get("name") not in MCP_TOOLS:
            return 200, _rpc_error(rid, -32602, f"Unknown tool: {params.get('name')}")
        if not isinstance(params.get("arguments") or {}, dict):
            return 200, _rpc_error(rid, -32602, "arguments must be an object")
        result = await _call_tool(params, base)
    else:
        return (404 if modern else 200), _rpc_error(rid, -32601, f"Method not found: {method}")
    if modern:
        result = {"resultType": "complete", **result, "_meta": {"io.modelcontextprotocol/serverInfo": {"name": MCP_INFO["name"], "version": STUDIO_VERSION}}}
    return 200, {"jsonrpc": "2.0", "id": rid, "result": result}


@app.api_route("/mcp", methods=["GET", "POST", "DELETE"], include_in_schema=False)
@app.api_route("/mcp/{key}", methods=["GET", "POST", "DELETE"], include_in_schema=False)
async def mcp_endpoint(request: Request, key: str = ""):
    # /mcp/<key> exists for clients that cannot send headers. The key also covers what an Origin check would.
    if key and not key_ok(key):
        return JSONResponse(_rpc_error(None, -32001, "Wrong access key"), 401)
    if request.method != "POST":
        return Response(status_code=405, headers={"Allow": "POST"})
    try:
        body = await request.json()
    except ValueError:
        return JSONResponse(_rpc_error(None, -32700, "Parse error"), 400)
    base = await run_in_threadpool(public_base, request)
    if isinstance(body, list):  # batches exist only in the 2025-03-26 revision
        if not body or len(body) > 20:
            return JSONResponse(_rpc_error(None, -32600, "Invalid batch"), 400)
        out = [r for _, r in [await mcp_handle(m, request.headers, base) for m in body] if r]
        return JSONResponse(out) if out else Response(status_code=202)
    status, out = await mcp_handle(body, request.headers, base)
    return JSONResponse(out, status) if out is not None else Response(status_code=status)


# ---------------------------------------------------------------------------
# 12. Agent guide and page
# ---------------------------------------------------------------------------
@app.get("/agents.md")
@app.get("/llms.txt")
def agents_guide(request: Request):
    b = public_base(request)
    tools = "\n".join(f"- `{n}`: {t['spec']['description']}" for n, t in MCP_TOOLS.items())
    return PlainTextResponse(f"""# Open-Higgsfield Studio: guide for agents

GPU studio for video with sound (LTX-2.5), images, voice and an OpenAI-compatible LLM.

Every request needs the access key, which the person running the notebook can give you:
`Authorization: Bearer <KEY>`

## MCP
- Endpoint: `{b}/mcp` (Streamable HTTP, send the header above)
- For clients that cannot send headers: `{b}/mcp/<KEY>`

{tools}

## Plain HTTP
```
curl -X POST {b}/api/generate -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \\
  -d '{{"prompt": "A red fox walks through fresh snow", "preset": "540p", "num_segments": 1}}'
curl {b}/api/jobs/JOB_ID -H "Authorization: Bearer $KEY"
```
Poll the job every few seconds until `status` is `completed`, `failed` or `cancelled`. The file is at `media.url`.
Other routes: `/api/extend-video`, `/api/generate-image`, `/api/voice/dub`, `/api/jobs/ID/cancel`, `/api/jobs/ID/retry`, `/api/videos`, `/api/logs?level=error`.
Full schema: `{b}/openapi.json`

## LLM
OpenAI-compatible base URL: `{b}/v1`, API key: the access key. 503 with Retry-After means the model is still loading.
409 means a render is using the GPU. On a trycloudflare.com link, streamed replies arrive all at once at the end.
""", media_type="text/markdown")


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(UI_FILE.read_text(encoding="utf-8"), headers={"Cache-Control": "no-cache"})


def install_hot_files() -> None:
    """Write ui.html and worker.py for a new version, but keep hot updates when only restarting."""
    stamp = BASE_DIR / "build.stamp"
    build = hashlib.sha256((DEFAULT_UI_HTML + DEFAULT_WORKER_CODE).encode()).hexdigest()
    if not (UI_FILE.exists() and WORKER_FILE.exists() and stamp.exists() and stamp.read_text() == build):
        UI_FILE.write_text(DEFAULT_UI_HTML, encoding="utf-8")
        WORKER_FILE.write_text(DEFAULT_WORKER_CODE, encoding="utf-8")
        stamp.write_text(build)


def serve(host: str = "0.0.0.0") -> None:
    install_hot_files()
    uvicorn.run(app, host=host, port=PORT, log_level="warning", timeout_keep_alive=75)


if __name__ == "__main__":
    serve()
