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

DEFAULT_WORKER_CODE = @@WORKER@@

DEFAULT_UI_HTML = @@UI@@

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
