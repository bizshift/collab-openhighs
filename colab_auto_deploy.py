"""Connects to Google Colab from this PC, then installs and starts the studio on the Colab GPU.

    Windows: install.bat once, then start.bat        Mac and Linux: ./install.sh once, then ./start.sh

It prints a Colab link, and with --open it opens it for you. Use the browser where you are signed in to Colab, and choose an L4 or A100 GPU.
The studio link, access key included, is saved to studio_url.txt. Status: http://127.0.0.1:64030/status

The connection token is made on the first run and kept in .colab_mcp_token, or set COLAB_MCP_TOKEN yourself.
Keep .colab_mcp_token, studio_url.txt and colab_deploy_status.json private.
"""

import asyncio
import base64
import json
import os
import re
import secrets
import sys
import time
import traceback
import webbrowser
import zlib
from datetime import datetime, timezone
from pathlib import Path

import httpx
import uvicorn
from fastmcp import Client
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import JSONResponse
from starlette.routing import Route

from colab_mcp.session import ColabTransport
from colab_mcp.websocket_server import ColabWebSocketServer

ROOT = Path(__file__).resolve().parent
LAUNCHER_FILE = ROOT / "colab_studio_launcher.py"
URL_FILE = ROOT / "studio_url.txt"
STATUS_FILE = ROOT / "colab_deploy_status.json"
TOKEN_FILE = ROOT / ".colab_mcp_token"



def connection_token() -> str:
    """The same token every run, so an open Colab tab can reconnect. It never belongs in the code."""
    token = os.environ.get("COLAB_MCP_TOKEN", "").strip()
    if not token and TOKEN_FILE.exists():
        token = TOKEN_FILE.read_text(encoding="utf-8").strip()
    if not token:
        token = secrets.token_urlsafe(16)
        TOKEN_FILE.write_text(token, encoding="utf-8")
    return token


STATE = {
    "ws_listening": False,
    "ws_port": 64029,
    "connect_link": None,
    "colab_connected": False,
    "deploy_phase": "waiting_for_colab_connect",
    "public_url": None,
    "gpu_info": None,
    "tools": [],
    "logs": [],
    "error": None,
}

WSS: ColabWebSocketServer | None = None
MCP_CLIENT: Client | None = None


def log(msg: str, phase: str | None = None):
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    STATE["logs"].append(line)
    STATE["logs"] = STATE["logs"][-120:]
    if phase:
        STATE["deploy_phase"] = phase
    STATUS_FILE.write_text(json.dumps(STATE, indent=2), encoding="utf-8")


def _extract_text(res) -> str:
    if res is None:
        return ""
    parts = []
    content = getattr(res, "content", None) or (res if isinstance(res, list) else [])
    for item in content:
        t = getattr(item, "text", None)
        if t is not None:
            parts.append(str(t))
        elif isinstance(item, dict) and "text" in item:
            parts.append(str(item["text"]))
    if not parts and hasattr(res, "data"):
        parts.append(json.dumps(res.data))
    return "\n".join(parts) if parts else str(res)


async def run_colab_snippet(client: Client, code: str, label: str) -> str:
    log(f"Adding Colab cell for: {label}...")
    add_res = await client.call_tool("add_code_cell", {"cellIndex": 0, "language": "python", "code": code})
    add_txt = _extract_text(add_res).strip()
    cell_id = None
    try:
        parsed = json.loads(add_txt)
        if isinstance(parsed, dict):
            cell_id = parsed.get("newCellId") or parsed.get("cellId") or parsed.get("id") or parsed.get("result")
        elif isinstance(parsed, str):
            cell_id = parsed
    except Exception:
        pass
    if not cell_id:
        m = re.search(r"[A-Za-z0-9_-]{8,24}", add_txt)
        cell_id = m.group(0) if m else add_txt
    log(f"Executing Colab cell `{cell_id}` ({label})...")
    run_res = await client.call_tool("run_code_cell", {"cellId": cell_id})
    out_txt = _extract_text(run_res)
    log(f"Finished `{cell_id}` ({label}): " + re.sub(r"#key=[\w-]+", "#key=***", out_txt[-300:]))
    return out_txt


async def auto_deploy(client: Client):
    try:
        tools = await client.list_tools()
        STATE["tools"] = [t.name for t in tools]
        log(f"Colab MCP connected! Unlocked tools: {STATE['tools']}", phase="checking_gpu_and_deps")

        # Step 1: Verify GPU + install missing deps (verified in clean subprocess to avoid torchao double-register!)
        prep_code = """import subprocess, sys, shutil, torch
print("CUDA:", torch.cuda.is_available(), "GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
if torch.cuda.is_available():
    print("VRAM_GB:", round(torch.cuda.get_device_properties(0).total_memory/(1024**3), 2), "CC:", torch.cuda.get_device_capability(0))
print("DISK_FREE_GB:", round(shutil.disk_usage('/').free/(1024**3), 1))
chk_cmd = [sys.executable, "-c", "import diffusers, torchao, edge_tts, deep_translator, fastapi, uvicorn, bitsandbytes; from diffusers import LTX2Pipeline, LTX2ImageToVideoPipeline, LTX2LatentUpsamplePipeline; from torchao.prototype.safetensors.safetensors_support import unflatten_tensor_state_dict; v=tuple(int(x) for x in torchao.__version__.split('.')[:2]); assert v>=(0,15), torchao.__version__; print('CLEAN_DEPS_OK', diffusers.__version__, torchao.__version__)"]
chk = subprocess.run(chk_cmd, capture_output=True, text=True)
if chk.returncode != 0:
    print("Installing/upgrading dependencies...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q", "-U",
        "diffusers>=0.43.0",
        "torchao>=0.15.0", "transformers", "accelerate", "bitsandbytes",
        "sentencepiece", "protobuf", "av", "scipy", "fastapi", "uvicorn",
        "psutil", "pillow", "edge-tts", "deep-translator"
    ])
    chk = subprocess.run(chk_cmd, capture_output=True, text=True)
print(chk.stdout.strip())
if chk.returncode != 0:
    print("DEP_ERR:", chk.stderr[-600:])
"""
        prep_out = await run_colab_snippet(client, prep_code, "GPU & dependency check")
        STATE["gpu_info"] = prep_out.strip()

        # Step 2: Upload & launch v6 colab_studio_launcher.py in a clean GPU daemon
        log("Uploading & launching Open-Higgsfield v6 Studio on Colab GPU...", phase="launching_studio")
        src_bytes = LAUNCHER_FILE.read_bytes()
        b64_z = base64.b64encode(zlib.compress(src_bytes, level=9)).decode("ascii")

        deploy_code = f"""import base64, subprocess, sys, time, zlib
from pathlib import Path

Path("/content/ltx_studio").mkdir(parents=True, exist_ok=True)
pub_file = Path("/content/ltx_studio/public_url.txt")
if pub_file.exists():
    pub_file.unlink()

src = zlib.decompress(base64.b64decode("{b64_z}")).decode("utf-8")
Path("/content/colab_studio_launcher.py").write_text(src, encoding="utf-8")

subprocess.run(["pkill", "-f", "run_studio_daemon.py"])
log_f = open("/content/ltx_studio/daemon.log", "w", encoding="utf-8")
proc = subprocess.Popen([sys.executable, "-u", "/content/colab_studio_launcher.py"], stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
url = None
for _ in range(360):
    time.sleep(0.5)
    if pub_file.exists():
        url = pub_file.read_text(encoding="utf-8").strip()
        if url:
            break
    if proc.poll() is not None:
        break
if url:
    print("LIVE_STUDIO_URL=" + url + "/#key=" + Path("/content/ltx_studio/access_key.txt").read_text().strip())
else:
    print(Path("/content/ltx_studio/daemon.log").read_text(encoding="utf-8")[-1500:])
"""
        deploy_out = await run_colab_snippet(client, deploy_code, "Deploy & Launch Open-Higgsfield v6")

        m = re.search(r"LIVE_STUDIO_URL=(https://[^/\s\"\\]+)/#key=([\w-]+)", deploy_out)
        if m:
            url, key = m.group(1), m.group(2)
            STATE["public_url"] = url
            URL_FILE.write_text(f"{url}/#key={key}", encoding="utf-8")
            log(f"LIVE v6 STUDIO URL CAPTURED & SAVED: {url}", phase="verifying_live_tunnel")

            for attempt in range(8):
                await asyncio.sleep(2.5)
                try:
                    async with httpx.AsyncClient(timeout=15) as hc:
                        r = await hc.get(f"{url}/api/status", headers={"Authorization": f"Bearer {key}"})
                        if r.status_code == 200:
                            st = r.json()
                            log(
                                f"VERIFIED LIVE v{st.get('version')} ON COLAB! "
                                f"GPU={st.get('telemetry', {}).get('gpu_name')} | long_video={st.get('long_video')}",
                                phase="deployed_and_verified",
                            )
                            break
                except Exception as he:
                    log(f"Tunnel warmup check {attempt + 1}/8: {he}")
        else:
            log(f"Launch output did not contain trycloudflare URL: {deploy_out[-500:]}", phase="launch_warning")

    except Exception as exc:
        STATE["error"] = f"{exc}\n{traceback.format_exc()[-800:]}"
        log(f"Deploy error: {exc}", phase="failed")


async def ws_bridge_loop():
    global WSS, MCP_CLIENT
    import anyio
    async with ColabWebSocketServer(host="localhost") as wss:
        WSS = wss
        STATE["ws_listening"] = True
        STATE["ws_port"] = wss.port
        wss.token = connection_token()
        STATE["connect_link"] = f"https://colab.research.google.com/notebooks/empty.ipynb#mcpProxyToken={wss.token}&mcpProxyPort={wss.port}"
        log("Waiting for Colab. Open this link in your browser: " + STATE["connect_link"])
        if "--open" in sys.argv:
            webbrowser.open(STATE["connect_link"])

        while True:
            # Reset memory streams cleanly before each connection session
            wss._read_stream_writer, wss.read_stream = anyio.create_memory_object_stream(32)
            wss.write_stream, wss._write_stream_reader = anyio.create_memory_object_stream(32)
            try:
                # Start Client(ColabTransport(wss)) upfront (matching ColabProxyClient) so MCP initialize fires immediately on WS open
                async with Client(ColabTransport(wss)) as client:
                    await wss.connection_live.wait()
                    STATE["colab_connected"] = True
                    MCP_CLIENT = client
                    log("Colab browser MCP session initialized! Starting v6 auto-deploy...", phase="initializing_mcp")
                    await auto_deploy(client)
                    while wss.connection_live.is_set():
                        await asyncio.sleep(1.0)
            except Exception as exc:
                log(f"MCP session closed/reset: {exc}")
            finally:
                MCP_CLIENT = None
                STATE["colab_connected"] = False
                log("Colab WebSocket disconnected — still listening for a reconnect.", phase="waiting_for_colab_connect")


async def http_status(request):
    return JSONResponse(STATE)


async def http_call(request):
    # This runs code in your Colab, so web pages must not reach it. A browser can't send JSON here without asking first.
    if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
        return JSONResponse({"error": "Send JSON with Content-Type: application/json"}, status_code=415)
    if MCP_CLIENT is None or not STATE["colab_connected"]:
        return JSONResponse({"error": "Colab not connected yet"}, status_code=503)
    body = await request.json()
    res = await MCP_CLIENT.call_tool(body["tool"], body.get("args", {}))
    return JSONResponse({"ok": True, "output": _extract_text(res)})


from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(ws_bridge_loop())
    try:
        yield
    finally:
        task.cancel()


app = Starlette(
    routes=[
        Route("/status", http_status),
        Route("/call", http_call, methods=["POST"]),
    ],
    lifespan=lifespan,
    middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])],
)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=64030, log_level="warning")
