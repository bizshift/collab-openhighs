"""Desktop MCP bridge for the Colab studio.

The studio now has its own MCP server at <public link>/mcp, so most apps can connect to it directly.
Use this bridge when you want what only your PC can do: local image paths as start frames,
downloads saved to disk, and hot updates. Call set_studio_url once with the full link from the notebook
(https://...trycloudflare.com/#key=...). It is saved to studio_url.txt.
"""

import base64
import os
from pathlib import Path
import httpx
from fastmcp import FastMCP

BASE_DIR = Path(__file__).resolve().parent
URL_FILE = BASE_DIR / "studio_url.txt"
DOWNLOAD_DIR = BASE_DIR / "downloads"

mcp = FastMCP(name="LTX25Studio")


def _load() -> tuple[str, str]:
    """Return (base url, access key). studio_url.txt holds the full link, including #key=..."""
    raw = os.environ.get("LTX_STUDIO_URL", "").strip() or (URL_FILE.read_text(encoding="utf-8").strip() if URL_FILE.exists() else "")
    if not raw:
        raise RuntimeError("No studio link yet. Call set_studio_url with the full link printed by the notebook.")
    base, _, frag = raw.partition("#")
    return base.rstrip("/"), os.environ.get("LTX_STUDIO_KEY", "").strip() or frag.removeprefix("key=")


def _get_url() -> str:
    return _load()[0]


def _client(timeout: float, **kw) -> httpx.Client:
    key = _load()[1]
    # Retries cover connections that never opened, so a job can not be started twice.
    return httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {key}"} if key else {}, transport=httpx.HTTPTransport(retries=3), **kw)


def _check(r: httpx.Response) -> httpx.Response:
    """Pass the studio's own explanation on, instead of a bare status code."""
    if r.is_error:
        r.read()
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = r.text[:200]
        raise RuntimeError(f"Studio answered {r.status_code}: {detail}")
    return r


@mcp.tool()
def set_studio_url(url: str, access_key: str = "") -> dict:
    """Save the studio link. Paste the full link from the notebook (it ends in #key=...), or pass access_key separately."""
    clean = url.strip()
    if access_key:
        clean = f"{clean.partition('#')[0].rstrip('/')}/#key={access_key.strip()}"
    URL_FILE.write_text(clean, encoding="utf-8")
    base, key = _load()
    return {"saved": True, "url": base, "has_key": bool(key)}


@mcp.tool()
def get_studio_status() -> dict:
    """Get live GPU/VRAM/RAM/disk telemetry, loaded LLM, queue size, and presets."""
    url = _get_url()
    with _client(20) as client:
        r = client.get(f"{url}/api/status")
        _check(r)
        return r.json()


@mcp.tool()
def generate_video(
    prompt: str,
    preset: str = "540p",
    aspect_ratio: str = "16:9",
    num_segments: int = 1,
    auto_evolve_camera: bool = True,
    flow: str = "continuous",
    num_steps: int = 8,
    allow_custom_steps: bool = False,
    guidance_scale: float = 1.0,
    negative_prompt: str = "",
    camera_motion: str = "none",
    style: str = "none",
    lighting: str = "none",
    lens: str = "none",
    color_grade: str = "none",
    framing: str = "none",
    atmosphere: str = "none",
    motion: str = "balanced",
    audio_prompt: str = "",
    model_repo: str = "unsloth/LTX-2.5-FP8",
    lora_repo: str = "",
    lora_scale: float = 0.8,
    num_frames: int = 121,
    fps: int = 24,
    seed: int = 42,
    variations: int = 1,
    image_path: str = "",
    storyboard: list[dict] | None = None,
) -> dict:
    """Queue an LTX-2.5 video+audio job on Colab: 4s clip (num_segments=1), 8s-60s+ seamless Long Film (num_segments=2..15), or multi-scene storyboard.

    flow="edit" cuts to a new camera angle every segment while the story carries on; "continuous" keeps one unbroken shot."""
    url = _get_url()
    image_b64 = None
    if image_path:
        p = Path(image_path)
        if not p.exists():
            raise FileNotFoundError(f"I2V image not found: {image_path}")
        image_b64 = base64.b64encode(p.read_bytes()).decode("ascii")

    mode = "long" if (num_segments > 1 or (storyboard and len(storyboard) > 1)) else ("i2v" if image_b64 else "t2v")

    payload = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "audio_prompt": audio_prompt,
        "camera_motion": camera_motion,
        "style": style,
        "lighting": lighting,
        "lens": lens,
        "color_grade": color_grade,
        "framing": framing,
        "atmosphere": atmosphere,
        "motion": motion,
        "model_repo": model_repo,
        "lora_repo": lora_repo,
        "lora_scale": lora_scale,
        "mode": mode,
        "aspect_ratio": aspect_ratio,
        "preset": preset,
        "num_frames": num_frames,
        "num_segments": num_segments,
        "auto_evolve_camera": auto_evolve_camera,
        "flow": flow,
        "storyboard": storyboard,
        "num_steps": num_steps,
        "allow_custom_steps": allow_custom_steps,
        "guidance_scale": guidance_scale,
        "fps": fps,
        "seed": seed,
        "variations": variations,
        "image_base64": image_b64,
    }
    with _client(30) as client:
        r = client.post(f"{url}/api/generate", json=payload)
        _check(r)
        return r.json()


@mcp.tool()
def extend_video(
    video_filename: str,
    prompt: str,
    num_segments: int = 2,
    preset: str = "540p",
    aspect_ratio: str = "auto",
    camera_motion: str = "dolly_in",
    style: str = "none",
    audio_prompt: str = "",
    num_frames: int = 121,
    num_steps: int = 8,
    guidance_scale: float = 1.0,
    fps: int = 24,
    seed: int = 42,
) -> dict:
    """Seamlessly extend an existing saved Colab MP4 by +4s to +60s (extracts final frame -> chains I2V segments -> stitches master MP4)."""
    url = _get_url()
    payload = {
        "video_filename": video_filename,
        "prompt": prompt,
        "audio_prompt": audio_prompt,
        "camera_motion": camera_motion,
        "style": style,
        "num_segments": num_segments,
        "num_frames": num_frames,
        "preset": preset,
        "aspect_ratio": aspect_ratio,
        "num_steps": num_steps,
        "guidance_scale": guidance_scale,
        "fps": fps,
        "seed": seed,
    }
    with _client(30) as client:
        r = client.post(f"{url}/api/extend-video", json=payload)
        _check(r)
        return r.json()


@mcp.tool()
def expand_storyboard(idea: str, num_scenes: int = 4) -> dict:
    """Expand a single movie idea into a multi-scene storyboard with camera choreography and transition modes."""
    url = _get_url()
    with _client(30) as client:
        r = client.post(f"{url}/api/storyboard/expand", json={"idea": idea, "num_scenes": num_scenes})
        _check(r)
        return r.json()


@mcp.tool()
def generate_image(
    prompt: str,
    model_repo: str = "black-forest-labs/FLUX.1-schnell",
    width: int = 1024,
    height: int = 576,
    num_steps: int = 4,
    seed: int = 42,
) -> dict:
    """Queue a Text-to-Image generation job on Colab (FLUX.1-schnell / Z-Image-Turbo)."""
    url = _get_url()
    with _client(30) as client:
        r = client.post(
            f"{url}/api/generate-image",
            json={"prompt": prompt, "model_repo": model_repo, "width": width, "height": height, "num_steps": num_steps, "seed": seed},
        )
        _check(r)
        return r.json()


@mcp.tool()
def chat_completion(
    prompt: str,
    model: str = "Qwen/Qwen2.5-Coder-14B-Instruct",
    system_prompt: str = "You are a helpful coding and creative AI assistant.",
    max_tokens: int = 1024,
    temperature: float = 0.7,
) -> dict:
    """Call the Colab OpenAI-compatible Coding / DeepSeek-V4.1-Flash Uncensored LLM endpoint (/v1/chat/completions)."""
    url = _get_url()
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    with _client(600) as client:
        r = client.post(f"{url}/v1/chat/completions", json=payload)
        _check(r)
        return r.json()


@mcp.tool()
def text_to_speech(
    text: str,
    voice: str = "en-US-AndrewMultilingualNeural",
    rate: str = "+0%",
    output_dir: str = "",
) -> dict:
    """Generate ElevenLabs-grade speech MP3 via Colab /v1/audio/speech and save locally."""
    url = _get_url()
    target_dir = Path(output_dir) if output_dir else DOWNLOAD_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"tts_{abs(hash(text)) % 10**9}.mp3"
    with _client(60) as client:
        r = client.post(f"{url}/v1/audio/speech", json={"input": text, "voice": voice, "rate": rate})
        _check(r)
        out_path.write_bytes(r.content)
    return {"saved": True, "path": str(out_path), "size_kb": round(out_path.stat().st_size / 1024, 1)}


@mcp.tool()
def dub_video(
    video_filename: str,
    target_lang: str = "hi",
    voice: str = "hi-IN-MadhurNeural",
    override_text: str = "",
) -> dict:
    """Queue a dub of a gallery video into another language. Returns a job_id: follow it with get_job_status."""
    url = _get_url()
    with _client(180) as client:
        r = client.post(
            f"{url}/api/voice/dub",
            json={"video_filename": video_filename, "target_lang": target_lang, "voice": voice, "override_text": override_text},
        )
        _check(r)
        return r.json()


@mcp.tool()
def get_job_status(job_id: str) -> dict:
    """Check progress, current pipeline phase, completed segments, logs, and output metadata for a job."""
    url = _get_url()
    with _client(20) as client:
        r = client.get(f"{url}/api/jobs/{job_id}")
        _check(r)
        return r.json()


@mcp.tool()
def cancel_job(job_id: str) -> dict:
    """Cancel a queued or running job. A running render stops after its current step."""
    with _client(30) as client:
        return _check(client.post(f"{_get_url()}/api/jobs/{job_id}/cancel")).json()


@mcp.tool()
def get_logs(level: str = "info", tail: int = 60) -> dict:
    """Recent studio log lines. level: debug, info, warn or error."""
    with _client(30) as client:
        return {"lines": _check(client.get(f"{_get_url()}/api/logs", params={"level": level, "tail": tail})).json()["lines"]}


@mcp.tool()
def list_videos() -> dict:
    """List all generated videos, long films, images, and audio saved on Colab with direct download URLs."""
    url = _get_url()
    with _client(20) as client:
        r = client.get(f"{url}/api/videos")
        _check(r)
        data = r.json()
        for v in data.get("videos", []):
            v["public_download_url"] = f"{url}{v.get('share', v['url'])}"
        return data


@mcp.tool()
def download_video(filename: str, output_dir: str = "") -> dict:
    """Download a generated MP4 from the Colab Studio to your local machine."""
    url = _get_url()
    target_dir = Path(output_dir) if output_dir else DOWNLOAD_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    out_path = target_dir / safe_name
    with _client(300, follow_redirects=True) as client:
        with client.stream("GET", f"{url}/videos/{safe_name}?download=1") as r:
            _check(r)
            with open(out_path, "wb") as f:
                for chunk in r.iter_bytes(chunk_size=1024 * 256):
                    f.write(chunk)
    return {"downloaded": True, "path": str(out_path), "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2)}


@mcp.tool()
def list_models() -> dict:
    """List all Ecosystem models (Video, Image, Coding/Uncensored LLMs, Voice, LoRAs) & cache status."""
    url = _get_url()
    with _client(20) as client:
        r = client.get(f"{url}/api/models")
        _check(r)
        return r.json()


@mcp.tool()
def download_model(repo_id: str, allow_patterns: list[str] | None = None, hf_token: str = "") -> dict:
    """Download any Hugging Face model or LoRA directly to Colab disk in the background."""
    url = _get_url()
    with _client(30) as client:
        r = client.post(
            f"{url}/api/models/download",
            json={"repo_id": repo_id, "allow_patterns": allow_patterns, "hf_token": hf_token or None},
        )
        _check(r)
        return r.json()


@mcp.tool()
def hot_update_ui(html_content: str) -> dict:
    """Push updated frontend HTML to the running Colab Studio with ZERO runtime restart."""
    url = _get_url()
    with _client(30) as client:
        r = client.post(f"{url}/api/admin/update-ui", json={"content": html_content})
        _check(r)
        return r.json()


@mcp.tool()
def hot_update_worker(python_code: str) -> dict:
    """Push updated worker.py generation logic to the running Colab Studio with ZERO runtime restart."""
    url = _get_url()
    with _client(30) as client:
        r = client.post(f"{url}/api/admin/update-worker", json={"content": python_code})
        _check(r)
        return r.json()


if __name__ == "__main__":
    mcp.run()
