"""Run the real studio on this PC with a simulated GPU, to try the page, API and MCP without Colab.

    uv run --group preview local_ui_preview.py

Renders are fake test clips made with ffmpeg. Data goes to ./preview_data.
Edits to studio_src/ui.html show up on reload.
"""

import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["HF_HOME"] = str(ROOT / "preview_data" / "hf")  # the disk clean-up must never touch this PC's own model folder
os.environ.setdefault("STUDIO_DIR", str(ROOT / "preview_data"))
os.environ.setdefault("STUDIO_PORT", "7860")
GB = 1024**3

fake = types.ModuleType("torch")
fake.cuda = types.SimpleNamespace(
    is_available=lambda: True, empty_cache=lambda: None, get_device_name=lambda d=0: "Simulated GPU",
    get_device_properties=lambda d=0: types.SimpleNamespace(total_memory=22 * GB),
    get_device_capability=lambda d=0: (8, 9), mem_get_info=lambda d=0: (17 * GB, 22 * GB),
)
sys.modules["torch"] = fake

MOCK_WORKER = '''
import json, subprocess, time
from datetime import datetime, timezone

def run_job(job_id, ctx):
    st, lock, log, step = ctx["STATE"], ctx["state_lock"], ctx["log_job"], ctx["step"]
    job, t0 = st["jobs"][job_id], time.time()
    kind = job["job_type"]
    def cancelled():
        with lock:
            return job["status"] == "cancelled"
    log(job_id, "Start (simulated render)", phase="encode", progress=5)
    if "t2v" not in ctx["CACHE"] and kind != "image":
        log(job_id, "Phase 2/4: loading the engine", phase="load_dit", progress=26)
        time.sleep(1.5)
        ctx["CACHE"]["t2v"] = True
    if "fail" in job["prompt"].lower():
        raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
    segs = 0 if kind == "warmup" else job.get("segments_total", 1)
    for s in range(segs):
        log(job_id, f"Segment {s + 1}/{segs}: rendering", phase="stage1")
        for i in range(8):
            if cancelled():
                return log(job_id, "Cancelled by user.", phase="cancelled")
            time.sleep(0.35)
            step(job_id, f"Segment {s + 1}/{segs}: step {i + 1}/8", 36 + int(56 * (s + (i + 1) / 8) / segs))
    meta = None
    if segs:
        now = datetime.now(timezone.utc)
        common = {"id": job_id, "prompt": job["prompt"], "seed": job["seed"], "created_at": now.isoformat(), "elapsed_s": round(time.time() - t0, 1)}
        hue = (job["seed"] * 47 + len(job["prompt"]) * 13) % 360
        if kind == "image":
            name, w, h = f"img_{job_id}.png", job["width"], job["height"]
            out = ctx["IMAGES_DIR"] / name
            args = ["-f", "lavfi", "-i", f"testsrc2=s={w}x{h},hue=h={hue}", "-frames:v", "1"]
        else:
            h, w = ctx["RESOLUTION_MATRIX"][job["aspect_ratio"]][job["preset"]]["stage1"]
            name, d = f"ltx25_{job['mode']}_{job_id}.mp4", job["est_duration_s"]
            out = ctx["VIDEOS_DIR"] / name
            args = ["-f", "lavfi", "-i", f"testsrc2=s={w}x{h}:r=24:d={d},hue=h={hue}", "-f", "lavfi", "-i", f"sine=f=220:d={d}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", "-movflags", "+faststart"]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args, str(out)], check=True)
        meta = {**common, "media_type": "image" if kind == "image" else "video", "filename": name, "url": f"/{'images' if kind == 'image' else 'videos'}/{name}", "resolution": f"{w}×{h}", "size_mb": round(out.stat().st_size / 1048576, 2)}
        if kind != "image":
            meta.update({"duration_s": d, "num_segments": segs, "is_long": segs > 1, "preset": job["preset"], "aspect_ratio": job["aspect_ratio"], "camera_motion": job["camera_motion"], "style": job["style"], "audio_prompt": job["audio_prompt"], "fps": 24, "num_frames": int(d * 24)})
    with lock:
        job.update({"status": "completed", "phase": "done", "progress": 100, "media": meta, "elapsed_s": round(time.time() - t0, 1)})
        if meta:
            st["images" if kind == "image" else "videos"].insert(0, meta)
        ctx["save_state"](st)
    log(job_id, "DONE (simulated)", phase="done", progress=100)
'''

sys.path.insert(0, str(ROOT))
import colab_studio_launcher as studio  # noqa: E402


def install_preview_files() -> None:
    studio.WORKER_FILE.write_text(MOCK_WORKER, encoding="utf-8")


studio.install_hot_files = install_preview_files
studio.UI_FILE = ROOT / "studio_src" / "ui.html"

if __name__ == "__main__":
    print(f"Open http://127.0.0.1:{studio.PORT}/#key={studio.ACCESS_KEY}", flush=True)
    studio.serve("127.0.0.1")
