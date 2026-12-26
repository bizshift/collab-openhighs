"""Hot-reloadable Media Worker v6 — single clip, multi-segment long video, extend, image and warm-up.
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
