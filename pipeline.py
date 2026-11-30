import asyncio
import base64
import io
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import httpx
import imageio_ffmpeg
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
LOCAL_PYTHON = BASE_DIR / ".venv312" / "Scripts" / "python.exe"
LOCAL_WORKER_SCRIPT = BASE_DIR / "local_worker.py"

# Resolution tiers and maximum frame counts per clip
RESOLUTION_LIMITS = {
    "720_16_9": {"max_frames": 121, "width": 704, "height": 480, "upscale_720p": True, "label": "720p HD (Upscaled, 6GB Safe)"},
    "480_16_9": {"max_frames": 121, "width": 704, "height": 480, "upscale_720p": False, "label": "480p SD (Native)"},
    "256_16_9": {"max_frames": 121, "width": 512, "height": 320, "upscale_720p": False, "label": "320p Fast (Draft)"},
}

MIN_FRAMES = 25
DEFAULT_FPS = 24
MIN_DURATION_SEC = 5
MAX_DURATION_SEC = 5 * 3600  # 5 hours = 18,000 seconds


@dataclass
class Shot:
    index: int
    prompt: str
    num_frames: int
    duration_sec: float
    status: str = "pending"  # pending | running | done | failed
    clip_path: Optional[str] = None
    error: Optional[str] = None


@dataclass
class JobState:
    job_id: str
    title: str
    script: str
    target_duration_sec: int
    resolution: str
    fps: int
    num_inference_steps: int
    guidance_scale: float
    continuity_mode: str  # "chain" (last-frame) or "anchor" (original photo)
    backend: str = "local_ltx"  # "local_ltx" | "cosmos_api"
    status: str = "queued"  # queued | running | paused | stitching | completed | failed | cancelled
    status_detail: str = ""
    current_shot_progress: float = 0.0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    reference_image_path: str = ""
    final_video_path: Optional[str] = None
    error: Optional[str] = None
    shots: list[Shot] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        done_count = sum(1 for s in self.shots if s.status == "done")
        data["completed_shots"] = done_count
        data["total_shots"] = len(self.shots)
        effective_done = done_count + (self.current_shot_progress if self.status == "running" else 0.0)
        data["progress_pct"] = round(min(100.0, (effective_done / len(self.shots)) * 100), 1) if self.shots else 0.0
        return data


def encode_image_to_data_uri(image_path: Path, max_dim: int = 1280) -> str:
    """Load an image, normalize to RGB JPEG, and return a base64 data URI."""
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        if max(img.size) > max_dim:
            img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _split_script_into_beats(script: str) -> list[str]:
    """Split a movie/video script into meaningful visual beats."""
    text = script.strip()
    if not text:
        return ["Cinematic wide shot, smooth natural camera movement, high detail."]

    # If the script uses structured **Video prompt:** blocks, extract them cleanly
    vp_matches = re.findall(
        r"\*\*Video prompt:\*\*\s*(.+?)(?=\*\*Voiceover:\*\*|###\s*PART|##\s*ACT|#\s*MASTER|\Z)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if vp_matches:
        cleaned = [re.sub(r"\s+", " ", m).strip() for m in vp_matches if m.strip()]
        if cleaned:
            return cleaned

    raw_blocks = re.split(
        r"\n\s*\n+|(?=^(?:SCENE|SHOT|INT\.|EXT\.|ACT)\b)",
        text,
        flags=re.MULTILINE | re.IGNORECASE,
    )
    beats = [re.sub(r"\s+", " ", b).strip() for b in raw_blocks if b and b.strip()]

    if len(beats) == 1 and len(beats[0]) > 180:
        sentences = re.split(r"(?<=[.!?])\s+", beats[0])
        beats = [s.strip() for s in sentences if s.strip()]

    return beats or [text]


def plan_shots(
    script: str,
    target_duration_sec: int,
    resolution: str = "720_16_9",
    fps: int = DEFAULT_FPS,
) -> list[Shot]:
    """Break a complete script into sequential shots totaling target_duration_sec."""
    target_duration_sec = max(MIN_DURATION_SEC, min(MAX_DURATION_SEC, int(target_duration_sec)))
    res_info = RESOLUTION_LIMITS.get(resolution, RESOLUTION_LIMITS["720_16_9"])
    max_frames = res_info["max_frames"]

    max_clip_sec = max_frames / fps
    num_shots = max(1, math.ceil(target_duration_sec / max_clip_sec))

    total_frames_needed = target_duration_sec * fps
    base_frames = total_frames_needed // num_shots
    remainder_frames = total_frames_needed % num_shots

    beats = _split_script_into_beats(script)
    camera_cues = [
        "Cinematic establishing shot, smooth camera motion",
        "Medium tracking shot following the subject naturally",
        "Dynamic angle with rich lighting and physical realism",
        "Smooth continuous motion, detailed textures and depth",
    ]

    shots: list[Shot] = []
    for i in range(num_shots):
        frames = base_frames + (1 if i < remainder_frames else 0)
        frames = max(MIN_FRAMES, min(max_frames, frames))
        # Snap to 8*k + 1 for LTX-Video compatibility
        k = max(1, round((frames - 1) / 8))
        frames = min(max_frames, k * 8 + 1)
        clip_sec = round(frames / fps, 2)

        beat_idx = min(len(beats) - 1, int((i / num_shots) * len(beats)))
        beat_text = beats[beat_idx]

        if num_shots == 1:
            prompt = beat_text
        else:
            cue = camera_cues[i % len(camera_cues)]
            prompt = f"{beat_text}. {cue}."

        shots.append(
            Shot(
                index=i,
                prompt=prompt[:1500],
                num_frames=frames,
                duration_sec=clip_sec,
            )
        )
    return shots


def extract_last_frame(video_path: Path, output_image_path: Path) -> Path:
    """Extract the final frame of an MP4 clip using bundled FFmpeg."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-sseof",
        "-0.15",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-q:v",
        "2",
        str(output_image_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if not output_image_path.exists():
        raise RuntimeError(f"Failed to extract last frame from {video_path}")
    return output_image_path


def stitch_clips(clip_paths: list[Path], output_path: Path) -> Path:
    """Concatenate generated MP4 clips into a single seamless MP4 movie."""
    if not clip_paths:
        raise ValueError("No clips to stitch")
    if len(clip_paths) == 1:
        output_path.write_bytes(clip_paths[0].read_bytes())
        return output_path

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    concat_file = output_path.parent / "concat_list.txt"
    lines = [f"file '{p.resolve().as_posix()}'" for p in clip_paths]
    concat_file.write_text("\n".join(lines), encoding="utf-8")

    cmd_copy = [
        ffmpeg_exe,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-c",
        "copy",
        str(output_path),
    ]
    res = subprocess.run(cmd_copy, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode == 0 and output_path.exists() and output_path.stat().st_size > 0:
        return output_path

    cmd_reencode = [
        ffmpeg_exe,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(output_path),
    ]
    subprocess.run(cmd_reencode, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return output_path


class LocalWorkerClient:
    """Persistent subprocess client for local LTX-Video GPU inference."""

    def __init__(self):
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()

    def _ensure_started(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        if not LOCAL_PYTHON.exists():
            raise RuntimeError(f"Local CUDA Python environment not found at {LOCAL_PYTHON}")

        self._proc = subprocess.Popen(
            [str(LOCAL_PYTHON), str(LOCAL_WORKER_SCRIPT), "--server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        ready_line = self._proc.stdout.readline().strip()
        if not ready_line:
            err = self._proc.stderr.read()
            raise RuntimeError(f"Local GPU worker failed to start: {err}")
        return self._proc

    def kill_worker(self) -> None:
        """Force-stop the local worker subprocess immediately (e.g. on cancel)."""
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        self._proc = None

    def generate_clip_sync(
        self,
        image_path: Path,
        prompt: str,
        output_path: Path,
        resolution: str,
        num_frames: int,
        fps: int,
        num_inference_steps: int,
        guidance_scale: float,
        seed: int = 42,
        on_progress: Optional[Callable[[str, float], None]] = None,
    ) -> Path:
        res_info = RESOLUTION_LIMITS.get(resolution, RESOLUTION_LIMITS["720_16_9"])
        payload = {
            "image_path": str(image_path),
            "prompt": prompt,
            "output_path": str(output_path),
            "width": res_info["width"],
            "height": res_info["height"],
            "upscale_720p": res_info["upscale_720p"],
            "num_frames": num_frames,
            "fps": fps,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": min(7.0, max(1.0, guidance_scale)),
            "seed": seed,
        }
        with self._lock:
            if on_progress:
                on_progress("Starting local GPU worker...", 0.0)
            proc = self._ensure_started()
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()

            while True:
                resp_line = proc.stdout.readline().strip()
                if not resp_line:
                    err = proc.stderr.read()
                    self._proc = None
                    raise RuntimeError(f"Local GPU worker stopped: {err}")
                msg = json.loads(resp_line)
                if msg.get("type") == "progress":
                    total = msg.get("total_steps") or 0
                    step = msg.get("step") or 0
                    frac = (step / total) if total > 0 else 0.0
                    if on_progress:
                        on_progress(msg.get("detail", "Working..."), frac)
                    continue
                if not msg.get("ok"):
                    raise RuntimeError(msg.get("error", "Unknown local worker error"))
                return Path(msg["output_path"])


def _extract_b64_video(payload: dict) -> str:
    if "b64_video" in payload and payload["b64_video"]:
        return payload["b64_video"]
    if "video" in payload and isinstance(payload["video"], str):
        return payload["video"]
    data = payload.get("data")
    if isinstance(data, list) and data and isinstance(data[0], dict):
        for key in ("b64_video", "b64_json", "video"):
            if key in data[0] and data[0][key]:
                return data[0][key]
    raise KeyError(f"Could not find b64_video in API response keys: {list(payload.keys())}")


async def generate_clip_cosmos(
    client: httpx.AsyncClient,
    api_url: str,
    api_key: str,
    prompt: str,
    input_reference_uri: str,
    resolution: str,
    num_frames: int,
    fps: int,
    num_inference_steps: int,
    guidance_scale: float,
    output_path: Path,
    max_retries: int = 4,
) -> Path:
    """Call NVIDIA Cosmos 3 Nano image2video endpoint and save the resulting MP4."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    body = {
        "model_mode": "image2video",
        "prompt": prompt,
        "input_reference": input_reference_uri,
        "resolution": resolution,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "fps": fps,
        "num_frames": num_frames,
    }

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = await client.post(api_url, headers=headers, json=body, timeout=300.0)
            if resp.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(min(60, 2 ** (attempt + 1)))
                last_exc = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:400]}")
                continue
            resp.raise_for_status()
            payload = resp.json()
            b64_video = _extract_b64_video(payload)
            if "," in b64_video and b64_video.startswith("data:"):
                b64_video = b64_video.split(",", 1)[1]
            output_path.write_bytes(base64.b64decode(b64_video))
            return output_path
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_exc = exc
            await asyncio.sleep(min(30, 2 ** (attempt + 1)))

    raise RuntimeError(f"Cosmos API failed after {max_retries} attempts: {last_exc}")


class JobManager:
    """Manages persistent movie generation jobs with checkpointing, pause, resume, and stitching."""

    def __init__(self, jobs_dir: Path, api_url: str, api_key: str):
        self.jobs_dir = jobs_dir
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.api_url = api_url
        self.api_key = api_key
        self.local_worker = LocalWorkerClient()
        self._tasks: dict[str, asyncio.Task] = {}
        self._control_flags: dict[str, str] = {}
        self._recover_stale_jobs()

    def _recover_stale_jobs(self) -> None:
        """Mark any jobs left in 'running'/'stitching' from a previous server run as 'paused'."""
        for p in self.jobs_dir.iterdir():
            state_file = p / "state.json"
            if state_file.exists():
                try:
                    state = self.load_state(p.name)
                    if state.status in ("running", "stitching"):
                        state.status = "paused"
                        for s in state.shots:
                            if s.status == "running":
                                s.status = "pending"
                        self.save_state(state)
                except Exception:
                    pass

    def _job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def _state_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "state.json"

    def save_state(self, state: JobState) -> None:
        state.updated_at = time.time()
        self._state_path(state.job_id).write_text(
            json.dumps(asdict(state), indent=2), encoding="utf-8"
        )

    def load_state(self, job_id: str) -> JobState:
        raw = json.loads(self._state_path(job_id).read_text(encoding="utf-8"))
        shots = [Shot(**s) for s in raw.pop("shots", [])]
        return JobState(**raw, shots=shots)

    def list_jobs(self) -> list[dict]:
        jobs = []
        for p in sorted(self.jobs_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            state_file = p / "state.json"
            if state_file.exists():
                try:
                    jobs.append(self.load_state(p.name).to_dict())
                except Exception:
                    pass
        return jobs

    def create_job(
        self,
        title: str,
        script: str,
        image_bytes: bytes,
        target_duration_sec: int,
        resolution: str = "720_16_9",
        fps: int = DEFAULT_FPS,
        num_inference_steps: int = 30,
        guidance_scale: float = 3.5,
        continuity_mode: str = "chain",
        backend: str = "local_ltx",
    ) -> JobState:
        job_id = uuid.uuid4().hex[:12]
        job_dir = self._job_dir(job_id)
        (job_dir / "clips").mkdir(parents=True, exist_ok=True)

        ref_path = job_dir / "reference.jpg"
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.convert("RGB").save(ref_path, format="JPEG", quality=95)

        shots = plan_shots(
            script=script,
            target_duration_sec=target_duration_sec,
            resolution=resolution,
            fps=fps,
        )
        state = JobState(
            job_id=job_id,
            title=title.strip() or f"Movie {job_id[:6]}",
            script=script,
            target_duration_sec=target_duration_sec,
            resolution=resolution,
            fps=fps,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            continuity_mode=continuity_mode,
            backend=backend,
            reference_image_path=str(ref_path),
            shots=shots,
        )
        self.save_state(state)
        return state

    def start_job(self, job_id: str) -> None:
        if job_id in self._tasks and not self._tasks[job_id].done():
            return
        self._control_flags[job_id] = "run"
        self._tasks[job_id] = asyncio.create_task(self._run_job(job_id))

    def pause_job(self, job_id: str) -> None:
        self._control_flags[job_id] = "pause"
        task = self._tasks.get(job_id)
        if not task or task.done():
            try:
                state = self.load_state(job_id)
                if state.status == "running":
                    state.status = "paused"
                    self.save_state(state)
            except FileNotFoundError:
                pass

    def cancel_job(self, job_id: str) -> None:
        self._control_flags[job_id] = "cancel"
        task = self._tasks.get(job_id)
        if task and not task.done():
            task.cancel()
        self.local_worker.kill_worker()
        try:
            state = self.load_state(job_id)
            if state.status in ("queued", "running", "paused", "stitching"):
                state.status = "cancelled"
                for s in state.shots:
                    if s.status == "running":
                        s.status = "pending"
                self.save_state(state)
        except FileNotFoundError:
            pass

    def delete_job(self, job_id: str) -> bool:
        self.cancel_job(job_id)
        job_dir = self._job_dir(job_id)
        if job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)
            return True
        return False

    def clear_jobs(self) -> int:
        count = 0
        for p in list(self.jobs_dir.iterdir()):
            if p.is_dir():
                if self.delete_job(p.name):
                    count += 1
        return count

    async def _run_job(self, job_id: str) -> None:
        state = self.load_state(job_id)
        if state.backend == "cosmos_api" and not self.api_key:
            state.status = "failed"
            state.error = "NVIDIA_API_KEY is not configured in .env"
            self.save_state(state)
            return

        state.status = "running"
        state.error = None
        self.save_state(state)

        job_dir = self._job_dir(job_id)
        clips_dir = job_dir / "clips"
        current_ref_path = Path(state.reference_image_path)

        completed_clips = [s for s in state.shots if s.status == "done" and s.clip_path]
        if state.continuity_mode == "chain" and completed_clips:
            last_clip = Path(completed_clips[-1].clip_path)
            if last_clip.exists():
                last_frame_path = job_dir / f"frame_{completed_clips[-1].index:05d}.jpg"
                extract_last_frame(last_clip, last_frame_path)
                current_ref_path = last_frame_path

        async with httpx.AsyncClient() as client:
            for shot in state.shots:
                flag = self._control_flags.get(job_id, "run")
                if flag == "pause":
                    state.status = "paused"
                    self.save_state(state)
                    return
                if flag == "cancel":
                    state.status = "cancelled"
                    self.save_state(state)
                    return

                if shot.status == "done" and shot.clip_path and Path(shot.clip_path).exists():
                    continue

                shot.status = "running"
                shot.error = None
                state.current_shot_progress = 0.0
                state.status_detail = f"Shot {shot.index + 1}/{len(state.shots)}: Preparing..."
                self.save_state(state)

                def _on_progress(detail: str, frac: float) -> None:
                    state.status_detail = f"Shot {shot.index + 1}/{len(state.shots)}: {detail}"
                    state.current_shot_progress = frac
                    self.save_state(state)

                clip_path = clips_dir / f"clip_{shot.index:05d}.mp4"
                try:
                    if state.backend == "local_ltx":
                        await asyncio.to_thread(
                            self.local_worker.generate_clip_sync,
                            current_ref_path,
                            shot.prompt,
                            clip_path,
                            state.resolution,
                            shot.num_frames,
                            state.fps,
                            state.num_inference_steps,
                            state.guidance_scale,
                            42 + shot.index,
                            _on_progress,
                        )
                    else:
                        state.status_detail = f"Shot {shot.index + 1}/{len(state.shots)}: Calling NVIDIA Cosmos API..."
                        self.save_state(state)
                        ref_uri = encode_image_to_data_uri(current_ref_path)
                        await generate_clip_cosmos(
                            client=client,
                            api_url=self.api_url,
                            api_key=self.api_key,
                            prompt=shot.prompt,
                            input_reference_uri=ref_uri,
                            resolution=state.resolution,
                            num_frames=shot.num_frames,
                            fps=state.fps,
                            num_inference_steps=state.num_inference_steps,
                            guidance_scale=state.guidance_scale,
                            output_path=clip_path,
                        )

                    shot.status = "done"
                    shot.clip_path = str(clip_path)
                    state.current_shot_progress = 0.0
                    state.status_detail = f"Completed Shot {shot.index + 1}/{len(state.shots)}"
                    self.save_state(state)

                    if state.continuity_mode == "chain":
                        frame_path = job_dir / f"frame_{shot.index:05d}.jpg"
                        extract_last_frame(clip_path, frame_path)
                        current_ref_path = frame_path
                except asyncio.CancelledError:
                    state.status = "cancelled"
                    shot.status = "pending"
                    self.save_state(state)
                    return
                except Exception as exc:
                    if self._control_flags.get(job_id) == "cancel":
                        state.status = "cancelled"
                        shot.status = "pending"
                        self.save_state(state)
                        return
                    shot.status = "failed"
                    shot.error = str(exc)
                    state.status = "failed"
                    state.error = f"Shot {shot.index + 1} failed: {exc}"
                    self.save_state(state)
                    return

        state.status = "stitching"
        self.save_state(state)
        try:
            clip_paths = [Path(s.clip_path) for s in state.shots if s.clip_path]
            final_path = job_dir / "final_movie.mp4"
            await asyncio.to_thread(stitch_clips, clip_paths, final_path)
            state.final_video_path = str(final_path)
            state.status = "completed"
            self.save_state(state)
        except Exception as exc:
            state.status = "failed"
            state.error = f"Stitching failed: {exc}"
            self.save_state(state)
