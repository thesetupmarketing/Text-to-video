import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from pipeline import (
    DEFAULT_FPS,
    LOCAL_PYTHON,
    MAX_DURATION_SEC,
    MIN_DURATION_SEC,
    RESOLUTION_LIMITS,
    JobManager,
    plan_shots,
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "").strip()
COSMOS_API_URL = os.getenv(
    "COSMOS_API_URL", "https://ai.api.nvidia.com/v1/cosmos/nvidia/cosmos3-nano"
).strip()

app = FastAPI(title="Cosmos 3 Nano Movie Studio", version="1.0.0")
manager = JobManager(jobs_dir=BASE_DIR / "jobs", api_url=COSMOS_API_URL, api_key=NVIDIA_API_KEY)

STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/config")
async def get_config():
    return {
        "local_ready": LOCAL_PYTHON.exists(),
        "api_configured": bool(NVIDIA_API_KEY),
        "api_url": COSMOS_API_URL,
        "resolutions": RESOLUTION_LIMITS,
        "min_duration_sec": MIN_DURATION_SEC,
        "max_duration_sec": MAX_DURATION_SEC,
        "default_fps": DEFAULT_FPS,
    }


@app.post("/api/preview-plan")
async def preview_plan(
    script: str = Form(...),
    target_duration_sec: int = Form(15),
    resolution: str = Form("720_16_9"),
    fps: int = Form(DEFAULT_FPS),
):
    shots = plan_shots(
        script=script,
        target_duration_sec=target_duration_sec,
        resolution=resolution,
        fps=fps,
    )
    return {
        "total_shots": len(shots),
        "total_duration_sec": round(sum(s.duration_sec for s in shots), 2),
        "shots": [
            {
                "index": s.index,
                "duration_sec": s.duration_sec,
                "num_frames": s.num_frames,
                "prompt": s.prompt,
            }
            for s in shots[:50]  # preview first 50 shots in UI
        ],
        "truncated": len(shots) > 50,
    }


@app.post("/api/jobs")
async def create_and_start_job(
    image: UploadFile = File(...),
    title: str = Form("Untitled Movie"),
    script: str = Form(...),
    target_duration_sec: int = Form(15),
    resolution: str = Form("720_16_9"),
    fps: int = Form(DEFAULT_FPS),
    num_inference_steps: int = Form(30),
    guidance_scale: float = Form(3.5),
    continuity_mode: str = Form("chain"),
    backend: str = Form("local_ltx"),
    auto_start: bool = Form(True),
):
    if resolution not in RESOLUTION_LIMITS:
        raise HTTPException(status_code=400, detail=f"Invalid resolution: {resolution}")
    if not (MIN_DURATION_SEC <= target_duration_sec <= MAX_DURATION_SEC):
        raise HTTPException(
            status_code=400,
            detail=f"Duration must be between {MIN_DURATION_SEC}s and {MAX_DURATION_SEC}s (5 hours).",
        )
    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    state = manager.create_job(
        title=title,
        script=script,
        image_bytes=image_bytes,
        target_duration_sec=target_duration_sec,
        resolution=resolution,
        fps=fps,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        continuity_mode=continuity_mode,
        backend=backend,
    )
    if auto_start:
        manager.start_job(state.job_id)
    return state.to_dict()


@app.get("/api/jobs")
async def list_jobs():
    return {"jobs": manager.list_jobs()}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    try:
        return manager.load_state(job_id).to_dict()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Job not found")


@app.post("/api/jobs/{job_id}/start")
async def start_job(job_id: str):
    try:
        manager.load_state(job_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Job not found")
    manager.start_job(job_id)
    return {"status": "started", "job_id": job_id}


@app.post("/api/jobs/{job_id}/pause")
async def pause_job(job_id: str):
    manager.pause_job(job_id)
    return {"status": "pausing", "job_id": job_id}


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    manager.cancel_job(job_id)
    return {"status": "cancelled", "job_id": job_id}


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str):
    deleted = manager.delete_job(job_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"status": "deleted", "job_id": job_id}


@app.delete("/api/jobs")
async def clear_jobs():
    count = manager.clear_jobs()
    return {"status": "cleared", "deleted_count": count}


@app.get("/api/jobs/{job_id}/reference")
async def get_reference_image(job_id: str):
    path = BASE_DIR / "jobs" / job_id / "reference.jpg"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Reference image not found")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/jobs/{job_id}/clips/{clip_index}")
async def get_clip(job_id: str, clip_index: int):
    path = BASE_DIR / "jobs" / job_id / "clips" / f"clip_{clip_index:05d}.mp4"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Clip not found")
    return FileResponse(path, media_type="video/mp4")


@app.get("/api/jobs/{job_id}/video")
async def get_final_video(job_id: str):
    path = BASE_DIR / "jobs" / job_id / "final_movie.mp4"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Final video not ready yet")
    return FileResponse(path, media_type="video/mp4", filename=f"{job_id}_movie.mp4")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
