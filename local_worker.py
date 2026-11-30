import argparse
import gc
import json
import os
import subprocess
import sys
from pathlib import Path

# Keep HuggingFace model cache on D:\ so C:\ does not fill up
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(MODELS_DIR))

import imageio_ffmpeg
import torch
from diffusers import LTXImageToVideoPipeline
from diffusers.utils import export_to_video
from PIL import Image
from transformers import T5EncoderModel, T5TokenizerFast

MODEL_ID = os.getenv("LOCAL_LTX_MODEL", "Lightricks/LTX-Video")
_PIPE = None


def emit_progress(stage: str, detail: str, step: int = 0, total_steps: int = 0) -> None:
    """Emit a live progress JSON line for the parent JobManager to surface in the UI."""
    print(
        json.dumps(
            {
                "type": "progress",
                "stage": stage,
                "detail": detail,
                "step": step,
                "total_steps": total_steps,
            }
        ),
        flush=True,
    )


def _has_local_cache() -> bool:
    try:
        LTXImageToVideoPipeline.from_pretrained(
            MODEL_ID, text_encoder=None, tokenizer=None, torch_dtype=torch.bfloat16, local_files_only=True
        )
        return True
    except Exception:
        return False


def encode_prompts_low_ram(prompt: str, negative_prompt: str, max_sequence_length: int = 128):
    """Load T5-XXL briefly to encode prompts, then immediately free its ~9.5 GB from RAM."""
    emit_progress("encoding_text", "Encoding script prompt (loading T5 text encoder)...")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    local_only = True
    try:
        tokenizer = T5TokenizerFast.from_pretrained(MODEL_ID, subfolder="tokenizer", local_files_only=True)
        text_encoder = T5EncoderModel.from_pretrained(
            MODEL_ID, subfolder="text_encoder", torch_dtype=dtype, low_cpu_mem_usage=True, local_files_only=True
        )
    except Exception:
        local_only = False
        emit_progress("loading_model", f"Downloading text encoder for {MODEL_ID} (one-time)...")
        tokenizer = T5TokenizerFast.from_pretrained(MODEL_ID, subfolder="tokenizer")
        text_encoder = T5EncoderModel.from_pretrained(
            MODEL_ID, subfolder="text_encoder", torch_dtype=dtype, low_cpu_mem_usage=True
        )

    text_encoder.eval()
    with torch.no_grad():
        pos = tokenizer(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            return_tensors="pt",
        )
        neg = tokenizer(
            negative_prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            return_tensors="pt",
        )
        pos_embeds = text_encoder(pos.input_ids, attention_mask=pos.attention_mask)[0]
        neg_embeds = text_encoder(neg.input_ids, attention_mask=neg.attention_mask)[0]

    del text_encoder, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return (
        pos_embeds,
        pos.attention_mask,
        neg_embeds,
        neg.attention_mask,
        local_only,
    )


def get_pipeline(local_only: bool = True):
    global _PIPE
    if _PIPE is not None:
        return _PIPE

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    try:
        emit_progress(
            "loading_model",
            f"Loading {MODEL_ID} video transformer & VAE (low-RAM mode)...",
        )
        pipe = LTXImageToVideoPipeline.from_pretrained(
            MODEL_ID,
            text_encoder=None,
            tokenizer=None,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            local_files_only=local_only,
        )
    except Exception:
        emit_progress(
            "loading_model",
            f"First-time download of {MODEL_ID} to D:\\Text to video\\models (one-time only)...",
        )
        pipe = LTXImageToVideoPipeline.from_pretrained(
            MODEL_ID,
            text_encoder=None,
            tokenizer=None,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )

    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb <= 8.5:
            pipe.enable_sequential_cpu_offload()
        else:
            pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    _PIPE = pipe

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    emit_progress("model_ready", f"Video model ready on {gpu_name}")
    return _PIPE


def _snap_dim(val: int, multiple: int = 32) -> int:
    return max(multiple, (val // multiple) * multiple)


def _snap_frames(num_frames: int) -> int:
    k = max(1, round((num_frames - 1) / 8))
    return k * 8 + 1


def generate_video_clip(
    image_path: Path,
    prompt: str,
    output_path: Path,
    width: int = 704,
    height: int = 480,
    num_frames: int = 97,
    fps: int = 24,
    num_inference_steps: int = 30,
    guidance_scale: float = 3.5,
    negative_prompt: str = "worst quality, inconsistent motion, blurry, jittery, distorted, watermark",
    upscale_720p: bool = True,
    seed: int = 42,
) -> Path:
    pos_embeds, pos_mask, neg_embeds, neg_mask, local_only = encode_prompts_low_ram(
        prompt=prompt, negative_prompt=negative_prompt
    )
    pipe = get_pipeline(local_only=local_only)

    width = _snap_dim(width, 32)
    height = _snap_dim(height, 32)
    num_frames = _snap_frames(num_frames)

    with Image.open(image_path) as img:
        cond_img = img.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    pos_embeds = pos_embeds.to(device=device, dtype=dtype)
    pos_mask = pos_mask.to(device=device)
    neg_embeds = neg_embeds.to(device=device, dtype=dtype)
    neg_mask = neg_mask.to(device=device)

    emit_progress(
        "denoising",
        f"Starting GPU inference ({width}x{height}, {num_frames} frames, {num_inference_steps} steps)...",
        0,
        num_inference_steps,
    )

    def on_step_end(_pipe, step_idx, _timestep, callback_kwargs):
        cur = step_idx + 1
        emit_progress(
            "denoising",
            f"Rendering on GPU: step {cur} / {num_inference_steps}",
            cur,
            num_inference_steps,
        )
        return callback_kwargs

    generator = torch.Generator(device="cpu").manual_seed(seed)
    result = pipe(
        image=cond_img,
        prompt_embeds=pos_embeds,
        prompt_attention_mask=pos_mask,
        negative_prompt_embeds=neg_embeds,
        negative_prompt_attention_mask=neg_mask,
        width=width,
        height=height,
        num_frames=num_frames,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
        callback_on_step_end=on_step_end,
    )
    frames = result.frames[0]

    emit_progress("encoding", "Encoding clip to MP4...", num_inference_steps, num_inference_steps)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = output_path.with_suffix(".raw.mp4") if upscale_720p else output_path
    export_to_video(frames, str(raw_path), fps=fps)

    if upscale_720p and (width != 1280 or height != 720):
        emit_progress("upscaling", "Upscaling clip to 720p HD (1280x720)...", num_inference_steps, num_inference_steps)
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(raw_path),
            "-vf",
            "scale=1280:720:flags=lanczos,unsharp=5:5:0.8:5:5:0.0",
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
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        raw_path.unlink(missing_ok=True)

    return output_path


def run_stdio_server():
    """Keep the video transformer warm in memory and process JSON requests line-by-line on stdin."""
    print(json.dumps({"status": "ready", "cuda": torch.cuda.is_available(), "model": MODEL_ID}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("action") == "ping":
                print(json.dumps({"type": "result", "ok": True}), flush=True)
                continue

            out = generate_video_clip(
                image_path=Path(req["image_path"]),
                prompt=req["prompt"],
                output_path=Path(req["output_path"]),
                width=int(req.get("width", 704)),
                height=int(req.get("height", 480)),
                num_frames=int(req.get("num_frames", 97)),
                fps=int(req.get("fps", 24)),
                num_inference_steps=int(req.get("num_inference_steps", 30)),
                guidance_scale=float(req.get("guidance_scale", 3.5)),
                upscale_720p=bool(req.get("upscale_720p", True)),
                seed=int(req.get("seed", 42)),
            )
            print(json.dumps({"type": "result", "ok": True, "output_path": str(out)}), flush=True)
        except Exception as exc:
            print(json.dumps({"type": "result", "ok": False, "error": str(exc)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", action="store_true", help="Run as warm stdin/stdout JSON worker")
    parser.add_argument("--image", type=str)
    parser.add_argument("--prompt", type=str)
    parser.add_argument("--output", type=str)
    parser.add_argument("--width", type=int, default=704)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--num-frames", type=int, default=97)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--fps", type=int, default=24)
    args = parser.parse_args()

    if args.server:
        run_stdio_server()
    else:
        if not (args.image and args.prompt and args.output):
            parser.error("--image, --prompt, and --output are required when not using --server")
        generate_video_clip(
            image_path=Path(args.image),
            prompt=args.prompt,
            output_path=Path(args.output),
            width=args.width,
            height=args.height,
            num_frames=args.num_frames,
            num_inference_steps=args.steps,
            fps=args.fps,
        )
