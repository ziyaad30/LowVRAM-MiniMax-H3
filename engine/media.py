"""Final media assembly; frames stream directly to FFmpeg without frame dumps."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch


def mux_video_audio(
    frames: torch.Tensor,
    audio_path: str | Path,
    fps: float,
    output_path: str | Path,
) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("FFmpeg was not found on PATH; install FFmpeg to create MP4 output.")
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected decoded RGB frames [T,H,W,3], got {tuple(frames.shape)}")
    if frames.shape[0] < 1 or fps <= 0:
        raise ValueError("Video must contain at least one frame and FPS must be positive.")

    audio_path = Path(audio_path).resolve()
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_video = output_path.with_name(output_path.stem + ".video.tmp.mp4")
    frame_count, height, width, _ = frames.shape

    encode_cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(float(fps)),
        "-i", "-", "-an", "-c:v", "libx264",
        "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(temp_video),
    ]
    process = subprocess.Popen(encode_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert process.stdin is not None
        for index in range(frame_count):
            frame = (
                frames[index].detach().float().clamp(0, 1)
                .mul(255).round().to(torch.uint8).contiguous().numpy()
            )
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        stderr = process.stderr.read() if process.stderr is not None else b""
        code = process.wait()
        if code:
            raise RuntimeError(f"FFmpeg video encode failed: {stderr.decode(errors='replace')[-1200:]}")
        if not audio_path.is_file():
            raise FileNotFoundError(f"Decoded audio WAV not found: {audio_path}")

        mux_cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-i", str(temp_video), "-i", str(audio_path),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart", str(output_path),
        ]
        result = subprocess.run(mux_cmd, capture_output=True, text=True, timeout=300, check=False)
        if result.returncode:
            raise RuntimeError(f"FFmpeg audio/video mux failed: {result.stderr[-1200:]}")
        return output_path
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        try:
            temp_video.unlink(missing_ok=True)
        except OSError:
            pass
