"""Small, no-file-write smoke test for the standalone H3 video VAE."""
from __future__ import annotations
import json
import time
import torch
from management.settings import SETTINGS
from engine.video_vae import H3VideoDecoder

def main():
    started = time.perf_counter()
    decoder = H3VideoDecoder(SETTINGS.video_vae_path)
    try:
        latent = torch.zeros((1, 24, 2, 2, 3), dtype=torch.float32)
        frames = decoder.decode(latent)
        result = {
            "result": "PASS",
            "shape": list(frames.shape),
            "finite": bool(torch.isfinite(frames).all().item()),
            "elapsed_seconds": round(time.perf_counter() - started, 2),
            "cuda_peak": decoder.last_cuda_memory,
        }
        print(json.dumps(result, separators=(",", ":")))
    finally:
        decoder.close()

if __name__ == "__main__":
    main()
