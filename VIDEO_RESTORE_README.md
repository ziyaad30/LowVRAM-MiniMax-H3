# Video Restore Studio

Standalone Flask UI for local GFPGAN / Real-ESRGAN video restoration.

## Run
Open **vid_upscaler.py** in PyCharm and click Run, then open http://127.0.0.1:7861.

Modes:
- GFPGAN face restoration at source resolution.
- GFPGAN + Real-ESRGAN x2 upscaling.
- Live frame progress, elapsed time, ETA, FPS, cancellation, and a download link.
- Original audio copied from the source video.

## Dependencies
Use the existing CUDA-enabled environment. Do not reinstall or replace PyTorch. If packages are missing, install only:
```powershell
python -m pip install Flask opencv-python gfpgan realesrgan
```
FFmpeg must be available on PATH. Model weights download on first use into models/gfpgan and models/realesrgan.

If Real-ESRGAN runs out of GPU memory on a 4 GB card, lower REALESRGAN_TILE in vid_upscaler.py from 128 to 64 (or 32).

Uploads are stored in video_uploads; completed videos are stored in restored_videos. The app binds to localhost only.
