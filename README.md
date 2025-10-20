# Demo: YOLOv8 Segmentation + ByteTrack (+ optional VLM)

This demo reads `input.mp4`, runs YOLOv8 segmentation, tracks with ByteTrack, and writes an annotated video to `demo_out.mp4`. Optionally, it calls a VLM to attach short attributes (color, type/state, apparel) to tracked objects.

## Setup
```bash
python -m venv .venv
# PowerShell:
.\.venv\Scripts\Activate.ps1
# cmd.exe:
.\.venv\Scripts\activate.bat
pip install -U pip
pip install -r requirements.txt
```

## Environment (optional VLM)
- Copy `.env.example` to `.env` and set your key:
```bash
copy .env.example .env
# edit .env to set OPENAI_API_KEY
```
- If `OPENAI_API_KEY` is not set, VLM is skipped automatically.

## Run
```bash
python demo.py
```
- Input: `input.mp4` (change `INPUT_PATH` in `demo.py` if needed)
- Output: `demo_out.mp4`

## Benchmark Summary
At the end of the run, the script prints: wall time, effective FPS, average stage timings (infer/track/annotate), detection counts, top classes, track stats, output video info, and VLM requests.

## GPU Notes
- For CUDA, install a matching PyTorch build from the official selector; then (re)install `ultralytics` and `supervision` if needed.
- Adjust `TARGET_W`/`FRAME_STRIDE` in `demo.py` to trade accuracy vs. speed.
