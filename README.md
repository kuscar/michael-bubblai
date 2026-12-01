# michael-bubblai

Clone your voice and generate your own cozy Christmas fireside playlist.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kuscar/michael-bubblai/blob/main/michael_bubblai.ipynb)

**michael-bubblai** is a `uv`-managed Python library and single interactive Jupyter Notebook (`michael_bubblai.ipynb`) for training an **RVC v2 (Applio)** singing voice model and replacing **only the lead singer's voice** in YouTube videos — including ~1-hour fireplace compilations — while keeping the original video (`-c:v copy`), instrumentals, backing vocals, and ambient fireplace sounds untouched.

---

## How It Works

1. **Voice Profile & Clips:** Provide 5–10+ minutes of clean audio recordings (`.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`).
2. **RVC v2 Training:** Preprocesses clips, extracts pitch (`rmvpe`) and features (`contentvec`), trains an RVC v2 voice model (`.pth`), and builds a FAISS retrieval index (`.index`).
3. **Resumable Long-Form Cover Pipeline:**
   - Downloads the YouTube video via `yt-dlp` and splits out `video_only.mp4` (`-c:v copy`) + `audio.wav`.
   - Slices long audio into overlapping 5-minute chunks with per-chunk checkpoints (`job.json`) so interrupted Colab sessions resume cleanly.
   - Runs **two-stage vocal isolation** via `audio-separator`:
     1. **BS-RoFormer** (with **HTDemucs** fallback) splits `all_vocals` and `instrumental`.
     2. **Karaoke lead/backing separation** isolates `lead_vocals` from `backing_vocals` so harmonies, choirs, and background/ambient noise remain untouched.
   - Converts **only `lead_vocals`** with your RVC v2 voice model, mixes with `backing_vocals` + `instrumental` (with clipping protection), crossfade-stitches chunks, and remuxes onto the original video.

---

## Option 1: Google Colab (Recommended for GPU Training & 1-Hour Videos)

1. Click the **Open In Colab** badge above.
2. Select a GPU runtime: `Runtime -> Change runtime type -> T4 GPU` (or L4 / A100).
3. Run cells top-to-bottom:
   - **Step 0** installs `uv` and `ffmpeg`, sets up isolated ML environments for `audio-separator` and `Applio`, and mounts Google Drive when `USE_GOOGLE_DRIVE = True` (saving under `/content/drive/MyDrive/michael-bubblai/`, with automatic fallback to local `data/` if Drive is unavailable).
   - **Steps 1–2** prepare your voice clips and train your RVC v2 model.
   - **Steps 3–4** generate and preview the `.mp4` cover. If Colab disconnects mid-run on a 1-hour compilation, re-running the cell with the same URL and voice resumes from the last completed chunk.

---

## Option 2: Local Setup with `uv`

### Prerequisites
- [`uv`](https://docs.astral.sh/uv/)
- `ffmpeg` and `ffprobe` on your `PATH` (e.g. `brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on Ubuntu)
- NVIDIA CUDA GPU recommended for RVC training and fast separation

### Launch Notebook Locally
```bash
uv sync --extra notebook
uv run jupyter lab michael_bubblai.ipynb
```

All local profiles, job checkpoints, model caches, and `.mp4` outputs are stored under `data/` (gitignored).

---

## Development & Tests

```bash
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

See [AGENTS.md](AGENTS.md) for engineering standards and the issue-first Git/PR workflow.
