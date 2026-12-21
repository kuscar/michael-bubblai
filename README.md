# michael-bubblai

Put your own singing voice into any YouTube song — or a full 1-hour Christmas fireplace compilation — without losing the original video, band, backing vocals, or fireplace crackling.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kuscar/michael-bubblai/blob/main/michael_bubblai.ipynb)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![uv](https://img.shields.io/badge/uv-managed-purple.svg)

> **Disclaimer:** This project is an independent open-source side project and is **not affiliated with, endorsed by, or connected to Michael Bublé** (or his label/management) in any way. The name is just a pun.

---

## Why this exists

I wanted a cozy 1-hour Christmas fireplace playlist on YouTube, except sung in my own voice. Everything lives in one Jupyter notebook ([`michael_bubblai.ipynb`](michael_bubblai.ipynb)) backed by a small `uv`-managed Python package — no web app, no Docker, no frontend build.

Give it some recordings of your voice (you don't need lyrics or transcripts) and a YouTube link. It trains an **RVC v2 (Applio)** model of your voice and spits out a normal `.mp4` video:

- **Only the lead singer** gets swapped for your voice (the melody, lyrics, and timing stay intact).
- **Instrumentals, backing harmonies, choirs, and ambient noise** (like fireplace crackling) stay untouched.
- **Original video stream** is copied as-is (`-c:v copy`).
- **Long videos don't lose progress:** audio is split into overlapping 5-minute chunks and checkpointed to disk (`job.json`), so if Colab disconnects or you stop halfway through an hour-long video, re-running picks up right where it left off.

---

## How it works under the hood

```mermaid
flowchart LR
    YT["YouTube URL"] --> DL["yt-dlp"]
    DL --> SPLIT["ffmpeg split"]
    SPLIT -->|"-c:v copy"| VID["video_only.mp4"]
    SPLIT --> CHUNK["5-min chunks"]
    CHUNK --> S1["BS-RoFormer<br/>vocals vs. band"]
    S1 --> INST["instrumental"]
    S1 --> S2["Karaoke model<br/>lead vs. backing"]
    S2 --> BACK["backing vocals"]
    S2 --> RVC["RVC v2 (Applio)<br/>lead only"]
    RVC --> MIX["Loudness match + mix"]
    BACK --> MIX
    INST --> MIX
    MIX --> STITCH["Crossfade stitch"]
    STITCH --> MUX["ffmpeg remux"]
    VID --> MUX
    MUX --> OUT["final.mp4"]
```

1. **Train once (`Steps 1–2`):** Normalizes your clips, extracts pitch (`rmvpe`) and features (`contentvec`), trains an RVC v2 `.pth` model, and builds a FAISS `.index`.
2. **Reuse on any link (`Steps 3–4`):** Two-stage separation (`audio-separator`) pulls out the lead vocal from both the band and the backing singers, converts just that lead track into your voice, matches the vocal volume back to the original singer, mixes everything with a limiter, stitches the chunks back together, and remuxes onto the original video.

---

## Getting started

### Option 1: Google Colab (easiest if you don't have a local GPU)

1. Click **Open In Colab** above.
2. Turn on a GPU: **Runtime → Change runtime type → T4 GPU** (or L4 / A100).
3. Run the cells from top to bottom (`0.1` → `4.1`).
   - Keep `USE_GOOGLE_DRIVE = True` so your trained model and chunk checkpoints save to `/content/drive/MyDrive/michael-bubblai/`. If Drive isn't mounted, it falls back to local `data/`.

### Option 2: Run locally with `uv`

You'll need [`uv`](https://docs.astral.sh/uv/) and `ffmpeg`/`ffprobe` installed (`sudo apt install ffmpeg` on Ubuntu/WSL2, `brew install ffmpeg` on macOS). An NVIDIA GPU makes training and separation much faster, though Apple Silicon (MPS) and CPU work too.

**Linux / macOS:**
```bash
git clone https://github.com/kuscar/michael-bubblai.git
cd michael-bubblai
uv sync --extra notebook
uv run jupyter lab michael_bubblai.ipynb
```

**Windows (WSL2 Ubuntu):**
Keep the virtualenv on Linux ext4 storage instead of `/mnt/c` so installs don't crawl:
```bash
git clone https://github.com/kuscar/michael-bubblai.git
cd michael-bubblai
UV_PROJECT_ENVIRONMENT=$HOME/.venvs/michael-bubblai uv sync --extra notebook
UV_PROJECT_ENVIRONMENT=$HOME/.venvs/michael-bubblai uv run jupyter lab michael_bubblai.ipynb --no-browser --ip=127.0.0.1 --port=8888
```
Then open the `http://127.0.0.1:8888/lab?...` link printed in your terminal.

---

## Using the notebook

Run cells top-to-bottom (`Shift + Enter`):

1. **Cells `0.1` & `0.2` (Setup):** Checks `ffmpeg` and your GPU, sets up isolated virtualenvs for `audio-separator` and Applio, and downloads the base RVC weights the first time. After that, these cells take ~1–2 seconds (still run them once whenever you restart the kernel).
2. **Cell `1.1` (Your voice clips):** Record **10–30 minutes** of yourself singing or speaking in a quiet room (`.wav`, `.mp3`, `.flac`, `.m4a`, or `.ogg`, no lyrics needed).
   - Locally, just drop your file(s) in `data/uploads/` and leave `CLIPS_FOLDER = ""` (or point `CLIPS_FOLDER` wherever your clips live).
   - On Colab, leave `CLIPS_FOLDER = ""` to upload from your browser.
   - Once your voice is trained, **skip Cell `1.1`** next time — re-running it resets `profile.json` back to `clips_ready`.
3. **Cell `2.1` (Train):** Trains your RVC v2 model and prints live epoch/batch progress.
   - `EPOCHS = 250`, `BATCH_SIZE = 16` (drop to `8` if you run out of VRAM), `CACHE_DATA_IN_GPU = True`.
   - On multi-GPU machines, `detect_best_gpu_index()` automatically picks the GPU with the most VRAM.
   - Checkpoints save every 25 epochs, so if training gets interrupted, re-running Cell `2.1` picks back up from the last checkpoint.
   - **You only train once per voice.** After it finishes, your model lives in `data/voices/<VOICE_ID>/model/`.
4. **Cell `3.1` (Generate a cover):** Paste a YouTube URL, set `TARGET_VOICE_ID` to your voice name, and run it.
   - `PITCH_SHIFT` (`0`): leave at `0` (or `±12` for an octave shift) — shifting by other values puts the vocal out of key with the band.
   - `INDEX_RATE` (`0.95`): how hard to pull the voice toward your training clips (`0.0`–`1.0`).
   - `PROTECT` (`0.05`): keeps original consonants/breaths (`0.0`–`0.5`). Lower values mean less of the original singer bleeding through.
   - `VOLUME_ENVELOPE` (`0.85`): blends your voice's natural volume envelope vs. the original singer's dynamics (`0.0`–`1.0`).
   - `LEAD_GAIN_DB` (`2.0`) & `INSTRUMENTAL_GAIN_DB` (`-1.5`): loudness is auto-matched to the original lead vocal first, then these trims are applied.
   - `ISOLATE_LEAD_VOCALS` (`True`): separates lead vocals from backing harmonies before converting.
5. **Cell `4.1` (Preview):** Plays `final.mp4` inline and shows where it's saved (`data/jobs/<job_id>/output/final.mp4`).

Next time you open the notebook to make another song with the same voice, you only need to run **`0.1` → `0.2` → `3.1` → `4.1`**.

---

## A few tips that actually make a difference

- **Sing dry with headphones.** Any background music or room echo bleeding into your mic hurts RVC quality more than anything else.
- **Give it range.** If you only record soft, low verses, loud high choruses will still sound a bit like the original singer. Mix in some louder belted phrases and higher sustained notes.
- **Test on a 3-minute song first.** Dial in `INDEX_RATE`, `PROTECT`, and `LEAD_GAIN_DB` before committing to a 1-hour video.
- **Don't overcook the epochs.** Around `200–250` epochs for 20–35 minutes of audio is usually the sweet spot. If `250e` ever sounds slightly metallic, Applio saves intermediate checkpoints every 25 epochs in `data/cache/applio/logs/<VOICE_ID>/` that you can swap in without retraining.
- **WSL2 speed tip:** If your repo is on `/mnt/c/...`, symlinking `.venvs/sep` and `.venvs/rvc` to folders under your WSL home directory makes installing PyTorch and Applio way faster.

---

## Where files go

Everything heavy stays inside gitignored `data/` (or Google Drive on Colab):

```text
data/
├── uploads/               # your local voice clips
├── voices/<voice_id>/     # prepared WAVs, profile.json, train.log, trained .pth + .index
├── jobs/<job_id>/         # downloaded video, chunk stems, job.json, output/final.mp4
└── cache/                 # Applio repo, RVC base weights, audio-separator models
```

---

## Dev & tests

```bash
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

See [AGENTS.md](AGENTS.md) for code conventions and the issue/PR workflow.

---

## Credits & responsible use

Powered by [Applio / RVC v2](https://github.com/IAHispano/Applio), [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) (BS-RoFormer, Mel-Band RoFormer Karaoke, HTDemucs), [yt-dlp](https://github.com/yt-dlp/yt-dlp), [FFmpeg](https://ffmpeg.org/), and [uv](https://docs.astral.sh/uv/).

Please only clone your own voice (or someone's voice with their clear permission), and keep generated covers for personal, non-commercial use in line with copyright law and YouTube's Terms of Service. Again, this project has no affiliation with Michael Bublé.
