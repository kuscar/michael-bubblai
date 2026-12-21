# michael-bubblai

**Clone your own singing voice and turn any YouTube song — or 1-hour cozy Christmas fireplace compilation — into a full video cover sung by you.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kuscar/michael-bubblai/blob/main/michael_bubblai.ipynb)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![Managed by uv](https://img.shields.io/badge/managed%20by-uv-purple.svg)

---

## What It Is

**michael-bubblai** is a `uv`-managed Python library wrapped in a single interactive Jupyter Notebook ([`michael_bubblai.ipynb`](michael_bubblai.ipynb)) that runs both **locally** and in **Google Colab** — no web server, frontend build chain, or Docker required.

Provide clean recordings of your voice (no lyrics or transcripts needed) and paste a YouTube URL. It trains a reusable **RVC v2 (Applio)** singing voice model and produces a ready-to-play `.mp4` video where:

- **Only the lead singer's voice** is replaced with your cloned singing voice (preserving the original lyrics, melody, and timing).
- **Instrumentals, backing harmonies, choirs, and ambient sounds** (such as cozy fireplace crackling) remain untouched.
- **The original YouTube video stream** is preserved losslessly (`-c:v copy`).
- **Long-form (~1-hour) videos are resumable:** audio is processed in overlapping 5-minute chunks with on-disk checkpoints (`job.json`), so interrupted runs resume cleanly from the last completed chunk.

---

## How It Works

```mermaid
flowchart LR
    YT["YouTube URL"] --> DL["yt-dlp Download"]
    DL --> SPLIT["ffmpeg Split"]
    SPLIT -->|"-c:v copy"| VID["video_only.mp4"]
    SPLIT --> CHUNK["5-min Overlapping Chunks"]
    CHUNK --> S1["Stage 1: BS-RoFormer<br/>Vocals vs. Instrumental"]
    S1 --> INST["instrumental.wav"]
    S1 --> S2["Stage 2: Karaoke Model<br/>Lead vs. Backing"]
    S2 --> BACK["backing_vocals.wav"]
    S2 --> RVC["RVC v2 (Applio)<br/>Convert Lead Only"]
    RVC --> MIX["Auto Loudness Match + Mix<br/>with Clipping Protection"]
    BACK --> MIX
    INST --> MIX
    MIX --> STITCH["Crossfade Stitch"]
    STITCH --> MUX["ffmpeg Remux"]
    VID --> MUX
    MUX --> OUT["final.mp4"]
```

1. **Train Once (`Steps 1–2`):** Your voice clips (`.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`) are normalized, analyzed with **RMVPE** (pitch) and **ContentVec** (acoustic features), fine-tuned into an **RVC v2** model (`.pth`), and indexed with **FAISS** (`.index`).
2. **Reuse on Any Song (`Steps 3–4`):** Two-stage separation (`audio-separator`) isolates the lead singer from both the instruments and backing harmonies, converts only the lead vocal into your voice, auto-matches loudness against the original vocal, mixes everything cleanly with a limiter, stitches chunks with triangular crossfades, and remuxes onto the original video.

---

## Hardware & Runtime Expectations

| Environment | Support | Typical Training (250 epochs, ~20–30 min audio) | Cover Generation (3-min song / 1-hour video) |
| --- | --- | --- | --- |
| **Google Colab (T4 / L4 / A100)** | Recommended | ~20–45 min | ~2 min / ~35–45 min (resumable with Drive) |
| **Local NVIDIA CUDA GPU (8–24 GB)** | Recommended | ~15–40 min (auto-picks highest-VRAM GPU) | ~1–2 min / ~25–40 min |
| **Apple Silicon (MPS) / CPU** | Supported | Slower; lower `EPOCHS`/`BATCH_SIZE` | Works cleanly with automatic HTDemucs fallback |

---

## Quickstart

### Option 1: Google Colab (Easiest — No Local Setup)

1. Click the **Open In Colab** badge at the top of this page.
2. Select a GPU runtime: **Runtime → Change runtime type → T4 GPU** (or L4 / A100).
3. Run the cells top-to-bottom (`0.1` → `4.1`).
   - Keep `USE_GOOGLE_DRIVE = True` so your trained voice models, chunk checkpoints, and finished `.mp4` videos persist in `/content/drive/MyDrive/michael-bubblai/` (automatically falls back to local `data/` if Drive isn't mounted).

### Option 2: Local Setup with `uv` (Linux / macOS / Windows WSL2)

#### Prerequisites
- [`uv`](https://docs.astral.sh/uv/)
- `ffmpeg` and `ffprobe` on your `PATH`:
  - Ubuntu / WSL2: `sudo apt update && sudo apt install -y ffmpeg`
  - macOS: `brew install ffmpeg`

#### Install & Launch

**Linux / macOS:**
```bash
git clone https://github.com/kuscar/michael-bubblai.git
cd michael-bubblai
uv sync --extra notebook
uv run jupyter lab michael_bubblai.ipynb
```

**Windows (WSL2 Ubuntu — recommended for NVIDIA GPUs):**
Put the `uv` virtual environment on native WSL ext4 storage for fast package installs:
```bash
git clone https://github.com/kuscar/michael-bubblai.git
cd michael-bubblai
UV_PROJECT_ENVIRONMENT=$HOME/.venvs/michael-bubblai uv sync --extra notebook
UV_PROJECT_ENVIRONMENT=$HOME/.venvs/michael-bubblai uv run jupyter lab michael_bubblai.ipynb --no-browser --ip=127.0.0.1 --port=8888
```
Open the `http://127.0.0.1:8888/lab?...` URL printed in the terminal.

---

## Step-by-Step Guide (`michael_bubblai.ipynb`)

Run the cells top-to-bottom (`Shift + Enter`):

### Step 0 — Bootstrap & ML Engine Setup (`0.1` & `0.2`)
- **Cell `0.1`:** Detects local vs. Colab environment and mounts Google Drive (on Colab).
- **Cell `0.2`:** Verifies `ffmpeg`, `ffprobe`, and GPU status, installs isolated virtualenvs (`.venvs/sep` for `audio-separator` and `.venvs/rvc` for Applio), and downloads pretrained RVC base weights on first run.
- After the first run, everything is cached on disk and Cells `0.1`–`0.2` finish in ~1–2 seconds.

### Step 1 — Prepare Your Voice Clips (`1.1`)
- Gather **10–30 minutes** of clean, dry recordings of your voice (`.wav`, `.mp3`, `.flac`, `.m4a`, or `.ogg`). **No lyrics or transcripts needed.**
- **Local:** Drop one or more files into `data/uploads/` (picked up automatically when `CLIPS_FOLDER = ""`), or set `CLIPS_FOLDER` to any folder path.
- **Colab:** Leave `CLIPS_FOLDER = ""` to upload via the browser file picker, or point to a Google Drive folder.
- Set `VOICE_ID` (e.g. `"my_crooner_voice"`) and run Cell `1.1`.
- *Important:* Once your voice finishes training in Step 2, **skip Cell `1.1`** in future sessions (re-running it resets `profile.json` back to `clips_ready`).

### Step 2 — Train Your RVC v2 Voice Model (`2.1`)
- Defaults:
  - `EPOCHS = 250` *(sweet spot for ~20–35 min of audio; avoid overtraining past ~300 epochs)*
  - `BATCH_SIZE = 16` *(lower to `8` on 8–12 GB VRAM GPUs if needed)*
  - `SAMPLE_RATE = 40000` *(or `48000`)*
  - `GPU_ID = detect_best_gpu_index()` *(auto-selects the highest-VRAM GPU on multi-GPU systems)*
  - `CACHE_DATA_IN_GPU = True` *(caches training audio in VRAM for faster epochs)*
- Streams live `[1/4]`–`[4/4]` stage banners and epoch/batch progress directly in the cell output.
- Saves checkpoints every 25 epochs — if interrupted, re-running Cell `2.1` resumes automatically.
- Once complete, your reusable `.pth` and `.index` files are saved in `data/voices/<VOICE_ID>/model/`.

### Step 3 — Generate a YouTube Cover (`3.1`)
Set `YOUTUBE_URL` and `TARGET_VOICE_ID`, then tune any controls you need:

| Parameter | Default | Description |
| --- | --- | --- |
| `YOUTUBE_URL` | — | YouTube song or 1-hour compilation URL |
| `TARGET_VOICE_ID` | `"my_crooner_voice"` | Trained voice profile ID from Step 1–2 |
| `PITCH_SHIFT` | `0` | Semitone shift (`0` keeps original key; only `0`, `+12`, or `-12` stays in key with the untouched instrumental) |
| `INDEX_RATE` | `0.95` | Strength of FAISS voice retrieval (`0.0`–`1.0`; higher = stronger voice likeness) |
| `PROTECT` | `0.05` | Preserves original singer's voiceless consonants/breaths (`0.0`–`0.5`; lower = less original singer bleed) |
| `VOLUME_ENVELOPE` | `0.85` | Blends your model's natural envelope vs. the original singer's dynamics (`0.0`–`1.0`) |
| `ISOLATE_LEAD_VOCALS` | `True` | Separates lead vocals from backing harmonies/choirs before voice conversion |
| `LEAD_GAIN_DB` | `2.0` | Fine gain trim (dB) applied *after* automatic vocal loudness matching |
| `INSTRUMENTAL_GAIN_DB` | `-1.5` | Instrumental gain trim (dB) |
| `BACKING_GAIN_DB` | `0.0` | Backing vocal gain trim (dB) |
| `CHUNK_SECONDS` | `300` | Chunk size in seconds for bounded VRAM and resume checkpoints |
| `CLEANUP_INTERMEDIATE` | `False` | Remove intermediate WAVs/chunks once `final.mp4` is created |

### Step 4 — Preview & Find Your Video (`4.1`)
- Run Cell `4.1` to list saved voices/jobs and preview `final.mp4` inline.
- Final output path: `data/jobs/<job_id>/output/final.mp4` (or under `/content/drive/MyDrive/michael-bubblai/jobs/` on Colab).

> **Returning later?** Once your voice is trained, you only need to run **Cell `0.1` → `0.2` → `3.1` → `4.1`**.

---

## Tips for Best Voice Quality

- **Record dry with headphones:** Sing in a quiet room with minimal echo and zero backing music leaking into the microphone.
- **Record across your full pitch and dynamic range:** Include soft low verses, relaxed mid-range phrases, and louder, higher sustained chorus notes so RVC has real examples of your voice at peak intensity.
- **Test on a short song first:** Run a 2–3 minute track to dial in `INDEX_RATE`, `PROTECT`, and `LEAD_GAIN_DB` before running a 1-hour compilation.
- **Compare intermediate checkpoints if needed:** Applio saves `.pth` weights every 25 epochs under `data/cache/applio/logs/<VOICE_ID>/` if you want to compare an earlier checkpoint (near lowest generator loss) with the final epoch.

---

## FAQ & Troubleshooting

- **Do I need lyrics or transcripts?**
  No. RVC v2 learns vocal timbre directly from audio and automatically preserves the original YouTube song's lyrics, timing, and melody.
- **Will it retrain my voice every time I generate a new song?**
  No. Your trained `.pth` and `.index` are persisted under `data/voices/<VOICE_ID>/model/` and automatically reused whenever you run Cell `3.1`.
- **What if Colab disconnects halfway through a 1-hour compilation?**
  With Google Drive enabled, every finished 5-minute chunk is checkpointed in `job.json`. Re-run Cells `0.1`, `0.2`, and `3.1` with the same `YOUTUBE_URL` and `TARGET_VOICE_ID` to resume automatically.
- **Why do some loud/high chorus phrases still sound slightly like the original singer?**
  Increase `INDEX_RATE` toward `1.0`, lower `PROTECT` toward `0.0`, and make sure your training clips include louder/higher sung notes in that pitch range.
- **Slow ML installs on Windows WSL2?**
  Keep the project repo inside your WSL home directory (`~/michael-bubblai`), or symlink `.venvs/sep` and `.venvs/rvc` onto native WSL ext4 storage to avoid NTFS (`/mnt/c`) file I/O overhead.

---

## Storage Layout

All runtime data, media, models, and caches live in gitignored paths (`data/` locally or `/content/drive/MyDrive/michael-bubblai/` on Colab):

```text
data/
├── uploads/               # Drop local voice recording clips here
├── voices/<voice_id>/     # Normalized WAVs, profile.json, train.log, model (.pth + .index)
├── jobs/<job_id>/         # Source media, resumable chunk stems, job.json, output/final.mp4
└── cache/                 # Cached Applio checkout, RVC pretrained weights, audio-separator models
```

---

## Development & Tests

```bash
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

See [AGENTS.md](AGENTS.md) for architecture details, coding standards, and the Git/PR workflow.

---

## Credits

Built on top of open-source audio & ML projects:
- [Applio / RVC v2](https://github.com/IAHispano/Applio) for singing voice conversion and training
- [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) (BS-RoFormer, Mel-Band RoFormer Karaoke, HTDemucs) for two-stage lead vocal isolation
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) & [FFmpeg](https://ffmpeg.org/) for media download, chunking, mixing, and lossless remuxing
- [uv](https://docs.astral.sh/uv/) for fast, reproducible Python environment management

---

## Responsible Use & Legal Notice

Only train voice models on **your own voice** or on voices for which you have **explicit consent**. Generated covers are intended for personal, non-commercial use — please respect the copyrights of original artists, labels, and content creators as well as YouTube's Terms of Service.
