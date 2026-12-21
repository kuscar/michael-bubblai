# michael-bubblai

**Clone your singing voice and turn any YouTube song — or 1-hour cozy Christmas fireplace compilation — into a cover sung by you.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kuscar/michael-bubblai/blob/main/michael_bubblai.ipynb)

---

## What It Is

**michael-bubblai** is a `uv`-managed Python library wrapped in a single interactive Jupyter Notebook ([`michael_bubblai.ipynb`](michael_bubblai.ipynb)) that runs both **locally** and on **Google Colab**.

Give it clean recordings of your voice (no lyrics or transcripts needed) and a YouTube link. It trains a reusable **RVC v2 (Applio)** singing voice model and outputs a full `.mp4` video where:

- **Only the lead singer's voice** is replaced with your cloned singing voice (preserving the original lyrics, melody, and timing).
- **Instrumentals, backing harmonies, choirs, and ambient sounds** (like fireplace crackling) stay untouched.
- **The original YouTube video stream** is preserved losslessly (`-c:v copy`).
- **Long-form (~1-hour) videos are resumable:** audio is processed in overlapping 5-minute chunks with per-chunk checkpoints (`job.json`), so interrupted runs resume cleanly without repeating finished chunks.

---

## How the Pipeline Works

1. **Voice Training (once per voice profile):**
   - Converts your audio clips (`.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`) into normalized training audio.
   - Extracts pitch (`rmvpe`) and speaker-independent acoustic embeddings (`contentvec`), trains an **RVC v2** model (`.pth`), and builds a **FAISS** retrieval index (`.index`).
2. **Cover Generation (reusable for any YouTube URL):**
   - Downloads the YouTube video via `yt-dlp` and splits out `video_only.mp4` (`-c:v copy`) and `audio.wav`.
   - Slices long audio into overlapping chunks (default 5 minutes with 2-second crossfade overlap).
   - Runs **two-stage vocal isolation** via `audio-separator`:
     1. **BS-RoFormer** (with **HTDemucs** fallback) separates `all_vocals` from `instrumental`.
     2. **Karaoke separation** isolates `lead_vocals` from `backing_vocals`.
   - Converts **only `lead_vocals`** into your voice with RVC v2.
   - Automatically matches converted vocal loudness to the original lead vocal, mixes `cloned_lead` + `backing_vocals` + `instrumental` with clipping protection, crossfade-stitches chunks, and remuxes onto the original video into `final.mp4`.

---

## Quickstart

### Option 1: Google Colab (Easiest — No Local GPU Needed)

1. Click the **Open In Colab** badge at the top of this page.
2. Enable a GPU runtime: **Runtime → Change runtime type → T4 GPU** (or L4 / A100).
3. Run the notebook cells top-to-bottom (`0.1` → `4.1`).
   - Leave `USE_GOOGLE_DRIVE = True` to save your trained voice models, resumable chunk checkpoints, and finished `.mp4` files persistently under `/content/drive/MyDrive/michael-bubblai/` (automatically falls back to local `data/` if Drive is not mounted).

### Option 2: Local Setup with `uv` (Linux / macOS / Windows WSL2)

#### Prerequisites
- [`uv`](https://docs.astral.sh/uv/)
- `ffmpeg` and `ffprobe` on your `PATH` (`sudo apt install ffmpeg` on Ubuntu/WSL2, `brew install ffmpeg` on macOS)
- NVIDIA CUDA GPU recommended for fast training and separation (Apple Silicon MPS and CPU also supported)

#### Install & Launch Jupyter Lab

**Linux / macOS:**
```bash
git clone https://github.com/kuscar/michael-bubblai.git
cd michael-bubblai
uv sync --extra notebook
uv run jupyter lab michael_bubblai.ipynb
```

**Windows (WSL2 Ubuntu — recommended for NVIDIA GPUs):**
Place the `uv` virtual environment on native WSL ext4 storage for fast package installs:
```bash
cd /mnt/c/path/to/michael-bubblai
UV_PROJECT_ENVIRONMENT=$HOME/.venvs/michael-bubblai uv sync --extra notebook
UV_PROJECT_ENVIRONMENT=$HOME/.venvs/michael-bubblai uv run jupyter lab michael_bubblai.ipynb --no-browser --ip=127.0.0.1 --port=8888
```
Then open the printed `http://127.0.0.1:8888/lab?...` URL in your browser.

---

## Step-by-Step User Guide (`michael_bubblai.ipynb`)

Run the cells top-to-bottom (`Shift + Enter`):

### Step 0 — Bootstrap & ML Engine Setup (`0.1` & `0.2`)
- **Cell `0.1`:** Detects local vs. Colab environment and optionally mounts Google Drive.
- **Cell `0.2`:** Checks `ffmpeg`, `ffprobe`, and GPU availability, provisions isolated virtualenvs (`.venvs/sep` for `audio-separator` and `.venvs/rvc` for Applio), and downloads pretrained base weights on first run.
- *Cached on disk:* After the first run, Cells `0.1` and `0.2` finish in ~1–2 seconds. Run them once whenever you start or restart the Jupyter kernel.

### Step 1 — Prepare Your Voice Clips (`1.1`)
- Record **10–30 minutes** of clean, dry audio of your voice (`.wav`, `.mp3`, `.flac`, `.m4a`, or `.ogg`). **No lyrics or transcripts are needed.**
- **Local:** Drop one or more audio files into `data/uploads/` (automatically detected when `CLIPS_FOLDER = ""`), or set `CLIPS_FOLDER` to any local folder path.
- **Colab:** Leave `CLIPS_FOLDER = ""` to upload clips via the browser picker, or point to a Google Drive folder.
- Set `VOICE_ID` (e.g. `"my_crooner_voice"`) and run Cell `1.1`.
- *Note:* Once your voice is trained in Step 2, **skip Cell `1.1`** in future sessions (re-running it resets `profile.json` back to `clips_ready`).

### Step 2 — Train Your RVC v2 Voice Model (`2.1`)
- Default settings:
  - `EPOCHS = 250` (sweet spot for ~20–35 minutes of audio; avoid pushing much higher or the voice can become metallic/overtrained)
  - `BATCH_SIZE = 16` (lower to `8` on 8–12 GB GPUs if needed)
  - `SAMPLE_RATE = 40000` (or `48000`)
  - `GPU_ID = detect_best_gpu_index()` (automatically selects the highest-VRAM NVIDIA GPU on multi-GPU machines)
  - `CACHE_DATA_IN_GPU = True` (loads the training dataset into GPU VRAM for faster epochs)
- Prints live `[1/4]`–`[4/4]` stage headers and epoch/batch progress every few seconds.
- Checkpoints save every 25 epochs — if interrupted, re-running Cell `2.1` resumes automatically from the latest checkpoint.
- Once finished, your reusable `.pth` model and `.index` file are saved under `data/voices/<VOICE_ID>/model/`. **You never need to retrain this voice for future songs.**

### Step 3 — Generate a YouTube Cover or 1-Hour Compilation (`3.1`)
Paste a YouTube link into `YOUTUBE_URL`, make sure `TARGET_VOICE_ID` matches your trained voice, and adjust controls as needed:

| Setting | Default | What it does |
| --- | --- | --- |
| `YOUTUBE_URL` | — | Any YouTube song or long-form compilation URL |
| `TARGET_VOICE_ID` | `"my_crooner_voice"` | Name of your trained voice profile |
| `PITCH_SHIFT` | `0` | Semitone shift (`0` keeps the original key; only `0`, `+12`, or `-12` stays in key with the untouched instrumental) |
| `INDEX_RATE` | `0.95` | How strongly to pull timbre/accent toward your voice index (`0.0`–`1.0`; higher = stronger likeness) |
| `PROTECT` | `0.05` | Preserves original singer's voiceless consonants/breaths (`0.0`–`0.5`; lower = less original singer bleed) |
| `VOLUME_ENVELOPE` | `0.85` | Blends your model's natural vocal envelope vs. the original singer's dynamics (`0.0`–`1.0`) |
| `ISOLATE_LEAD_VOCALS` | `True` | Separates lead vocals from backing harmonies/choirs so only the lead singer is converted |
| `LEAD_GAIN_DB` | `2.0` | Vocal trim in dB applied *after* automatic loudness matching to the original lead vocal |
| `INSTRUMENTAL_GAIN_DB` | `-1.5` | Instrumental trim in dB |
| `BACKING_GAIN_DB` | `0.0` | Backing vocals trim in dB |
| `CHUNK_SECONDS` | `300` | Chunk length in seconds for bounded VRAM and resume checkpoints |
| `CLEANUP_INTERMEDIATE` | `False` | Set `True` to remove intermediate source/chunk WAVs after `final.mp4` is created |

- If a long run is interrupted, re-running Cell `3.1` with the same `YOUTUBE_URL` and `TARGET_VOICE_ID` resumes from the last completed chunk.

### Step 4 — Preview & Export (`4.1`)
- Run Cell `4.1` to list saved voices/jobs and preview the output inline.
- Your finished video is saved at:
  ```text
  data/jobs/<job_id>/output/final.mp4
  ```

### Future Sessions (After Your Voice Is Trained)
Once your voice profile is trained, you only need to run:
**Cell `0.1` → Cell `0.2` → Cell `3.1` → Cell `4.1`**.

---

## Tips for Best Results

- **Record dry with headphones:** Sing or speak in a quiet room with no echo and no background music leaking into the microphone.
- **Cover a wide pitch & energy range:** Include soft low verses, relaxed mid-range lines, and louder/higher belted sustained vowels so RVC has real examples of your voice on big chorus notes.
- **Start with a short 2–3 minute song:** Verify your voice model, `INDEX_RATE`, `PROTECT`, and vocal gain before launching a 1-hour compilation.
- **Check intermediate checkpoints if needed:** Applio saves `.pth` checkpoints every 25 epochs in `data/cache/applio/logs/<VOICE_ID>/` if you ever want to compare an earlier epoch (e.g. near the lowest generator loss) against the final epoch.

---

## Storage Layout

All runtime data, media files, models, and caches live in gitignored directories (`data/` locally, or `/content/drive/MyDrive/michael-bubblai/` on Colab):

- `data/uploads/` — drop local voice recording clips here
- `data/voices/<voice_id>/` — normalized clips, training logs, `profile.json`, and trained `.pth`/`.index`
- `data/jobs/<job_id>/` — downloaded media, resumable chunk stems, `job.json`, `job.log`, and `output/final.mp4`
- `data/cache/` — cached Applio checkout, RVC base weights, and `audio-separator` checkpoints

---

## Development & Tests

```bash
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

See [AGENTS.md](AGENTS.md) for engineering standards, architecture notes, and the Git/PR workflow.
