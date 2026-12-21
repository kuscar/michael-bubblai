# michael-bubblai

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kuscar/michael-bubblai/blob/main/michael_bubblai.ipynb)

Clone your own voice and sing over any YouTube song (for example, a 1-hour Christmas fireplace video) while keeping the original video, instruments, backing vocals, and fireplace sounds intact.

*Disclaimer: This is an independent project and is not affiliated with, endorsed by, or connected to Michael Bublé in any way. The name is just a pun.*

## What it does

Everything runs from one Jupyter notebook ([`michael_bubblai.ipynb`](michael_bubblai.ipynb)) backed by Python code in `src/michael_bubblai/`.

1. **Train your voice once:** Feed in 10 to 30 minutes of clean audio of your voice (no lyrics needed). It trains an RVC v2 (Applio) voice model and saves the `.pth` and `.index` files.
2. **Generate covers from YouTube:** Paste a YouTube link. It downloads the video (`yt-dlp`), splits audio into resumable 5-minute chunks, separates vocals from the band (BS-RoFormer) and lead vocals from backing vocals (karaoke model), converts only the lead vocal to your voice, auto-matches vocal loudness, mixes everything back together, and remuxes onto the original video (`-c:v copy`).

## Quickstart

### Google Colab (easiest)

1. Click **Open In Colab** above.
2. Switch to a GPU runtime (`Runtime -> Change runtime type -> T4 GPU`).
3. Run the cells top to bottom (`0.1` to `4.1`). Keep `USE_GOOGLE_DRIVE = True` if you want models and 1-hour video checkpoints saved to Drive.

### Local (`uv`)

Requires [`uv`](https://docs.astral.sh/uv/) and `ffmpeg` / `ffprobe` (`sudo apt install ffmpeg` or `brew install ffmpeg`). An NVIDIA GPU is recommended.

```bash
git clone https://github.com/kuscar/michael-bubblai.git
cd michael-bubblai
uv sync --extra notebook
uv run jupyter lab michael_bubblai.ipynb
```

On Windows with WSL2 (Ubuntu), keep the venv on Linux ext4 so installs stay fast:

```bash
UV_PROJECT_ENVIRONMENT=$HOME/.venvs/michael-bubblai uv sync --extra notebook
UV_PROJECT_ENVIRONMENT=$HOME/.venvs/michael-bubblai uv run jupyter lab michael_bubblai.ipynb --no-browser --ip=127.0.0.1 --port=8888
```

## Running the notebook

- **Cells `0.1` & `0.2`:** Sets up the environment, isolated ML venvs (`audio-separator` + Applio), and base RVC weights. Cached after the first run.
- **Cell `1.1`:** Prepares your voice clips (`.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`). Drop files into `data/uploads/` locally (or upload via browser on Colab). Skip this cell once your voice is trained.
- **Cell `2.1`:** Trains the RVC v2 model with live epoch/batch output. Auto-picks your highest-VRAM GPU and saves checkpoints every 25 epochs (resumes automatically if stopped). Default: `EPOCHS = 250`, `BATCH_SIZE = 16`.
- **Cell `3.1`:** Generates the cover from `YOUTUBE_URL`. Long videos resume from the last finished chunk if interrupted.
  - `PITCH_SHIFT` (`0`): keep at `0`, `+12`, or `-12` to stay in key with the band.
  - `INDEX_RATE` (`0.95`), `PROTECT` (`0.05`), `VOLUME_ENVELOPE` (`0.85`): control how strongly it locks onto your voice vs. the original singer.
  - `LEAD_GAIN_DB` (`2.0`), `INSTRUMENTAL_GAIN_DB` (`-1.5`): fine mix trims applied after automatic vocal loudness matching.
- **Cell `4.1`:** Previews the output video (`data/jobs/<job_id>/output/final.mp4`).

After your voice is trained once, future songs only need cells `0.1 -> 0.2 -> 3.1 -> 4.1`.

## Recording tips

- Record dry with headphones in a quiet room (no background music or echo leaking into the mic).
- Include low, mid, and louder high singing notes so chorus belts sound like you.
- Test on a short 3-minute song first before running a 1-hour compilation.

## Dev & tests

```bash
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## Credits & responsible use

Uses [Applio / RVC v2](https://github.com/IAHispano/Applio), [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator), [yt-dlp](https://github.com/yt-dlp/yt-dlp), [FFmpeg](https://ffmpeg.org/), and [uv](https://docs.astral.sh/uv/).

Only train on your own voice (or with explicit permission), and keep covers for personal, non-commercial use.

## License

[MIT](LICENSE)
