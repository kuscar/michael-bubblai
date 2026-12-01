# AGENTS.md — michael-bubblai

Instructions and engineering standards for AI coding agents and contributors working on **michael-bubblai**.

---

## 1. Project Overview

**michael-bubblai** is a local, Dockerized web application for cloning a user's voice and generating singing covers from YouTube links—keeping the original YouTube video as the visual background and the original song's melody and accompaniment, while replacing the original singer's vocals with the user's cloned singing voice.

### End-to-End User Experience
The web UI must stay **simple and local-first** (no CLI required for end users):
1. **Voice Profiles & Clips:** User creates a named voice profile and uploads one or more clean audio clips of their voice (5–10+ minutes total recommended).
2. **Model Training:** User clicks train to build a reusable **RVC v2** voice model (`.pth` weights + `.index` FAISS retrieval index) from their uploaded clips, with live progress feedback.
3. **Song Generation:** User pastes a **YouTube URL**, selects one of their trained voice profiles (with optional simple controls like pitch shift in semitones and vocal/instrumental mix level), and starts generation:
   - Download video + audio from YouTube (`yt-dlp`).
   - Split media into the original video stream (visual background) and audio track (`ffmpeg`).
   - Separate the audio track into **vocals** and **instrumental** stems (**BS-RoFormer** via `audio-separator`).
   - Convert the isolated vocals into the user's cloned singing voice using the trained **RVC v2** model (preserving melody, timing, and lyrics).
   - Mix the cloned vocals back with the original instrumental track.
   - Recombine the new mixed audio with the original YouTube video track (`ffmpeg`) to produce a playable/downloadable `.mp4`.

---

## 2. Core Agent Rules

1. **Ask, Don't Assume:** Whenever requirements, architecture trade-offs, external model choices, UI flows, or environment details are unclear or missing, **ask the user** before making assumptions.
2. **Issue-First Development:** Never start coding a feature, fix, refactor, or docs update without a corresponding GitHub Issue (see Section 3).
3. **Keep Changes Scoped:** One issue = one focused branch = one PR. Avoid bundling unrelated changes.
4. **Local Simplicity First:** Prefer straightforward, maintainable Python/FastAPI/HTMX solutions over over-engineered microservices, heavy JS build chains, or unnecessary external infrastructure.
5. **Respect Hardware & Disk:** Never commit audio/video media, model weights (`.pth`, `.ckpt`, `.onnx`, `.index`), datasets, or secrets to Git. Keep heavy data in mounted/gitignored directories (`data/`, `models/`).

---

## 3. Git, Issue & Pull Request Workflow (Mandatory)

All work after initial bootstrap **must** follow this exact lifecycle:

### Step 1: Create a GitHub Issue
Before writing code, open a GitHub issue describing the goal, scope, and acceptance criteria:
```bash
gh issue create --title "<concise title>" --body "<problem, scope, acceptance criteria>"
```
> If `gh` CLI is not installed or not authenticated in your environment, stop and ask the user to set up `gh` (or confirm how they want the issue/PR created) rather than skipping the workflow or pushing directly to `main`.

### Step 2: Sync `main` and Create a Branch
Always branch off an up-to-date `main`:
```bash
git checkout main
git pull --ff-only origin main
git checkout -b <type>/<issue-number>-<short-kebab-slug>
```
**Branch naming examples:**
- `feat/1-docker-fastapi-skeleton`
- `feat/4-rvc-training-pipeline`
- `fix/9-ffmpeg-audio-desync`
- `docs/12-docker-gpu-setup`

### Step 3: Implement, Test, and Commit
- Write clean, tested code following Sections 5–7.
- Make atomic commits using the **Google / Angular Open-Source Commit Convention** (Section 4).
- Push the branch to `origin`:
  ```bash
  git push -u origin <branch-name>
  ```

### Step 4: Open a Pull Request
Open a PR targeting `main` that links and auto-closes the issue:
```bash
gh pr create \
  --base main \
  --title "<type>(<scope>): <short description>" \
  --body "Closes #<issue-number>

## Summary
- ...

## Verification
- ..."
```

### Step 5: Merge & Delete Branch
Once checks pass and the PR is approved/ready to merge:
- Merge the PR and **delete the remote branch**:
  ```bash
  gh pr merge <pr-number> --squash --delete-branch
  ```
  *(Use `--squash` or the repo's configured merge strategy so commit history stays clean and follows the commit convention.)*
- Sync local `main` and **delete the local branch**:
  ```bash
  git checkout main
  git pull --ff-only origin main
  git branch -d <branch-name>
  ```
- Prune stale remote-tracking refs when needed: `git fetch --prune`.

**Never commit or push directly to `main`.**

---

## 4. Commit Message Convention (Google / Angular Open-Source Style)

All commit messages (and squash-merge PR titles) must follow the **Google / Angular Commit Message Guidelines** (Conventional Commits):

```text
<type>(<scope>): <subject>

[optional body]

[optional footer(s)]
```

### Header Rules
- **Max length:** Keep the header line **≤ 100 characters** (ideally ≤ 72).
- **`<type>`** (required) — must be one of:
  - `feat`: A new feature
  - `fix`: A bug fix
  - `docs`: Documentation-only changes
  - `style`: Formatting/whitespace/linting changes that do not affect code behavior
  - `refactor`: Code restructuring that neither fixes a bug nor adds a feature
  - `perf`: A change that improves performance
  - `test`: Adding or updating tests
  - `build`: Changes to build system, Dockerfiles, or external dependencies
  - `ci`: Changes to CI/CD configuration and workflows
  - `chore`: Repository maintenance and tooling tasks not touching `src`/tests
  - `revert`: Reverts a previous commit
- **`(<scope>)`** (recommended) — affected subsystem/module:
  - `web` — HTML/HTMX templates, static assets, web routes
  - `api` — FastAPI endpoints, schemas, validation
  - `yt` — YouTube downloading (`yt-dlp`)
  - `audio` — `ffmpeg` splitting, mixing, normalization, loudness
  - `separate` — Vocal/instrumental separation (BS-RoFormer / `audio-separator`)
  - `rvc` — RVC v2 / Applio engine wrapper (general)
  - `train` — Voice dataset preprocessing, feature extraction, RVC model training, FAISS indexing
  - `infer` — Singing voice conversion inference
  - `video` — Video stream extraction and final audio+video muxing
  - `jobs` — Background task queue, worker orchestration, progress streaming
  - `docker` — `Dockerfile`, `docker-compose.yml`, NVIDIA GPU config
  - `deps` — Python dependency lockfiles / `pyproject.toml`
  - `docs` — `README.md`, `AGENTS.md`, guides
  - `ci` — GitHub Actions / automation
- **`<subject>`** (required):
  - Use **imperative, present tense** (`add`, `fix`, `change` — not `added` or `adds`).
  - Start with a **lowercase** letter.
  - **No trailing period** (`.`).

### Body & Footer Rules
- Separate body and footer from the header with a blank line; wrap lines at ~100 characters.
- Explain *what* changed and *why* (not line-by-line *how*).
- Reference or close issues in the footer: `Closes #14`, `Fixes #22`, `Refs #7`.
- **Breaking changes:** Add `!` after `<type>(<scope>)` (e.g., `feat(api)!: ...`) and/or include a `BREAKING CHANGE: <details>` footer.
- **Reverts:** Header `revert: <original header>` and body `This reverts commit <full-or-short-sha>.`.

### Good Examples
```text
feat(web): add voice profile upload form with progress indicator
fix(audio): preserve original sample rate when mixing cloned vocals
feat(train): integrate Applio RVC v2 preprocessing and RMVPE extraction
build(docker): configure NVIDIA CUDA GPU passthrough in docker compose
docs(readme): document local docker compose quickstart

Closes #12
```

---

## 5. Architecture & Tech Stack

### Core Stack
- **Language:** Python 3.11+
- **Web App:** **FastAPI** + **Jinja2** templates + **HTMX** (lightweight server-rendered UI with live job status polling or SSE; no Node/bundler required).
- **Voice Cloning / Singing Voice Conversion Engine:** **RVC v2 via Applio core**
  - *Why:* Supports high-fidelity singing voice conversion trained on 5–10+ minutes of user voice clips, with headless programmatic CLI/Python execution (`preprocess` → `extract` → `train` → `create-index` → `infer`).
  - *Defaults:* `rmvpe` pitch ($f_0$) extraction, `contentvec` embedder, 40kHz or 48kHz target sample rate, FAISS feature index retrieval.
  - *Modularity:* Wrap the engine behind clean internal service interfaces (`VoiceTrainer`, `VoiceConverter`) so model versions/parameters can be upgraded cleanly without rewriting web or pipeline code.
  - *(Note: Do **not** use NVIDIA Parakeet for voice cloning—Parakeet is an ASR speech-to-text model, not a singing voice conversion model.)*
- **Vocal / Instrumental Separation:** **BS-RoFormer** via `audio-separator` (SOTA vocal isolation; optional fallback to HTDemucs for lower-VRAM/CPU mode).
- **YouTube Download:** `yt-dlp` (invoked safely via Python API or subprocess argument list).
- **Audio & Video Processing:** `ffmpeg` / `ffprobe` (lossless video stream extraction/remuxing with `-c:v copy`, WAV/FLAC intermediate audio, loudness-balanced vocal+instrumental mixing).
- **Containerization:** **Docker Compose**
  - GPU-first configuration using **NVIDIA Container Toolkit** (`deploy.resources.reservations.devices` for CUDA GPUs).
  - Persistent volumes for uploaded voice clips, trained models (`.pth` + `.index`), model caches (HuggingFace / BS-RoFormer / RVC pretrained base checkpoints), and generated `.mp4` outputs.
  - Optional CPU profile for non-GPU testing (note: RVC training practically requires an NVIDIA GPU).

### Job Execution & Concurrency
- Heavy tasks (**model training**, **vocal separation**, **RVC inference**) must run asynchronously outside FastAPI request handlers (e.g., background worker queue with job state persisted to SQLite or JSON on disk).
- **Serialize GPU jobs** (concurrency = 1 GPU job at a time by default) to prevent CUDA out-of-memory errors, while exposing real-time status, current pipeline step, and logs to the web UI.

---

## 6. Processing Pipelines

### Pipeline A — Voice Profile & Model Training
1. **Create Profile & Upload Clips:** Accept common audio formats (`.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`), validate duration/integrity via `ffprobe`, and convert to clean mono/stereo WAV in `data/voices/<voice_id>/raw/`.
2. **Preprocess Dataset:** Slice into clean training segments and normalize volume via RVC/Applio preprocessing.
3. **Feature Extraction:** Extract pitch ($f_0$) with **RMVPE** and speaker-independent acoustic features with **ContentVec**.
4. **Train RVC v2 Model:** Fine-tune from pretrained RVC v2 base weights with configurable epochs/batch size (sensible defaults for local NVIDIA GPUs) and progress reporting.
5. **Build FAISS Index:** Generate the `.index` retrieval file and register the completed model (`.pth` + `.index` + metadata) under `data/voices/<voice_id>/model/`.

### Pipeline B — YouTube Cover & Video Generation
1. **Download (`yt-dlp`):** Download the YouTube URL (video + best audio) into `data/jobs/<job_id>/source/`. Validate URL format before invoking `yt-dlp`.
2. **Split Video & Audio (`ffmpeg`):**
   - Extract muted video track (`video_only.mp4` via `-an -c:v copy`).
   - Extract uncompressed audio (`audio.wav`, 44.1kHz or 48kHz stereo PCM).
3. **Vocal Separation (`audio-separator` / BS-RoFormer):**
   - Split `audio.wav` into `vocals.wav` and `instrumental.wav`.
4. **Singing Voice Conversion (RVC v2 Inference):**
   - Convert `vocals.wav` using the selected voice profile's `.pth` and `.index` with RMVPE pitch extraction and user-configurable parameters (default: `pitch=0`, `index_rate=0.7`, `rms_mix_rate=0.25`, `protect=0.33`).
   - Output `cloned_vocals.wav`.
5. **Audio Mixing (`ffmpeg`):**
   - Align lengths/sample rates and mix `cloned_vocals.wav` + `instrumental.wav` with configurable vocal/instrumental gain and clipping protection (limiter/loudness normalization) into `final_audio.wav`.
6. **Video Recombination (`ffmpeg`):**
   - Mux `video_only.mp4` (stream copy `-c:v copy`) + `final_audio.wav` (encoded AAC, e.g., `-c:a aac -b:a 192k`) with `-shortest` into `data/jobs/<job_id>/output/final.mp4`.
7. **Deliver to User:** Surface HTML5 video player + download link in the web UI, plus optional cleanup of intermediate files.

---

## 7. Target Repository Structure

Organize code cleanly as features are implemented:

```text
michael-bubblai/
├── AGENTS.md                  # Agent & contributor instructions (this file)
├── README.md                  # User-facing overview & Docker quickstart
├── docker-compose.yml         # Main GPU-enabled Compose stack (+ optional CPU profile)
├── Dockerfile                 # App + ML runtime image (Python, ffmpeg, CUDA PyTorch, Applio/RVC, audio-separator)
├── pyproject.toml             # Dependencies, ruff, pytest configuration
├── .gitignore                 # Ignore data/, models/, caches, .env, __pycache__, etc.
├── app/
│   ├── main.py                # FastAPI entrypoint
│   ├── config.py              # Pydantic settings (paths, GPU device, defaults)
│   ├── db.py                  # Lightweight state store (SQLite) for voices & jobs
│   ├── api/                   # JSON & HTMX routes (voices, training, jobs, downloads)
│   ├── services/
│   │   ├── youtube.py         # yt-dlp download wrapper
│   │   ├── media.py           # ffmpeg split, audio mix, video mux helpers
│   │   ├── separator.py       # BS-RoFormer / audio-separator wrapper
│   │   ├── rvc_engine.py      # Applio / RVC v2 training & inference wrapper
│   │   └── pipeline.py        # End-to-end orchestration for training & song jobs
│   ├── workers/
│   │   └── runner.py          # Single-GPU async/thread job queue runner
│   ├── templates/             # Jinja2 + HTMX views
│   └── static/                # Minimal CSS / JS
├── tests/                     # Unit & API tests (mocking GPU/yt-dlp/ffmpeg calls)
└── data/                      # Gitignored runtime storage (mounted volume in Docker)
    ├── voices/                # Uploaded clips & trained models per voice profile
    ├── jobs/                  # Per-job downloads, stems, and final .mp4 outputs
    └── cache/                 # Downloaded pretrained checkpoints (RVC base, BS-RoFormer, RMVPE, ContentVec)
```

---

## 8. Coding, Security & Quality Standards

- **Type Hints & Validation:** Use Python type annotations everywhere and Pydantic models for API inputs, config, and job metadata.
- **Formatting & Linting:** Use `ruff check` and `ruff format` (configured in `pyproject.toml`).
- **Safe Subprocess Calls:** Always pass argument lists (`["ffmpeg", "-i", str(src), ...]`) to `subprocess.run` / `asyncio.create_subprocess_exec`. **Never** use `shell=True` with user-supplied input (URLs, filenames, voice names).
- **Path Safety:** Sanitize voice profile names and uploaded filenames; always resolve paths strictly inside `DATA_DIR` to prevent path traversal.
- **Testing:**
  - Every new service/endpoint should include `pytest` tests.
  - Mock external network calls (`yt-dlp`), `ffmpeg`, and heavy GPU inference/training in unit tests so the test suite runs quickly in CI and on CPU machines.
  - Clearly document manual GPU/Docker smoke tests performed in each PR description.
- **Error Handling & Observability:** Capture stdout/stderr of `yt-dlp`, `ffmpeg`, separation, and RVC steps into per-job log files and surface clear, actionable error messages in the web UI.

---

## 9. Recommended Implementation Roadmap (Create Issues One by One)

When building out the project, break work into small, reviewable issues:
1. `build(docker): scaffold FastAPI app, pyproject.toml, and GPU Docker Compose setup`
2. `feat(web): add voice profile management and audio clip upload UI`
3. `feat(train): integrate Applio RVC v2 preprocessing, training, and FAISS indexing`
4. `feat(yt): implement YouTube download and ffmpeg video/audio splitting`
5. `feat(separate): integrate BS-RoFormer vocal and instrumental separation`
6. `feat(infer): implement RVC v2 singing conversion, audio mixing, and video remuxing`
7. `feat(web): add end-to-end song generation UI with live progress, preview, and download`
8. `docs(readme): write setup, GPU requirements, and usage guide`
