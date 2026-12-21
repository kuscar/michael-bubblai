# AGENTS.md — michael-bubblai

Instructions and engineering standards for AI coding agents and contributors working on **michael-bubblai**.

---

## 1. Project Overview

**michael-bubblai** is a `uv`-managed Python library and single interactive **Jupyter Notebook** (`michael_bubblai.ipynb`) — runnable both **locally** and in **Google Colab** (GPU) — for cloning a user's voice and generating singing covers from YouTube links, including long-form (~1-hour) cozy fireplace compilations. It keeps the original YouTube video as the visual background, preserves the original song's instrumentals, backing vocals, and ambient sounds, and replaces **only the lead singer's voice** with the user's cloned singing voice.

### End-to-End User Experience
The workflow lives inside one clean, self-contained notebook (`michael_bubblai.ipynb`) backed by modular, tested Python code under `src/michael_bubblai/`:
1. **Environment Bootstrap & Storage:** Detects local `uv` vs. Google Colab. Stores data in local `data/` by default; when running on Google Colab, uses Google Drive when mounted and automatically falls back to local `data/`.
2. **Voice Profiles & Clips:** User creates a named voice profile and supplies one or more clean audio clips of their voice (5–10+ minutes total recommended).
3. **Model Training:** User trains a reusable **RVC v2** voice model (`.pth` weights + `.index` FAISS retrieval index) from their voice clips with live notebook progress.
4. **Song / Compilation Generation:** User pastes a **YouTube URL** (e.g., a 1-hour Michael Bublé fireplace compilation), selects a trained voice profile, adjusts simple controls (pitch shift in semitones, vocal/instrumental balance, chunk length), and runs the resumable pipeline:
   - Download video + audio from YouTube (`yt-dlp`).
   - Split media into the original muted video stream (`-c:v copy`) and uncompressed audio (`ffmpeg`).
   - Split long audio into overlapping chunks (with per-chunk disk checkpointing for resume safety).
   - Run **two-stage vocal isolation** via `audio-separator`:
     1. **BS-RoFormer** separates `all_vocals` from `instrumental`.
     2. **Lead vs. Backing (Karaoke) separation** isolates `lead_vocals` from `backing_vocals` so harmonies, choirs, and ambient/fireplace noise remain untouched.
   - Convert **only `lead_vocals`** into the user's cloned singing voice using the trained **RVC v2** model (preserving melody, timing, and lyrics).
   - Recombine `cloned_lead_vocals` + `backing_vocals` + `instrumental` with loudness balancing and clipping protection (`ffmpeg`).
   - Crossfade-stitch converted audio chunks and remux with the untouched original video stream (`-c:v copy`) into a playable/downloadable `.mp4`.

---

## 2. Core Agent Rules

1. **Ask, Don't Assume:** Whenever requirements, architecture trade-offs, external model choices, UX flows, or environment details are unclear or missing, **ask the user** before making assumptions.
2. **Issue-First Development:** Never start coding a feature, fix, refactor, or docs update without a corresponding GitHub Issue (see Section 3).
3. **Keep Changes Scoped:** One issue = one focused branch = one PR. Avoid bundling unrelated changes.
4. **Simplicity First:** No web server, JS build chain, or Docker layer—keep everything in clean `uv`-managed Python modules and one clear, Colab-compatible Jupyter Notebook.
5. **Respect Hardware & Disk:** Never commit audio/video media, model weights (`.pth`, `.ckpt`, `.onnx`, `.index`), datasets, or secrets to Git. Keep heavy data in gitignored runtime directories (`data/` or Google Drive).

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
- `build/2-uv-pyproject-skeleton`
- `feat/4-lead-vocal-separation`
- `fix/9-ffmpeg-audio-desync`
- `docs/8-colab-quickstart-readme`

### Step 3: Implement, Test, and Commit
- Write clean, tested code following Sections 5–8.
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
  - `build`: Changes to build system, packaging, or external dependencies
  - `ci`: Changes to CI/CD configuration and workflows
  - `chore`: Repository maintenance and tooling tasks not touching `src`/tests
  - `revert`: Reverts a previous commit
- **`(<scope>)`** (recommended) — affected subsystem/module:
  - `notebook` — `michael_bubblai.ipynb` cells, widgets, Colab/local UX
  - `config` — Pydantic settings and local/Drive storage path resolution
  - `state` — Voice profile metadata and resumable job/chunk state store
  - `yt` — YouTube downloading (`yt-dlp`)
  - `audio` — `ffmpeg` splitting, chunking, crossfade stitching, mixing, loudness
  - `separate` — Vocal/instrumental and lead/backing separation (`audio-separator`)
  - `rvc` — RVC v2 / Applio engine wrapper (general)
  - `train` — Voice dataset preprocessing, feature extraction, RVC model training, FAISS indexing
  - `infer` — Singing voice conversion inference
  - `video` — Video stream extraction and final audio+video muxing
  - `pipeline` — End-to-end orchestration and checkpoint resume logic
  - `deps` — `uv` / `pyproject.toml` / lockfile / dependency isolation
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
- **Breaking changes:** Add `!` after `<type>(<scope>)` (e.g., `feat(pipeline)!: ...`) and/or include a `BREAKING CHANGE: <details>` footer.
- **Reverts:** Header `revert: <original header>` and body `This reverts commit <full-or-short-sha>.`.

### Good Examples
```text
build(deps): scaffold uv pyproject, config, and test harness
fix(audio): preserve sample rate when crossfade-stitching chunks
feat(separate): add two-stage BS-RoFormer and karaoke lead isolation
feat(notebook): add Colab bootstrap and 1-hour cover generation cells
docs(readme): add Open in Colab link and local uv quickstart

Closes #12
```

---

## 5. Architecture & Tech Stack

### Core Stack
- **Language & Environment:** Python 3.11 managed via **`uv`** (`pyproject.toml`, `.python-version`, `uv.lock`). Compatible with both local `uv run jupyter lab` and **Google Colab** (CUDA T4/L4/A100 GPUs).
- **Interactive UI:** Single **Jupyter Notebook** (`michael_bubblai.ipynb`) at the repository root, using clean helper functions/widgets from `src/michael_bubblai/` and inline `IPython.display` audio/video previews.
- **Voice Cloning / Singing Voice Conversion Engine:** **RVC v2 via Applio core**
  - *Why:* High-fidelity singing voice conversion trained on 5–10+ minutes of user voice clips, with headless programmatic execution (`preprocess` → `extract` → `train` → `index` → `infer`).
  - *Defaults:* `rmvpe` pitch ($f_0$) extraction, `contentvec` embedder, 40kHz or 48kHz target sample rate, FAISS feature index retrieval.
  - *Modularity:* Wrap behind clean internal service interfaces (`VoiceTrainer`, `VoiceConverter`) so engine versions, dependency isolation (e.g., optional `uv` sub-venvs if Applio pins diverge from `audio-separator`), or parameters can evolve without rewriting pipeline or notebook code.
  - *(Note: Do **not** use NVIDIA Parakeet for voice cloning—Parakeet is an ASR speech-to-text model, not a singing voice conversion model.)*
- **Vocal / Instrumental & Lead Isolation:** **`audio-separator`**
  - Stage 1: **BS-RoFormer** (`model_bs_roformer_ep_317_sdr_12.9755.ckpt` default; optional HTDemucs fallback for lower-VRAM/CPU mode) splits mix into `all_vocals` + `instrumental`.
  - Stage 2: **Lead vs. Backing (Karaoke)** separation splits `all_vocals` into `lead_vocals` + `backing_vocals` so backing harmonies, choirs, and ambient/background noise stay untouched.
- **YouTube Download:** `yt-dlp` (invoked safely via Python API or subprocess argument list).
- **Audio & Video Processing:** `ffmpeg` / `ffprobe` (lossless video stream copy `-c:v copy`, WAV intermediate audio, overlapping chunking & crossfade stitching, loudness-balanced mixing).

### Storage, Chunking & Resume Semantics
- **Storage Resolution:**
  - Local runs write to `<repo>/data/` (`voices/`, `jobs/`, `cache/`).
  - Google Colab runs write to Google Drive (`/content/drive/MyDrive/michael-bubblai/`) when mounted, automatically falling back to local `data/` when Drive is not mounted.
- **Long-Form Video Reliability:** Long compilations (e.g., 1-hour videos) are split into bounded overlapping audio chunks (e.g., 5 minutes + 2s overlap) before separation and RVC inference. Each completed stage and chunk is recorded on disk so an interrupted run resumes cleanly without reprocessing finished chunks.
- **Lazy Model Caching:** Pretrained checkpoints (RVC v2 base weights, RMVPE, ContentVec, BS-RoFormer, karaoke model) download on first use into `<storage_root>/cache/`.

---

## 6. Processing Pipelines

### Pipeline A — Voice Profile & Model Training
1. **Create Profile & Prepare Clips:** Accept common audio formats (`.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`), validate duration/integrity via `ffprobe`, and convert to clean WAV files in `<storage_root>/voices/<voice_id>/raw/`.
2. **Preprocess Dataset:** Slice into clean training segments and normalize volume via RVC/Applio preprocessing.
3. **Feature Extraction:** Extract pitch ($f_0$) with **RMVPE** and speaker-independent acoustic features with **ContentVec**.
4. **Train RVC v2 Model:** Fine-tune from pretrained RVC v2 base weights with configurable epochs/batch size and progress reporting.
5. **Build FAISS Index:** Generate the `.index` retrieval file and register the completed model (`.pth` + `.index` + metadata) under `<storage_root>/voices/<voice_id>/model/`.

### Pipeline B — YouTube Cover & Compilation Generation
1. **Download (`yt-dlp`):** Validate URL format and download video + best audio into `<storage_root>/jobs/<job_id>/source/`.
2. **Split Video & Audio (`ffmpeg`):**
   - Extract muted video track (`video_only.mp4` via `-an -c:v copy`).
   - Extract uncompressed audio (`audio.wav`, 44.1kHz or 48kHz stereo PCM).
3. **Chunk Audio (`ffmpeg`):** Split `audio.wav` into overlapping segments (e.g., 300s chunks with 2s overlap) under `chunks/` for bounded VRAM usage and chunk-level resume.
4. **Two-Stage Vocal Isolation (`audio-separator`):**
   - Stage 1 (BS-RoFormer): `chunk.wav` → `all_vocals.wav` + `instrumental.wav`.
   - Stage 2 (Karaoke Lead/Backing): `all_vocals.wav` → `lead_vocals.wav` + `backing_vocals.wav`.
5. **Singing Voice Conversion (RVC v2 Inference):**
   - Convert **only `lead_vocals.wav`** using the selected voice profile's `.pth` and `.index` (`rmvpe`, defaults: `pitch=0`, `index_rate=0.95`, `rms_mix_rate=0.85`, `protect=0.05`).
   - Output `cloned_lead_vocals.wav`.
6. **Mix & Crossfade-Stitch (`ffmpeg`):**
   - Mix `cloned_lead_vocals.wav` + `backing_vocals.wav` + `instrumental.wav` per chunk (or crossfade-stitch full stems first, then mix) with configurable lead-vocal/accompaniment gain and clipping protection (limiter/loudness normalization) into `final_audio.wav`.
7. **Video Recombination (`ffmpeg`):**
   - Mux `video_only.mp4` (stream copy `-c:v copy`) + `final_audio.wav` (encoded AAC, `-c:a aac -b:a 192k`) with `-shortest` into `<storage_root>/jobs/<job_id>/output/final.mp4`.
8. **Deliver in Notebook:** Display inline audio/video player and final output path, with optional cleanup of intermediate chunk files.

---

## 7. Target Repository Structure

```text
michael-bubblai/
├── AGENTS.md                        # Agent & contributor instructions (this file)
├── CONTRIBUTING.md                  # Contributor guide
├── LICENSE                          # MIT License
├── README.md                        # "Open in Colab" badge, local uv quickstart, usage guide
├── SECURITY.md                      # Security & safe usage policy
├── pyproject.toml                   # uv dependencies, ruff, pytest configuration
├── .python-version                  # 3.11
├── .gitignore                       # Ignore data/, .venv/, .venvs/, caches, media, checkpoints
├── .github/                         # Issue & PR templates
├── michael_bubblai.ipynb            # Single interactive Colab & local Jupyter Notebook
├── src/
│   └── michael_bubblai/
│       ├── __init__.py
│       ├── bootstrap.py             # Environment checks, GPU selection, and ML venv setup
│       ├── config.py                # Pydantic settings & local/Google Drive StoragePaths
│       ├── state.py                 # Voice profile metadata & resumable job/chunk state (JSON)
│       ├── youtube.py               # URL validation & safe yt-dlp download wrapper
│       ├── media.py                 # ffprobe, video split, chunk/stitch, mix, mux helpers
│       ├── separator.py             # BS-RoFormer + lead/backing vocal isolation wrapper
│       ├── rvc_engine.py            # Applio / RVC v2 training & inference wrapper
│       └── pipeline.py              # End-to-end training & resumable cover orchestration
├── tests/                           # Fast CPU unit tests (mocking yt-dlp, ffmpeg, ML calls)
└── data/                            # Gitignored local runtime storage (voices/, jobs/, cache/)
```

---

## 8. Coding, Security & Quality Standards

- **Type Hints & Validation:** Use Python type annotations everywhere and Pydantic models for settings, inputs, voice metadata, and job checkpoints.
- **Formatting & Linting:** Use `uv run ruff check .` and `uv run ruff format --check .` (configured in `pyproject.toml`).
- **Safe Subprocess Calls:** Always pass argument lists (`["ffmpeg", "-i", str(src), ...]`) to `subprocess.run`. **Never** use `shell=True` with user-supplied input (URLs, filenames, voice names).
- **Path Safety:** Sanitize voice profile names, job IDs, and filenames; always resolve paths strictly inside `storage_root` to prevent path traversal.
- **Testing:**
  - Every new module/service must include `pytest` tests (`uv run pytest`).
  - Mock external network calls (`yt-dlp`), `ffmpeg`, and heavy GPU inference/training in unit tests so the suite runs quickly in CI and on CPU/macOS machines.
  - Clearly document manual local/Colab GPU smoke tests performed in each PR description.
- **Error Handling & Observability:** Capture stdout/stderr of `yt-dlp`, `ffmpeg`, separation, and RVC steps into per-job log files and surface clear, actionable error messages in notebook output.

---

## 9. Recommended Implementation Roadmap (Create Issues One by One)

When building out the project, break work into small, reviewable issues:
1. `docs(agents): align AGENTS.md with uv and Colab notebook architecture`
2. `build(deps): scaffold uv project, config, state store, and test harness`
3. `feat(yt): add YouTube downloader and ffmpeg split, chunk, mix, and mux helpers`
4. `feat(separate): integrate chunked, resumable two-stage lead-vocal separation`
5. `feat(rvc): integrate Applio RVC v2 training, FAISS indexing, and chunked inference`
6. `feat(pipeline): orchestrate resumable voice training and long-form cover jobs`
7. `feat(notebook): build interactive Colab and local uv notebook`
8. `docs(readme): document Colab quickstart, local uv setup, and usage`
