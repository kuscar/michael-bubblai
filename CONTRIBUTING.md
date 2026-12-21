# Contributing

Contributions are welcome!

## Setup

```bash
git clone https://github.com/kuscar/michael-bubblai.git
cd michael-bubblai
uv sync --extra dev --extra notebook
```

## Workflow

1. Open an issue describing the bug or feature first.
2. Branch off `main` (for example `feat/25-my-change` or `fix/26-bug-slug`).
3. Make focused changes and add unit tests (mock `yt-dlp`, `ffmpeg`, and GPU ML calls so `pytest` stays fast on CPU).
4. Run checks before opening a PR:
   ```bash
   uv run ruff check .
   uv run ruff format --check .
   uv run pytest
   ```
5. Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat(scope): ...`, `fix(scope): ...`, `docs(scope): ...`) and link the issue (`Closes #<id>`) in your PR description.

Never commit audio/video files, model weights (`.pth`, `.ckpt`, `.index`), or anything inside `data/`. See [AGENTS.md](AGENTS.md) for full engineering guidelines.
