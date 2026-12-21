# Security Policy

## Reporting a Vulnerability

This project is not actively maintained or regularly updated. If you find a security issue, feel free to open a pull request with a fix (or open an issue describing the problem).

## Scope & Safe Usage

- All subprocess calls (`ffmpeg`, `ffprobe`, `yt-dlp`, `audio-separator`, Applio) must use argument lists (`shell=False`) and keep runtime files inside `storage_root`.
- Never commit private audio recordings, credentials, or model weights to the repository.
- Only clone your own voice or voices with explicit consent.
