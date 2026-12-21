# Security Policy

## Reporting a Vulnerability

If you find a security issue (for example, command injection in media/yt-dlp wrappers, path traversal in storage handling, or unsafe deserialization), please do not open a public issue with exploit details.

Instead, report it privately using GitHub Security Advisories:
- Go to the repository's **Security** tab and click **Report a vulnerability**.

Include steps to reproduce, affected files/versions, and any suggested fix. You should get a response within a few days.

## Scope & Safe Usage

- All subprocess calls (`ffmpeg`, `ffprobe`, `yt-dlp`, `audio-separator`, Applio) must use argument lists (`shell=False`) and keep runtime files inside `storage_root`.
- Never commit private audio recordings, credentials, or model weights to the repository.
- Only clone your own voice or voices with explicit consent.
