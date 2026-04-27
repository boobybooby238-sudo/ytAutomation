# YouTube Automation

YouTube Automation is a Python project that creates fact-style YouTube videos using AI-generated narration, Whisper transcription, stock media, and optional YouTube upload support.

## Features

- Generates narration audio
- Transcribes audio into timed scenes
- Finds matching stock videos and images
- Builds the final video automatically
- Exports scene metadata as JSON
- Supports optional YouTube upload with the user's own account

## Files

- `main.py` - full automation pipeline
- `hindi.py` - creates a video from an input audio file
- `.env.example` - sample environment variables
- `requirements.txt` - Python dependencies

## Requirements

- Python 3.10 or newer
- FFmpeg installed and added to PATH
- Gemini API key
- Pexels API key

## Installation

```bash
pip install -r requirements.txt
```

## Before you publish

- Do not upload `.env`, `token.json`, `credentials.json`, `client_secret*.json`, or the `.secrets/` folder.
- This repo already ignores those files in `.gitignore`.
- If you ever exposed `token.json` publicly, revoke that token in your Google account before sharing the project.

## Safe setup for new users

1. Clone the repo.
2. Copy `.env.example` to `.env`.
3. Add personal API keys to `.env`.
4. Put the user's Google OAuth client file at `.secrets/credentials.json`.
5. Keep `UPLOAD_TO_YOUTUBE=false` until everything is tested locally.
6. Set `YOUTUBE_PRIVACY_STATUS=private` or `unlisted` before enabling uploads.
7. Run the script. The first OAuth login will create `.secrets/token.json` on that machine only.

## Environment variables

- `GEMINI_API_KEY`: personal Gemini API key.
- `PEXELS_API_KEY`: personal Pexels API key.
- `UPLOAD_TO_YOUTUBE`: set to `true` only when ready to upload.
- `YOUTUBE_PRIVACY_STATUS`: `private`, `unlisted`, or `public`.
- `YOUTUBE_CREDENTIALS_FILE`: defaults to `.secrets/credentials.json`.
- `YOUTUBE_TOKEN_FILE`: defaults to `.secrets/token.json`.

## Notes

- The code does not contain a hardcoded personal YouTube channel URL.
- Upload links printed by the app are generated from the returned `video_id` after upload.
- Each user must authenticate with their own Google account on their own system.
