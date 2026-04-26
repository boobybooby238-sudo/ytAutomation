# YT Automation

YT Automation is a Python project that automatically creates fact-style YouTube videos using AI-generated narration, Whisper transcription, and stock media.

## Features

- Generates narration audio
- Transcribes audio into timed scenes
- Finds matching stock videos and images
- Builds the final video automatically
- Exports scene metadata as JSON
- Optional YouTube upload support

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
