import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

try:
    from src.ingest import parse_vtt
except ImportError:
    from ingest import parse_vtt

BASE_DIR = Path(__file__).resolve().parent.parent
REQUIRED_CLIP_KEYS = {"start_time", "end_time", "title", "caption", "hashtags"}


def _clean_json_text(raw_text):
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def find_viral_clip(transcript_text):
    """Uses Gemini API to pick the single best 30-50s viral clip from a transcript."""
    if not transcript_text or not transcript_text.strip():
        raise ValueError("Transcript text cannot be empty")

    # Load project-root .env regardless of CWD, while also allowing shell env vars
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found in .env or environment variables")

    client = genai.Client(api_key=api_key)
    prompt = f"""You are an expert viral YouTube Shorts & Instagram Reels clipping editor targeting Tier-1 English audiences (US/UK/CA/AU).

Analyze the timestamped transcript below and pick the SINGLE MOST VIRAL 30-to-50-second moment.
Prioritize:
- An instant 0-2 second hook (funny, shocking, rage, or emotional — no slow buildup)
- High retention and a strong punchline ending
- A curiosity-gap English title under 60 characters with 1 emoji
- A short caption ending with a question that makes viewers comment
- 5 niche-specific English hashtags

Return ONLY a valid JSON object with these exact keys:
{{
  "start_time": "HH:MM:SS",
  "end_time": "HH:MM:SS",
  "title": "string",
  "caption": "string",
  "hashtags": ["#tag1", "#tag2", "#tag3", "#tag4", "#tag5"]
}}

Transcript:
{transcript_text}
"""
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    if not response.text:
        raise RuntimeError("Gemini returned an empty response")

    data = json.loads(_clean_json_text(response.text))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object from Gemini, got {type(data).__name__}")

    missing = REQUIRED_CLIP_KEYS - data.keys()
    if missing:
        raise ValueError(f"Gemini JSON missing required keys: {sorted(missing)}")

    return data


if __name__ == "__main__":
    vtt_path = BASE_DIR / "work" / "sub.en.vtt"
    if not vtt_path.exists():
        raise FileNotFoundError(f"Run ingest.py first — missing {vtt_path}")

    lines = parse_vtt(vtt_path)
    sample_text = "\n".join(lines[:300])
    clip = find_viral_clip(sample_text)
    print(json.dumps(clip, indent=2, ensure_ascii=False))