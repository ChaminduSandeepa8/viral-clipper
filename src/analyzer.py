import os 
from dotenv import load_dotenv
from google import genai
import json
from pathlib import Path
from google.genai import types
from ingest import parse_vtt

def find_viral_clip(transcript_text):

    if load_dotenv():

        api_key = os.getenv("GEMINI_API_KEY")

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
        response = client.models.generate_content(model="gemini-3.5-flash-lite",contents=prompt,config=types.GenerateContentConfig(response_mime_type="application/json"))
        return json.loads(response.text)
    
    else :
        print("env not found")
 
if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent 
    vtt_path = BASE_DIR / "work" / "sub.en.vtt" 
    lines = parse_vtt(vtt_path) 
    sample_text = "\n".join(lines[:300])
    clip = find_viral_clip(sample_text) 
    print(clip)