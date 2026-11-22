import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def sanitize_timestamp(timestamp):
    parts = timestamp.split(":")

    if len(parts) != 4:
        raise ValueError("Invalid timestamp format")

    time_part = ":".join(parts[:3])
    result = time_part + "." + parts[3]

    return result

def download_clip(url, clip):
    start_time = clip.get("start_time")
    end_time = clip.get("end_time")
    start_time = sanitize_timestamp(start_time)
    end_time = sanitize_timestamp(end_time)
    output_path = BASE_DIR / "work" / "raw_clip.mp4"
    section = f"*{start_time}-{end_time}"
    command = [
    "yt-dlp",
    "--merge-output-format",
    "mp4",
    "--download-sections",
    section,
    "-o",
    str(output_path),
    url
    ]
    subprocess.run(command, check=True)
    return output_path


def convert_video(input_path):
    converted_path = BASE_DIR / "work" / "converted_clip.mp4"
    command = ["ffmpeg", "-i", str(input_path), "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-c:a", "aac", "-b:a", "192k", str(converted_path)]
    subprocess.run(command,check=True)
    return converted_path

    