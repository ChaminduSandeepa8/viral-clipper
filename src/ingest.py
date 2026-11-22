import subprocess
from pathlib import Path
import re

def download_subtitles(url):
    BASE_DIR = Path(__file__).resolve().parent.parent
    work_dir = BASE_DIR / "work"
    work_dir.mkdir(exist_ok=True)
    cmd = ["yt-dlp", "--no-playlist", "--skip-download", "--write-auto-subs", "--sub-lang", "en", "--sub-format", "vtt", "-o", str(work_dir / "sub.%(ext)s"), url]
    result = subprocess.run(cmd,check=True)
    return work_dir / "sub.en.vtt"

def get_video_info(url):
    cmd = ["yt-dlp","--no-playlist", "--skip-download", "--print", "%(channel)s|||%(title)s", url]
    result = subprocess.run(cmd, capture_output=True, text=True,check=True)
    channel_title_list = result.stdout.strip().split("|||")
    return {
        "channel":channel_title_list[0],
        "title":channel_title_list[1]
            }

def parse_vtt(vtt_path):
    text = vtt_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    clean_lines = []
    for line in lines:
        line = re.sub(r"<[^>]+>", "", line).strip()

        if line and (not clean_lines or clean_lines[-1] != line):
            clean_lines.append(line)
    return clean_lines
        
if __name__ == "__main__":
    info = get_video_info("https://www.youtube.com/watch?v=OIeLbmyraRQ")
    print(info)

    sub_path = download_subtitles("https://www.youtube.com/watch?v=OIeLbmyraRQ")
    print("Saved:", sub_path)