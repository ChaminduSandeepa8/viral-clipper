import html
import re
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
TIMESTAMP_RE = re.compile(
    r"^(?:(\d{2}):)?(\d{2}):(\d{2})[.,]\d{3}\s+-->\s+(?:(\d{2}):)?(\d{2}):(\d{2})[.,]\d{3}"
)


def download_subtitles(url):
    """Downloads English subtitles (manual or auto-generated) as VTT into work/."""
    if not url or not isinstance(url, str):
        raise ValueError("A valid video URL is required")

    work_dir = BASE_DIR / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Clear previous subtitle files so a failed download never leaves stale data
    for old_sub in work_dir.glob("sub*.vtt"):
        old_sub.unlink()

    cmd = [
        "yt-dlp",
        "--no-playlist",
        "--skip-download",
        "--write-subs",
        "--write-auto-subs",
        "--sub-langs", "en",
        "--sub-format", "vtt",
        "-o", str(work_dir / "sub.%(ext)s"),
        url,
    ]
    subprocess.run(cmd, check=True)

    vtt_path = work_dir / "sub.en.vtt"
    if not vtt_path.exists():
        matches = sorted(work_dir.glob("sub*.vtt"))
        if not matches:
            raise FileNotFoundError("No English VTT subtitles found for this video")
        vtt_path = matches[0]

    return vtt_path


def get_video_info(url):
    """Fetches channel name and video title without downloading media."""
    if not url or not isinstance(url, str):
        raise ValueError("A valid video URL is required")

    cmd = [
        "yt-dlp",
        "--no-playlist",
        "--skip-download",
        "--print", "%(channel)s|||%(title)s",
        url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not lines or "|||" not in lines[-1]:
        raise ValueError(f"Unexpected yt-dlp metadata output: {result.stdout!r}")

    channel, title = lines[-1].split("|||", 1)
    return {
        "channel": channel.strip(),
        "title": title.strip(),
    }


def _format_cue_start(match):
    hours = match.group(1) or "00"
    minutes = match.group(2)
    seconds = match.group(3)
    return f"{hours}:{minutes}:{seconds}"


def parse_vtt(vtt_path):
    """Parses a VTT file into deduplicated '[HH:MM:SS] text' transcript lines."""
    path = Path(vtt_path)
    if not path.exists():
        raise FileNotFoundError(f"Subtitle file not found: {path}")

    text = path.read_text(encoding="utf-8")
    clean_lines = []
    current_ts = None
    last_spoken = None
    in_note_block = False

    for raw_line in text.splitlines():
        stripped = raw_line.strip()

        if not stripped:
            in_note_block = False
            continue

        if in_note_block:
            continue

        if stripped.startswith("NOTE"):
            in_note_block = True
            continue

        if stripped == "WEBVTT" or stripped.startswith(("Kind:", "Language:", "STYLE", "REGION")):
            continue

        ts_match = TIMESTAMP_RE.match(stripped)
        if ts_match:
            current_ts = _format_cue_start(ts_match)
            continue

        # Skip standalone numeric cue indices
        if stripped.isdigit():
            continue

        cleaned = re.sub(r"<[^>]+>", "", stripped)
        cleaned = html.unescape(cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned:
            continue

        # Skip rolling caption lines repeated across consecutive/10ms-flush cues
        if cleaned == last_spoken:
            continue

        last_spoken = cleaned
        entry = f"[{current_ts}] {cleaned}" if current_ts else cleaned
        clean_lines.append(entry)

    return clean_lines


if __name__ == "__main__":
    test_url = "https://www.youtube.com/watch?v=OIeLbmyraRQ"
    info = get_video_info(test_url)
    print(info)

    sub_path = download_subtitles(test_url)
    print("Saved:", sub_path)