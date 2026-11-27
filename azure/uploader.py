import argparse
import json
import os
from pathlib import Path
import time

from dotenv import load_dotenv
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
import requests

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DEFAULT_QUEUE_DIR = Path(os.getenv("AZURE_QUEUE_DIR", str(Path.home() / "queue"))).expanduser()
YOUTUBE_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
GRAPH_API_BASE = "https://graph.facebook.com/v21.0"


def find_next_queued_clip(queue_dir):
    """Returns oldest (mp4_path, json_path) pair in queue_dir (FIFO), or None."""
    qdir = Path(queue_dir)
    if not qdir.exists():
        return None

    for mp4 in sorted(qdir.glob("*.mp4"), key=lambda p: p.stat().st_mtime):
        meta_path = mp4.with_suffix(".json")
        if meta_path.exists():
            return mp4, meta_path
    return None


def build_youtube_payload(metadata):
    """Formats title, description, tags, and Shorts metadata for YouTube Data API v3."""
    title = str(metadata.get("title") or "Viral Moment #Shorts").strip()
    if "#shorts" not in title.lower():
        if len(title) <= 91:
            title = f"{title} #Shorts"
        else:
            title = title[:99]

    caption = str(metadata.get("caption") or "").strip()
    hashtags = [str(h).strip() for h in (metadata.get("hashtags") or []) if str(h).strip()]
    if "#Shorts" not in hashtags and "#shorts" not in [h.lower() for h in hashtags]:
        hashtags.append("#Shorts")

    description_parts = [p for p in (caption, " ".join(hashtags)) if p]
    return {
        "snippet": {
            "title": title[:100],
            "description": "\n\n".join(description_parts),
            "tags": [h.lstrip("#") for h in hashtags],
            "categoryId": "24",  # Entertainment (works for gaming/podcast/shorts)
        },
        "status": {
            "privacyStatus": os.getenv("YOUTUBE_PRIVACY", "public"),
            "selfDeclaredMadeForKids": False,
        },
    }


def upload_to_youtube(mp4_path, metadata, token_path):
    """Uploads a Short via YouTube Data API v3 using stored OAuth2 refresh token."""
    tpath = Path(token_path)
    if not tpath.exists():
        raise FileNotFoundError(
            f"YouTube token file missing: {tpath}. Run azure/auth_youtube.py locally first."
        )

    creds = Credentials.from_authorized_user_file(str(tpath), YOUTUBE_SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        tpath.write_text(creds.to_json(), encoding="utf-8")

    youtube = build("youtube", "v3", credentials=creds)
    body = build_youtube_payload(metadata)
    media = MediaFileUpload(str(mp4_path), chunksize=4 * 1024 * 1024, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        _, response = request.next_chunk()
    return response.get("id")


def upload_to_instagram_reels(public_video_url, metadata, ig_user_id, access_token):
    """Publishes a Reel via official Meta Instagram Graph API (requires public video URL)."""
    caption = str(metadata.get("caption") or metadata.get("title") or "").strip()
    hashtags = " ".join(str(h).strip() for h in (metadata.get("hashtags") or []) if str(h).strip())
    full_caption = f"{caption}\n\n{hashtags}".strip()

    # Step 1: Create Reels media container
    create_resp = requests.post(
        f"{GRAPH_API_BASE}/{ig_user_id}/media",
        data={
            "media_type": "REELS",
            "video_url": public_video_url,
            "caption": full_caption,
            "share_to_feed": "true",
            "access_token": access_token,
        },
        timeout=30,
    )
    create_resp.raise_for_status()
    creation_id = create_resp.json()["id"]

    # Step 2: Poll container processing until FINISHED
    for _ in range(24):
        status_resp = requests.get(
            f"{GRAPH_API_BASE}/{creation_id}",
            params={"fields": "status_code", "access_token": access_token},
            timeout=15,
        )
        status_resp.raise_for_status()
        status = status_resp.json().get("status_code")
        if status == "FINISHED":
            break
        if status == "ERROR":
            raise RuntimeError(f"Instagram container processing failed: {status_resp.json()}")
        time.sleep(5)
    else:
        raise TimeoutError("Timed out waiting for Instagram Reels container processing")

    # Step 3: Publish Reel
    pub_resp = requests.post(
        f"{GRAPH_API_BASE}/{ig_user_id}/media_publish",
        data={"creation_id": creation_id, "access_token": access_token},
        timeout=30,
    )
    pub_resp.raise_for_status()
    return pub_resp.json().get("id")


def process_queue_once(queue_dir=DEFAULT_QUEUE_DIR, dry_run=False, delete_after_upload=True):
    """Processes the oldest queued Short, uploads to enabled platforms, and cleans up."""
    load_dotenv(PROJECT_ROOT / ".env")
    load_dotenv(BASE_DIR / ".env")

    pair = find_next_queued_clip(queue_dir)
    if pair is None:
        print(f"Queue empty in {queue_dir}")
        return None

    mp4_path, meta_path = pair
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    print(f"Processing queued clip: {mp4_path.name}")

    results = {"clip": mp4_path.name, "youtube_id": None, "instagram_id": None, "dry_run": dry_run}
    token_path = Path(os.getenv("YOUTUBE_TOKEN_PATH", str(BASE_DIR / "youtube_token.json")))

    if dry_run:
        yt_payload = build_youtube_payload(metadata)
        print("[DRY-RUN] YouTube payload:", json.dumps(yt_payload, ensure_ascii=False))
        return results

    if token_path.exists():
        yt_id = upload_to_youtube(mp4_path, metadata, token_path)
        results["youtube_id"] = yt_id
        print(f"Uploaded to YouTube Shorts: https://youtube.com/shorts/{yt_id}")
    else:
        raise FileNotFoundError(
            f"YouTube OAuth token not found at {token_path}. Run azure/auth_youtube.py first."
        )

    ig_user_id = os.getenv("IG_USER_ID", "").strip()
    ig_token = os.getenv("IG_ACCESS_TOKEN", "").strip()
    public_base_url = os.getenv("IG_PUBLIC_VIDEO_BASE_URL", "").strip()
    if ig_user_id and ig_token and public_base_url:
        public_url = f"{public_base_url.rstrip('/')}/{mp4_path.name}"
        ig_id = upload_to_instagram_reels(public_url, metadata, ig_user_id, ig_token)
        results["instagram_id"] = ig_id
        print(f"Uploaded to Instagram Reels: {ig_id}")

    if delete_after_upload:
        mp4_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
        print(f"Cleaned uploaded files from queue: {mp4_path.name}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Azure 24/7 Peak-Time Shorts/Reels Uploader")
    parser.add_argument("--queue-dir", default=str(DEFAULT_QUEUE_DIR), help="Path to queue directory")
    parser.add_argument("--dry-run", action="store_true", help="Inspect next clip & payload without uploading")
    parser.add_argument("--keep-files", action="store_true", help="Do not delete clip after upload")
    args = parser.parse_args()

    process_queue_once(
        queue_dir=Path(args.queue_dir),
        dry_run=args.dry_run,
        delete_after_upload=not args.keep_files,
    )

