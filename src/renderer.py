import re
import subprocess
from pathlib import Path

import cv2

# Project root folder (viral-clipper/)
BASE_DIR = Path(__file__).resolve().parent.parent

# OpenCV YuNet deep-learning face detector model path
YUNET_PATH = BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"

# Downscale wide frames before YuNet inference for ~5x speed & fewer tiny false positives
MAX_DETECT_WIDTH = 960

_TS_PATTERN = re.compile(r"^(?:(\d{1,2}):)?(\d{1,2}):(\d{1,2})(?:[:.](\d{1,3}))?$")


def sanitize_timestamp(timestamp):
    """Converts Gemini's timestamp (MM:SS, HH:MM:SS, or HH:MM:SS:ms) into yt-dlp format."""
    if not isinstance(timestamp, str):
        raise ValueError(f"Timestamp must be a string, got {type(timestamp).__name__}")

    cleaned = timestamp.strip()
    match = _TS_PATTERN.match(cleaned)
    if not match:
        raise ValueError(f"Invalid timestamp format: {timestamp!r}")

    hours_raw, minutes_raw, seconds_raw, ms_raw = match.groups()
    hours = int(hours_raw) if hours_raw is not None else 0
    minutes = int(minutes_raw)
    seconds = int(seconds_raw)

    if minutes >= 60 or seconds >= 60:
        raise ValueError(f"Timestamp minutes/seconds out of range: {timestamp!r}")

    base = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{base}.{ms_raw}" if ms_raw is not None else base


def _timestamp_to_seconds(ts):
    hh, mm, ss_part = ts.split(":")
    return int(hh) * 3600 + int(mm) * 60 + float(ss_part)


def download_clip(url, clip):
    """Downloads only the selected viral clip segment from YouTube."""
    if not url or not isinstance(url, str):
        raise ValueError("A valid video URL is required")
    if not isinstance(clip, dict):
        raise ValueError("clip must be a dict with 'start_time' and 'end_time'")

    start_time = sanitize_timestamp(clip.get("start_time"))
    end_time = sanitize_timestamp(clip.get("end_time"))
    if _timestamp_to_seconds(end_time) <= _timestamp_to_seconds(start_time):
        raise ValueError(f"end_time ({end_time}) must be after start_time ({start_time})")

    work_dir = BASE_DIR / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    output_path = work_dir / "raw_clip.mp4"
    # Remove previous raw clip so yt-dlp doesn't skip downloading
    output_path.unlink(missing_ok=True)

    section = f"*{start_time}-{end_time}"
    command = [
        "yt-dlp",
        "--no-playlist",
        "--merge-output-format", "mp4",
        "--download-sections", section,
        "--force-keyframes-at-cuts",  # Ensures clean cuts without frozen first frames
        "-o", str(output_path),
        url,
    ]
    subprocess.run(command, check=True)
    if not output_path.exists():
        raise FileNotFoundError(f"Expected downloaded clip not found: {output_path}")
    return output_path


def convert_video(input_path):
    """Normalizes the downloaded clip to standard H.264/AAC MP4 for OpenCV & FFmpeg."""
    src_path = Path(input_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Input video not found: {src_path}")

    work_dir = BASE_DIR / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    converted_path = work_dir / "converted_clip.mp4"

    command = [
        "ffmpeg", "-y", "-i", str(src_path),
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "192k",
        str(converted_path),
    ]
    subprocess.run(command, check=True)
    return converted_path


def detect_facecam(video_path, sample_interval_sec=2):
    """Samples frames every `sample_interval_sec` seconds and returns YuNet face detections."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")
    if not YUNET_PATH.exists():
        raise FileNotFoundError(f"YuNet model file not found: {YUNET_PATH}")
    if sample_interval_sec <= 0:
        raise ValueError("sample_interval_sec must be positive")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Cannot open video file: {path}")

    detections = []
    total_samples = 0
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_w = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or frame_w <= 0 or frame_h <= 0:
            raise ValueError(f"Invalid video properties: fps={fps}, size={frame_w}x{frame_h}")

        # Downscale only for inference and scale bounding boxes back to original resolution
        scale = min(1.0, MAX_DETECT_WIDTH / frame_w)
        det_w = max(1, round(frame_w * scale))
        det_h = max(1, round(frame_h * scale))
        inv_scale_x = frame_w / det_w
        inv_scale_y = frame_h / det_h

        detector = cv2.FaceDetectorYN.create(
            str(YUNET_PATH), "", (det_w, det_h), score_threshold=0.7
        )

        # Sequential grab()+read() avoids slow keyframe seeking on high-res H.264 clips
        step_frames = max(1, round(fps * sample_interval_sec))
        frame_idx = 0
        while True:
            if frame_idx % step_frames == 0:
                success, frame = capture.read()
                if not success:
                    break
                total_samples += 1
                infer_frame = (
                    cv2.resize(frame, (det_w, det_h)) if scale < 1.0 else frame
                )
                _, faces = detector.detect(infer_frame)
                if faces is not None:
                    sample_sec = round(frame_idx / fps, 2)
                    for face in faces:
                        x = max(0.0, float(face[0]) * inv_scale_x)
                        y = max(0.0, float(face[1]) * inv_scale_y)
                        w = min(float(frame_w) - x, float(face[2]) * inv_scale_x)
                        h = min(float(frame_h) - y, float(face[3]) * inv_scale_y)
                        detections.append({
                            "time": sample_sec,
                            "x": round(x, 2),
                            "y": round(y, 2),
                            "w": round(w, 2),
                            "h": round(h, 2),
                            "score": round(float(face[-1]), 4),
                        })
            else:
                if not capture.grab():
                    break

            frame_idx += 1
    finally:
        capture.release()

    return {"frame_w":frame_w,
            "frame_h":frame_h,
            "total_samples":total_samples,
            "detections":detections}

def get_grid_cell(face, frame_w, frame_h):
    center_x = face["x"] + face["w"] / 2
    center_y = face["y"] + face["h"] / 2
    col = int((center_x / frame_w) * 6)
    row = int((center_y / frame_h) * 6)
    col = min(5, max(0, col))
    row = min(5, max(0, row))
    return col, row

def group_faces_by_grid(detections, frame_w, frame_h):
    grid = {}
    for face in detections:
        cell = get_grid_cell(face, frame_w, frame_h)
        if cell not in grid:
            grid[cell] = []
        grid[cell].append(face)
    return grid

def find_persistent_face(grid, total_samples):
    """Finds the grid cell present in at least 50% of sampled frames, or returns None."""
    if not grid or total_samples <= 0:
        return None

    best_cell = None
    best_faces = []
    best_count = 0

    for cell, faces in grid.items():
        unique_times = {face["time"] for face in faces}
        unique_count = len(unique_times)
        if unique_count > best_count:
            best_count = unique_count
            best_cell = cell
            best_faces = faces

    if best_count < total_samples * 0.5:
        return None

    return {
        "cell": best_cell,
        "frame_count": best_count,
        "faces": best_faces,
    }


if __name__ == "__main__":
    test_video = BASE_DIR / "work" / "converted_clip.mp4"
    found = detect_facecam(test_video)
    grid = group_faces_by_grid(found["detections"], found["frame_w"], found["frame_h"])
    for cell, faces in grid.items():
        print(cell, "->", len(faces), "faces")

    persistent = find_persistent_face(grid, found["total_samples"])
    if persistent is not None:
        print(f"Persistent face: {persistent['cell']} ({persistent['frame_count']}/{found['total_samples']} frames)")
    else:
        print("No persistent face found")