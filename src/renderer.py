import gc
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

try:
    from src.ingest import _extract_yt_dlp_error, has_nvenc, run_whisper_with_fallback, yt_dlp_base_cmd
    from src.sfx import ensure_sfx_assets
except ImportError:
    from ingest import _extract_yt_dlp_error, has_nvenc, run_whisper_with_fallback, yt_dlp_base_cmd
    from sfx import ensure_sfx_assets

# Project root folder (viral-clipper/)
BASE_DIR = Path(__file__).resolve().parent.parent

# OpenCV YuNet deep-learning face detector model path
YUNET_PATH = BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"

# Downscale wide frames before YuNet inference for fast detection & fewer tiny false positives
MAX_DETECT_WIDTH = 720

VALID_CATEGORIES = ("gaming_cam", "podcast", "normal")

OUT_W = 1080
OUT_H = 1920
DIVIDER_H = 4
GAMING_TOP_H = 760
GAMING_BOTTOM_H = OUT_H - GAMING_TOP_H - DIVIDER_H  # 1156
PODCAST_SPLIT_H = (OUT_H - DIVIDER_H) // 2  # 958

_TS_PATTERN = re.compile(r"^(?:(\d{1,2}):)?(\d{1,2}):(\d{1,2})(?:[:.](\d{1,3}))?$")
_POWER_WORD_HINTS = {
    "never", "always", "crazy", "insane", "actually", "literally", "secret",
    "wait", "stop", "bro", "what", "why", "how", "million", "thousand",
    "hundred", "dead", "killed", "died", "impossible", "wtf", "omg", "oh",
    "no", "yes", "best", "worst", "broken", "banned", "real", "fake", "win",
}


# ---------------------------------------------------------------------------
# 1. Clip Download & Normalization (Step 3A)
# ---------------------------------------------------------------------------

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


def download_clip(url, clip, output_name="raw_clip.mp4"):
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
    output_path = work_dir / output_name

    section = f"*{start_time}-{end_time}"
    command = [
        *yt_dlp_base_cmd(),
        "--no-playlist",
        "-f",
        (
            "bv*[height<=1080][vcodec^=avc1]+(ba[format_note*=original][acodec^=mp4a]/ba[format_note*=original]/ba[acodec^=mp4a])/"
            "bv*[height<=1080][ext=mp4]+(ba[format_note*=original]/ba)/bv*[height<=1080]+(ba[format_note*=original]/ba)/b"
        ),
        "--merge-output-format", "mp4",
        "--download-sections", section,
        "--force-keyframes-at-cuts",
        "-o", str(output_path),
        url,
    ]
    last_detail = ""
    for attempt in range(1, 4):
        output_path.unlink(missing_ok=True)
        res = subprocess.run(command, capture_output=True, text=True)
        if res.returncode == 0 and output_path.exists() and output_path.stat().st_size > 10_000:
            return output_path
        last_detail = _extract_yt_dlp_error(res.stderr) if res.returncode != 0 else "empty clip output"
        if attempt < 3:
            print(f"      [download_clip] Retry {attempt}/3 ({last_detail})...", flush=True)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download clip {section}: {last_detail}")


def convert_video(input_path):
    """Normalizes the downloaded clip to 8-bit yuv420p H.264/AAC with even dimensions (skips if compliant)."""
    src_path = Path(input_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Input video not found: {src_path}")

    work_dir = BASE_DIR / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    converted_path = work_dir / "converted_clip.mp4"

    # Skip redundant re-encoding only when stream is 8-bit yuv420p H.264 (+ AAC if audio exists) & even dimensions
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_type,codec_name,pix_fmt,width,height",
            "-of", "json",
            str(src_path),
        ],
        capture_output=True,
        text=True,
    )
    can_copy = False
    try:
        streams = (os.sys.modules["json"] if "json" in os.sys.modules else __import__("json")).loads(probe.stdout or "{}").get("streams", [])
        vstreams = [s for s in streams if s.get("codec_type") == "video"]
        astreams = [s for s in streams if s.get("codec_type") == "audio"]
        if vstreams:
            vs = vstreams[0]
            vw, vh = int(vs.get("width") or 0), int(vs.get("height") or 0)
            v_ok = vs.get("codec_name") == "h264" and vs.get("pix_fmt") == "yuv420p" and vw > 0 and vw % 2 == 0 and vh > 0 and vh % 2 == 0
            a_ok = (not astreams) or (astreams[0].get("codec_name") == "aac")
            can_copy = v_ok and a_ok
    except Exception:
        can_copy = False

    if can_copy:
        if src_path.resolve() != converted_path.resolve():
            shutil.copy2(src_path, converted_path)
        return converted_path

    def _run(nvenc):
        dec = ["-hwaccel", "cuda"] if nvenc else []
        vargs = (
            ["-c:v", "h264_nvenc", "-preset", "p3", "-cq", "20"]
            if nvenc
            else ["-c:v", "libx264", "-preset", "fast", "-crf", "23"]
        )
        subprocess.run(
            [
                "ffmpeg", "-y", *dec, "-i", str(src_path),
                "-map", "0:v:0", "-map", "0:a:0?",
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-pix_fmt", "yuv420p",
                *vargs,
                "-c:a", "aac", "-b:a", "192k",
                str(converted_path),
            ],
            check=True,
        )

    use_nvenc = _has_nvenc()
    try:
        _run(use_nvenc)
    except subprocess.CalledProcessError:
        if not use_nvenc:
            raise
        _run(False)
    return converted_path


def probe_video(video_path):
    """Returns basic width, height, fps, duration, and audio availability for a video file."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Cannot open video file: {video_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
        total_frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if (fps > 0 and total_frames > 0) else 0.0
    finally:
        capture.release()

    has_audio = True
    try:
        aprobe = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=codec_type",
                "-of", "csv=p=0",
                str(video_path),
            ],
            capture_output=True,
            text=True,
        )
        has_audio = "audio" in aprobe.stdout
    except Exception:
        has_audio = True

    return {
        "width": width,
        "height": height,
        "fps": fps,
        "duration": duration,
        "has_audio": has_audio,
    }


# ---------------------------------------------------------------------------
# 2. YuNet Detection & Grid / Proximity Face Clustering (Steps 3B-1 & 3B-2)
# ---------------------------------------------------------------------------

def _is_corner_pip_box(x, y, w, h, frame_w, frame_h):
    """Returns True when a face box matches small corner/edge or tight-corner leaned-in PiP webcam geometry."""
    h_ratio = h / max(frame_h, 1.0)
    w_ratio = w / max(frame_w, 1.0)
    cx_norm = (x + w / 2.0) / max(frame_w, 1.0)
    cy_norm = (y + h / 2.0) / max(frame_h, 1.0)
    if 0.042 <= h_ratio <= 0.215 and w_ratio <= 0.25:
        return cx_norm <= 0.35 or cx_norm >= 0.65 or cy_norm <= 0.36 or cy_norm >= 0.64
    if 0.215 < h_ratio <= 0.275 and w_ratio <= 0.22:
        in_x_corner = cx_norm <= 0.26 or cx_norm >= 0.74
        in_y_corner = cy_norm <= 0.28 or cy_norm >= 0.70
        return in_x_corner and in_y_corner
    return False


def detect_facecam(video_path, sample_interval_sec=1.0, enhance_dark_corners=True):
    """Samples frames every `sample_interval_sec` seconds and returns YuNet face detections (with dark-corner CLAHE boost)."""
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
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)) if enhance_dark_corners else None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_w = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or frame_w <= 0 or frame_h <= 0:
            raise ValueError(f"Invalid video properties: fps={fps}, size={frame_w}x{frame_h}")

        scale = min(1.0, MAX_DETECT_WIDTH / frame_w)
        det_w = max(1, round(frame_w * scale))
        det_h = max(1, round(frame_h * scale))
        inv_scale_x = frame_w / det_w
        inv_scale_y = frame_h / det_h

        detector = cv2.FaceDetectorYN.create(
            str(YUNET_PATH), "", (det_w, det_h), score_threshold=0.60
        )

        step_frames = max(1, round(fps * sample_interval_sec))
        frame_idx = 0
        while True:
            if frame_idx % step_frames == 0:
                success, frame = capture.read()
                if not success:
                    break
                total_samples += 1
                infer_frame = cv2.resize(frame, (det_w, det_h)) if scale < 1.0 else frame
                _, faces = detector.detect(infer_frame)
                sample_sec = round(frame_idx / fps, 2)

                frame_dets = []
                has_corner_primary = False
                if faces is not None:
                    for face in faces:
                        x = max(0.0, float(face[0]) * inv_scale_x)
                        y = max(0.0, float(face[1]) * inv_scale_y)
                        w = min(float(frame_w) - x, float(face[2]) * inv_scale_x)
                        h = min(float(frame_h) - y, float(face[3]) * inv_scale_y)
                        sc = round(float(face[-1]), 4)
                        det = {
                            "time": sample_sec,
                            "x": round(x, 2),
                            "y": round(y, 2),
                            "w": round(w, 2),
                            "h": round(h, 2),
                            "score": sc,
                        }
                        frame_dets.append(det)
                        if _is_corner_pip_box(x, y, w, h, frame_w, frame_h):
                            has_corner_primary = True

                # Rescue dim/RGB-lit corner facecams when primary pass detects no corner face
                if clahe is not None and not has_corner_primary:
                    ycrcb = cv2.cvtColor(infer_frame, cv2.COLOR_BGR2YCrCb)
                    ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
                    boosted = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
                    _, boosted_faces = detector.detect(boosted)
                    if boosted_faces is not None:
                        for face in boosted_faces:
                            x = max(0.0, float(face[0]) * inv_scale_x)
                            y = max(0.0, float(face[1]) * inv_scale_y)
                            w = min(float(frame_w) - x, float(face[2]) * inv_scale_x)
                            h = min(float(frame_h) - y, float(face[3]) * inv_scale_y)
                            sc = round(float(face[-1]), 4)
                            if sc >= 0.62 and _is_corner_pip_box(x, y, w, h, frame_w, frame_h):
                                frame_dets.append({
                                    "time": sample_sec,
                                    "x": round(x, 2),
                                    "y": round(y, 2),
                                    "w": round(w, 2),
                                    "h": round(h, 2),
                                    "score": sc,
                                })

                detections.extend(frame_dets)
            else:
                if not capture.grab():
                    break
            frame_idx += 1
    finally:
        capture.release()

    return {
        "frame_w": frame_w,
        "frame_h": frame_h,
        "total_samples": total_samples,
        "detections": detections,
    }


def get_grid_cell(face, frame_w, frame_h):
    """Maps a face bounding box center into a 6x6 grid cell (col, row)."""
    center_x = face["x"] + face["w"] / 2
    center_y = face["y"] + face["h"] / 2
    col = min(5, max(0, int((center_x / frame_w) * 6)))
    row = min(5, max(0, int((center_y / frame_h) * 6)))
    return col, row


def group_faces_by_grid(detections, frame_w, frame_h):
    """Groups face detections into a dict keyed by (col, row) grid cells."""
    grid = {}
    for face in detections:
        cell = get_grid_cell(face, frame_w, frame_h)
        grid.setdefault(cell, []).append(face)
    return grid


def find_persistent_face(grid, total_samples, min_ratio=0.5):
    """Finds the grid cell present in at least `min_ratio` of sampled frames, or None."""
    if not grid or total_samples <= 0:
        return None

    best_cell = None
    best_faces = []
    best_count = 0

    for cell, faces in grid.items():
        unique_count = len({face["time"] for face in faces})
        if unique_count > best_count:
            best_count = unique_count
            best_cell = cell
            best_faces = faces

    if best_count < total_samples * min_ratio:
        return None

    return {
        "cell": best_cell,
        "frame_count": best_count,
        "faces": best_faces,
    }


# ---------------------------------------------------------------------------
# 3. Smart Category Framing & Crop Calculators (Step 3B-3)
# ---------------------------------------------------------------------------

def get_average_face_box(faces):
    """Computes average (x, y, w, h) across a list of face detection dicts."""
    if not faces:
        return None
    count = len(faces)
    return {
        "x": round(sum(f["x"] for f in faces) / count, 2),
        "y": round(sum(f["y"] for f in faces) / count, 2),
        "w": round(sum(f["w"] for f in faces) / count, 2),
        "h": round(sum(f["h"] for f in faces) / count, 2),
    }


def _fit_box_to_aspect(cx, cy, box_w, box_h, target_aspect, frame_w, frame_h, inside=False):
    """Adjusts a centered crop box to `target_aspect` (w/h) and clamps inside the frame."""
    cur_aspect = box_w / max(box_h, 1.0)
    if inside:
        # Shrink the longer dimension so we never spill outside a detected webcam border
        if cur_aspect < target_aspect:
            box_h = box_w / target_aspect
        else:
            box_w = box_h * target_aspect
    else:
        if cur_aspect < target_aspect:
            box_w = box_h * target_aspect
        else:
            box_h = box_w / target_aspect

    # Prevent exceeding frame boundaries while keeping exact aspect ratio
    if box_w > frame_w:
        box_w = float(frame_w)
        box_h = box_w / target_aspect
    if box_h > frame_h:
        box_h = float(frame_h)
        box_w = box_h * target_aspect

    w = max(2, int(round(box_w)) & ~1)
    h = max(2, int(round(box_h)) & ~1)
    x = int(round(cx - w / 2))
    y = int(round(cy - h / 2))
    x = max(0, min(frame_w - w, x))
    y = max(0, min(frame_h - h, y))
    return (x, y, w, h)


def cluster_persistent_faces(detections, frame_w, frame_h):
    """Clusters face detections by spatial proximity and size, eliminating grid-boundary splits."""
    if not detections:
        return []

    clusters = []
    for det in sorted(detections, key=lambda d: d.get("score", 0.0), reverse=True):
        cx = det["x"] + det["w"] / 2.0
        cy = det["y"] + det["h"] / 2.0
        best_cl = None
        best_dist = float("inf")
        for cl in clusters:
            ref = cl["avg"]
            rcx = ref["x"] + ref["w"] / 2.0
            rcy = ref["y"] + ref["h"] / 2.0
            tol_x = max(ref["w"], det["w"]) * 0.95
            tol_y = max(ref["h"], det["h"]) * 0.95
            size_ratio = det["h"] / max(ref["h"], 1.0)
            if abs(cx - rcx) <= tol_x and abs(cy - rcy) <= tol_y and 0.50 <= size_ratio <= 2.0:
                dist = abs(cx - rcx) + abs(cy - rcy)
                if dist < best_dist:
                    best_dist = dist
                    best_cl = cl

        if best_cl is None:
            clusters.append({"faces": [det], "avg": dict(det)})
        else:
            best_cl["faces"].append(det)
            best_cl["avg"] = get_average_face_box(best_cl["faces"])

    enriched = []
    for cl in clusters:
        faces = cl["faces"]
        avg = cl["avg"]
        times = {f["time"] for f in faces}
        xs = [f["x"] + f["w"] / 2.0 for f in faces]
        ys = [f["y"] + f["h"] / 2.0 for f in faces]
        pos_std = float(np.std(xs) + np.std(ys)) if len(faces) > 1 else 0.0
        h_ratio = avg["h"] / max(frame_h, 1.0)
        w_ratio = avg["w"] / max(frame_w, 1.0)
        cx_norm = (avg["x"] + avg["w"] / 2.0) / max(frame_w, 1.0)
        cy_norm = (avg["y"] + avg["h"] / 2.0) / max(frame_h, 1.0)
        is_corner = _is_corner_pip_box(avg["x"], avg["y"], avg["w"], avg["h"], frame_w, frame_h)
        enriched.append({
            "faces": faces,
            "avg_box": avg,
            "frame_count": len(times),
            "h_ratio": round(h_ratio, 4),
            "w_ratio": round(w_ratio, 4),
            "cx_norm": round(cx_norm, 4),
            "cy_norm": round(cy_norm, 4),
            "pos_std": round(pos_std, 2),
            "is_corner_pip": is_corner,
            "is_large_subject": (not is_corner) and h_ratio >= 0.22,
        })

    enriched.sort(key=lambda c: (c["frame_count"], -c["pos_std"]), reverse=True)
    return enriched


def _sample_video_frames_gray(video_path, num_samples=10, start_sec=0.0, end_sec=None, max_w=960):
    """Samples grayscale frames resized to `max_w` across [start_sec, end_sec] for border/activity analysis."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return [], 1.0
    frames = []
    scale = 1.0
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_w = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        if total_frames < 2 or frame_w <= 0:
            return [], 1.0
        f_start = max(0, int(round(start_sec * fps)))
        f_end = total_frames - 1 if end_sec is None else min(total_frames - 1, int(round(end_sec * fps)))
        if f_end <= f_start:
            f_start, f_end = 0, total_frames - 1

        scale = min(1.0, max_w / float(frame_w))
        indices = np.linspace(f_start, f_end, min(num_samples, max(2, f_end - f_start + 1)), dtype=int)
        for idx in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = capture.read()
            if not ok:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if scale < 1.0:
                gray = cv2.resize(gray, (max(2, round(gray.shape[1] * scale)), max(2, round(gray.shape[0] * scale))))
            frames.append(gray)
    finally:
        capture.release()
    return frames, scale


def _verify_pip_box_active(video_path, box_norm, start_sec=0.0, end_sec=None):
    """Checks whether a candidate corner PiP box contains live video contrast & motion (not static blank screen)."""
    frames, _ = _sample_video_frames_gray(video_path, num_samples=6, start_sec=start_sec, end_sec=end_sec, max_w=640)
    if len(frames) < 2:
        return False
    sh, sw = frames[0].shape
    nx, ny, nw, nh = box_norm
    x1 = max(0, min(sw - 4, int(round(nx * sw))))
    y1 = max(0, min(sh - 4, int(round(ny * sh))))
    x2 = max(x1 + 4, min(sw, int(round((nx + nw) * sw))))
    y2 = max(y1 + 4, min(sh, int(round((ny + nh) * sh))))

    crops = np.stack([f[y1:y2, x1:x2].astype(np.float32) for f in frames], axis=0)
    temporal_std = float(np.mean(np.std(crops, axis=0)))
    spatial_range = float(np.percentile(crops[-1], 95) - np.percentile(crops[-1], 5))
    return temporal_std >= 2.8 and spatial_range >= 22.0


def detect_static_webcam_border(video_path, avg_face, frame_w, frame_h, num_samples=10, start_sec=0.0, end_sec=None):
    """Detects a persistent rectangular webcam frame enclosing `avg_face` using multi-frame persistent edges."""
    frames, scale = _sample_video_frames_gray(
        video_path, num_samples=num_samples, start_sec=start_sec, end_sec=end_sec, max_w=960
    )
    if len(frames) < 3:
        return None

    sh, sw = frames[0].shape
    gx_stack = np.stack([np.abs(cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)) for f in frames], axis=0)
    gy_stack = np.stack([np.abs(cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)) for f in frames], axis=0)
    # 25th-percentile persistent edges erase transient gameplay motion while preserving OBS webcam frames
    persist_gx = np.percentile(gx_stack, 25, axis=0)
    persist_gy = np.percentile(gy_stack, 25, axis=0)

    fx = avg_face["x"] * scale
    fy = avg_face["y"] * scale
    fw = avg_face["w"] * scale
    fh = avg_face["h"] * scale
    fcx = fx + fw / 2.0
    fcy = fy + fh / 2.0

    rx1 = max(0, int(fcx - min(sw * 0.28, fw * 3.8)))
    rx2 = min(sw, int(fcx + min(sw * 0.28, fw * 3.8)))
    ry1 = max(0, int(fcy - min(sh * 0.30, fh * 2.6)))
    ry2 = min(sh, int(fcy + min(sh * 0.32, fh * 2.8)))

    if rx2 - rx1 < fw * 1.3 or ry2 - ry1 < fh * 1.3:
        return None

    # First locate continuous horizontal top/bottom borders spanning across the head-centered X band
    hx1 = max(rx1, int(fx - fw * 0.65))
    hx2 = min(rx2, int(fx + fw * 1.65))
    if hx2 - hx1 < max(12, int(fw * 0.8)):
        return None

    def _pick_horizontal_border(y_lo, y_hi, anchor_y, search_upward):
        best_y = None
        best_score = 0.0
        span = max(1.0, float(y_hi - y_lo))
        for y in range(max(0, y_lo), min(sh, y_hi)):
            row = persist_gy[y, hx1:hx2]
            cov = float(np.mean(row >= 14.0))
            if cov < 0.48:
                continue
            strength = cov * float(np.mean(row))
            if strength < 9.5:
                continue
            # Slight proximity preference prevents jumping over the webcam border into sky/HUD elements
            dist_ratio = abs(anchor_y - y) / span
            score = strength * (1.0 - 0.22 * dist_ratio)
            if score > best_score:
                best_score = score
                best_y = y
        if best_y is not None:
            return best_y
        if search_upward and ry1 == 0 and fy <= min(fh * 2.2, sh * 0.16):
            return 0
        if (not search_upward) and ry2 == sh and (sh - (fy + fh)) <= min(fh * 2.2, sh * 0.16):
            return sh
        return None

    by1 = _pick_horizontal_border(ry1, int(fy + 2), fy, search_upward=True)
    by2 = _pick_horizontal_border(int(fy + fh - 2), ry2, fy + fh, search_upward=False)
    if by1 is None or by2 is None or by2 - by1 < fh * 1.25:
        return None

    vy1 = min(by2 - 4, by1 + max(3, int((by2 - by1) * 0.08)))
    vy2 = max(vy1 + 4, by2 - max(3, int((by2 - by1) * 0.08)))

    def _pick_vertical_border(x_lo, x_hi, anchor_x, is_left):
        best_x = None
        best_score = 0.0
        for x in range(max(0, x_lo), min(sw, x_hi)):
            col = persist_gx[vy1:vy2, x]
            cov = float(np.mean(col >= 14.0))
            if cov < 0.52:
                continue
            strength = cov * float(np.mean(col))
            if strength < 10.0:
                continue
            # Prefer full-height outer rectangle border over internal mic/chair spikes
            if strength > best_score:
                best_score = strength
                best_x = x
        if best_x is not None:
            return best_x
        if is_left and rx1 == 0 and fx <= min(fw * 2.8, sw * 0.18):
            return 0
        if (not is_left) and rx2 == sw and (sw - (fx + fw)) <= min(fw * 2.8, sw * 0.18):
            return sw
        return None

    bx1 = _pick_vertical_border(rx1, int(fx + 2), fx, is_left=True)
    bx2 = _pick_vertical_border(int(fx + fw - 2), rx2, fx + fw, is_left=False)
    if bx1 is None or bx2 is None:
        return None

    # Corner-extent refinement: tighten by1/by2 to where detected inner vertical wall(s) actually start/end
    # so static Twitch chat or sky horizon strips sitting above/below a floating box are never included.
    wall_cols = [wx for wx in (bx1 if bx1 > 0 else None, bx2 if bx2 < sw else None) if wx is not None]
    if wall_cols:
        wall_profile = np.max(
            np.stack(
                [np.max(persist_gx[:, max(0, wx - 1):min(sw, wx + 2)], axis=1) for wx in wall_cols],
                axis=0,
            ),
            axis=0,
        )
        max_top_y = max(by1, int(fy - fh * 0.25))
        if max_top_y - by1 >= 4:
            for y in range(by1, max_top_y + 1):
                if float(np.mean(wall_profile[y:min(sh, y + 4)])) >= 16.0:
                    if y - by1 >= 4 and (by2 - y) >= fh * 1.25:
                        by1 = y
                    break
        min_bot_y = min(by2, int(fy + fh * 1.25))
        if by2 - min_bot_y >= 4:
            for y in range(by2, min_bot_y - 1, -1):
                if float(np.mean(wall_profile[max(0, y - 4):y])) >= 16.0:
                    if by2 - y >= 4 and (y - by1) >= fh * 1.25:
                        by2 = y
                    break

    inv = 1.0 / scale
    obx1 = max(0, int(round(bx1 * inv)))
    oby1 = max(0, int(round(by1 * inv)))
    obx2 = min(frame_w, int(round(bx2 * inv)))
    oby2 = min(frame_h, int(round(by2 * inv)))

    # Snap near-edge flush frames only when border sits within 1.5% of screen boundary
    if rx1 == 0 and obx1 <= max(8, frame_w * 0.015):
        obx1 = 0
    if rx2 == sw and frame_w - obx2 <= max(8, frame_w * 0.015):
        obx2 = frame_w

    bw, bh = obx2 - obx1, oby2 - oby1
    if bw < avg_face["w"] * 1.35 or bh < avg_face["h"] * 1.30:
        return None
    if bw > frame_w * 0.42 or bh > frame_h * 0.48:
        return None
    aspect = bw / max(bh, 1)
    if not (0.75 <= aspect <= 2.3):
        return None

    return (obx1, oby1, bw, bh)


def _fallback_tight_facecam_crop(avg_face, top_aspect, frame_w, frame_h, multi_host=False):
    """Tight borderless facecam crop (supporting single or adjacent co-host green-screen cams)."""
    pad_top = avg_face["h"] * 0.42
    pad_bottom = avg_face["h"] * 0.78
    pad_sides = avg_face["h"] * 0.45 if multi_host else avg_face["w"] * 0.80
    max_w_frac = 0.44 if multi_host else 0.36
    max_h_frac = 0.44 if multi_host else 0.38
    raw_w = min(frame_w * max_w_frac, avg_face["w"] + 2 * pad_sides)
    raw_h = min(frame_h * max_h_frac, avg_face["h"] + pad_top + pad_bottom)
    cx = avg_face["x"] + avg_face["w"] / 2.0
    cy = (avg_face["y"] - pad_top) + (avg_face["h"] + pad_top + pad_bottom) / 2.0
    return _fit_box_to_aspect(cx, cy, raw_w, raw_h, top_aspect, frame_w, frame_h)


def compute_gaming_crops(
    video_path,
    face_info,
    stream_cam_profile=None,
    start_sec=0.0,
    end_sec=None,
):
    """Classifies gaming scene (`split_facecam`, `fullcam`, `gameplay_only`) and computes crops."""
    frame_w = face_info["frame_w"]
    frame_h = face_info["frame_h"]
    top_aspect = OUT_W / GAMING_TOP_H
    bot_aspect = OUT_W / GAMING_BOTTOM_H
    bot_crop = _fit_box_to_aspect(
        frame_w / 2.0, frame_h / 2.0, frame_h * bot_aspect, frame_h, bot_aspect, frame_w, frame_h
    )

    dets = face_info["detections"]
    if end_sec is not None:
        dets = [d for d in dets if start_sec <= d["time"] <= end_sec]
        shot_samples = max(1, len({d["time"] for d in dets}) if dets else int(max(1, end_sec - start_sec)))
    else:
        shot_samples = max(1, face_info["total_samples"])

    clusters = cluster_persistent_faces(dets, frame_w, frame_h)
    corner_clusters = [c for c in clusters if c["is_corner_pip"]]
    large_clusters = [c for c in clusters if c["is_large_subject"]]

    # Priority 1: Persistent Corner PiP Facecam (never triggers on full-screen giant faces!)
    chosen_corner = None
    border_box = None
    for cl in corner_clusters:
        if cl["frame_count"] >= max(2, shot_samples * 0.25):
            chosen_corner = cl
            break
    if chosen_corner is None and corner_clusters:
        # Rare dim corner detection: rescue if persistent rectangle border encloses it cleanly
        cand = corner_clusters[0]
        test_border = detect_static_webcam_border(
            video_path, cand["avg_box"], frame_w, frame_h, start_sec=start_sec, end_sec=end_sec
        )
        if test_border is not None:
            bx, by, bw, bh = test_border
            if _verify_pip_box_active(video_path, (bx / frame_w, by / frame_h, bw / frame_w, bh / frame_h), start_sec, end_sec):
                chosen_corner = cand
                border_box = test_border

    if chosen_corner is not None:
        avg_face = chosen_corner["avg_box"]
        if border_box is None:
            border_box = detect_static_webcam_border(
                video_path, avg_face, frame_w, frame_h, start_sec=start_sec, end_sec=end_sec
            )
        if border_box is not None:
            bx, by, bw, bh = border_box
            inset = max(4, int(min(bw, bh) * 0.025))
            top_crop = _fit_box_to_aspect(
                bx + bw / 2.0,
                by + bh / 2.0,
                max(2, bw - 2 * inset),
                max(2, bh - 2 * inset),
                top_aspect,
                frame_w,
                frame_h,
                inside=True,
            )
            profile = (
                round(bx / frame_w, 4),
                round(by / frame_h, 4),
                round(bw / frame_w, 4),
                round(bh / frame_h, 4),
            )
        else:
            # Merge adjacent co-host green-screen corner face in the same corner when borderless
            c_box = dict(avg_face)
            multi_host = False
            c_cx = c_box["x"] + c_box["w"] / 2.0
            c_cy = c_box["y"] + c_box["h"] / 2.0
            for sib in corner_clusters:
                if sib is chosen_corner or sib["frame_count"] < max(2, shot_samples * 0.20):
                    continue
                s_box = sib["avg_box"]
                s_cx = s_box["x"] + s_box["w"] / 2.0
                s_cy = s_box["y"] + s_box["h"] / 2.0
                if abs(s_cx - c_cx) <= frame_w * 0.24 and abs(s_cy - c_cy) <= frame_h * 0.14:
                    x1 = min(c_box["x"], s_box["x"])
                    y1 = min(c_box["y"], s_box["y"])
                    x2 = max(c_box["x"] + c_box["w"], s_box["x"] + s_box["w"])
                    y2 = max(c_box["y"] + c_box["h"], s_box["y"] + s_box["h"])
                    c_box = {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1}
                    multi_host = True
            top_crop = _fallback_tight_facecam_crop(c_box, top_aspect, frame_w, frame_h, multi_host=multi_host)
            tx, ty, tw, th = top_crop
            profile = (
                round(tx / frame_w, 4),
                round(ty / frame_h, 4),
                round(tw / frame_w, 4),
                round(th / frame_h, 4),
            )
        return {
            "mode": "split_facecam",
            "has_facecam": True,
            "border_detected": border_box is not None,
            "avg_face": avg_face,
            "top_crop": top_crop,
            "bottom_crop": bot_crop,
            "profile_box": profile,
        }

    # Priority 2: Full-Screen Talking Head ("Just Chatting" / intro) without a corner PiP cam
    if large_clusters:
        main_subj = large_clusters[0]
        if main_subj["frame_count"] >= max(2, shot_samples * 0.35):
            # Confirm stream_cam_profile isn't actually an active corner box in a dark cutscene
            use_stream_rescue = (
                stream_cam_profile is not None
                and _verify_pip_box_active(video_path, stream_cam_profile, start_sec, end_sec)
                and not (main_subj["pos_std"] < frame_w * 0.08 and main_subj["h_ratio"] >= 0.28)
            )
            if not use_stream_rescue:
                rebased_faces = (
                    [{**f, "time": round(max(0.0, f["time"] - start_sec), 3)} for f in main_subj["faces"]]
                    if start_sec > 0
                    else main_subj["faces"]
                )
                shot_info = {
                    "frame_w": frame_w,
                    "frame_h": frame_h,
                    "total_samples": shot_samples,
                    "detections": rebased_faces,
                }
                return {
                    "mode": "fullcam",
                    "has_facecam": False,
                    "subject_framing": compute_podcast_framing(shot_info),
                    "top_crop": None,
                    "bottom_crop": None,
                }

    # Priority 3: Dark/red-lit clip rescue via verified stream_cam_profile (same stream OBS overlay)
    if stream_cam_profile is not None and _verify_pip_box_active(
        video_path, stream_cam_profile, start_sec, end_sec
    ):
        nx, ny, nw, nh = stream_cam_profile
        bx, by, bw, bh = nx * frame_w, ny * frame_h, nw * frame_w, nh * frame_h
        inset = max(4, int(min(bw, bh) * 0.025))
        top_crop = _fit_box_to_aspect(
            bx + bw / 2.0,
            by + bh / 2.0,
            max(2, bw - 2 * inset),
            max(2, bh - 2 * inset),
            top_aspect,
            frame_w,
            frame_h,
            inside=True,
        )
        return {
            "mode": "split_facecam",
            "has_facecam": True,
            "border_detected": True,
            "avg_face": None,
            "top_crop": top_crop,
            "bottom_crop": bot_crop,
            "profile_box": tuple(stream_cam_profile),
        }

    # Priority 4: Pure gameplay / cutscene without PiP cam -> upgraded vertical gameplay framing
    return {
        "mode": "gameplay_only",
        "has_facecam": False,
        "top_crop": None,
        "bottom_crop": None,
    }


def plan_gaming_shots(video_path, face_info, total_duration, stream_cam_profile=None):
    """Detects mid-clip scene switches (e.g., Full-Screen Cam <-> Split Gameplay) for `gaming_cam`."""
    dets = face_info["detections"]
    frame_w = face_info["frame_w"]
    frame_h = face_info["frame_h"]
    if not dets or total_duration < 6.0:
        return [(0.0, round(total_duration, 3), compute_gaming_crops(video_path, face_info, stream_cam_profile))]

    # Bucket sampled detections per second to look for sustained scene switches
    by_time = {}
    for d in dets:
        by_time.setdefault(d["time"], []).append(d)

    times = sorted(by_time)
    if len(times) < 4:
        return [(0.0, round(total_duration, 3), compute_gaming_crops(video_path, face_info, stream_cam_profile))]

    labels = []
    for t in times:
        fdets = by_time[t]
        has_corner = any(_is_corner_pip_box(d["x"], d["y"], d["w"], d["h"], frame_w, frame_h) for d in fdets)
        has_large = any(
            not _is_corner_pip_box(d["x"], d["y"], d["w"], d["h"], frame_w, frame_h)
            and (d["h"] / max(frame_h, 1.0)) >= 0.25
            for d in fdets
        )
        if has_corner:
            labels.append((t, "split_facecam"))
        elif has_large:
            labels.append((t, "fullcam"))
        else:
            labels.append((t, "other"))

    # Group contiguous non-"other" labels; only split when >=2 sustained (>=3.0s) opposite modes exist
    runs = []
    for i, (t, lbl) in enumerate(labels):
        if lbl == "other":
            continue
        t_end = times[i + 1] if i + 1 < len(times) else total_duration
        if runs and runs[-1][2] == lbl and t - runs[-1][1] <= 3.5:
            runs[-1][1] = t_end
        else:
            runs.append([t, t_end, lbl])

    sustained = [r for r in runs if (r[1] - r[0]) >= 3.0]
    distinct_modes = {r[2] for r in sustained}
    if len(distinct_modes) <= 1:
        return [(0.0, round(total_duration, 3), compute_gaming_crops(video_path, face_info, stream_cam_profile))]

    # Expand contiguous boundaries to cover [0.0 .. total_duration] seamlessly
    shots = []
    cur_start = 0.0
    for idx, (rs, re_t, _) in enumerate(sustained):
        shot_s = cur_start
        shot_e = total_duration if idx == len(sustained) - 1 else round((re_t + sustained[idx + 1][0]) / 2.0, 3)
        shot_e = min(round(total_duration, 3), max(shot_s + 1.0, shot_e))
        cur_start = shot_e
        shot_framing = compute_gaming_crops(
            video_path, face_info, stream_cam_profile=stream_cam_profile, start_sec=shot_s, end_sec=shot_e
        )
        shots.append((shot_s, shot_e, shot_framing))

    # Merge adjacent shots if compute_gaming_crops resolved to the exact same mode
    merged = []
    for s_t, e_t, fr in shots:
        if merged and merged[-1][2]["mode"] == fr["mode"] and fr["mode"] != "fullcam":
            prev_s, _, prev_fr = merged[-1]
            merged[-1] = (prev_s, e_t, prev_fr)
        else:
            merged.append((s_t, e_t, fr))
    return merged


def _build_piecewise_pan_expr(points):
    """Builds a smooth piecewise-linear FFmpeg `crop` X expression over [(t, x), ...]."""
    if not points:
        return "0"
    if len(points) == 1:
        return str(int(round(points[0][1])))

    expr = str(int(round(points[-1][1])))
    for i in range(len(points) - 2, -1, -1):
        t0, x0 = points[i]
        t1, x1 = points[i + 1]
        dt = max(t1 - t0, 0.01)
        slope = (x1 - x0) / dt
        seg = f"({x0:.2f}+({slope:.2f})*(t-{t0:.2f}))"
        expr = f"if(between(t,{t0:.2f},{t1:.2f}),{seg},{expr})"
    return expr


def compute_podcast_framing(face_info):
    """Computes single-speaker EMA pan trajectory or 2-host split framing for `podcast`."""
    frame_w = face_info["frame_w"]
    frame_h = face_info["frame_h"]
    detections = face_info["detections"]
    total_samples = face_info["total_samples"]

    grid = group_faces_by_grid(detections, frame_w, frame_h)
    # Check if 2 separate speakers sit stably on left and right halves
    candidates = []
    for cell, faces in grid.items():
        count = len({f["time"] for f in faces})
        if total_samples > 0 and count >= total_samples * 0.40:
            avg_box = get_average_face_box(faces)
            candidates.append((count, cell, avg_box))
    candidates.sort(key=lambda item: item[0], reverse=True)

    if len(candidates) >= 2:
        box_a = candidates[0][2]
        for _, _, box_b in candidates[1:]:
            cx_a = box_a["x"] + box_a["w"] / 2
            cx_b = box_b["x"] + box_b["w"] / 2
            if abs(cx_a - cx_b) > frame_w * 0.25:
                left_box, right_box = (box_a, box_b) if cx_a < cx_b else (box_b, box_a)
                split_aspect = OUT_W / PODCAST_SPLIT_H
                top_crop = _fit_box_to_aspect(
                    left_box["x"] + left_box["w"] / 2,
                    left_box["y"] + left_box["h"] / 2,
                    left_box["w"] * 3.0,
                    left_box["h"] * 3.0,
                    split_aspect,
                    frame_w,
                    frame_h,
                )
                bot_crop = _fit_box_to_aspect(
                    right_box["x"] + right_box["w"] / 2,
                    right_box["y"] + right_box["h"] / 2,
                    right_box["w"] * 3.0,
                    right_box["h"] * 3.0,
                    split_aspect,
                    frame_w,
                    frame_h,
                )
                return {
                    "layout": "split_2_speakers",
                    "top_crop": top_crop,
                    "bottom_crop": bot_crop,
                }

    return _compute_subject_pan(detections, frame_w, frame_h)


def _compute_subject_pan(detections, frame_w, frame_h):
    """Computes single-subject 9:16 crop dimensions and smooth EMA horizontal pan expression."""
    target_ar = OUT_W / OUT_H
    if frame_w / max(frame_h, 1) >= target_ar:
        crop_h = max(2, frame_h - (frame_h % 2))
        crop_w = max(2, min(frame_w, int(round(crop_h * target_ar)) & ~1))
    else:
        crop_w = max(2, frame_w - (frame_w % 2))
        crop_h = max(2, min(frame_h, int(round(crop_w / target_ar)) & ~1))
    max_x = max(0, frame_w - crop_w)
    default_x = max_x / 2.0

    by_time = {}
    for det in detections:
        t = det["time"]
        if t not in by_time or det["score"] > by_time[t]["score"]:
            by_time[t] = det

    ema_x = default_x
    alpha = 0.22
    deadzone = frame_w * 0.03
    points = []
    for t in sorted(by_time):
        face = by_time[t]
        target_cx = face["x"] + face["w"] / 2.0
        target_x = max(0.0, min(float(max_x), target_cx - crop_w / 2.0))
        if abs(target_x - ema_x) > deadzone:
            ema_x = alpha * target_x + (1.0 - alpha) * ema_x
        points.append((t, ema_x))

    if not points:
        points = [(0.0, default_x)]

    return {
        "layout": "smooth_pan",
        "crop_w": crop_w,
        "crop_h": crop_h,
        "x_expr": _build_piecewise_pan_expr(points),
    }


def compute_normal_framing(face_info):
    """Chooses smooth 9:16 subject tracking if a main non-PiP face exists, else crisp Center Action Blur-Fill."""
    frame_w = face_info["frame_w"]
    frame_h = face_info["frame_h"]
    total_samples = max(1, face_info["total_samples"])
    clusters = cluster_persistent_faces(face_info["detections"], frame_w, frame_h)

    for cl in clusters:
        if not cl["is_corner_pip"] and cl["h_ratio"] >= 0.16 and cl["frame_count"] >= max(2, total_samples * 0.35):
            return _compute_subject_pan(cl["faces"], frame_w, frame_h)

    return {"layout": "blur_fill"}


# ---------------------------------------------------------------------------
# 4. Whisper Word Timestamps & Dead-Air Jump-Cut Planner (Step 3C-1)
# ---------------------------------------------------------------------------

def transcribe_words(video_path, model_size="base.en", language=None):
    """Extracts word-level timestamps using faster-whisper on RTX GPU (CUDA float16 with CPU fallback)."""
    eff_model = model_size
    if language and not language.lower().startswith("en") and eff_model.endswith(".en"):
        eff_model = eff_model[:-3]

    def _run(model):
        segments, _ = model.transcribe(
            str(video_path),
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 250},
        )
        words = []
        for seg in segments:
            for w in (seg.words or []):
                text = w.word.strip()
                if text:
                    words.append({
                        "word": text,
                        "start": round(float(w.start), 3),
                        "end": round(float(w.end), 3),
                    })
        return words

    return run_whisper_with_fallback(eff_model, _run)


def _extract_rms_profile(video_path, step_sec=0.25):
    """Returns (times, rms_values) audio loudness profile using FFmpeg PCM + NumPy."""
    sample_rate = 16000
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-ac", "1", "-ar", str(sample_rate), "-f", "s16le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32)
    win = int(sample_rate * step_sec)
    if len(pcm) < win:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    rms = []
    times = []
    for i in range(0, len(pcm) - win, win):
        chunk = pcm[i:i + win]
        rms.append(float(np.sqrt(np.mean(chunk ** 2))))
        times.append(round((i + win / 2) / sample_rate, 2))
    return np.array(times, dtype=np.float32), np.array(rms, dtype=np.float32)


def plan_jump_cuts(words, total_duration, min_gap=0.65, pad=0.12, video_path=None):
    """Computes kept [start, end] segments, preserving emotional/high-energy non-speech moments."""
    if not words or total_duration <= 0:
        return [(0.0, max(0.0, total_duration))]

    times_rms, rms_vals = (
        _extract_rms_profile(video_path) if video_path is not None else (np.array([]), np.array([]))
    )
    quiet_thresh = float(np.mean(rms_vals) * 0.45) if len(rms_vals) else None

    def _gap_has_energy(g_start, g_end):
        if quiet_thresh is None or len(times_rms) == 0:
            return False
        mask = (times_rms >= g_start) & (times_rms <= g_end)
        if not np.any(mask):
            return False
        return float(np.max(rms_vals[mask])) > quiet_thresh

    raw_intervals = []
    for w in words:
        s = max(0.0, w["start"] - pad)
        e = min(total_duration, w["end"] + pad)
        if not raw_intervals:
            raw_intervals.append([s, e])
            continue
        gap = s - raw_intervals[-1][1]
        if gap <= min_gap or _gap_has_energy(raw_intervals[-1][1], s):
            raw_intervals[-1][1] = max(raw_intervals[-1][1], e)
        else:
            raw_intervals.append([s, e])

    # Always keep the opening 0.0s hook smooth if speech begins within 0.6s
    if raw_intervals and raw_intervals[0][0] <= 0.6:
        raw_intervals[0][0] = 0.0

    segments = [(round(s, 3), round(e, 3)) for s, e in raw_intervals if e - s >= 0.25]
    if not segments:
        return [(0.0, total_duration)]

    kept_duration = sum(e - s for s, e in segments)
    # Only apply jump cuts if meaningful dead air is trimmed without over-chopping action/montage visuals
    if (
        total_duration - kept_duration < 1.2
        or len(segments) <= 1
        or kept_duration < total_duration * 0.35
    ):
        return [(0.0, round(total_duration, 3))]

    return segments


def _map_time_to_cuts(t, segments):
    """Maps a timestamp `t` in original clip time to the concatenated cut timeline."""
    offset = 0.0
    for seg_s, seg_e in segments:
        if t < seg_s:
            return offset
        if t <= seg_e:
            return offset + (t - seg_s)
        offset += seg_e - seg_s
    return offset


def remap_words_to_cuts(words, segments):
    """Shifts word timestamps onto the concatenated jump-cut timeline."""
    remapped = []
    for w in words:
        # Check whether word belongs inside any kept segment
        for seg_s, seg_e in segments:
            if w["end"] >= seg_s and w["start"] <= seg_e:
                new_s = _map_time_to_cuts(max(w["start"], seg_s), segments)
                new_e = _map_time_to_cuts(min(w["end"], seg_e), segments)
                if new_e > new_s:
                    remapped.append({
                        "word": w["word"],
                        "start": round(new_s, 3),
                        "end": round(new_e, 3),
                    })
                break
    return remapped


# ---------------------------------------------------------------------------
# 5. Karaoke Pop Captions & 0-2.5s Hook Card (Step 3C-2)
# ---------------------------------------------------------------------------

def _ass_time(seconds):
    cs = max(0, int(round(seconds * 100)))
    h = cs // 360000
    cs %= 360000
    m = cs // 6000
    cs %= 6000
    s = cs // 100
    cs %= 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass(text):
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def _chunk_words(words, max_words=3, max_pause=0.28):
    """Splits word list into punchy 2-3 word caption phrases."""
    chunks = []
    current = []
    for w in words:
        if current:
            gap = w["start"] - current[-1]["end"]
            prev_word = current[-1]["word"]
            ends_sentence = prev_word.endswith((".", "!", "?", ","))
            if len(current) >= max_words or gap > max_pause or ends_sentence:
                chunks.append(current)
                current = []
        current.append(w)
    if current:
        chunks.append(current)
    return chunks


def _wrap_hook_text(text, max_chars=22):
    words = text.strip().split()
    lines = []
    cur = []
    for w in words:
        if cur and len(" ".join(cur + [w])) > max_chars:
            lines.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(" ".join(cur))
    return r"\N".join(lines[:2])


def generate_ass_subtitles(
    words,
    output_ass_path,
    hook_text=None,
    power_words=None,
    category="gaming_cam",
):
    """Generates Hormozi-style karaoke pop `.ass` captions + 0-2.5s hook title card."""
    ass_path = Path(output_ass_path)
    ass_path.parent.mkdir(parents=True, exist_ok=True)

    power_set = {re.sub(r"[^\w]", "", w.lower()) for w in (power_words or [])}
    power_set |= _POWER_WORD_HINTS

    # Safe-zone MarginV: right below divider for gaming_cam; bottom safe-zone for full 9:16
    caption_margin_v = 870 if category == "gaming_cam" else 500
    # Place gaming_cam HookBanner right over the split divider bar so it never covers the face!
    hook_align = 5 if category == "gaming_cam" else 8
    hook_margin_v = 0 if category == "gaming_cam" else 220

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OUT_W}
PlayResY: {OUT_H}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,Liberation Sans,74,&H00FFFFFF,&H0000EAFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,6,3,2,60,60,{caption_margin_v},1
Style: HookBanner,Liberation Sans,52,&H0000EAFF,&H00FFFFFF,&H00000000,&HD8101010,-1,0,0,0,100,100,0,0,3,18,0,{hook_align},70,70,{hook_margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []

    if hook_text and hook_text.strip():
        wrapped_hook = _wrap_hook_text(_escape_ass(hook_text.upper()))
        pos_tag = r"\pos(540,762)" if category == "gaming_cam" else ""
        hook_override = rf"{{{pos_tag}\fad(120,250)\t(0,90,\fscx108\fscy108)\t(90,180,\fscx100\fscy100)}}"
        events.append(
            f"Dialogue: 2,{_ass_time(0.0)},{_ass_time(2.5)},HookBanner,,0,0,0,,{hook_override}{wrapped_hook}"
        )

    chunks = _chunk_words(words)
    for chunk_idx, chunk in enumerate(chunks):
        next_chunk_start = chunks[chunk_idx + 1][0]["start"] if chunk_idx + 1 < len(chunks) else chunk[-1]["end"] + 0.15
        for active_idx, active_word in enumerate(chunk):
            ev_start = active_word["start"]
            if active_idx + 1 < len(chunk):
                ev_end = max(active_word["end"], chunk[active_idx + 1]["start"])
            else:
                ev_end = min(active_word["end"] + 0.12, next_chunk_start)
            if ev_end <= ev_start:
                ev_end = ev_start + 0.08

            rendered_tokens = []
            for j, token in enumerate(chunk):
                clean_tok = _escape_ass(token["word"].upper())
                stripped = re.sub(r"[^\w]", "", token["word"].lower())
                is_power = stripped in power_set or any(ch.isdigit() for ch in stripped)
                if j == active_idx:
                    # High-contrast active word: Neon Green for power words, Neon Yellow otherwise
                    color = "&H0066FF00&" if is_power else "&H0000EAFF&"
                    rendered_tokens.append(rf"{{\c{color}\fscx110\fscy110}}{clean_tok}{{\r}}")
                else:
                    # Non-active words stay crisp white so the active word pops sharply
                    rendered_tokens.append(clean_tok)

            pop_prefix = r"{\t(0,65,\fscx109\fscy109)\t(65,130,\fscx100\fscy100)}" if active_idx == 0 else ""
            line_text = pop_prefix + " ".join(rendered_tokens)
            events.append(
                f"Dialogue: 1,{_ass_time(ev_start)},{_ass_time(ev_end)},Caption,,0,0,0,,{line_text}"
            )

    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return ass_path


# ---------------------------------------------------------------------------
# 6. Audio Peak Detection & Mastering (Step 3D-1)
# ---------------------------------------------------------------------------

def detect_audio_peaks(video_path, max_peaks=3, min_spacing=6.0, min_time=2.5):
    """Finds top emotional/hype loudness peak timestamps in seconds using FFmpeg PCM + NumPy."""
    times, rms_arr = _extract_rms_profile(video_path, step_sec=0.25)
    if len(rms_arr) == 0:
        return []

    threshold = float(np.mean(rms_arr) + 1.15 * np.std(rms_arr))
    ranked = sorted(
        [(float(rms_arr[idx]), float(times[idx])) for idx in range(len(rms_arr)) if times[idx] >= min_time and rms_arr[idx] >= threshold],
        reverse=True,
    )

    chosen = []
    for _, peak_t in ranked:
        if all(abs(peak_t - c) >= min_spacing for c in chosen):
            chosen.append(peak_t)
        if len(chosen) >= max_peaks:
            break
    return sorted(chosen)


def _build_zoom_expr(peak_times, duration, time_var="t"):
    """Builds smooth FFmpeg zoom expression: subtle intro push-in + peak punch-zooms."""
    terms = ["1"]
    if duration >= 2.5:
        terms.append(f"0.05*between({time_var},0,2.4)*sin(PI*{time_var}/2.4)")
    for pt in peak_times:
        if pt + 0.5 <= duration:
            terms.append(
                f"0.12*between({time_var},{pt:.2f},{pt+0.55:.2f})*sin(PI*({time_var}-{pt:.2f})/0.55)"
            )
    return "+".join(terms)


def _zoom_chain(out_w, out_h, zoom_expr, target_fps):
    """Multi-threaded bicubic zoom+crop filter chain avoiding single-core zoompan overhead."""
    w_expr = f"max({out_w},trunc({out_w}*({zoom_expr})/2)*2)"
    h_expr = f"max({out_h},trunc({out_h}*({zoom_expr})/2)*2)"
    return (
        f"scale='{w_expr}':'{h_expr}':eval=frame:flags=bicubic,"
        f"crop={out_w}:{out_h}:(iw-{out_w})/2:(ih-{out_h})/2,fps={target_fps},setsar=1"
    )


def _escape_ffmpeg_path(path):
    return str(path).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def _has_nvenc():
    return has_nvenc()


# ---------------------------------------------------------------------------
# 7. Final Pro FFmpeg Renderer (Step 3D-2)
# ---------------------------------------------------------------------------

def _concat_video_segments(src_video, segments, out_path, target_fps=60, use_nvenc=True):
    """Extracts and stitches segments sequentially so FFmpeg peak RAM stays <500 MB (zero OOM)."""
    work_dir = BASE_DIR / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    seg_paths = []
    aligned_segments = []
    list_path = work_dir / "_seg_concat.txt"

    try:
        for idx, (seg_s, seg_e) in enumerate(segments):
            frames = max(1, round((seg_e - seg_s) * target_fps))
            dur = round(frames / target_fps, 4)
            seg_path = work_dir / f"_seg_{idx:03d}.mkv"

            def _extract(nvenc):
                dec = ["-hwaccel", "cuda"] if nvenc else []
                enc = (
                    ["-c:v", "h264_nvenc", "-preset", "p3", "-cq", "16"]
                    if nvenc
                    else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16"]
                )
                subprocess.run(
                    [
                        "ffmpeg", "-y",
                        *dec,
                        "-ss", f"{seg_s:.3f}",
                        "-t", f"{dur:.4f}",
                        "-i", str(src_video),
                        "-map", "0:v:0", "-map", "0:a:0?",
                        "-pix_fmt", "yuv420p",
                        "-avoid_negative_ts", "make_zero",
                        "-threads", "4",
                        "-r", str(target_fps),
                        *enc,
                        "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2",
                        "-shortest",
                        str(seg_path),
                    ],
                    check=True,
                )

            try:
                _extract(use_nvenc)
            except subprocess.CalledProcessError:
                if not use_nvenc:
                    raise
                use_nvenc = False
                _extract(False)

            seg_paths.append(seg_path)
            aligned_segments.append((round(seg_s, 4), round(seg_s + dur, 4)))

        list_lines = [f"file '{p.as_posix()}'" for p in seg_paths]
        list_path.write_text("\n".join(list_lines) + "\n", encoding="utf-8")

        subprocess.run(
            [
                "ffmpeg", "-y",
                "-fflags", "+genpts",
                "-f", "concat", "-safe", "0",
                "-i", str(list_path),
                "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart",
                str(out_path),
            ],
            check=True,
        )
    finally:
        list_path.unlink(missing_ok=True)
        for sp in seg_paths:
            sp.unlink(missing_ok=True)

    return out_path, aligned_segments, use_nvenc


def _prepend_climax_flash_hook(video_path, peak_times, total_duration, flash_sec=0.9, target_fps=60, use_nvenc=True):
    """Prepends a 0.9s climax reaction flash teaser at 0.0s before the clip story."""
    work_dir = BASE_DIR / "work"
    out_path = work_dir / "flashhook_clip.mp4"
    anchor = peak_times[-1] if peak_times else total_duration * 0.72
    f_start = max(2.0, min(total_duration - flash_sec - 0.1, anchor - 0.35))
    f_end = min(total_duration, f_start + flash_sec)
    _, aligned, _ = _concat_video_segments(
        video_path,
        [(f_start, f_end), (0.0, total_duration)],
        out_path,
        target_fps=target_fps,
        use_nvenc=use_nvenc,
    )
    actual_flash = round(aligned[0][1] - aligned[0][0], 3)
    return out_path, actual_flash


def _build_layout_filter(eff_mode, framing, frame_w, frame_h, dur_sec, zoom_expr, target_fps):
    """Builds the `[layout]` 1080x1920 FFmpeg filter graph cleanly for any framing mode."""
    if eff_mode == "split_facecam":
        fx, fy, fw, fh = framing["top_crop"]
        bx, by, bw, bh = framing["bottom_crop"]
        return (
            f"[0:v]split=2[vtop_in][vbot_in];"
            f"[vtop_in]crop={fw}:{fh}:{fx}:{fy},{_zoom_chain(OUT_W, GAMING_TOP_H, zoom_expr, target_fps)}[top];"
            f"[vbot_in]crop={bw}:{bh}:{bx}:{by},scale={OUT_W}:{GAMING_BOTTOM_H}:flags=bicubic,fps={target_fps},setsar=1[bot];"
            f"color=c=0x111827:s={OUT_W}x{DIVIDER_H}:r={target_fps}:d={dur_sec:.3f}[bar];"
            f"[top][bar][bot]vstack=inputs=3:shortest=1[layout]"
        )

    if eff_mode == "split_2_speakers":
        tx, ty, tw, th = framing["top_crop"]
        bx, by, bw, bh = framing["bottom_crop"]
        return (
            f"[0:v]split=2[vtop_in][vbot_in];"
            f"[vtop_in]crop={tw}:{th}:{tx}:{ty},{_zoom_chain(OUT_W, PODCAST_SPLIT_H, zoom_expr, target_fps)}[top];"
            f"[vbot_in]crop={bw}:{bh}:{bx}:{by},scale={OUT_W}:{PODCAST_SPLIT_H}:flags=bicubic,fps={target_fps},setsar=1[bot];"
            f"color=c=0x111827:s={OUT_W}x{DIVIDER_H}:r={target_fps}:d={dur_sec:.3f}[bar];"
            f"[top][bar][bot]vstack=inputs=3:shortest=1[layout]"
        )

    if eff_mode in ("smooth_pan", "fullcam"):
        fr = framing.get("subject_framing", framing)
        cw, ch, x_expr = fr["crop_w"], fr["crop_h"], fr["x_expr"]
        return f"[0:v]crop={cw}:{ch}:'{x_expr}':0,{_zoom_chain(OUT_W, OUT_H, zoom_expr, target_fps)}[layout]"

    if eff_mode == "subject_crop":
        cx, cy, cw, ch = framing["crop"]
        return f"[0:v]crop={cw}:{ch}:{cx}:{cy},{_zoom_chain(OUT_W, OUT_H, zoom_expr, target_fps)}[layout]"

    # Upgraded universal landscape/portrait non-face fill (no tiny dark 16:9 letterboxes)
    if frame_w <= frame_h:
        return (
            f"[0:v]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,"
            f"crop={OUT_W}:{OUT_H},{_zoom_chain(OUT_W, OUT_H, zoom_expr, target_fps)}[layout]"
        )

    act_w = min(frame_w, int(round(frame_h * 1.18)) & ~1)
    act_h = frame_h - (frame_h % 2)
    act_x = max(0, (frame_w - act_w) // 2)
    fg_h = min(OUT_H, int(round(OUT_W * (act_h / act_w))) & ~1)
    return (
        f"[0:v]split=2[bg_in][fg_in];"
        f"[bg_in]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,"
        f"crop={OUT_W}:{OUT_H},setsar=1,gblur=sigma=24,eq=brightness=-0.05:saturation=1.25[bg];"
        f"[fg_in]crop={act_w}:{act_h}:{act_x}:0,{_zoom_chain(OUT_W, fg_h, zoom_expr, target_fps)}[fg];"
        f"[bg][fg]overlay=(W-w)/2:(H-h)/2:shortest=1[layout]"
    )


def _render_multi_shot_layout(src_video, shots, frame_w, frame_h, target_fps, has_audio=True, use_nvenc=True):
    """Renders heterogeneous mid-clip shots (e.g. FullCam -> Split Gameplay) sequentially into 1080x1920 MKV."""
    work_dir = BASE_DIR / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    out_mkv = work_dir / "shot_layout_clip.mkv"
    list_path = work_dir / "_shot_concat.txt"
    shot_paths = []

    try:
        for idx, (s_t, e_t, fr) in enumerate(shots):
            dur = max(0.2, round(e_t - s_t, 4))
            sp = work_dir / f"_shot_{idx:03d}.mkv"
            layout_fc = _build_layout_filter(fr["mode"], fr, frame_w, frame_h, dur, "1", target_fps)

            def _run_shot(nvenc):
                dec = ["-hwaccel", "cuda"] if nvenc else []
                enc = (
                    ["-c:v", "h264_nvenc", "-preset", "p3", "-cq", "16"]
                    if nvenc
                    else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16"]
                )
                inputs = [*dec, "-ss", f"{s_t:.3f}", "-t", f"{dur:.4f}", "-i", str(src_video)]
                if has_audio:
                    a_args = ["-map", "0:a", "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2"]
                else:
                    inputs += ["-f", "lavfi", "-t", f"{dur:.4f}", "-i", "anullsrc=r=44100:cl=stereo"]
                    a_args = ["-map", "1:a", "-c:a", "pcm_s16le"]
                subprocess.run(
                    [
                        "ffmpeg", "-y",
                        "-threads", "4",
                        "-filter_complex_threads", "4",
                        *inputs,
                        "-avoid_negative_ts", "make_zero",
                        "-filter_complex", f"{layout_fc};[layout]format=yuv420p[vshot]",
                        "-map", "[vshot]",
                        *a_args,
                        "-r", str(target_fps),
                        *enc,
                        "-shortest",
                        str(sp),
                    ],
                    check=True,
                )

            try:
                _run_shot(use_nvenc)
            except subprocess.CalledProcessError:
                if not use_nvenc:
                    raise
                use_nvenc = False
                _run_shot(False)
            shot_paths.append(sp)

        list_path.write_text("\n".join(f"file '{p.as_posix()}'" for p in shot_paths) + "\n", encoding="utf-8")
        subprocess.run(
            ["ffmpeg", "-y", "-fflags", "+genpts", "-f", "concat", "-safe", "0", "-i", str(list_path), "-c", "copy", str(out_mkv)],
            check=True,
        )
    finally:
        list_path.unlink(missing_ok=True)
        for sp in shot_paths:
            sp.unlink(missing_ok=True)

    return out_mkv, use_nvenc


def render_short(
    video_path,
    output_path,
    category="gaming_cam",
    hook_text=None,
    power_words=None,
    enable_jump_cuts=True,
    enable_sfx=True,
    enable_flash_hook=False,
    whisper_model="base.en",
    stream_cam_profile=None,
    layout_override="auto",
    language=None,
):
    """Renders a 1080x1920 60fps pro-edited Short with scene-aware framing, jump cuts, captions, SFX & mastering."""
    if category not in VALID_CATEGORIES:
        raise ValueError(f"Unsupported category {category!r}; choose from {VALID_CATEGORIES}")

    src_video = Path(video_path)
    out_video = Path(output_path)
    out_video.parent.mkdir(parents=True, exist_ok=True)
    work_dir = BASE_DIR / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    meta = probe_video(src_video)
    target_fps = min(60, max(24, int(round(meta["fps"]))))
    has_audio = meta.get("has_audio", True)

    # 1. Word transcription & optional dead-air jump cuts (skipped safely if input clip has no audio)
    words = transcribe_words(src_video, model_size=whisper_model, language=language) if has_audio else []
    segments = (
        plan_jump_cuts(words, meta["duration"], video_path=src_video)
        if (enable_jump_cuts and has_audio)
        else [(0.0, round(meta["duration"], 3))]
    )

    working_video = src_video
    use_nvenc = _has_nvenc()
    if len(segments) > 1:
        cut_video = work_dir / "jumpcut_clip.mp4"
        working_video, aligned_segments, use_nvenc = _concat_video_segments(
            src_video,
            segments,
            cut_video,
            target_fps=target_fps,
            use_nvenc=use_nvenc,
        )
        segments = aligned_segments
        words = remap_words_to_cuts(words, segments)
        meta = probe_video(working_video)

    # 2. Optional 0.9s climax flash-forward teaser prepended at 0.0s
    flash_offset = 0.0
    if enable_flash_hook and has_audio and meta["duration"] >= 15.0:
        pre_peaks = detect_audio_peaks(working_video)
        working_video, flash_offset = _prepend_climax_flash_hook(
            working_video, pre_peaks, meta["duration"], target_fps=target_fps, use_nvenc=use_nvenc
        )
        words = [
            {
                "word": w["word"],
                "start": round(w["start"] + flash_offset, 3),
                "end": round(w["end"] + flash_offset, 3),
            }
            for w in words
        ]
        meta = probe_video(working_video)

    # 3. Scene-aware vision analysis + audio peaks
    face_info = detect_facecam(working_video, sample_interval_sec=1.0)
    peak_times = detect_audio_peaks(working_video) if has_audio else []
    zoom_expr = _build_zoom_expr(peak_times, meta["duration"])

    scene_mode = category
    detected_profile = stream_cam_profile
    shot_layout_tmp = None
    shots = None

    if category == "gaming_cam":
        override = (layout_override or "auto").strip().lower()
        if override == "fullcam":
            shots = [(0.0, round(meta["duration"], 3), {
                "mode": "fullcam",
                "has_facecam": False,
                "subject_framing": compute_podcast_framing(face_info),
            })]
        elif override == "gameplay_only":
            shots = [(0.0, round(meta["duration"], 3), {"mode": "gameplay_only", "has_facecam": False})]
        elif override == "split_facecam":
            fr = compute_gaming_crops(working_video, face_info, stream_cam_profile=stream_cam_profile)
            shots = [(0.0, round(meta["duration"], 3), fr)]
        else:
            shots = plan_gaming_shots(
                working_video, face_info, meta["duration"], stream_cam_profile=stream_cam_profile
            )

        for _, _, fr in shots:
            if fr.get("profile_box"):
                detected_profile = fr["profile_box"]
                break

        if len(shots) == 1:
            scene_mode = shots[0][2]["mode"]
            layout_graph = _build_layout_filter(
                scene_mode,
                shots[0][2],
                face_info["frame_w"],
                face_info["frame_h"],
                meta["duration"],
                zoom_expr,
                target_fps,
            )
        else:
            scene_mode = "mixed"
            shot_layout_tmp, use_nvenc = _render_multi_shot_layout(
                working_video,
                shots,
                face_info["frame_w"],
                face_info["frame_h"],
                target_fps,
                has_audio=has_audio,
                use_nvenc=use_nvenc,
            )
            working_video = shot_layout_tmp
            has_audio = True
            layout_graph = f"[0:v]{_zoom_chain(OUT_W, OUT_H, zoom_expr, target_fps)}[layout]"
    elif category == "podcast":
        framing = compute_podcast_framing(face_info)
        scene_mode = framing["layout"]
        layout_graph = _build_layout_filter(
            scene_mode, framing, face_info["frame_w"], face_info["frame_h"], meta["duration"], zoom_expr, target_fps
        )
    else:
        framing = compute_normal_framing(face_info)
        scene_mode = framing["layout"]
        layout_graph = _build_layout_filter(
            scene_mode, framing, face_info["frame_w"], face_info["frame_h"], meta["duration"], zoom_expr, target_fps
        )

    # Place divider HookBanner when split_facecam owns the opening 0-2.2s; otherwise place at top safe zone
    opens_split = (
        scene_mode == "split_facecam"
        or (scene_mode == "mixed" and shots and shots[0][2]["mode"] == "split_facecam" and shots[0][1] >= 2.2)
    )
    ass_category = "gaming_cam" if opens_split else ("podcast" if category == "podcast" else "normal")
    ass_path = work_dir / "captions.ass"
    generate_ass_subtitles(
        words,
        ass_path,
        hook_text=hook_text,
        power_words=power_words,
        category=ass_category,
    )

    ass_escaped = _escape_ffmpeg_path(ass_path)
    video_chain = (
        f"{layout_graph};"
        f"[layout]eq=contrast=1.05:saturation=1.12,"
        f"ass='{ass_escaped}',format=yuv420p[vfinal]"
    )

    # 5. Audio mastering + optional SFX mixing (with silent-video fallback)
    ffmpeg_inputs = ["-i", str(working_video)]
    next_in_idx = 1
    if has_audio:
        base_audio_spec = "[0:a]"
    else:
        ffmpeg_inputs += ["-f", "lavfi", "-t", f"{meta['duration']:.3f}", "-i", "anullsrc=r=44100:cl=stereo"]
        base_audio_spec = f"[{next_in_idx}:a]"
        next_in_idx += 1

    audio_base = (
        f"{base_audio_spec}aformat=sample_rates=44100:channel_layouts=stereo,"
        "highpass=f=80,acompressor=threshold=-18dB:ratio=3:attack=5:release=60[voice]"
    )

    sfx_chains = []
    sfx_labels = ["[voice]"]
    if enable_sfx:
        sfx_paths = ensure_sfx_assets()
        hook_sfx = sfx_paths["riser"] if flash_offset > 0 else sfx_paths["whoosh"]
        ffmpeg_inputs += ["-i", str(hook_sfx)]
        idx = next_in_idx
        next_in_idx += 1
        sfx_chains.append(
            f"[{idx}:a]aformat=sample_rates=44100:channel_layouts=stereo,volume=-14dB[sfx{idx}]"
        )
        sfx_labels.append(f"[sfx{idx}]")

        for pt in peak_times:
            idx = next_in_idx
            next_in_idx += 1
            delay_ms = int(round(pt * 1000))
            ffmpeg_inputs += ["-i", str(sfx_paths["pop"])]
            sfx_chains.append(
                f"[{idx}:a]aformat=sample_rates=44100:channel_layouts=stereo,"
                f"adelay={delay_ms}|{delay_ms},volume=-15dB[sfx{idx}]"
            )
            sfx_labels.append(f"[sfx{idx}]")

    if len(sfx_labels) > 1:
        audio_chain = (
            f"{audio_base};{';'.join(sfx_chains)};"
            f"{''.join(sfx_labels)}amix=inputs={len(sfx_labels)}:duration=first:normalize=0,"
            f"loudnorm=I=-14:TP=-1.0:LRA=7[afinal]"
        )
    else:
        audio_chain = f"{audio_base};[voice]loudnorm=I=-14:TP=-1.0:LRA=7[afinal]"

    filter_complex = f"{video_chain};{audio_chain}"

    def _build_cmd(nvenc):
        dec = ["-hwaccel", "cuda"] if nvenc else []
        vcodec_args = (
            ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "19", "-b:v", "8M", "-maxrate", "12M"]
            if nvenc
            else ["-c:v", "libx264", "-preset", "medium", "-crf", "18"]
        )
        return [
            "ffmpeg", "-y",
            "-threads", "4",
            "-filter_complex_threads", "4",
            *dec,
            *ffmpeg_inputs,
            "-filter_complex", filter_complex,
            "-map", "[vfinal]",
            "-map", "[afinal]",
            "-r", str(target_fps),
            *vcodec_args,
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-movflags", "+faststart",
            str(out_video),
        ]

    used_encoder = "h264_nvenc" if use_nvenc else "libx264"
    try:
        try:
            subprocess.run(_build_cmd(use_nvenc), check=True)
        except subprocess.CalledProcessError:
            if not use_nvenc:
                raise
            used_encoder = "libx264"
            subprocess.run(_build_cmd(False), check=True)
    finally:
        if shot_layout_tmp is not None:
            shot_layout_tmp.unlink(missing_ok=True)

    return {
        "output_path": out_video,
        "category": category,
        "scene_mode": scene_mode,
        "stream_cam_profile": detected_profile,
        "duration": meta["duration"],
        "fps": target_fps,
        "encoder": used_encoder,
        "jump_cuts": len(segments),
        "flash_hook_sec": flash_offset,
        "audio_peaks": peak_times,
        "words_count": len(words),
        "ass_path": ass_path,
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
