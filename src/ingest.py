import ctypes
import gc
import hashlib
import html
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
TIMESTAMP_RE = re.compile(
    r"^(?:(\d{2}):)?(\d{2}):(\d{2})[.,]\d{3}\s+-->\s+(?:(\d{2}):)?(\d{2}):(\d{2})[.,]\d{3}"
)
_LINE_TS_RE = re.compile(r"^\[(\d{2}:\d{2}:\d{2})\]\s*(.+)$")
_CUDA_LIBS_PRELOADED = False
_NVENC_CACHE = None


def has_nvenc():
    """Returns True when FFmpeg supports NVIDIA `h264_nvenc` hardware encoding."""
    global _NVENC_CACHE
    if _NVENC_CACHE is None:
        res = subprocess.run(["ffmpeg", "-encoders"], capture_output=True, text=True)
        _NVENC_CACHE = "h264_nvenc" in res.stdout
    return _NVENC_CACHE


def ensure_whisper_cuda_libs():
    """Preloads CUDA 12 cuBLAS + cuDNN 9 libraries with RTLD_GLOBAL so CTranslate2 runs on GPU without cu12 env edits."""
    global _CUDA_LIBS_PRELOADED
    if _CUDA_LIBS_PRELOADED:
        return True

    prefix = Path(sys.prefix)
    nvidia_root = next(prefix.glob("lib/python*/site-packages/nvidia"), None)
    conda_pkgs = prefix.parent.parent / "pkgs"
    cublas12_dirs = sorted(conda_pkgs.glob("libcublas-12.*/lib")) if conda_pkgs.is_dir() else []

    candidates = []
    if nvidia_root and nvidia_root.is_dir():
        for pat in ("cublas/lib/libcublasLt.so.12", "cublas/lib/libcublas.so.12", "cudnn/lib/libcudnn_ops.so.9", "cudnn/lib/libcudnn_cnn.so.9", "cudnn/lib/libcudnn.so.9"):
            p = nvidia_root / pat
            if p.exists():
                candidates.append(p)
    if cublas12_dirs:
        for name in ("libcublasLt.so.12", "libcublas.so.12"):
            p = cublas12_dirs[-1] / name
            if p.exists():
                candidates.append(p)

    loaded_cublas = False
    for lib_path in candidates:
        try:
            ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
            if "libcublas.so.12" in lib_path.name:
                loaded_cublas = True
        except OSError:
            pass

    _CUDA_LIBS_PRELOADED = True
    return loaded_cublas


def run_whisper_with_fallback(model_name, fn):
    """Runs `fn(model)` on RTX GPU (CUDA float16) and cleanly falls back to CPU int8 if CUDA is unavailable."""
    from faster_whisper import WhisperModel

    ensure_whisper_cuda_libs()
    model = None
    try:
        model = WhisperModel(model_name, device="cuda", compute_type="float16")
        return fn(model)
    except Exception as cuda_err:
        print(f"Whisper CUDA fallback to CPU int8 ({cuda_err})", flush=True)
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        return fn(model)
    finally:
        del model
        gc.collect()


def yt_dlp_base_cmd():
    """Returns base yt-dlp command including local Node.js runtime when available."""
    cmd = ["yt-dlp", "--retries", "5", "--fragment-retries", "5"]
    node_path = shutil.which("node") or str(Path.home() / ".local" / "bin" / "node")
    if node_path and Path(node_path).exists():
        cmd += ["--js-runtimes", f"node:{node_path}"]
    return cmd


def _extract_yt_dlp_error(stderr_text):
    """Returns the most informative error line from yt-dlp stderr."""
    lines = [ln.strip() for ln in (stderr_text or "").splitlines() if ln.strip()]
    err_lines = [ln for ln in lines if "ERROR:" in ln]
    return err_lines[-1] if err_lines else (lines[-1] if lines else "yt-dlp failed")


def _run_yt_dlp(cmd, retries=2, backoff_sec=1.5):
    """Runs yt-dlp with retries on transient failures and surfaces readable stderr on error."""
    last_res = None
    for attempt in range(1, retries + 1):
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            return res
        last_res = res
        if attempt < retries:
            time.sleep(backoff_sec * attempt)
    detail = _extract_yt_dlp_error(last_res.stderr if last_res else "")
    raise RuntimeError(f"yt-dlp error: {detail}")


def download_subtitles(url):
    """Downloads English subtitles (manual or auto-generated) as VTT into work/, tolerating partial HTTP 429s."""
    if not url or not isinstance(url, str):
        raise ValueError("A valid video URL is required")

    work_dir = BASE_DIR / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    for old_sub in work_dir.glob("sub*.vtt"):
        old_sub.unlink()

    # Request only English tracks (avoid en-.* which hits 429s across 25+ auto-translated dubs)
    cmd = [
        *yt_dlp_base_cmd(),
        "--no-playlist",
        "--skip-download",
        "--write-subs",
        "--write-auto-subs",
        "--sub-langs", "en,en-orig,en-US,en-GB",
        "--sub-format", "vtt",
        "-o", str(work_dir / "sub.%(ext)s"),
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)

    preferred_names = ("sub.en.vtt", "sub.en-orig.vtt", "sub.en-US.vtt", "sub.en-GB.vtt")
    for name in preferred_names:
        cand = work_dir / name
        if cand.is_file() and cand.stat().st_size > 50:
            return cand

    matches = sorted(
        (p for p in work_dir.glob("sub*.vtt") if p.is_file() and p.stat().st_size > 50),
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    if matches:
        return matches[0]

    hint = _extract_yt_dlp_error(res.stderr) if res.returncode != 0 else "no English VTT returned"
    raise FileNotFoundError(f"No English VTT subtitles found ({hint})")


def get_video_info(url):
    """Fetches channel, title, duration (sec), language, and YouTube heatmap without downloading media."""
    if not url or not isinstance(url, str):
        raise ValueError("A valid video URL is required")

    cmd = [
        *yt_dlp_base_cmd(),
        "--no-playlist",
        "--skip-download",
        "--dump-single-json",
        url,
    ]
    result = _run_yt_dlp(cmd, retries=2)
    raw_lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not raw_lines:
        raise ValueError("Empty yt-dlp metadata output")

    data = json.loads(raw_lines[-1])
    duration = int(float(data.get("duration") or 0))
    if duration <= 0:
        raise ValueError("Video duration is 0s (active live stream or unavailable VOD); try again once seekable.")
    return {
        "channel": str(data.get("channel") or data.get("uploader") or "Unknown").strip(),
        "title": str(data.get("title") or "Untitled Video").strip(),
        "duration": duration,
        "language": str(data.get("language") or "").strip(),
        "heatmap": data.get("heatmap") or [],
    }


def _format_cue_start(match):
    hours = match.group(1) or "00"
    minutes = match.group(2)
    seconds = match.group(3)
    return f"{hours}:{minutes}:{seconds}"


def _ts_to_sec(ts):
    h, m, s = [int(p) for p in ts.split(":")]
    return h * 3600 + m * 60 + s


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
        ts_match = TIMESTAMP_RE.match(stripped)
        if ts_match:
            in_note_block = False
            current_ts = _format_cue_start(ts_match)
            continue
        if in_note_block:
            continue
        upper = stripped.upper()
        if upper.startswith(("NOTE", "STYLE", "REGION")):
            in_note_block = True
            continue
        if stripped in ("WEBVTT", "##") or stripped.startswith(("Kind:", "Language:")):
            continue
        if current_ts is None or stripped.isdigit():
            continue

        cleaned = re.sub(r"<[^>]+>", "", stripped)
        cleaned = html.unescape(cleaned).replace("\u200b", "").replace("\ufeff", "")
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned or cleaned == last_spoken:
            continue

        last_spoken = cleaned
        clean_lines.append(f"[{current_ts}] {cleaned}")

    return clean_lines


def compact_vtt_blocks(vtt_lines, block_sec=15):
    """Merges consecutive '[HH:MM:SS] text' cues into compact ~`block_sec` dialogue blocks."""
    blocks = []
    block_start_ts = None
    block_start_sec = None
    buf = []

    for line in vtt_lines:
        m = _LINE_TS_RE.match(line.strip())
        if not m:
            if line.strip():
                buf.append(line.strip())
            continue

        ts, text = m.group(1), m.group(2).strip()
        sec = _ts_to_sec(ts)
        if block_start_sec is None:
            block_start_ts = ts
            block_start_sec = sec
            buf = [text]
        elif sec - block_start_sec < block_sec and len(buf) < 6:
            buf.append(text)
        else:
            blocks.append(f"[{block_start_ts}] {' '.join(buf)}")
            block_start_ts = ts
            block_start_sec = sec
            buf = [text]

    if buf:
        prefix = f"[{block_start_ts}] " if block_start_ts else ""
        blocks.append(f"{prefix}{' '.join(buf)}")

    return blocks


_CHAT_HYPE_RE = re.compile(
    r"\b(?:w+|lol+|lmao+|lmfao+|omg+|wtf+|bro+|bruh|clip|insane|crazy|wild|noo+|yes+)\b|[!?]{2,}|[\U0001F300-\U0001FAFF]",
    re.IGNORECASE,
)


def _sec_to_hhmmss(sec):
    total = max(0, int(sec))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def download_live_chat(url):
    """Downloads YouTube live_chat replay JSON if available, else returns None."""
    work_dir = BASE_DIR / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    for old in work_dir.glob("chat*.json*"):
        old.unlink(missing_ok=True)

    cmd = [
        *yt_dlp_base_cmd(),
        "--no-playlist",
        "--skip-download",
        "--write-subs",
        "--sub-langs", "live_chat",
        "-o", str(work_dir / "chat.%(ext)s"),
        url,
    ]
    subprocess.run(cmd, capture_output=True, text=True)
    matches = sorted(p for p in work_dir.glob("chat*.json*") if p.is_file() and p.stat().st_size > 0)
    return matches[0] if matches else None


def score_live_chat_buckets(chat_path, duration_sec, bucket_sec=15):
    """Computes normalized 0..1 viewer-hype density scores per `bucket_sec` window from live_chat JSON."""
    n_buckets = max(1, math.ceil(max(1, duration_sec) / bucket_sec))
    scores = [0.0] * n_buckets
    if not chat_path or not Path(chat_path).exists():
        return scores

    with Path(chat_path).open("r", encoding="utf-8", errors="ignore") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            replay = obj.get("replayChatItemAction") or {}
            offset_ms = replay.get("videoOffsetTimeMsec")
            if offset_ms is None:
                continue
            sec = max(0.0, float(offset_ms) / 1000.0)
            b_idx = min(n_buckets - 1, int(sec // bucket_sec))
            for act in replay.get("actions") or []:
                renderer = ((act.get("addChatItemAction") or {}).get("item") or {}).get("liveChatTextMessageRenderer")
                if not renderer:
                    continue
                msg = "".join(r.get("text", "") for r in (renderer.get("message") or {}).get("runs") or [])
                hype_hits = len(_CHAT_HYPE_RE.findall(msg))
                scores[b_idx] += 1.0 + 0.8 * min(3, hype_hits)

    peak = max(scores) if scores else 0.0
    if peak <= 0.0:
        return scores
    return [round(v / peak, 4) for v in scores]


def _download_low_bitrate_audio(url):
    """Downloads lightweight low-bitrate original audio stream (~48-64kbps) into work/ for excitement scanning."""
    work_dir = BASE_DIR / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    for old in work_dir.glob("fallback_audio*"):
        old.unlink(missing_ok=True)

    cmd = [
        *yt_dlp_base_cmd(),
        "--no-playlist",
        "-f", "ba[format_note*=original][abr<=96]/139/ba[abr<=96]/ba[format_note*=original]/ba/worst",
        "-o", str(work_dir / "fallback_audio.%(ext)s"),
        url,
    ]
    _run_yt_dlp(cmd, retries=2)
    matches = sorted(
        p for p in work_dir.glob("fallback_audio.*")
        if p.is_file() and not p.name.endswith((".part", ".ytdl")) and p.stat().st_size > 1024
    )
    if not matches:
        raise FileNotFoundError("Failed to download fallback audio stream")
    return matches[0]


def _scan_audio_excitement(audio_path, duration_sec=0, bucket_sec=15):
    """Streams 8kHz mono PCM in chunks (<10 MB RAM) and computes normalized 0..1 reaction spike scores."""
    sr = 8000
    chunk_bytes = sr * bucket_sec * 2
    proc = subprocess.Popen(
        [
            "ffmpeg", "-v", "error",
            "-i", str(audio_path),
            "-ac", "1", "-ar", str(sr), "-f", "s16le",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
    )
    rms_list = []
    peak_list = []
    try:
        while True:
            raw = proc.stdout.read(chunk_bytes)
            if not raw:
                break
            if len(raw) % 2:
                raw = raw[:-1]
            if not raw:
                break
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
            rms_list.append(float(np.sqrt(np.mean(samples ** 2))))
            peak_list.append(float(np.percentile(np.abs(samples), 98)))
    finally:
        proc.stdout.close()
        proc.wait()

    if not rms_list:
        n_buckets = max(1, math.ceil(max(1, duration_sec) / bucket_sec))
        return [0.0] * n_buckets

    rms_arr = np.array(rms_list, dtype=np.float32)
    peak_arr = np.array(peak_list, dtype=np.float32)
    med = float(np.median(rms_arr)) or 1.0
    raw_spikes = np.maximum(0.0, (rms_arr - med) / med) + 0.35 * (peak_arr / (med + 1.0))
    max_s = float(np.max(raw_spikes)) or 1.0
    scores = [round(float(v / max_s), 4) for v in raw_spikes]

    if duration_sec > 0:
        target_n = max(1, math.ceil(duration_sec / bucket_sec))
        if len(scores) < target_n:
            scores.extend([0.0] * (target_n - len(scores)))
        elif len(scores) > target_n:
            scores = scores[:target_n]
    return scores


def _select_excitement_windows(combined_scores, bucket_sec=15, duration_sec=0, win_sec=65, max_windows=26):
    """Selects diverse non-overlapping excitement windows spread evenly across the full stream timeline."""
    n = len(combined_scores)
    total_dur = max(duration_sec, n * bucket_sec)
    if n == 0 or total_dur <= win_sec:
        return [(0, max(1, int(total_dur)))]

    min_gap = win_sec + 10
    chosen_centers = []

    def _can_add(center_sec):
        return all(abs(center_sec - c) >= min_gap for c in chosen_centers)

    # Guarantee coverage across chapters/zones of long VODs
    num_zones = min(8, max(2, n // 24))
    zone_len = max(1, n // num_zones)
    for z in range(num_zones):
        lo = z * zone_len
        hi = n if z == num_zones - 1 else (z + 1) * zone_len
        ranked_zone = sorted(range(lo, hi), key=lambda i: combined_scores[i], reverse=True)
        added = 0
        for b_idx in ranked_zone:
            center = b_idx * bucket_sec + (bucket_sec // 2)
            if _can_add(center):
                chosen_centers.append(center)
                added += 1
                if added >= 2:
                    break

    # Fill remaining budget with global peak buckets
    for b_idx in sorted(range(n), key=lambda i: combined_scores[i], reverse=True):
        if len(chosen_centers) >= max_windows:
            break
        center = b_idx * bucket_sec + (bucket_sec // 2)
        if _can_add(center):
            chosen_centers.append(center)

    half = win_sec // 2
    windows = []
    for c in sorted(chosen_centers):
        ws = max(0, int(c - half))
        we = min(int(total_dur), ws + win_sec)
        if we - ws >= 20:
            windows.append((ws, we))
    return windows


def build_audio_fallback_transcript(
    url,
    duration_sec=0,
    heatmap=None,
    whisper_model="tiny.en",
    language=None,
    use_cache=True,
):
    """Generates timestamped Whisper transcript lines + excitement heatmap when YouTube VTT captions are missing."""
    eff_model = whisper_model
    if language and not language.lower().startswith("en") and eff_model.endswith(".en"):
        eff_model = eff_model[:-3]

    work_dir = BASE_DIR / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    sig = hashlib.sha1(f"{url}|{duration_sec}|{eff_model}".encode("utf-8")).hexdigest()[:12]
    cache_path = work_dir / f"transcript_fallback_{sig}.json"
    if use_cache and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("lines"):
                print(f"      Loaded cached audio/chat fallback transcript ({len(cached['lines'])} lines)", flush=True)
                return cached["lines"], cached.get("heatmap") or []
        except Exception:
            pass

    bucket_sec = 15
    audio_path = None
    chat_path = None
    temp_wav = work_dir / "_fallback_slice.wav"
    try:
        print("      [Fallback] Checking live_chat replay & downloading lightweight audio stream...", flush=True)
        chat_path = download_live_chat(url)
        audio_path = _download_low_bitrate_audio(url)

        audio_scores = _scan_audio_excitement(audio_path, duration_sec=duration_sec, bucket_sec=bucket_sec)
        n = len(audio_scores)
        est_dur = duration_sec or (n * bucket_sec)
        chat_scores = score_live_chat_buckets(chat_path, est_dur, bucket_sec=bucket_sec)
        if len(chat_scores) != n:
            chat_scores = (chat_scores + [0.0] * n)[:n]

        heat_scores = [0.0] * n
        for pt in heatmap or []:
            hs = float(pt.get("start_time", 0.0))
            val = float(pt.get("value", 0.0))
            idx = min(n - 1, max(0, int(hs // bucket_sec)))
            heat_scores[idx] = max(heat_scores[idx], val)

        has_chat = any(v > 0 for v in chat_scores)
        has_heat = any(v > 0 for v in heat_scores)
        w_audio = 0.60 if has_chat or has_heat else 1.0
        w_chat = 0.25 if has_chat else 0.0
        w_heat = 0.15 if has_heat else 0.0
        w_sum = w_audio + w_chat + w_heat
        combined = [
            round((w_audio * audio_scores[i] + w_chat * chat_scores[i] + w_heat * heat_scores[i]) / w_sum, 4)
            for i in range(n)
        ]

        synthetic_heatmap = [
            {"start_time": i * bucket_sec, "end_time": (i + 1) * bucket_sec, "value": combined[i]}
            for i in range(n)
        ]

        print(f"      [Fallback] Loading Whisper '{eff_model}' on GPU CUDA float16 (CPU fallback enabled)...", flush=True)

        def _transcribe_fallback(model):
            lines = []
            if est_dur <= 1800:
                print(f"      [Fallback] Transcribing full {int(est_dur)}s audio directly...", flush=True)
                segments, _ = model.transcribe(str(audio_path), beam_size=1, vad_filter=True)
                for seg in segments:
                    txt = re.sub(r"\s+", " ", seg.text).strip()
                    if txt:
                        lines.append(f"[{_sec_to_hhmmss(seg.start)}] {txt}")
            else:
                windows = _select_excitement_windows(combined, bucket_sec=bucket_sec, duration_sec=est_dur)
                print(
                    f"      [Fallback] Scanning {len(windows)} top audio/chat excitement windows across "
                    f"{int(est_dur)}s stream...",
                    flush=True,
                )
                for idx, (ws, we) in enumerate(windows, start=1):
                    temp_wav.unlink(missing_ok=True)
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-v", "error",
                            "-ss", str(ws), "-t", str(we - ws),
                            "-i", str(audio_path),
                            "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                            str(temp_wav),
                        ],
                        check=True,
                    )
                    segments, _ = model.transcribe(str(temp_wav), beam_size=1, vad_filter=True)
                    win_lines = []
                    for seg in segments:
                        txt = re.sub(r"\s+", " ", seg.text).strip()
                        if txt:
                            win_lines.append(f"[{_sec_to_hhmmss(ws + seg.start)}] {txt}")
                    if not win_lines:
                        win_lines.append(f"[{_sec_to_hhmmss(ws)}] [HIGH ENERGY AUDIO REACTION]")
                    lines.extend(win_lines)
                    if idx % 6 == 0 or idx == len(windows):
                        print(f"      [Fallback] Whisper transcribed {idx}/{len(windows)} hotspot windows...", flush=True)
            return lines

        lines = run_whisper_with_fallback(eff_model, _transcribe_fallback)

        if not lines:
            lines = [f"[{_sec_to_hhmmss(ws)}] [HIGH ENERGY STREAM MOMENT]" for ws, _ in _select_excitement_windows(combined, bucket_sec, est_dur, max_windows=10)]

        out_heatmap = heatmap if heatmap else synthetic_heatmap
        cache_path.write_text(
            json.dumps({"lines": lines, "heatmap": out_heatmap}, ensure_ascii=False),
            encoding="utf-8",
        )
        return lines, out_heatmap
    finally:
        temp_wav.unlink(missing_ok=True)
        if audio_path and Path(audio_path).exists():
            Path(audio_path).unlink(missing_ok=True)
        if chat_path and Path(chat_path).exists():
            Path(chat_path).unlink(missing_ok=True)


def get_or_build_transcript(url, duration_sec=0, heatmap=None, language=None, use_cache=True):
    """Fetches YouTube VTT subtitles when available, or falls back cleanly to audio+chat Whisper transcript."""
    try:
        vtt_path = download_subtitles(url)
        lines = parse_vtt(vtt_path)
        if len(lines) >= 3:
            return lines, (heatmap or [])
        print("      Downloaded VTT has too little dialogue — activating Audio + Live-Chat Excitement Scanner...", flush=True)
    except FileNotFoundError as exc:
        print(f"      {exc} — activating Audio + Live-Chat Excitement Scanner...", flush=True)

    return build_audio_fallback_transcript(
        url,
        duration_sec=duration_sec,
        heatmap=heatmap,
        language=language,
        use_cache=use_cache,
    )


if __name__ == "__main__":
    test_url = "https://www.youtube.com/watch?v=OIeLbmyraRQ"
    info = get_video_info(test_url)
    print(f"Channel: {info['channel']} | Title: {info['title']} | Duration: {info['duration']}s | Heatmap: {len(info['heatmap'])}")
