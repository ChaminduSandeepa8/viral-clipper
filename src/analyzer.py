from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

try:
    from src.ingest import compact_vtt_blocks, has_nvenc, parse_vtt, yt_dlp_base_cmd
except ImportError:
    from ingest import compact_vtt_blocks, has_nvenc, parse_vtt, yt_dlp_base_cmd

BASE_DIR = Path(__file__).resolve().parent.parent

# Empirically verified model tiers for this project's API key
STAGE1_MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-flash", "gemini-3.6-flash")
STAGE2_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
)

VALID_CATEGORIES = ("gaming_cam", "podcast", "normal")

HOOK_ARCHETYPES = (
    "Pattern-Interrupt Cold Open",
    "Open Curiosity Loop",
    "Bold Contrarian Hot Take",
    "Extreme Stakes / Numbers",
    "Direct Question Callout",
    "Climax Foreshadowing",
    "Mid-Action Shock Reveal",
)

_CATEGORY_GUIDANCE = {
    "gaming_cam": (
        "Focus on explosive gaming streamer moments: sudden rage, hilarious fails, "
        "jumpscares, impossible clutches, plot twists, or loud streamer/chat reactions."
    ),
    "podcast": (
        "Focus on gripping podcast moments: bold contrarian takes, heated debates, "
        "emotional stories, surprising insider secrets, or high-value life/business insights."
    ),
    "normal": (
        "Focus on high-retention standalone moments: jaw-dropping reveals, emotional twists, "
        "funny unexpected interactions, or satisfying story payoffs."
    ),
}

_VTT_LINE_TS_RE = re.compile(r"^\[(\d{2}:\d{2}:\d{2})\]\s*(.*)$")
_EXCITEMENT_WORDS = {
    "bro", "wait", "what", "why", "how", "stop", "no", "yes", "oh", "omg", "wtf",
    "crazy", "insane", "actually", "literally", "never", "impossible", "dead",
    "died", "killed", "million", "thousand", "hundred", "secret", "truth",
}


def compute_target_clips(duration_sec, max_override=None):
    """Computes target viral clip quota scaled to total video duration."""
    if max_override is not None and max_override > 0:
        return int(max_override)
    if duration_sec <= 0:
        return 5
    if duration_sec < 20 * 60:
        return 2
    if duration_sec < 60 * 60:
        return 5
    if duration_sec < 3 * 3600:
        return 9
    if duration_sec < 5 * 3600:
        return 12
    return 15


class _Stage1Clip(BaseModel):
    start_time: str
    end_time: str
    viral_score: int
    hook_archetype: str
    reason: str
    hook_banner: str
    power_words: list[str] = Field(default_factory=list)
    title: str
    caption: str
    hashtags: list[str] = Field(default_factory=list)


class _Stage1Response(BaseModel):
    clips: list[_Stage1Clip] = Field(default_factory=list)


class _Stage2Response(BaseModel):
    hook_score: int
    energy_score: int
    standalone_score: int
    payoff_score: int
    visual_score: int
    refined_start_offset: float
    refined_end_offset: float
    hook_archetype: str
    hook_banner: str
    power_words: list[str] = Field(default_factory=list)
    title: str
    caption: str
    hashtags: list[str] = Field(default_factory=list)
    reason: str


def _clean_json_text(raw_text):
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    obj_start = text.find("{")
    arr_start = text.find("[")
    starts = [i for i in (obj_start, arr_start) if i != -1]
    if starts:
        idx = min(starts)
        opener = text[idx]
        closer = "}" if opener == "{" else "]"
        end_idx = text.rfind(closer)
        if end_idx > idx:
            text = text[idx:end_idx + 1]
    # Remove trailing commas before } or ] that occasionally appear in LLM output
    text = re.sub(r",\s*([}\]])", r"\1", text)
    return text.strip()


def _ts_to_seconds(ts):
    parts = [int(float(p)) for p in ts.strip().split(":")[:3]]
    while len(parts) < 3:
        parts.insert(0, 0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def _seconds_to_ts(seconds):
    total = max(0, int(round(seconds)))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def _get_gemini_client(timeout_ms=45000):
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found in .env or environment variables")
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )


def _call_models_with_fallback(
    client,
    models,
    contents,
    use_grounding=False,
    dead_models=None,
    response_schema=None,
    preferred_first=None,
):
    """Calls Gemini models in priority order with schema enforcement and JSON validation."""
    dead = dead_models if dead_models is not None else set()
    ordered = list(models)
    if preferred_first and preferred_first in ordered:
        ordered.remove(preferred_first)
        ordered.insert(0, preferred_first)

    last_error = None

    for model_name in ordered:
        if model_name in dead:
            continue
        attempts = [True, False] if use_grounding else [False]
        for grounding in attempts:
            try:
                cfg_kwargs = {"response_mime_type": "application/json"}
                if response_schema is not None:
                    cfg_kwargs["response_schema"] = response_schema
                if grounding:
                    cfg_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(**cfg_kwargs),
                )
                if response.text:
                    json.loads(_clean_json_text(response.text))
                    return response.text, model_name
            except Exception as exc:
                last_error = exc
                msg = str(exc)
                if "404 NOT_FOUND" in msg or "429 RESOURCE_EXHAUSTED" in msg:
                    dead.add(model_name)
                    break
    raise RuntimeError(f"All Gemini attempts failed: {last_error}") from last_error


# ---------------------------------------------------------------------------
# Hotspot Radar (Multi-Signal Recall Before/With Gemini)
# ---------------------------------------------------------------------------

def score_transcript_hotspots(vtt_lines, heatmap=None, window_sec=45, step_sec=20, top_k=12):
    """Scores sliding VTT windows using heatmap + speech-velocity (WPM) + reaction cues."""
    entries = []
    for line in vtt_lines:
        m = _VTT_LINE_TS_RE.match(line.strip())
        if m:
            entries.append((_ts_to_seconds(m.group(1)), m.group(2).strip()))
    if not entries:
        return []

    max_sec = entries[-1][0]
    if max_sec <= 0:
        return []

    heatmap_pts = heatmap or []
    windows = []
    wpms = []

    for w_start in range(0, max(1, max_sec - 15), step_sec):
        w_end = w_start + window_sec
        win_items = [(t, txt) for (t, txt) in entries if w_start <= t <= w_end]
        if not win_items:
            continue

        joined = " ".join(txt for _, txt in win_items)
        words = joined.split()
        wpm = len(words) / (window_sec / 60.0)
        wpms.append(wpm)

        exclam = joined.count("!") + joined.count("?")
        turns = joined.count(">>")
        cues = len(re.findall(r"\[\s*__\s*\]|\[laughter\]|\[applause\]|\[screaming\]", joined, re.I))
        excite_hits = sum(
            1 for w in words if re.sub(r"[^\w]", "", w.lower()) in _EXCITEMENT_WORDS
        )
        hm_val = 0.0
        if heatmap_pts:
            overlapping = [
                float(pt.get("value", 0.0))
                for pt in heatmap_pts
                if float(pt.get("end_time", 0.0)) >= w_start and float(pt.get("start_time", 0.0)) <= w_end
            ]
            if overlapping:
                hm_val = max(overlapping)

        windows.append({
            "start_sec": w_start,
            "end_sec": min(max_sec, w_end),
            "wpm": wpm,
            "reaction_raw": cues * 6 + exclam * 2.5 + turns * 1.5 + excite_hits * 1.8,
            "heatmap_val": hm_val,
            "text": "\n".join(f"[{_seconds_to_ts(t)}] {txt}" for t, txt in win_items),
        })

    if not windows:
        return []

    med_wpm = statistics.median(wpms) if wpms else 120.0
    for w in windows:
        wpm_ratio = w["wpm"] / max(med_wpm, 60.0)
        wpm_score = min(25.0, max(0.0, (wpm_ratio - 0.85) * 28.0))
        react_score = min(35.0, w["reaction_raw"])
        hm_score = min(40.0, w["heatmap_val"] * 40.0)
        w["hotspot_score"] = round(wpm_score + react_score + hm_score, 2)

    windows.sort(key=lambda item: item["hotspot_score"], reverse=True)
    selected = []
    for cand in windows:
        if all(abs(cand["start_sec"] - s["start_sec"]) >= 45 for s in selected):
            selected.append(cand)
        if len(selected) >= top_k:
            break
    return selected


def _split_blocks_into_chunks(blocks, max_blocks_per_chunk=220, overlap=12):
    """Splits compacted VTT blocks so 100% of a multi-hour stream is scanned without gaps."""
    total = len(blocks)
    if total <= max_blocks_per_chunk:
        return ["\n".join(blocks)]

    chunks = []
    step = max(50, max_blocks_per_chunk - overlap)
    for start in range(0, total, step):
        chunks.append("\n".join(blocks[start:start + max_blocks_per_chunk]))
        if start + max_blocks_per_chunk >= total:
            break
    return chunks


# ---------------------------------------------------------------------------
# Candidate Normalization & VTT Boundary Snapping
# ---------------------------------------------------------------------------

def _clamp_clip_bounds(start_sec, end_sec, max_duration=0):
    """Clamps candidate timestamps cleanly within [0, max_duration] while preserving valid duration."""
    s = max(0.0, float(start_sec))
    e = float(end_sec)
    min_dur = min(22.0, max(8.0, max_duration - 2.0)) if max_duration > 0 else 22.0

    if max_duration > 0:
        if s >= max_duration - 6.0:
            s = max(0.0, max_duration - min_dur)
        if e - s < min_dur:
            e = s + min_dur
        elif e - s > 58.0:
            e = s + 52.0
        if e > max_duration:
            e = float(max_duration)
            if e - s < min_dur and max_duration > min_dur:
                s = max(0.0, e - min_dur)
    else:
        if e - s < 22.0:
            e = s + 34.0
        elif e - s > 58.0:
            e = s + 52.0

    if e <= s:
        return None
    return s, e


def _safe_int(val, default, lo, hi):
    if val is None or val == "":
        return default
    try:
        return max(lo, min(hi, int(round(float(val)))))
    except (ValueError, TypeError):
        return default


def _normalize_candidate(item, max_duration=0):
    if not isinstance(item, dict):
        return None
    if not {"start_time", "end_time", "title", "caption", "hashtags"} <= item.keys():
        return None

    try:
        start_sec = _ts_to_seconds(str(item["start_time"]))
        end_sec = _ts_to_seconds(str(item["end_time"]))
    except (ValueError, TypeError):
        return None

    if end_sec <= start_sec:
        return None

    clamped = _clamp_clip_bounds(start_sec, end_sec, max_duration=max_duration)
    if clamped is None:
        return None
    start_sec, end_sec = clamped

    viral_score = _safe_int(item.get("viral_score"), 70, 1, 100)

    hashtags = item.get("hashtags") or []
    if not isinstance(hashtags, list):
        hashtags = [str(hashtags)]

    power_words = item.get("power_words") or []
    if not isinstance(power_words, list):
        power_words = []

    hook_banner = str(item.get("hook_banner") or item["title"]).strip()
    hook_banner = " ".join(hook_banner.split()[:6])

    return {
        "start_time": _seconds_to_ts(start_sec),
        "end_time": _seconds_to_ts(end_sec),
        "viral_score": viral_score,
        "hook_archetype": str(item.get("hook_archetype") or "Pattern-Interrupt Cold Open").strip(),
        "reason": str(item.get("reason") or "").strip(),
        "hook_banner": hook_banner,
        "power_words": [str(w).strip() for w in power_words if str(w).strip()],
        "title": str(item["title"]).strip(),
        "caption": str(item["caption"]).strip(),
        "hashtags": [str(h).strip() for h in hashtags[:6] if str(h).strip()],
    }


def snap_clip_to_vtt(clip, vtt_lines, max_snap_sec=3, max_duration=0):
    """Snaps clip start/end times to nearest clean VTT cue start within video duration bounds."""
    cue_seconds = []
    for line in vtt_lines:
        m = _VTT_LINE_TS_RE.match(line)
        if m:
            cue_seconds.append(_ts_to_seconds(m.group(1)))
    if not cue_seconds:
        return clip

    s_sec = _ts_to_seconds(clip["start_time"])
    e_sec = _ts_to_seconds(clip["end_time"])

    best_s = min(cue_seconds, key=lambda c: abs(c - s_sec))
    if abs(best_s - s_sec) <= max_snap_sec:
        s_sec = best_s

    best_e = min(cue_seconds, key=lambda c: abs(c - e_sec))
    if abs(best_e - e_sec) <= max_snap_sec and best_e > s_sec + 10:
        e_sec = best_e

    clamped = _clamp_clip_bounds(s_sec, e_sec, max_duration=max_duration)
    if clamped is not None:
        s_sec, e_sec = clamped

    updated = dict(clip)
    updated["start_time"] = _seconds_to_ts(s_sec)
    updated["end_time"] = _seconds_to_ts(e_sec)
    return updated


# ---------------------------------------------------------------------------
# Stage 1: Full-Stream Broad Hunter
# ---------------------------------------------------------------------------

def discover_candidates(
    vtt_lines,
    category="gaming_cam",
    video_title="",
    duration_sec=0,
    heatmap=None,
    target_pool=24,
    use_grounding=False,
):
    """Stage 1: Scans 100% of compacted transcript + top hotspots to gather candidate clips."""
    blocks = compact_vtt_blocks(vtt_lines, block_sec=15)
    chunks = _split_blocks_into_chunks(blocks, max_blocks_per_chunk=220, overlap=12)
    hotspots = score_transcript_hotspots(vtt_lines, heatmap=heatmap, top_k=min(10, len(chunks) + 4))

    client = _get_gemini_client(timeout_ms=45000)
    dead_models = set()
    guidance = _CATEGORY_GUIDANCE[category]
    title_ctx = f"Video Title: {video_title}\n" if video_title else ""
    per_chunk = max(4, min(18, (target_pool // max(1, len(chunks))) + 3))

    raw_candidates = []
    last_stage1_error = None

    def _scan_text(window_label, text_block, ask_count):
        nonlocal last_stage1_error
        prompt = f"""You are a senior viral Shorts & Reels discovery editor targeting Tier-1 English audiences (US/UK/CA/AU).
Category: {category}
{title_ctx}Segment: {window_label}
Direction: {guidance}

Scan this transcript segment and extract up to {ask_count} DISTINCT, high-retention 30-to-50-second candidate moments.
Rules:
- Open directly on a strong hook sentence (skip slow "um/so guys" intros)
- Must end on a payoff, twist, or laugh
- Include a curiosity `hook_banner` (3-5 uppercase words) that NEVER repeats the opening spoken line
- Pick one `hook_archetype` from: {', '.join(HOOK_ARCHETYPES)}

Return ONLY valid JSON:
{{
  "clips": [
    {{
      "start_time": "HH:MM:SS",
      "end_time": "HH:MM:SS",
      "viral_score": 85,
      "hook_archetype": "Open Curiosity Loop",
      "reason": "1-sentence why this hooks cold viewers",
      "hook_banner": "WAIT FOR THE ENDING",
      "power_words": ["word1", "word2"],
      "title": "Curiosity title <60 chars + 1 emoji",
      "caption": "Short question caption for comments?",
      "hashtags": ["#tag1", "#tag2", "#tag3", "#tag4", "#tag5"]
    }}
  ]
}}

Transcript:
{text_block}
"""
        try:
            raw_text, used_model = _call_models_with_fallback(
                client,
                STAGE1_MODELS,
                prompt,
                use_grounding=use_grounding,
                dead_models=dead_models,
                response_schema=_Stage1Response,
            )
            parsed = json.loads(_clean_json_text(raw_text))
        except Exception as exc:
            last_stage1_error = exc
            print(f"      [Stage 1 chunk warning ({window_label})]: {exc}")
            return

        items = parsed.get("clips") if isinstance(parsed, dict) else parsed
        if not isinstance(items, list):
            items = [parsed] if isinstance(parsed, dict) else []
        for item in items:
            norm = _normalize_candidate(item, max_duration=duration_sec)
            if norm is not None:
                norm = snap_clip_to_vtt(norm, vtt_lines, max_duration=duration_sec)
                norm["stage1_model"] = used_model
                raw_candidates.append(norm)

    for idx, chunk_text in enumerate(chunks, start=1):
        print(f"      Stage 1 scanning chunk {idx}/{len(chunks)}...", flush=True)
        _scan_text(f"Full Stream Chunk {idx}/{len(chunks)}", chunk_text, per_chunk)

    # Extra focused pass on top detected statistical/heatmap hotspots when stream is long
    if hotspots and len(chunks) > 2:
        print("      Stage 1 scanning top multi-signal hotspots...", flush=True)
        merged_hot = "\n---\n".join(
            f"[HOTSPOT score={h['hotspot_score']}]\n{h['text']}" for h in hotspots[:5]
        )
        _scan_text("Top Multi-Signal Hotspots", merged_hot, 4)

    if not raw_candidates and last_stage1_error is not None:
        raise RuntimeError(f"Stage 1 failed across all transcript chunks: {last_stage1_error}") from last_stage1_error

    # Deduplicate overlapping candidates while keeping highest Stage 1 score
    raw_candidates.sort(key=lambda c: c["viral_score"], reverse=True)
    deduped = []
    for cand in raw_candidates:
        c_start = _ts_to_seconds(cand["start_time"])
        if all(abs(c_start - _ts_to_seconds(u["start_time"])) >= 25 for u in deduped):
            deduped.append(cand)
        if len(deduped) >= target_pool:
            break

    return deduped


# ---------------------------------------------------------------------------
# Stage 2: Lightweight 360p Preview + Multimodal Video+Audio Critic
# ---------------------------------------------------------------------------

def _preview_cache_path(url, pad_start, pad_end, preview_dir=None):
    pdir = Path(preview_dir) if preview_dir else (BASE_DIR / "work" / "candidates")
    sig = hashlib.sha1(f"{url}|{pad_start}|{pad_end}".encode("utf-8")).hexdigest()[:12]
    return pdir / f"cand_{pad_start}_{pad_end}_{sig}.mp4"


def _download_360p_preview(url, start_sec, end_sec, out_path):
    """Downloads and compresses a lightweight 360p 15fps preview MP4 (~1-2MB) for Gemini Critic."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size > 10_000:
        return out

    raw_tmp = out.with_name(out.stem + "_raw.mp4")
    section = f"*{_seconds_to_ts(start_sec)}-{_seconds_to_ts(end_sec)}"
    dl_cmd = [
        *yt_dlp_base_cmd(),
        "--no-playlist",
        "-f",
        "18/b[height<=360][ext=mp4]/b[height<=360]/bv*[height<=360]+(ba[format_note*=original]/ba)/worst",
        "--merge-output-format", "mp4",
        "--download-sections", section,
        "-o", str(raw_tmp),
        url,
    ]
    for attempt in range(1, 3):
        raw_tmp.unlink(missing_ok=True)
        out.unlink(missing_ok=True)
        res = subprocess.run(dl_cmd, capture_output=True, text=True)
        if res.returncode == 0 and raw_tmp.exists() and raw_tmp.stat().st_size > 5_000:
            break
        if attempt < 2:
            time.sleep(2)
    if not raw_tmp.exists() or raw_tmp.stat().st_size <= 5_000:
        raise FileNotFoundError(f"360p preview download failed for {section}")

    def _encode_preview(use_gpu):
        dec = ["-hwaccel", "cuda"] if use_gpu else []
        enc = (
            ["-c:v", "h264_nvenc", "-preset", "p3", "-rc", "vbr", "-cq", "34", "-b:v", "350k", "-maxrate", "600k"]
            if use_gpu
            else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "32"]
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                *dec, "-i", str(raw_tmp),
                "-vf", "scale=-2:360", "-r", "15", "-pix_fmt", "yuv420p",
                *enc,
                "-c:a", "aac", "-b:a", "64k",
                str(out),
            ],
            check=True,
        )

    use_gpu = has_nvenc()
    try:
        _encode_preview(use_gpu)
    except subprocess.CalledProcessError:
        if not use_gpu:
            raise
        _encode_preview(False)
    raw_tmp.unlink(missing_ok=True)
    return out


def evaluate_candidate_multimodal(
    client,
    url,
    cand,
    idx,
    category="gaming_cam",
    duration_sec=0,
    dead_models=None,
    preview_dir=None,
    preferred_model=None,
):
    """Stage 2: Downloads 360p clip, lets Gemini watch+hear it, scores rubric, and refines cuts."""
    c_start = _ts_to_seconds(cand["start_time"])
    c_end = _ts_to_seconds(cand["end_time"])
    pad_start = max(0, c_start - 4)
    pad_end = c_end + 4
    if duration_sec > 0:
        pad_end = min(int(duration_sec), pad_end)
    win_dur = max(10, pad_end - pad_start)

    preview_path = _preview_cache_path(url, pad_start, pad_end, preview_dir=preview_dir)
    _download_360p_preview(url, pad_start, pad_end, preview_path)
    video_bytes = preview_path.read_bytes()

    prompt = f"""You are a ruthless viral Shorts & Reels Head Editor evaluating this {win_dur}s video+audio clip for Tier-1 English audiences (US/UK/CA/AU).
Category: {category}
Stage-1 Draft Hook: {cand.get('hook_banner')}
Stage-1 Reason: {cand.get('reason')}

WATCH the facial expressions/visual action and LISTEN to voice emotion, screaming, laughs, dead air, and comedic timing.

Score STRICTLY across 5 dimensions (do NOT inflate scores; average clips score 55-72, true bangers score 82-96):
1. hook_score (0-30): Does the first 0-2s stop a cold stranger mid-scroll?
2. energy_score (0-25): Genuine vocal/emotional climax, shock, or comedy?
3. standalone_score (0-20): Makes total sense with ZERO prior stream lore?
4. payoff_score (0-15): Ends cleanly on a punchline, reveal, or reaction peak?
5. visual_score (0-10): Clear visual expression/action (not staring blankly)?

Also perform EXACT HOOK SURGERY inside this {win_dur}s clip:
- Set `refined_start_offset` (seconds from 0.0) right on the strongest opening hook word/reaction (skip warmup filler).
- Set `refined_end_offset` (seconds from 0.0, keeping duration 25-56s) right after the payoff.
- Pick the best `hook_archetype` from: {', '.join(HOOK_ARCHETYPES)}
- Write a sharper 3-5 word uppercase `hook_banner` following the Dual-Channel Hook Rule (visual banner adds curiosity/stakes and NEVER repeats the exact first spoken words).

Return ONLY valid JSON:
{{
  "hook_score": 25,
  "energy_score": 22,
  "standalone_score": 17,
  "payoff_score": 13,
  "visual_score": 9,
  "refined_start_offset": 4.0,
  "refined_end_offset": 41.0,
  "hook_archetype": "Pattern-Interrupt Cold Open",
  "hook_banner": "WAIT UNTIL HE SEES THIS",
  "power_words": ["word1", "word2", "word3"],
  "title": "Sharp curiosity title <60 chars + 1 emoji",
  "caption": "Short engaging comment-bait question?",
  "hashtags": ["#tag1", "#tag2", "#tag3", "#tag4", "#tag5"],
  "reason": "1-sentence critique referencing what was actually seen/heard"
}}
"""
    raw_text, critic_model = _call_models_with_fallback(
        client,
        STAGE2_MODELS,
        [types.Part.from_bytes(data=video_bytes, mime_type="video/mp4"), prompt],
        use_grounding=False,
        dead_models=dead_models,
        response_schema=_Stage2Response,
        preferred_first=preferred_model,
    )
    data = json.loads(_clean_json_text(raw_text))

    rubric = {
        "hook": _safe_int(data.get("hook_score"), 18, 0, 30),
        "energy": _safe_int(data.get("energy_score"), 15, 0, 25),
        "standalone": _safe_int(data.get("standalone_score"), 14, 0, 20),
        "payoff": _safe_int(data.get("payoff_score"), 10, 0, 15),
        "visual": _safe_int(data.get("visual_score"), 7, 0, 10),
    }
    total_score = sum(rubric.values())

    min_clip = min(22.0, max(8.0, float(win_dur) - 2.0))
    off_s = max(0.0, min(max(0.0, float(win_dur) - min_clip), float(data.get("refined_start_offset") or 4.0)))
    off_e = max(off_s + min_clip, min(float(win_dur), float(data.get("refined_end_offset") or (win_dur - 1.0))))
    if off_e - off_s > 56.0:
        off_e = off_s + 52.0
    if duration_sec > 0 and pad_start + off_e > duration_sec:
        off_e = max(off_s + 6.0, float(duration_sec) - pad_start)

    refined = dict(cand)
    refined.update({
        "start_time": _seconds_to_ts(pad_start + off_s),
        "end_time": _seconds_to_ts(pad_start + off_e),
        "viral_score": total_score,
        "rubric": rubric,
        "hook_archetype": str(data.get("hook_archetype") or cand.get("hook_archetype")).strip(),
        "hook_banner": " ".join(str(data.get("hook_banner") or cand.get("hook_banner")).split()[:6]),
        "power_words": [str(w).strip() for w in (data.get("power_words") or cand.get("power_words") or []) if str(w).strip()],
        "title": str(data.get("title") or cand["title"]).strip(),
        "caption": str(data.get("caption") or cand["caption"]).strip(),
        "hashtags": [str(h).strip() for h in (data.get("hashtags") or cand["hashtags"])[:6] if str(h).strip()],
        "reason": str(data.get("reason") or cand.get("reason")).strip(),
        "critic_model": critic_model,
        "multimodal_verified": True,
        "preview_file": preview_path.name,
    })
    return refined


# ---------------------------------------------------------------------------
# Public Entrypoints
# ---------------------------------------------------------------------------

def _pick_stage2_model(dead_models):
    """Fast 8s text ping to select the highest-tier Stage 2 model currently up (avoids 1MB uploads to 503s)."""
    probe_client = _get_gemini_client(timeout_ms=8000)
    for model_name in STAGE2_MODELS:
        if model_name in dead_models:
            continue
        try:
            res = probe_client.models.generate_content(model=model_name, contents="OK")
            if res.text:
                return model_name
        except Exception as exc:
            msg = str(exc)
            if "404 NOT_FOUND" in msg or "429 RESOURCE_EXHAUSTED" in msg:
                dead_models.add(model_name)
    return "gemini-3.5-flash-lite"


def find_viral_clips(
    transcript_input,
    category="gaming_cam",
    video_title="",
    duration_sec=0,
    heatmap=None,
    url=None,
    top_n=None,
    use_grounding=False,
    enable_multimodal=True,
    use_cache=True,
):
    """Runs Two-Stage Viral Hunter + Multimodal Critic and returns top ranked clips."""
    if category not in VALID_CATEGORIES:
        raise ValueError(f"Unsupported category {category!r}; choose from {VALID_CATEGORIES}")

    if isinstance(transcript_input, list):
        lines = [str(l).strip() for l in transcript_input if str(l).strip()]
    elif isinstance(transcript_input, str):
        lines = [l.strip() for l in transcript_input.splitlines() if l.strip()]
    else:
        raise ValueError("transcript_input must be a string or list of lines")

    if not lines:
        raise ValueError("Transcript text cannot be empty")

    # Estimate duration from last VTT timestamp if metadata duration wasn't supplied
    if not duration_sec:
        for line in reversed(lines):
            m = _VTT_LINE_TS_RE.match(line)
            if m:
                duration_sec = _ts_to_seconds(m.group(1))
                break

    target_clips = compute_target_clips(duration_sec, max_override=top_n)
    cache_path = None
    stage1_cache_path = None
    if url and use_cache:
        work_dir = BASE_DIR / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        cache_key = hashlib.sha1(
            f"{url}|{category}|{target_clips}|{bool(enable_multimodal)}|{bool(use_grounding)}".encode("utf-8")
        ).hexdigest()[:12]
        cache_path = work_dir / f"analysis_cache_{cache_key}.json"
        stage1_cache_path = work_dir / f"stage1_cache_{cache_key}.json"
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(cached, list) and cached:
                    print(f"      Loaded cached analysis ({len(cached)} clips) from {cache_path.name}", flush=True)
                    return cached[:target_clips]
            except Exception:
                pass

    candidate_pool = min(36, max(10, target_clips * 2))
    candidates = None
    if stage1_cache_path is not None and stage1_cache_path.exists():
        try:
            cached_s1 = json.loads(stage1_cache_path.read_text(encoding="utf-8"))
            if isinstance(cached_s1, list) and cached_s1:
                candidates = cached_s1
                print(f"      Loaded Stage 1 cache ({len(candidates)} candidates)", flush=True)
        except Exception:
            candidates = None

    if not candidates:
        candidates = discover_candidates(
            lines,
            category=category,
            video_title=video_title,
            duration_sec=duration_sec,
            heatmap=heatmap,
            target_pool=candidate_pool,
            use_grounding=use_grounding,
        )
        if not candidates:
            raise ValueError("Stage 1 did not return any valid viral clip candidates")
        if stage1_cache_path is not None:
            try:
                stage1_cache_path.write_text(json.dumps(candidates, indent=2, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass

    if enable_multimodal and url:
        eval_count = min(len(candidates), max(target_clips + 4, int(target_clips * 1.5)), 20)
        batch_cands = candidates[:eval_count]
        print(f"      Stage 2: prefetching {eval_count} lightweight 360p previews...", flush=True)

        # Pre-download 360p previews concurrently (3 workers keeps RAM/CPU gentle)
        def _prefetch(cand):
            cs = _ts_to_seconds(cand["start_time"])
            ce = _ts_to_seconds(cand["end_time"])
            ps, pe = max(0, cs - 4), ce + 4
            if duration_sec > 0:
                pe = min(int(duration_sec), pe)
            out = _preview_cache_path(url, ps, pe)
            try:
                _download_360p_preview(url, ps, pe, out)
            except Exception:
                pass

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(_prefetch, batch_cands))

        client = _get_gemini_client(timeout_ms=90000)
        dead_models = set()
        preferred_model = _pick_stage2_model(dead_models)
        print(f"      Stage 2 Critic active model: {preferred_model} (evaluating {eval_count} 360p previews)", flush=True)
        evaluated = []
        for idx, cand in enumerate(batch_cands, start=1):
            try:
                print(f"      Stage 2 Critic [{idx}/{eval_count}]...", flush=True)
                refined = evaluate_candidate_multimodal(
                    client,
                    url,
                    cand,
                    idx,
                    category=category,
                    duration_sec=duration_sec,
                    dead_models=dead_models,
                    preferred_model=preferred_model,
                )
                preferred_model = refined.get("critic_model")
                evaluated.append(refined)
            except Exception as exc:
                print(f"      [Stage 2 fallback for candidate #{idx}] {exc}")
                fallback_cand = dict(cand)
                fallback_cand["multimodal_verified"] = False
                evaluated.append(fallback_cand)

        evaluated.sort(
            key=lambda c: (1 if c.get("multimodal_verified") else 0, c["viral_score"]),
            reverse=True,
        )
        strong = [c for c in evaluated if c.get("multimodal_verified") and c["viral_score"] >= 62]
        final_pool = strong if len(strong) >= min(target_clips, len(evaluated)) else evaluated
        selected = final_pool[:target_clips]
    else:
        selected = candidates[:target_clips]

    if cache_path is not None and selected:
        try:
            cache_path.write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    return selected


def find_viral_clip(transcript_text, category="gaming_cam"):
    """Backward-compatible helper returning the single highest-scoring viral clip dict."""
    clips = find_viral_clips(
        transcript_text,
        category=category,
        top_n=1,
        enable_multimodal=False,
    )
    return clips[0]


if __name__ == "__main__":
    vtt_path = BASE_DIR / "work" / "sub.en.vtt"
    if not vtt_path.exists():
        raise FileNotFoundError(f"Run ingest.py first — missing {vtt_path}")

    lines = parse_vtt(vtt_path)
    top_clips = find_viral_clips(lines, category="gaming_cam", enable_multimodal=False)
    print(f"Discovered {len(top_clips)} clips:")
    print(json.dumps(top_clips[:5], indent=2, ensure_ascii=False))
