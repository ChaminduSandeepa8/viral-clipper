import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

try:
    from azure.uploader import build_youtube_payload
    from src.analyzer import (
        HOOK_ARCHETYPES,
        VALID_CATEGORIES,
        _download_360p_preview,
        _preview_cache_path,
        _ts_to_seconds,
        compute_target_clips,
    )
    from src.main import (
        OUTPUT_DIR,
        _slugify,
        _write_batch_summary,
        analyze_video,
        render_clip_batch,
    )
    from src.renderer import _has_nvenc, convert_video, download_clip, probe_video, render_short
    from src.sync import SYNCED_DIR, _find_ready_pairs, sync_output_to_azure
except ImportError:
    from azure.uploader import build_youtube_payload
    from analyzer import (
        HOOK_ARCHETYPES,
        VALID_CATEGORIES,
        _download_360p_preview,
        _preview_cache_path,
        _ts_to_seconds,
        compute_target_clips,
    )
    from main import (
        OUTPUT_DIR,
        _slugify,
        _write_batch_summary,
        analyze_video,
        render_clip_batch,
    )
    from renderer import _has_nvenc, convert_video, download_clip, probe_video, render_short
    from sync import SYNCED_DIR, _find_ready_pairs, sync_output_to_azure


BASE_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = BASE_DIR / "work"
CANDIDATES_DIR = WORK_DIR / "candidates"
UI_DIR = Path(__file__).resolve().parent / "ui"
SESSION_PATH = WORK_DIR / "studio_session.json"
ENV_PATH = BASE_DIR / ".env"

ALLOWED_ENV_KEYS = (
    "GEMINI_API_KEY",
    "AZURE_VM_HOST",
    "AZURE_VM_USER",
    "AZURE_SSH_KEY",
    "AZURE_QUEUE_DIR",
    "YOUTUBE_TOKEN_PATH",
    "YOUTUBE_PRIVACY",
    "IG_USER_ID",
    "IG_ACCESS_TOKEN",
    "IG_PUBLIC_VIDEO_BASE_URL",
)
SECRET_ENV_KEYS = {"GEMINI_API_KEY", "IG_ACCESS_TOKEN"}


# ---------------------------------------------------------------------------
# Thread-Scoped Log Capture & Studio Job State
# ---------------------------------------------------------------------------

class _JobLogTee(io.TextIOBase):
    """Captures stdout only from the active worker thread while still printing to console."""

    def __init__(self, orig_stream, state, worker_ident_ref):
        self._orig = orig_stream
        self._state = state
        self._worker_ident_ref = worker_ident_ref
        self._buf = ""

    def write(self, data):
        if not data:
            return 0
        self._orig.write(data)
        if threading.get_ident() == self._worker_ident_ref[0]:
            text = data.replace("\r", "\n")
            self._buf += text
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                clean = line.strip()
                if clean and not clean.startswith("frame="):
                    self._state.append_log(clean)
        return len(data)

    def flush(self):
        self._orig.flush()


class _StudioState:
    def __init__(self):
        self.lock = threading.Lock()
        self.cancel_event = threading.Event()
        self.worker_thread = None
        self.worker_ident = [None]
        self.job = {
            "status": "idle",  # idle | running | done | error | canceled
            "mode": None,
            "stage": "idle",
            "message": "Ready",
            "rank": 0,
            "total": 0,
            "progress_pct": 0,
            "batch_id": None,
            "started_at": None,
            "finished_at": None,
            "error": None,
            "logs": [],
            "log_seq": 0,
        }
        self.session = self._load_initial_session()

    def _load_initial_session(self):
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        if SESSION_PATH.exists():
            try:
                data = json.loads(SESSION_PATH.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass

        # Bootstrap from latest batch summary + analysis cache if present on disk
        session = {
            "url": "",
            "category": "gaming_cam",
            "info": None,
            "candidates": [],
            "target_quota": 0,
            "last_batch_id": None,
        }
        summaries = sorted(OUTPUT_DIR.glob("*/batch_summary.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if summaries:
            try:
                bs = json.loads(summaries[0].read_text(encoding="utf-8"))
                session["url"] = bs.get("source_url", "")
                session["category"] = bs.get("category", "gaming_cam")
                session["last_batch_id"] = summaries[0].parent.name
                session["info"] = {
                    "title": bs.get("source_title", ""),
                    "duration": bs.get("source_duration_sec", 0),
                    "channel": (bs.get("clips") or [{}])[0].get("source_channel", "Creator"),
                    "heatmap": [],
                }
                cands = []
                for clip in bs.get("clips") or []:
                    cands.append({
                        "start_time": clip.get("start_time"),
                        "end_time": clip.get("end_time"),
                        "viral_score": clip.get("viral_score", 80),
                        "rubric": clip.get("rubric") or {},
                        "hook_archetype": clip.get("hook_archetype", "Pattern-Interrupt Cold Open"),
                        "hook_banner": clip.get("hook_banner", ""),
                        "power_words": clip.get("power_words") or [],
                        "title": clip.get("title", ""),
                        "caption": clip.get("caption", ""),
                        "hashtags": clip.get("hashtags") or [],
                        "reason": clip.get("reason", ""),
                        "critic_model": clip.get("critic_model", ""),
                        "multimodal_verified": bool(clip.get("multimodal_verified")),
                    })
                session["candidates"] = cands
                session["target_quota"] = len(cands)
            except Exception:
                pass
        return session

    def save_session(self):
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        SESSION_PATH.write_text(json.dumps(self.session, indent=2, ensure_ascii=False), encoding="utf-8")

    def append_log(self, line):
        with self.lock:
            self.job["log_seq"] += 1
            stamp = datetime.now().strftime("%H:%M:%S")
            self.job["logs"].append(f"[{stamp}] {line}")
            if len(self.job["logs"]) > 400:
                self.job["logs"] = self.job["logs"][-400:]

    def update_job(self, **kwargs):
        with self.lock:
            self.job.update(kwargs)

    def snapshot(self):
        with self.lock:
            return {
                "job": {**self.job, "logs": list(self.job["logs"])},
                "session": self.session,
            }


STUDIO = _StudioState()


# ---------------------------------------------------------------------------
# Filesystem & Metadata Helpers
# ---------------------------------------------------------------------------

def _safe_under(root: Path, rel_path: str) -> Path:
    root_resolved = root.resolve()
    target = (root_resolved / rel_path).resolve()
    if not target.is_relative_to(root_resolved):
        raise HTTPException(status_code=403, detail="Path escapes allowed directory")
    return target


def _batch_dir_for_id(batch_id: str) -> Path:
    if batch_id == "_standalone":
        return OUTPUT_DIR
    bdir = _safe_under(OUTPUT_DIR, batch_id)
    if not bdir.is_dir():
        raise HTTPException(status_code=404, detail=f"Batch not found: {batch_id}")
    return bdir


def _list_batches():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    batches = []

    for sub in sorted(OUTPUT_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not sub.is_dir() or sub.name == "synced":
            continue
        mp4s = sorted(sub.glob("*.mp4"))
        summary_file = sub / "batch_summary.json"
        meta = {}
        if summary_file.exists():
            try:
                meta = json.loads(summary_file.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        total_mb = round(sum(p.stat().st_size for p in mp4s) / (1024 * 1024), 1)
        batches.append({
            "id": sub.name,
            "title": meta.get("source_title") or sub.name,
            "source_url": meta.get("source_url", ""),
            "category": meta.get("category", "gaming_cam"),
            "clip_count": len(mp4s),
            "size_mb": total_mb,
            "modified_at": datetime.fromtimestamp(sub.stat().st_mtime, tz=timezone.utc).isoformat(),
            "is_standalone": False,
        })

    root_mp4s = sorted(OUTPUT_DIR.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if root_mp4s:
        total_mb = round(sum(p.stat().st_size for p in root_mp4s) / (1024 * 1024), 1)
        batches.append({
            "id": "_standalone",
            "title": "Standalone & Demo Shorts",
            "source_url": "",
            "category": "mixed",
            "clip_count": len(root_mp4s),
            "size_mb": total_mb,
            "modified_at": datetime.fromtimestamp(root_mp4s[0].stat().st_mtime, tz=timezone.utc).isoformat(),
            "is_standalone": True,
        })

    return batches


def _list_batch_clips(batch_id: str):
    bdir = _batch_dir_for_id(batch_id)
    clips = []
    for idx, mp4 in enumerate(sorted(bdir.glob("*.mp4")), start=1):
        meta_path = mp4.with_suffix(".json")
        meta = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        rel_media = mp4.relative_to(OUTPUT_DIR).as_posix()
        clips.append({
            "filename": mp4.name,
            "batch_id": batch_id,
            "media_url": f"/api/media/{rel_media}",
            "size_mb": round(mp4.stat().st_size / (1024 * 1024), 2),
            "has_json": meta_path.exists(),
            "rank": meta.get("rank", idx),
            "title": meta.get("title") or mp4.stem,
            "caption": meta.get("caption", ""),
            "hashtags": meta.get("hashtags") or [],
            "category": meta.get("category", "gaming_cam"),
            "scene_mode": meta.get("scene_mode", ""),
            "layout_override": meta.get("layout_override", "auto"),
            "hook_archetype": meta.get("hook_archetype", ""),
            "hook_banner": meta.get("hook_banner", ""),
            "viral_score": meta.get("viral_score"),
            "rubric": meta.get("rubric") or {},
            "multimodal_verified": bool(meta.get("multimodal_verified", False)),
            "critic_model": meta.get("critic_model", ""),
            "reason": meta.get("reason", ""),
            "source_url": meta.get("source_url", ""),
            "source_channel": meta.get("source_channel", ""),
            "source_title": meta.get("source_title", ""),
            "start_time": meta.get("start_time", ""),
            "end_time": meta.get("end_time", ""),
            "duration_sec": meta.get("duration_sec", 0),
            "fps": meta.get("fps", 60),
            "encoder": meta.get("encoder", "h264"),
            "jump_cuts": meta.get("jump_cuts", 1),
            "flash_hook_sec": meta.get("flash_hook_sec", 0.0),
            "audio_peaks": meta.get("audio_peaks") or [],
            "created_at": meta.get("created_at", ""),
        })
    return clips


def _rebuild_summary_from_disk(bdir: Path, stream_cam_profile=None):
    if bdir == OUTPUT_DIR:
        return
    summary_path = bdir / "batch_summary.json"
    existing = {}
    if summary_path.exists():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    clips_meta = []
    for mp4 in sorted(bdir.glob("*.mp4")):
        jpath = mp4.with_suffix(".json")
        if jpath.exists():
            try:
                clips_meta.append(json.loads(jpath.read_text(encoding="utf-8")))
            except Exception:
                pass

    info = {
        "title": existing.get("source_title") or (clips_meta[0].get("source_title") if clips_meta else bdir.name),
        "duration": existing.get("source_duration_sec", 0),
    }
    url = existing.get("source_url") or (clips_meta[0].get("source_url") if clips_meta else "")
    category = existing.get("category") or (clips_meta[0].get("category") if clips_meta else "gaming_cam")
    profile = stream_cam_profile if stream_cam_profile is not None else existing.get("stream_cam_profile")
    _write_batch_summary(
        bdir,
        url,
        info,
        category,
        [{"metadata": m} for m in clips_meta],
        stream_cam_profile=profile,
    )


def _read_env_dict():
    values = {}
    if ENV_PATH.exists():
        for raw in ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            values[k.strip()] = v.strip()
    return values


def _mask_secret(val: str) -> str:
    if not val:
        return ""
    if len(val) <= 8:
        return "••••••••"
    return f"{val[:4]}••••{val[-4:]}"


def _read_mem_info():
    info = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ":" in line:
                k, rest = line.split(":", 1)
                num = rest.strip().split()[0]
                if num.isdigit():
                    info[k] = int(num)  # kB
        total_gb = round(info.get("MemTotal", 0) / (1024 * 1024), 1)
        avail_gb = round(info.get("MemAvailable", 0) / (1024 * 1024), 1)
        return {"total_gb": total_gb, "available_gb": avail_gb}
    except Exception:
        return {"total_gb": 0, "available_gb": 0}


def _read_gpu_info():
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                return {
                    "name": parts[0],
                    "vram_used_mb": int(parts[1]),
                    "vram_total_mb": int(parts[2]),
                    "util_pct": int(parts[3]),
                }
    except Exception:
        pass
    return None


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return round(total / (1024 * 1024), 1)


def _find_candidate_preview_file(url: str, start_time: str, end_time: str):
    if not url or not start_time or not end_time:
        return None
    cs = _ts_to_seconds(start_time)
    ce = _ts_to_seconds(end_time)
    ps, pe = max(0, cs - 4), ce + 4
    exact = _preview_cache_path(url, ps, pe, preview_dir=CANDIDATES_DIR)
    if exact.exists() and exact.stat().st_size > 10_000:
        return exact.name
    # Check any existing preview file close to that window (Stage 2 offset shifts by a few seconds)
    if CANDIDATES_DIR.exists():
        for p in CANDIDATES_DIR.glob("cand_*.mp4"):
            parts = p.stem.split("_")
            if len(parts) >= 4 and parts[1].isdigit() and parts[2].isdigit():
                s0, e0 = int(parts[1]), int(parts[2])
                if abs(s0 - ps) <= 10 and abs(e0 - pe) <= 10 and p.stat().st_size > 10_000:
                    return p.name
    return None


# ---------------------------------------------------------------------------
# FastAPI App & Request Schemas
# ---------------------------------------------------------------------------

class AnalyzeRequest(BaseModel):
    url: str
    category: str = "gaming_cam"
    max_clips: int | None = None
    enable_multimodal: bool = True
    use_cache: bool = True


class RenderRequest(BaseModel):
    url: str
    category: str = "gaming_cam"
    info: dict = Field(default_factory=dict)
    clips: list[dict] = Field(default_factory=list)
    enable_jump_cuts: bool = True
    enable_sfx: bool = True
    enable_flash_hook: bool = False
    whisper_model: str = "base.en"
    resume_dir: str | None = None
    push_azure: bool = False


class AutoBatchRequest(BaseModel):
    url: str
    category: str = "gaming_cam"
    max_clips: int | None = None
    enable_multimodal: bool = True
    use_cache: bool = True
    enable_jump_cuts: bool = True
    enable_sfx: bool = True
    enable_flash_hook: bool = False
    whisper_model: str = "base.en"
    resume_dir: str | None = None
    push_azure: bool = False


class PreviewEnsureRequest(BaseModel):
    url: str
    start_time: str
    end_time: str


class ClipMetaUpdateRequest(BaseModel):
    batch_id: str
    filename: str
    title: str
    caption: str = ""
    hashtags: list[str] = Field(default_factory=list)
    hook_banner: str = ""


class ClipDeleteRequest(BaseModel):
    batch_id: str
    filename: str


class ClipRerenderRequest(BaseModel):
    batch_id: str
    filename: str
    category: str = "gaming_cam"
    layout_override: str = "auto"
    start_time: str
    end_time: str
    title: str
    caption: str = ""
    hashtags: list[str] = Field(default_factory=list)
    hook_banner: str = ""
    enable_jump_cuts: bool = True
    enable_sfx: bool = True
    enable_flash_hook: bool = False
    whisper_model: str = "base.en"


class EnvUpdateRequest(BaseModel):
    values: dict[str, str]


class AzureSyncRequest(BaseModel):
    dry_run: bool = True


def _resolve_resume_dir(resume_dir: str | None) -> str | None:
    if not resume_dir:
        return None
    raw = resume_dir.strip()
    name = Path(raw).name if raw.startswith("output/") else raw
    return str(_batch_dir_for_id(name))


def _prepare_session_for_job(url: str, category: str):
    """Commits chosen URL/category immediately so poll/refresh never snaps back to a stale session."""
    with STUDIO.lock:
        same_video = STUDIO.session.get("url") == url
        STUDIO.session["category"] = category
        if not same_video:
            STUDIO.session["url"] = url
            STUDIO.session["info"] = None
            STUDIO.session["candidates"] = []
            STUDIO.session["target_quota"] = 0
            STUDIO.session["last_batch_id"] = None
        STUDIO.save_session()


def _run_background_job(mode: str, target_fn):
    with STUDIO.lock:
        if STUDIO.job["status"] == "running":
            raise HTTPException(status_code=409, detail="Another job is already running")
        STUDIO.cancel_event.clear()
        STUDIO.job.update({
            "status": "running",
            "mode": mode,
            "stage": "starting",
            "message": f"Starting {mode}...",
            "rank": 0,
            "total": 0,
            "progress_pct": 5,
            "error": None,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
            "logs": [],
            "log_seq": 0,
        })

    def _runner():
        STUDIO.worker_ident[0] = threading.get_ident()
        tee = _JobLogTee(sys.stdout, STUDIO, STUDIO.worker_ident)
        try:
            with redirect_stdout(tee):
                target_fn()
            with STUDIO.lock:
                if STUDIO.cancel_event.is_set():
                    STUDIO.job["status"] = "canceled"
                    STUDIO.job["stage"] = "canceled"
                    STUDIO.job["message"] = "Stopped cleanly by user."
                else:
                    STUDIO.job["status"] = "done"
                    STUDIO.job["stage"] = "complete"
                    STUDIO.job["progress_pct"] = 100
                STUDIO.job["finished_at"] = datetime.now(timezone.utc).isoformat()
        except Exception as exc:
            STUDIO.append_log(f"[ERROR] {exc}")
            with STUDIO.lock:
                STUDIO.job["status"] = "error"
                STUDIO.job["stage"] = "error"
                STUDIO.job["message"] = str(exc)
                STUDIO.job["error"] = str(exc)
                STUDIO.job["finished_at"] = datetime.now(timezone.utc).isoformat()
        finally:
            STUDIO.worker_ident[0] = None

    t = threading.Thread(target=_runner, daemon=True)
    STUDIO.worker_thread = t
    t.start()


def create_app() -> FastAPI:
    app = FastAPI(title="ViralClipper Studio v3 Pro")
    if UI_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def serve_index():
        index_file = UI_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="UI frontend not found")
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @app.get("/api/system/status")
    def system_status():
        usage = shutil.disk_usage(BASE_DIR)
        env = _read_env_dict()
        return {
            "disk_free_gb": round(usage.free / (1024 ** 3), 1),
            "disk_total_gb": round(usage.total / (1024 ** 3), 1),
            "mem": _read_mem_info(),
            "gpu": _read_gpu_info(),
            "nvenc": _has_nvenc(),
            "work_mb": _dir_size_mb(WORK_DIR),
            "output_mb": _dir_size_mb(OUTPUT_DIR),
            "categories": list(VALID_CATEGORIES),
            "hook_archetypes": list(HOOK_ARCHETYPES),
            "credentials": {
                "gemini": bool(env.get("GEMINI_API_KEY")),
                "azure_vm": bool(env.get("AZURE_VM_HOST")),
                "youtube_oauth": (BASE_DIR / env.get("YOUTUBE_TOKEN_PATH", "azure/youtube_token.json")).exists(),
                "instagram_api": bool(env.get("IG_USER_ID") and env.get("IG_ACCESS_TOKEN")),
            },
        }

    @app.get("/api/jobs/current")
    def get_current_job(since_seq: int = 0):
        snap = STUDIO.snapshot()
        logs = snap["job"]["logs"]
        seq = snap["job"]["log_seq"]
        if since_seq > 0 and since_seq <= seq:
            drop = max(0, len(logs) - (seq - since_seq))
            logs = logs[drop:]
            snap["job"]["logs"] = logs
        return snap

    @app.post("/api/jobs/cancel")
    def cancel_current_job():
        if STUDIO.job["status"] != "running":
            return {"ok": True, "message": "No running job"}
        STUDIO.cancel_event.set()
        STUDIO.append_log("Cancellation requested — finishing active step then stopping safely...")
        STUDIO.update_job(message="Stopping after current step...")
        return {"ok": True}

    @app.post("/api/jobs/analyze")
    def start_analyze_job(req: AnalyzeRequest):
        if req.category not in VALID_CATEGORIES:
            raise HTTPException(status_code=400, detail=f"Invalid category: {req.category}")
        url = req.url.strip()
        if not url:
            raise HTTPException(status_code=400, detail="YouTube URL is required")
        _prepare_session_for_job(url, req.category)

        def _work():
            def _on_prog(ev):
                st = ev.get("stage", "analyze")
                pct = 15 if st == "ingest" else 45
                STUDIO.update_job(stage=st, message=ev.get("message", ""), progress_pct=pct)

            info, _, candidates, quota = analyze_video(
                url=url,
                category=req.category,
                max_clips=req.max_clips,
                enable_multimodal=req.enable_multimodal,
                use_cache=req.use_cache,
                on_progress=_on_prog,
            )
            for c in candidates:
                if not c.get("preview_file"):
                    pf = _find_candidate_preview_file(url, c.get("start_time"), c.get("end_time"))
                    if pf:
                        c["preview_file"] = pf

            with STUDIO.lock:
                same_video = STUDIO.session.get("url") == url
                STUDIO.session = {
                    "url": url,
                    "category": req.category,
                    "info": info,
                    "candidates": candidates,
                    "target_quota": quota,
                    "last_batch_id": STUDIO.session.get("last_batch_id") if same_video else None,
                }
                STUDIO.save_session()
                STUDIO.job["message"] = f"Discovered {len(candidates)} ranked viral moments!"
                STUDIO.job["progress_pct"] = 100

        _run_background_job("analyze", _work)
        return {"ok": True}

    @app.post("/api/jobs/render")
    def start_render_job(req: RenderRequest):
        if req.category not in VALID_CATEGORIES:
            raise HTTPException(status_code=400, detail=f"Invalid category: {req.category}")
        if not req.clips:
            raise HTTPException(status_code=400, detail="Select at least one clip to render")
        safe_resume_dir = _resolve_resume_dir(req.resume_dir)
        with STUDIO.lock:
            STUDIO.session["category"] = req.category
            STUDIO.save_session()

        def _work():
            info = dict(req.info or STUDIO.session.get("info") or {})
            if not info.get("title"):
                info["title"] = "Viral Shorts Batch"
            if not info.get("channel"):
                info["channel"] = "Creator"
            info.setdefault("duration", 0)

            def _on_prog(ev):
                rank = ev.get("rank", 0)
                total = max(1, ev.get("total", 1))
                bdir = ev.get("batch_dir")
                pct = int(round((rank / total) * 90)) if ev.get("stage") == "clip_done" else int(round(((rank - 0.6) / total) * 90))
                updates = {
                    "stage": "render",
                    "rank": rank,
                    "total": total,
                    "progress_pct": max(5, min(99, pct)),
                }
                if ev.get("message"):
                    updates["message"] = ev["message"]
                if bdir:
                    bid = Path(bdir).name
                    updates["batch_id"] = bid
                    STUDIO.session["last_batch_id"] = bid
                STUDIO.update_job(**updates)

            _, summary_path = render_clip_batch(
                url=req.url.strip(),
                info=info,
                selected_list=req.clips,
                category=req.category,
                enable_jump_cuts=req.enable_jump_cuts,
                enable_sfx=req.enable_sfx,
                enable_flash_hook=req.enable_flash_hook,
                push_azure=req.push_azure,
                whisper_model=req.whisper_model,
                resume_dir=safe_resume_dir,
                cancel_check=STUDIO.cancel_event.is_set,
                on_progress=_on_prog,
            )
            bid = Path(summary_path).parent.name
            with STUDIO.lock:
                STUDIO.session["last_batch_id"] = bid
                STUDIO.save_session()
                STUDIO.job["batch_id"] = bid
                STUDIO.job["message"] = f"Render complete -> {bid}"

        _run_background_job("render", _work)
        return {"ok": True}

    @app.post("/api/jobs/auto-batch")
    def start_auto_batch(req: AutoBatchRequest):
        if req.category not in VALID_CATEGORIES:
            raise HTTPException(status_code=400, detail=f"Invalid category: {req.category}")
        url = req.url.strip()
        if not url:
            raise HTTPException(status_code=400, detail="YouTube URL is required")
        safe_resume_dir = _resolve_resume_dir(req.resume_dir)
        _prepare_session_for_job(url, req.category)

        def _work():
            def _on_an(ev):
                st = ev.get("stage", "analyze")
                STUDIO.update_job(stage=st, message=ev.get("message", ""), progress_pct=10 if st == "ingest" else 25)

            info, _, candidates, quota = analyze_video(
                url=url,
                category=req.category,
                max_clips=req.max_clips,
                enable_multimodal=req.enable_multimodal,
                use_cache=req.use_cache,
                on_progress=_on_an,
            )
            for c in candidates:
                if not c.get("preview_file"):
                    pf = _find_candidate_preview_file(url, c.get("start_time"), c.get("end_time"))
                    if pf:
                        c["preview_file"] = pf
            with STUDIO.lock:
                same_video = STUDIO.session.get("url") == url
                STUDIO.session.update({
                    "url": url,
                    "category": req.category,
                    "info": info,
                    "candidates": candidates,
                    "target_quota": quota,
                    "last_batch_id": STUDIO.session.get("last_batch_id") if same_video else None,
                })
                STUDIO.save_session()

            if STUDIO.cancel_event.is_set():
                return

            def _on_ren(ev):
                rank = ev.get("rank", 0)
                total = max(1, ev.get("total", 1))
                bdir = ev.get("batch_dir")
                pct = 30 + int(round((rank / total) * 68))
                updates = {
                    "stage": "render",
                    "rank": rank,
                    "total": total,
                    "progress_pct": min(99, pct),
                }
                if ev.get("message"):
                    updates["message"] = ev["message"]
                if bdir:
                    updates["batch_id"] = Path(bdir).name
                STUDIO.update_job(**updates)

            _, summary_path = render_clip_batch(
                url=url,
                info=info,
                selected_list=candidates,
                category=req.category,
                enable_jump_cuts=req.enable_jump_cuts,
                enable_sfx=req.enable_sfx,
                enable_flash_hook=req.enable_flash_hook,
                push_azure=req.push_azure,
                whisper_model=req.whisper_model,
                resume_dir=safe_resume_dir,
                cancel_check=STUDIO.cancel_event.is_set,
                on_progress=_on_ren,
            )
            bid = Path(summary_path).parent.name
            with STUDIO.lock:
                STUDIO.session["last_batch_id"] = bid
                STUDIO.save_session()
                STUDIO.job["batch_id"] = bid
                STUDIO.job["message"] = f"Auto batch finished ({len(candidates)} clips)"

        _run_background_job("auto_batch", _work)
        return {"ok": True}

    @app.post("/api/previews/ensure")
    def ensure_candidate_preview(req: PreviewEnsureRequest):
        existing = _find_candidate_preview_file(req.url, req.start_time, req.end_time)
        if existing:
            return {"preview_url": f"/api/previews/{existing}"}
        cs = _ts_to_seconds(req.start_time)
        ce = _ts_to_seconds(req.end_time)
        ps, pe = max(0, cs - 4), ce + 4
        out = _preview_cache_path(req.url, ps, pe, preview_dir=CANDIDATES_DIR)
        _download_360p_preview(req.url, ps, pe, out)
        return {"preview_url": f"/api/previews/{out.name}"}

    @app.get("/api/previews/{filename}")
    def serve_preview(filename: str):
        path = _safe_under(CANDIDATES_DIR, filename)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Preview clip not found")
        return FileResponse(path, media_type="video/mp4")

    @app.get("/api/media/{rel_path:path}")
    def serve_output_media(rel_path: str):
        path = _safe_under(OUTPUT_DIR, rel_path)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Media file not found")
        return FileResponse(path, media_type="video/mp4")

    @app.get("/api/batches")
    def list_batches():
        return {"batches": _list_batches()}

    @app.get("/api/batches/{batch_id}")
    def get_batch_detail(batch_id: str):
        return {"batch_id": batch_id, "clips": _list_batch_clips(batch_id)}

    @app.post("/api/clips/meta")
    def update_clip_metadata(req: ClipMetaUpdateRequest):
        bdir = _batch_dir_for_id(req.batch_id)
        mp4 = _safe_under(bdir, req.filename)
        if not mp4.is_file():
            raise HTTPException(status_code=404, detail="Clip MP4 not found")
        jpath = mp4.with_suffix(".json")
        meta = json.loads(jpath.read_text(encoding="utf-8")) if jpath.exists() else {}
        meta["title"] = req.title.strip()
        meta["caption"] = req.caption.strip()
        meta["hashtags"] = [h.strip() for h in req.hashtags if h.strip()]
        meta["hook_banner"] = req.hook_banner.strip()
        jpath.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        _rebuild_summary_from_disk(bdir)
        return {"ok": True, "metadata": meta}

    @app.post("/api/clips/delete")
    def delete_clip(req: ClipDeleteRequest):
        bdir = _batch_dir_for_id(req.batch_id)
        mp4 = _safe_under(bdir, req.filename)
        if not mp4.is_file():
            raise HTTPException(status_code=404, detail="Clip not found")
        mp4.unlink(missing_ok=True)
        mp4.with_suffix(".json").unlink(missing_ok=True)
        _rebuild_summary_from_disk(bdir)
        return {"ok": True}

    @app.post("/api/clips/rerender")
    def rerender_single_clip(req: ClipRerenderRequest):
        if req.category not in VALID_CATEGORIES:
            raise HTTPException(status_code=400, detail=f"Invalid category: {req.category}")
        bdir = _batch_dir_for_id(req.batch_id)
        mp4 = _safe_under(bdir, req.filename)
        if not mp4.is_file():
            raise HTTPException(status_code=404, detail="Clip not found")
        jpath = mp4.with_suffix(".json")
        old_meta = json.loads(jpath.read_text(encoding="utf-8")) if jpath.exists() else {}
        url = old_meta.get("source_url") or STUDIO.session.get("url")
        if not url:
            raise HTTPException(status_code=400, detail="Source URL missing in clip metadata")

        def _work():
            STUDIO.update_job(stage="render", message=f"Re-rendering {mp4.name}...", progress_pct=20, rank=1, total=1)
            stream_profile = None
            bs_path = bdir / "batch_summary.json"
            if bs_path.exists():
                try:
                    bs_data = json.loads(bs_path.read_text(encoding="utf-8"))
                    if isinstance(bs_data.get("stream_cam_profile"), list):
                        stream_profile = tuple(bs_data["stream_cam_profile"])
                except Exception:
                    pass
            clip_spec = {"start_time": req.start_time, "end_time": req.end_time}
            raw_clip = download_clip(url, clip_spec)
            converted_clip = convert_video(raw_clip)
            STUDIO.update_job(progress_pct=55, message="Running Vision + Whisper + NVENC...")
            stats = render_short(
                converted_clip,
                mp4,
                category=req.category,
                hook_text=req.hook_banner,
                power_words=old_meta.get("power_words"),
                enable_jump_cuts=req.enable_jump_cuts,
                enable_sfx=req.enable_sfx,
                enable_flash_hook=req.enable_flash_hook,
                whisper_model=req.whisper_model,
                stream_cam_profile=stream_profile,
                layout_override=req.layout_override,
            )
            new_meta = {
                **old_meta,
                "title": req.title.strip(),
                "caption": req.caption.strip(),
                "hashtags": [h.strip() for h in req.hashtags if h.strip()],
                "category": req.category,
                "scene_mode": stats.get("scene_mode"),
                "layout_override": req.layout_override,
                "hook_banner": req.hook_banner.strip(),
                "start_time": req.start_time,
                "end_time": req.end_time,
                "duration_sec": round(stats["duration"], 2),
                "fps": stats["fps"],
                "encoder": stats["encoder"],
                "jump_cuts": stats["jump_cuts"],
                "flash_hook_sec": stats.get("flash_hook_sec", 0.0),
                "audio_peaks": stats["audio_peaks"],
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            jpath.write_text(json.dumps(new_meta, indent=2, ensure_ascii=False), encoding="utf-8")
            _rebuild_summary_from_disk(bdir, stream_cam_profile=stats.get("stream_cam_profile") or stream_profile)
            for tmp_name in (
                "raw_clip.mp4", "converted_clip.mp4", "jumpcut_clip.mp4",
                "flashhook_clip.mp4", "shot_layout_clip.mkv", "captions.ass",
            ):
                (WORK_DIR / tmp_name).unlink(missing_ok=True)
            for seg in (*WORK_DIR.glob("_seg_*"), *WORK_DIR.glob("_shot_*")):
                seg.unlink(missing_ok=True)
            STUDIO.update_job(batch_id=req.batch_id, message=f"Re-rendered {mp4.name} [{new_meta['scene_mode']}]")

        _run_background_job("rerender", _work)
        return {"ok": True}

    @app.post("/api/open-folder")
    def open_folder(batch_id: str | None = None):
        target = _batch_dir_for_id(batch_id) if batch_id else OUTPUT_DIR
        subprocess.Popen(["xdg-open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return {"ok": True, "path": str(target)}

    @app.post("/api/cache/clear")
    def clear_work_cache():
        removed = 0
        for p in WORK_DIR.glob("*_cache_*.json"):
            p.unlink(missing_ok=True)
            removed += 1
        if CANDIDATES_DIR.exists():
            for p in CANDIDATES_DIR.glob("*.mp4"):
                p.unlink(missing_ok=True)
                removed += 1
        return {"ok": True, "removed_files": removed, "work_mb": _dir_size_mb(WORK_DIR)}

    @app.get("/api/env")
    def get_env_config():
        vals = _read_env_dict()
        out = {}
        for k in ALLOWED_ENV_KEYS:
            raw = vals.get(k, "")
            if k in SECRET_ENV_KEYS:
                out[k] = {"is_set": bool(raw), "display": _mask_secret(raw)}
            else:
                out[k] = {"is_set": bool(raw), "display": raw}
        return {"env": out}

    @app.post("/api/env")
    def update_env_config(req: EnvUpdateRequest):
        current = _read_env_dict()
        for k, v in req.values.items():
            if k not in ALLOWED_ENV_KEYS:
                continue
            val = (v or "").strip()
            if k in SECRET_ENV_KEYS and ("••••" in val or not val):
                continue
            current[k] = val

        lines = [f"{k}={current[k]}" for k in ALLOWED_ENV_KEYS if k in current and current[k] != ""]
        for k, v in current.items():
            if k not in ALLOWED_ENV_KEYS and v != "":
                lines.append(f"{k}={v}")
        ENV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
        try:
            os.chmod(ENV_PATH, 0o600)
        except OSError:
            pass
        load_dotenv(ENV_PATH, override=True)
        return {"ok": True}

    @app.get("/api/azure/queue")
    def inspect_azure_queue():
        pairs = _find_ready_pairs()
        previews = []
        for mp4, meta_path in pairs[:15]:
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
            previews.append({
                "filename": mp4.name,
                "folder": mp4.parent.name,
                "size_mb": round(mp4.stat().st_size / (1024 * 1024), 1),
                "youtube_payload": build_youtube_payload(meta),
            })
        return {"ready_count": len(pairs), "items": previews}

    @app.post("/api/azure/sync")
    def run_azure_sync(req: AzureSyncRequest):
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                synced = sync_output_to_azure(dry_run=req.dry_run)
            return {
                "ok": True,
                "dry_run": req.dry_run,
                "count": len(synced),
                "output": buf.getvalue(),
            }
        except Exception as exc:
            return {
                "ok": False,
                "dry_run": req.dry_run,
                "count": 0,
                "output": buf.getvalue(),
                "error": str(exc),
            }

    return app


app = create_app()


def _pick_free_port(preferred=8765):
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return preferred


def launch_desktop(host="127.0.0.1", port=8765, open_window=True):
    chosen_port = _pick_free_port(port)
    url = f"http://{host}:{chosen_port}"
    print(f"ViralClipper Studio v3 Pro running at {url}", flush=True)

    if not open_window:
        uvicorn.run(app, host=host, port=chosen_port, log_level="warning")
        return

    config = uvicorn.Config(app, host=host, port=chosen_port, log_level="warning")
    server = uvicorn.Server(config)
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()

    # Wait briefly until HTTP server binds
    for _ in range(40):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex((host, chosen_port)) == 0:
                break
        time.sleep(0.1)

    chrome_bin = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if chrome_bin:
        profile_dir = Path.home() / ".cache" / "viral-clipper-studio-profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen([
            chrome_bin,
            f"--app={url}",
            f"--user-data-dir={profile_dir}",
            "--class=ViralClipperStudio",
            "--window-size=1480,920",
        ])
        try:
            proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
        finally:
            server.should_exit = True
    else:
        webbrowser.open(url)
        try:
            while srv_thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            server.should_exit = True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ViralClipper Studio v3 Pro Desktop App")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8765, help="Preferred HTTP port")
    parser.add_argument("--no-browser", action="store_true", help="Run API/UI server without opening app window")
    args = parser.parse_args()
    launch_desktop(host=args.host, port=args.port, open_window=not args.no_browser)
