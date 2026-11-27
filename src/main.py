import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

try:
    from src.analyzer import VALID_CATEGORIES, compute_target_clips, find_viral_clips
    from src.ingest import get_or_build_transcript, get_video_info
    from src.renderer import convert_video, download_clip, render_short
    from src.sync import sync_output_to_azure
except ImportError:
    from analyzer import VALID_CATEGORIES, compute_target_clips, find_viral_clips
    from ingest import get_or_build_transcript, get_video_info
    from renderer import convert_video, download_clip, render_short
    from sync import sync_output_to_azure

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "output"


def _slugify(text, max_len=48):
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return (cleaned[:max_len] or "viral_short").strip("_")


def _prompt_category():
    print("\nSelect Video Category:")
    print("  1. gaming_cam  (Streamer Facecam + Gameplay Split-Screen Pro)")
    print("  2. podcast     (Speaker Tracking / 2-Host Split)")
    print("  3. normal      (Subject Tracking / Blurred-BG Cinematic 9:16)")
    choice = input("Enter 1, 2, or 3 [1]: ").strip() or "1"
    mapping = {"1": "gaming_cam", "2": "podcast", "3": "normal"}
    if choice in mapping:
        return mapping[choice]
    if choice in VALID_CATEGORIES:
        return choice
    raise ValueError(f"Invalid category selection: {choice!r}")


def parse_clip_selection(raw, total_count):
    """Parses 'all', '1-5', '1,3,4', or '2' into sorted 0-based indices."""
    val = (raw or "1").strip().lower()
    if val == "all":
        return list(range(total_count))

    indices = set()
    for part in val.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            a, b = token.split("-", 1)
            start_i, end_i = int(a), int(b)
            for idx in range(min(start_i, end_i), max(start_i, end_i) + 1):
                if 1 <= idx <= total_count:
                    indices.add(idx - 1)
        else:
            idx = int(token)
            if not (1 <= idx <= total_count):
                raise ValueError(f"Selection {idx} out of range 1..{total_count}")
            indices.add(idx - 1)

    if not indices:
        raise ValueError("No valid clip indices selected")
    return sorted(indices)


def _choose_clips(candidates, batch=False, clip_index=None, interactive=False):
    if not interactive:
        if batch:
            return list(candidates)
        idx = max(0, min(len(candidates) - 1, (clip_index or 1) - 1))
        return [candidates[idx]]

    print(f"\nDiscovered {len(candidates)} Ranked Viral Moments:")
    for i, c in enumerate(candidates, start=1):
        mm_tag = "MM-OK" if c.get("multimodal_verified") else "TXT"
        print(
            f"  [{i:02d}] Score {c['viral_score']:3d}/100 [{mm_tag}] | "
            f"{c['start_time']} -> {c['end_time']} | {c.get('hook_archetype', '')} | {c['title']}"
        )
        print(f"       Hook Banner: {c.get('hook_banner')} | Reason: {c.get('reason', '')}")

    raw = input(
        f"\nChoose clips to render ('all', '1-5', '1,3', or '1') [all]: "
    ).strip() or "all"
    picked_indices = parse_clip_selection(raw, len(candidates))
    return [candidates[i] for i in picked_indices]


def _write_batch_summary(batch_dir, url, info, category, rendered_items, stream_cam_profile=None):
    """Persists batch_summary.json after each completed clip for resume safety."""
    summary_path = batch_dir / "batch_summary.json"
    summary_payload = {
        "source_url": url,
        "source_title": info["title"],
        "source_duration_sec": info["duration"],
        "category": category,
        "stream_cam_profile": list(stream_cam_profile) if stream_cam_profile else None,
        "clips_rendered": len(rendered_items),
        "clips": [item["metadata"] for item in rendered_items],
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary_path


def analyze_video(
    url,
    category="gaming_cam",
    max_clips=None,
    enable_multimodal=True,
    use_cache=True,
    on_progress=None,
):
    """Fetches metadata + subtitles and runs Two-Stage Viral Hunter + Multimodal Critic."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if on_progress:
        on_progress({"stage": "ingest", "message": "Fetching video metadata, heatmap & subtitles..."})
    print(f"[1/5] Fetching video metadata, heatmap & subtitles: {url}", flush=True)
    info = get_video_info(url)
    target_quota = compute_target_clips(info["duration"], max_override=max_clips)
    print(
        f"      Channel: {info['channel']} | Title: {info['title']} | "
        f"Duration: {info['duration']}s | Target Clips: {target_quota}",
        flush=True,
    )

    vtt_lines, fallback_heatmap = get_or_build_transcript(
        url,
        duration_sec=info["duration"],
        heatmap=info.get("heatmap"),
        language=info.get("language"),
        use_cache=use_cache,
    )
    if not info.get("heatmap") and fallback_heatmap:
        info["heatmap"] = fallback_heatmap
    print(f"      Prepared {len(vtt_lines)} timestamped transcript lines", flush=True)

    if on_progress:
        on_progress({
            "stage": "analyze",
            "message": f"Running Two-Stage Viral Hunter (target {target_quota} clips)...",
            "info": info,
            "target_quota": target_quota,
        })
    print(f"[2/5] Running Two-Stage Viral Hunter (Multimodal={enable_multimodal}) for '{category}'...", flush=True)
    candidates = find_viral_clips(
        vtt_lines,
        category=category,
        video_title=info["title"],
        duration_sec=info["duration"],
        heatmap=info.get("heatmap"),
        url=url,
        top_n=target_quota,
        enable_multimodal=enable_multimodal,
        use_cache=use_cache,
    )
    return info, vtt_lines, candidates, target_quota


def render_clip_batch(
    url,
    info,
    selected_list,
    category="gaming_cam",
    enable_jump_cuts=True,
    enable_sfx=True,
    enable_flash_hook=False,
    push_azure=False,
    whisper_model="base.en",
    resume_dir=None,
    cancel_check=None,
    on_progress=None,
):
    """Downloads, edits, and renders selected viral clips into output/<batch>/."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if resume_dir:
        batch_dir = Path(resume_dir)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        batch_dir = OUTPUT_DIR / f"{stamp}_{_slugify(info['title'], max_len=36)}"
    batch_dir.mkdir(parents=True, exist_ok=True)

    rendered_items = []
    total_to_render = len(selected_list)
    last_clip_error = None
    summary_path = batch_dir / "batch_summary.json"
    stream_cam_profile = None
    if summary_path.exists():
        try:
            prev_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(prev_summary.get("stream_cam_profile"), list):
                stream_cam_profile = tuple(prev_summary["stream_cam_profile"])
        except Exception:
            pass

    for rank, selected in enumerate(selected_list, start=1):
        if cancel_check and cancel_check():
            print(f"\n[Canceled] Stopping batch cleanly after {len(rendered_items)} rendered clip(s).", flush=True)
            break

        existing_jsons = sorted(batch_dir.glob(f"clip_{rank:02d}_*.json"))
        existing_mp4 = existing_jsons[0].with_suffix(".mp4") if existing_jsons else None
        if existing_mp4 and existing_mp4.exists():
            try:
                existing_meta = json.loads(existing_jsons[0].read_text(encoding="utf-8"))
                item = {"mp4": str(existing_mp4), "json": str(existing_jsons[0]), "metadata": existing_meta}
                rendered_items.append(item)
                print(f"\n[3-4/5] ({rank}/{total_to_render}) Resuming: already rendered {existing_mp4.name}", flush=True)
                summary_path = _write_batch_summary(
                    batch_dir, url, info, category, rendered_items, stream_cam_profile=stream_cam_profile
                )
                if on_progress:
                    on_progress({"stage": "render", "rank": rank, "total": total_to_render, "batch_dir": str(batch_dir), "item": existing_meta})
                continue
            except Exception:
                pass

        if on_progress:
            on_progress({
                "stage": "render",
                "rank": rank,
                "total": total_to_render,
                "batch_dir": str(batch_dir),
                "message": f"Rendering clip {rank}/{total_to_render}: {selected['title']}",
            })
        print(
            f"\n[3-4/5] ({rank}/{total_to_render}) Downloading & rendering "
            f"[{selected['start_time']} -> {selected['end_time']}] Score {selected['viral_score']}/100",
            flush=True,
        )
        try:
            raw_clip = download_clip(url, selected)
            converted_clip = convert_video(raw_clip)

            stem = f"clip_{rank:02d}_score{selected['viral_score']}_{_slugify(selected['title'], max_len=32)}"
            out_mp4 = batch_dir / f"{stem}.mp4"
            out_json = batch_dir / f"{stem}.json"

            render_stats = render_short(
                converted_clip,
                out_mp4,
                category=category,
                hook_text=selected.get("hook_banner"),
                power_words=selected.get("power_words"),
                enable_jump_cuts=enable_jump_cuts,
                enable_sfx=enable_sfx,
                enable_flash_hook=enable_flash_hook,
                whisper_model=whisper_model,
                stream_cam_profile=stream_cam_profile,
                layout_override=selected.get("layout_override", "auto"),
                language=info.get("language"),
            )
            if render_stats.get("stream_cam_profile"):
                stream_cam_profile = render_stats["stream_cam_profile"]

            metadata = {
                "rank": rank,
                "title": selected["title"],
                "caption": selected["caption"],
                "hashtags": selected["hashtags"],
                "category": category,
                "scene_mode": render_stats.get("scene_mode"),
                "layout_override": selected.get("layout_override", "auto"),
                "hook_archetype": selected.get("hook_archetype"),
                "hook_banner": selected.get("hook_banner"),
                "viral_score": selected["viral_score"],
                "rubric": selected.get("rubric"),
                "multimodal_verified": selected.get("multimodal_verified", False),
                "critic_model": selected.get("critic_model") or selected.get("stage1_model"),
                "reason": selected.get("reason"),
                "source_url": url,
                "source_channel": info["channel"],
                "source_title": info["title"],
                "start_time": selected["start_time"],
                "end_time": selected["end_time"],
                "duration_sec": round(render_stats["duration"], 2),
                "fps": render_stats["fps"],
                "encoder": render_stats["encoder"],
                "jump_cuts": render_stats["jump_cuts"],
                "flash_hook_sec": render_stats.get("flash_hook_sec", 0.0),
                "audio_peaks": render_stats["audio_peaks"],
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            out_json.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
            rendered_items.append({"mp4": str(out_mp4), "json": str(out_json), "metadata": metadata})
            summary_path = _write_batch_summary(
                batch_dir, url, info, category, rendered_items, stream_cam_profile=stream_cam_profile
            )
            print(f"      Saved: {out_mp4.name} [{metadata['scene_mode']}]", flush=True)
            if on_progress:
                on_progress({"stage": "clip_done", "rank": rank, "total": total_to_render, "batch_dir": str(batch_dir), "item": metadata})

            if push_azure:
                sync_output_to_azure(mp4_path=out_mp4, json_path=out_json)
        except Exception as exc:
            last_clip_error = exc
            print(f"      [Clip #{rank} skipped due to error]: {exc}", flush=True)
        finally:
            work_dir = BASE_DIR / "work"
            for tmp_name in (
                "raw_clip.mp4", "converted_clip.mp4", "jumpcut_clip.mp4",
                "flashhook_clip.mp4", "shot_layout_clip.mkv", "captions.ass",
            ):
                (work_dir / tmp_name).unlink(missing_ok=True)
            for seg in (*work_dir.glob("_seg_*"), *work_dir.glob("_shot_*")):
                seg.unlink(missing_ok=True)

    summary_path = _write_batch_summary(
        batch_dir, url, info, category, rendered_items, stream_cam_profile=stream_cam_profile
    )
    if selected_list and not rendered_items and not (cancel_check and cancel_check()):
        raise RuntimeError(f"All {len(selected_list)} clip render(s) failed: {last_clip_error}")
    print(f"\n[5/5] Batch complete! {len(rendered_items)} Short(s) saved in: {batch_dir}", flush=True)
    return rendered_items, summary_path


def run_pipeline(
    url,
    category="gaming_cam",
    max_clips=None,
    batch=False,
    clip_index=1,
    interactive=False,
    enable_multimodal=True,
    enable_jump_cuts=True,
    enable_sfx=True,
    enable_flash_hook=False,
    push_azure=False,
    whisper_model="base.en",
    use_cache=True,
    resume_dir=None,
):
    """Runs end-to-end duration-scaled multi-clip pipeline and writes batch outputs."""
    info, _, candidates, _ = analyze_video(
        url=url,
        category=category,
        max_clips=max_clips,
        enable_multimodal=enable_multimodal,
        use_cache=use_cache,
    )
    selected_list = _choose_clips(
        candidates, batch=batch, clip_index=clip_index, interactive=interactive
    )
    return render_clip_batch(
        url=url,
        info=info,
        selected_list=selected_list,
        category=category,
        enable_jump_cuts=enable_jump_cuts,
        enable_sfx=enable_sfx,
        enable_flash_hook=enable_flash_hook,
        push_azure=push_azure,
        whisper_model=whisper_model,
        resume_dir=resume_dir,
    )


def main():
    parser = argparse.ArgumentParser(description="Automated Viral Short Clipping System (v3 Pro)")
    parser.add_argument("--url", help="YouTube video or livestream URL")
    parser.add_argument("--category", choices=VALID_CATEGORIES, help="Video layout category")
    parser.add_argument("--max-clips", type=int, default=None, help="Override duration-scaled clip count (default: auto 2-15)")
    parser.add_argument("--batch", action="store_true", help="Render all discovered top clips into output/<video_slug>/")
    parser.add_argument("--clip-index", type=int, default=1, help="Single clip rank to render when not using --batch")
    parser.add_argument("--interactive-clip", action="store_true", help="Interactively choose clips from Top N list")
    parser.add_argument("--no-multimodal", action="store_true", help="Skip Stage 2 360p video+audio Critic")
    parser.add_argument("--flash-hook", action="store_true", help="Prepend 0.9s climax reaction flash teaser at 0.0s")
    parser.add_argument("--no-jump-cuts", action="store_true", help="Disable dead-air silence jump cuts")
    parser.add_argument("--no-sfx", action="store_true", help="Disable hook/peak SFX mixing")
    parser.add_argument("--whisper-model", default="base.en", help="faster-whisper model name")
    parser.add_argument("--push-azure", action="store_true", help="Push rendered outputs to Azure VM queue")
    parser.add_argument("--resume-dir", default=None, help="Existing output batch folder to resume incomplete renders")
    parser.add_argument("--no-cache", action="store_true", help="Ignore cached Stage 1/2 analysis results")
    args = parser.parse_args()

    url = args.url or input("Enter YouTube URL: ").strip()
    category = args.category or _prompt_category()
    interactive = args.interactive_clip or (args.url is None)

    run_pipeline(
        url=url,
        category=category,
        max_clips=args.max_clips,
        batch=args.batch,
        clip_index=args.clip_index,
        interactive=interactive,
        enable_multimodal=not args.no_multimodal,
        enable_jump_cuts=not args.no_jump_cuts,
        enable_sfx=not args.no_sfx,
        enable_flash_hook=args.flash_hook,
        push_azure=args.push_azure,
        whisper_model=args.whisper_model,
        use_cache=not args.no_cache,
        resume_dir=args.resume_dir,
    )


if __name__ == "__main__":
    main()
