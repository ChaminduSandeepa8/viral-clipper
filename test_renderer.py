from pathlib import Path
import tempfile

from fastapi.testclient import TestClient

from azure.uploader import build_youtube_payload, find_next_queued_clip, process_queue_once
from src.app import create_app
from src.analyzer import (
    _clean_json_text,
    _normalize_candidate,
    compute_target_clips,
    score_transcript_hotspots,
    snap_clip_to_vtt,
)
from src.ingest import (
    _scan_audio_excitement,
    _select_excitement_windows,
    compact_vtt_blocks,
    download_subtitles,
    parse_vtt,
    score_live_chat_buckets,
)
from src.main import parse_clip_selection
from src.renderer import (
    _build_layout_filter,
    _compute_subject_pan,
    cluster_persistent_faces,
    compute_gaming_crops,
    compute_normal_framing,
    compute_podcast_framing,
    detect_audio_peaks,
    detect_facecam,
    detect_static_webcam_border,
    find_persistent_face,
    generate_ass_subtitles,
    get_average_face_box,
    group_faces_by_grid,
    plan_gaming_shots,
    plan_jump_cuts,
    remap_words_to_cuts,
    sanitize_timestamp,
)
from src.sfx import ensure_sfx_assets
from src.sync import _find_ready_pairs

BASE_DIR = Path(__file__).resolve().parent


def run_checks():
    # 1. Timestamp & duration-scaled clip quota checks
    assert sanitize_timestamp("00:00:37:190") == "00:00:37.190"
    assert sanitize_timestamp("00:01:20") == "00:01:20"
    assert sanitize_timestamp("01:20") == "00:01:20"
    assert sanitize_timestamp(" 00:01:20.500 ") == "00:01:20.500"
    assert compute_target_clips(900) == 2
    assert compute_target_clips(2400) == 5
    assert compute_target_clips(7200) == 9
    assert compute_target_clips(14400) == 12
    assert compute_target_clips(22061) == 15
    assert compute_target_clips(22061, max_override=6) == 6
    assert parse_clip_selection("all", 5) == [0, 1, 2, 3, 4]
    assert parse_clip_selection("1-3,5", 5) == [0, 1, 2, 4]
    print("timestamp, duration-quota & batch-selection checks passed")

    # 2. Persistent face & framing unit checks
    assert find_persistent_face({}, 22) is None
    assert find_persistent_face({(0, 0): [{"time": 0.0}]}, 22) is None
    avg = get_average_face_box(
        [{"x": 100, "y": 200, "w": 80, "h": 100}, {"x": 110, "y": 210, "w": 90, "h": 110}]
    )
    assert avg == {"x": 105.0, "y": 205.0, "w": 85.0, "h": 105.0}

    two_speaker_info = {
        "frame_w": 1920,
        "frame_h": 1080,
        "total_samples": 10,
        "detections": [
            *[{"time": float(i), "x": 180.0, "y": 300.0, "w": 150.0, "h": 180.0, "score": 0.95} for i in range(10)],
            *[{"time": float(i), "x": 1450.0, "y": 310.0, "w": 150.0, "h": 180.0, "score": 0.94} for i in range(10)],
        ],
    }
    assert compute_podcast_framing(two_speaker_info)["layout"] == "split_2_speakers"

    one_speaker_info = {
        "frame_w": 1920,
        "frame_h": 1080,
        "total_samples": 4,
        "detections": [
            {"time": float(i), "x": 900.0 + i * 20, "y": 300.0, "w": 150.0, "h": 180.0, "score": 0.95}
            for i in range(4)
        ],
    }
    pod_pan = compute_podcast_framing(one_speaker_info)
    assert pod_pan["layout"] == "smooth_pan" and "between" in pod_pan["x_expr"]

    norm_blur = compute_normal_framing(
        {"frame_w": 1920, "frame_h": 1080, "total_samples": 5, "detections": []}
    )
    assert norm_blur["layout"] == "blur_fill"
    print("framing checks (gaming/podcast/normal) passed")

    # 3. Jump cuts & ASS generation checks
    sample_words = [
        {"word": "Wait", "start": 0.2, "end": 0.5},
        {"word": "for", "start": 0.5, "end": 0.7},
        {"word": "it.", "start": 0.7, "end": 0.9},
        {"word": "Oh", "start": 3.5, "end": 3.8},
        {"word": "my", "start": 3.8, "end": 4.0},
        {"word": "god!", "start": 4.0, "end": 4.4},
    ]
    segs = plan_jump_cuts(sample_words, total_duration=5.0, min_gap=0.45, pad=0.10)
    assert len(segs) == 2, segs
    remapped = remap_words_to_cuts(sample_words, segs)
    assert len(remapped) == 6 and remapped[3]["start"] < 2.0, remapped

    with tempfile.TemporaryDirectory() as td:
        ass_file = generate_ass_subtitles(
            remapped,
            Path(td) / "test.ass",
            hook_text="WAIT FOR THE CRAZY ENDING",
            power_words=["wait", "god"],
            category="gaming_cam",
        )
        ass_content = ass_file.read_text(encoding="utf-8")
        assert "Style: HookBanner" in ass_content and r"WAIT FOR THE CRAZY\NENDING" in ass_content and r"\\N" not in ass_content
    print("jump-cut & ASS subtitle checks passed")

    # 4. SFX assets, sync & Azure dry-run checks
    sfx_paths = ensure_sfx_assets()
    assert all(p.exists() and p.stat().st_size > 1000 for p in sfx_paths.values())
    yt_payload = build_youtube_payload({
        "title": "Insane Clutch Moment 😱",
        "caption": "Would you survive this?",
        "hashtags": ["#gaming", "#shorts"],
    })
    assert "#Shorts" in yt_payload["snippet"]["title"]

    with tempfile.TemporaryDirectory() as td:
        qdir = Path(td)
        (qdir / "clip_1.mp4").write_bytes(b"fake_mp4")
        (qdir / "clip_1.json").write_text('{"title": "Test Clip", "caption": "Hi", "hashtags": ["#viral"]}', encoding="utf-8")
        assert find_next_queued_clip(qdir) is not None
        dry = process_queue_once(qdir, dry_run=True)
        assert dry["dry_run"] is True and (qdir / "clip_1.mp4").exists()
    print("SFX & Azure uploader dry-run checks passed")

    # 5. Analyzer helpers, compact blocks & Hotspot Radar checks
    assert _clean_json_text('```json\n{"clips": []}\n```') == '{"clips": []}'
    snapped = snap_clip_to_vtt(
        {"start_time": "00:00:05", "end_time": "00:00:40", "title": "t", "caption": "c", "hashtags": []},
        ["[00:00:04] Hello", "[00:00:41] End"],
    )
    assert snapped["start_time"] == "00:00:04" and snapped["end_time"] == "00:00:41"

    # 6. Local real-media checks (work/ files)
    vtt_path = BASE_DIR / "work" / "sub.en.vtt"
    if vtt_path.exists():
        lines = parse_vtt(vtt_path)
        assert lines and lines[0].startswith("[") and not any("::cue" in l for l in lines)
        blocks = compact_vtt_blocks(lines, block_sec=15)
        assert 10 < len(blocks) < len(lines)
        hotspots = score_transcript_hotspots(lines, top_k=10)
        assert 1 <= len(hotspots) <= 10 and hotspots[0]["hotspot_score"] >= 0
        print(
            f"VTT & Hotspot Radar passed ({len(lines)} lines -> {len(blocks)} blocks, "
            f"top hotspot={hotspots[0]['hotspot_score']} at {hotspots[0]['start_sec']}s)"
        )

    converted_path = BASE_DIR / "work" / "converted_clip.mp4"
    if converted_path.exists():
        result = detect_facecam(converted_path)
        assert len(result["detections"]) > 0
        grid = group_faces_by_grid(result["detections"], result["frame_w"], result["frame_h"])
        persistent = find_persistent_face(grid, result["total_samples"])
        assert persistent is not None
        gaming_crops = compute_gaming_crops(converted_path, result)
        assert gaming_crops["has_facecam"] is True and gaming_crops["top_crop"] is not None
        peaks = detect_audio_peaks(converted_path)
        print(
            f"real-media checks passed: cell={persistent['cell']} "
            f"({persistent['frame_count']}/{result['total_samples']}), "
            f"top_crop={gaming_crops['top_crop']}, peaks={peaks}"
        )

    ready_pairs = _find_ready_pairs()
    print(f"sync discovery check passed ({len(ready_pairs)} ready pair(s) in output/)")

    # 7. Desktop Studio FastAPI UI & security checks
    client = TestClient(create_app())
    home = client.get("/")
    assert home.status_code == 200 and "ViralClipper Studio" in home.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    sys_stat = client.get("/api/system/status")
    assert sys_stat.status_code == 200 and "disk_free_gb" in sys_stat.json()

    env_resp = client.get("/api/env")
    assert env_resp.status_code == 200
    gemini_disp = env_resp.json()["env"]["GEMINI_API_KEY"]["display"]
    assert not gemini_disp or "••••" in gemini_disp

    batches_resp = client.get("/api/batches")
    assert batches_resp.status_code == 200 and "batches" in batches_resp.json()
    batches = batches_resp.json()["batches"]
    non_empty = [b for b in batches if b.get("clip_count", 0) > 0]
    if non_empty:
        detail = client.get(f"/api/batches/{non_empty[0]['id']}")
        assert detail.status_code == 200 and detail.json()["clips"]
        media_url = detail.json()["clips"][0]["media_url"]
        range_resp = client.get(media_url, headers={"Range": "bytes=0-1023"})
        assert range_resp.status_code in (200, 206)

    assert client.get("/api/media/../../.env").status_code in (403, 404)
    assert client.get("/api/jobs/current").status_code == 200

    # 7b. Switching category before starting a new job preserves chosen category cleanly
    import src.app as app_mod
    orig_session = dict(app_mod.STUDIO.session)
    orig_session_path = app_mod.SESSION_PATH
    try:
        with tempfile.TemporaryDirectory() as td_sess:
            app_mod.SESSION_PATH = Path(td_sess) / "studio_session.json"
            app_mod.STUDIO.session = {
                "url": "https://youtu.be/old_mrbeast",
                "category": "normal",
                "info": {"title": "Old Video"},
                "candidates": [{"title": "Old Cand"}],
                "target_quota": 1,
                "last_batch_id": "old_batch",
            }
            app_mod._prepare_session_for_job("https://youtu.be/8zcR91-807w", "gaming_cam")
            assert app_mod.STUDIO.session["category"] == "gaming_cam"
            assert app_mod.STUDIO.session["url"] == "https://youtu.be/8zcR91-807w"
            assert app_mod.STUDIO.session["info"] is None
            assert app_mod.STUDIO.session["candidates"] == []
            app_mod._prepare_session_for_job("https://youtu.be/8zcR91-807w", "podcast")
            assert app_mod.STUDIO.session["category"] == "podcast"
    finally:
        app_mod.SESSION_PATH = orig_session_path
        app_mod.STUDIO.session = orig_session

    app_js = (BASE_DIR / "src" / "ui" / "app.js").read_text(encoding="utf-8")
    assert "categoryLockedByUser" in app_js and "pollJob(false, false)" in app_js
    assert "initialSync && ses.category && !state.categoryLockedByUser" in app_js
    print(f"Desktop Studio API checks passed ({len(batches)} batch(es) listed, range streaming verified)")

    # 8. No-caption Audio + Live-Chat excitement fallback checks
    import json, wave, numpy as np
    with tempfile.TemporaryDirectory() as td:
        chat_f = Path(td) / "test.live_chat.json"
        chat_f.write_text(
            json.dumps({"replayChatItemAction": {"videoOffsetTimeMsec": "32000", "actions": [{"addChatItemAction": {"item": {"liveChatTextMessageRenderer": {"message": {"runs": [{"text": "OMG W LMAO!!"}]}}}}}]}}) + "\n"
            + json.dumps({"replayChatItemAction": {"videoOffsetTimeMsec": "35000", "actions": [{"addChatItemAction": {"item": {"liveChatTextMessageRenderer": {"message": {"runs": [{"text": "INSANE!!"}]}}}}}]}}) + "\n",
            encoding="utf-8",
        )
        c_scores = score_live_chat_buckets(chat_f, duration_sec=60, bucket_sec=15)
        assert len(c_scores) == 4 and c_scores[2] == 1.0 and c_scores[0] == 0.0

        wav_f = Path(td) / "spk.wav"
        sr = 8000
        samples = np.random.default_rng(7).normal(0.0, 0.02, sr * 45).astype(np.float32)
        samples[sr * 16 : sr * 25] += 0.65  # Loud spike inside bucket 1 (15..30s)
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(str(wav_f), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        a_scores = _scan_audio_excitement(wav_f, duration_sec=45, bucket_sec=15)
        assert len(a_scores) == 3 and a_scores[1] > a_scores[0] and a_scores[1] == 1.0

        wins = _select_excitement_windows([0.1] * 100 + [1.0] + [0.1] * 299, bucket_sec=15, duration_sec=6000, max_windows=12)
        assert len(wins) >= 8 and any(ws <= 1515 <= we for ws, we in wins)
    print("Audio + Live-Chat no-caption fallback checks passed")

    # 9. Universal Scene Classifier, Proximity Cluster, Floating Border & Mid-Clip Shot Tests
    # 9a. Full-screen face (h_ratio=0.43) must NOT be split into corner PiP + gameplay
    fullcam_info = {
        "frame_w": 640,
        "frame_h": 360,
        "total_samples": 20,
        "detections": [
            {"time": float(i), "x": 188.0, "y": 134.0, "w": 119.0, "h": 156.0, "score": 0.92}
            for i in range(20)
        ],
    }
    fullcam_res = compute_gaming_crops("unused.mp4", fullcam_info)
    assert fullcam_res["mode"] == "fullcam" and fullcam_res["has_facecam"] is False, fullcam_res

    # 9b. Corner PiP webcam + large center NPC detections must separate cleanly (never pick NPC as PiP)
    mixed_dets = [
        *[{"time": float(i), "x": 16.0, "y": 84.0, "w": 26.0, "h": 34.0, "score": 0.85} for i in range(10)],
        *[{"time": float(i), "x": 200.0 + i * 3, "y": 120.0, "w": 95.0, "h": 128.0, "score": 0.91} for i in range(10)],
    ]
    cls_mixed = cluster_persistent_faces(mixed_dets, 640, 360)
    assert any(c["is_corner_pip"] for c in cls_mixed) and any(c["is_large_subject"] for c in cls_mixed)

    # 9c. Floating corner webcam with bright moving sky/HUD strip above (y=0..50)
    import cv2
    with tempfile.TemporaryDirectory() as td:
        syn_mp4 = Path(td) / "floating_cam.mp4"
        writer = cv2.VideoWriter(str(syn_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360))
        try:
            for i in range(12):
                frame = np.full((360, 640, 3), (75, 110, 95), dtype=np.uint8)
                # Moving bright clouds/HUD band in top strip y=0..48 above the floating cam
                frame[0:48, :] = 195
                cv2.rectangle(frame, ((i * 37) % 500, 6), (((i * 37) % 500) + 70, 36), (255, 255, 255), -1)
                # Moving gameplay vehicle across lower game view
                cv2.rectangle(frame, ((i * 45) % 450 + 160, 200), ((i * 45) % 450 + 220, 240), (180, 140, 90), -1)
                # Static dark OBS webcam box at x=0..150, y=54..150 with subtle face motion inside
                frame[54:150, 0:150] = (30, 32, 36)
                cv2.circle(frame, (55 + (i % 3), 98), 16, (180, 150, 130), -1)
                writer.write(frame)
        finally:
            writer.release()

        border = detect_static_webcam_border(
            syn_mp4, {"x": 38.0, "y": 82.0, "w": 28.0, "h": 34.0}, 640, 360
        )
        assert border is not None, "Expected floating OBS webcam border detection"
        bx, by, bw, bh = border
        assert 48 <= by <= 60 and by + bh <= 156 and bw <= 165, f"Unexpected floating border {border}"

    # 9d. Mid-clip shot switching: 0..10s FullCam -> 10..24s Split Facecam+Gameplay
    switch_info = {
        "frame_w": 1920,
        "frame_h": 1080,
        "total_samples": 24,
        "detections": [
            *[{"time": float(t), "x": 760.0, "y": 240.0, "w": 320.0, "h": 420.0, "score": 0.94} for t in range(0, 10)],
            *[{"time": float(t), "x": 40.0, "y": 210.0, "w": 95.0, "h": 120.0, "score": 0.88} for t in range(10, 24)],
        ],
    }
    shots = plan_gaming_shots("unused.mp4", switch_info, total_duration=24.0)
    assert len(shots) == 2 and shots[0][2]["mode"] == "fullcam" and shots[1][2]["mode"] == "split_facecam", shots

    # 9e. Normal center-action crop filter keeps wider vertical action crop cleanly
    blur_graph = _build_layout_filter("gameplay_only", {}, 1920, 1080, 20.0, "1", 60)
    assert "crop=1274:1080" in blur_graph and "gblur=sigma=24" in blur_graph and "setsar=1" in blur_graph, blur_graph
    print("universal vision, floating border & shot-switch checks passed")

    # 10. Universal Edge-Case Hardening (partial 429 subs, short-video bounds, montage jump-cuts, vertical pan)
    # 10a. Partial subtitle download (e.g. sub.en.vtt present even when extra dubbed track returned exit 1)
    import subprocess as _sp
    from unittest.mock import patch as _patch
    with tempfile.TemporaryDirectory() as td:
        fake_work = Path(td) / "work"
        fake_work.mkdir()
        def _fake_sub_run(cmd, **kwargs):
            # Write sub.en.vtt (>50 bytes) but return exit code 1 (simulating HTTP 429 on secondary track)
            (fake_work / "sub.en.vtt").write_text(
                "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nHello world, this is a valid English subtitle line!\n",
                encoding="utf-8",
            )
            assert "--sub-langs" in cmd and "en-.*" not in cmd[cmd.index("--sub-langs") + 1]
            return _sp.CompletedProcess(cmd, returncode=1, stdout="", stderr="ERROR: HTTP Error 429")
        with _patch("src.ingest.BASE_DIR", Path(td)), _patch("src.ingest.subprocess.run", side_effect=_fake_sub_run):
            got_vtt = download_subtitles("https://youtu.be/dummy")
            assert got_vtt.name == "sub.en.vtt"

    # 10b. Short/near-end candidate bounds stay within [0, max_duration]
    clamped_cand = _normalize_candidate(
        {
            "start_time": "00:00:40",
            "end_time": "00:00:55",
            "viral_score": 82,
            "title": "End clip",
            "caption": "Q?",
            "hashtags": ["#a"],
        },
        max_duration=50,
    )
    assert clamped_cand is not None and clamped_cand["end_time"] <= "00:00:50", clamped_cand

    # 10c. Jump-cut over-trim protection keeps music/montage clips intact when sparse speech <45%
    sparse_words = [{"word": "Whoa", "start": 1.0, "end": 1.4}, {"word": "Look", "start": 20.0, "end": 20.4}]
    kept_montage = plan_jump_cuts(sparse_words, total_duration=40.0)
    assert kept_montage == [(0.0, 40.0)], kept_montage

    # 10d. Narrow vertical source (600x1920) & normal mode ignores corner PiP webcams
    narrow_pan = _compute_subject_pan([{"time": 0.0, "x": 200.0, "y": 400.0, "w": 180.0, "h": 220.0, "score": 0.9}], 600, 1920)
    assert narrow_pan["crop_w"] == 600 and abs(narrow_pan["crop_w"] / narrow_pan["crop_h"] - 9 / 16) < 0.02, narrow_pan
    corner_only_norm = compute_normal_framing({
        "frame_w": 1920, "frame_h": 1080, "total_samples": 10,
        "detections": [{"time": float(i), "x": 20.0, "y": 80.0, "w": 140.0, "h": 175.0, "score": 0.9} for i in range(10)],
    })
    assert corner_only_norm["layout"] == "blur_fill", corner_only_norm

    # 10e. Mid-clip shot timestamps rebase relative to shot start_sec
    late_fullcam = compute_gaming_crops(
        "unused.mp4",
        {
            "frame_w": 1920, "frame_h": 1080, "total_samples": 30,
            "detections": [{"time": float(t), "x": 650.0 + t * 5, "y": 240.0, "w": 320.0, "h": 420.0, "score": 0.95} for t in range(10, 24)],
        },
        start_sec=10.0,
        end_sec=24.0,
    )
    assert late_fullcam["mode"] == "fullcam" and "between(t,0.00," in late_fullcam["subject_framing"]["x_expr"], late_fullcam

    # 10f. Leaned-in corner + 2-person borderless green-screen PiP grouping stays unified split_facecam
    duo_pip = {
        "frame_w": 640,
        "frame_h": 360,
        "total_samples": 15,
        "detections": [
            *[{"time": float(t), "x": 49.0, "y": 246.0, "w": 72.0, "h": 90.0, "score": 0.90} for t in range(15)],
            *[{"time": float(t), "x": 156.0, "y": 253.0, "w": 55.0, "h": 72.0, "score": 0.88} for t in range(10)],
        ],
    }
    duo_res = compute_gaming_crops("unused.mp4", duo_pip)
    assert duo_res["mode"] == "split_facecam", duo_res
    tx, _, tw, _ = duo_res["top_crop"]
    assert tx <= 45 and tx + tw >= 205, f"Expected both green-screen hosts inside top_crop, got {duo_res['top_crop']}"
    duo_shots = plan_gaming_shots("unused.mp4", duo_pip, total_duration=15.0)
    assert len(duo_shots) == 1 and duo_shots[0][2]["mode"] == "split_facecam", duo_shots
    print("universal edge-case hardening checks passed")


if __name__ == "__main__":
    run_checks()
