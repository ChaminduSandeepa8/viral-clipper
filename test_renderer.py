from pathlib import Path

from src.ingest import parse_vtt
from src.renderer import (
    detect_facecam,
    find_persistent_face,
    group_faces_by_grid,
    sanitize_timestamp,
)

BASE_DIR = Path(__file__).resolve().parent


def run_checks():
    assert sanitize_timestamp("00:00:37:190") == "00:00:37.190"
    assert sanitize_timestamp("00:01:20") == "00:01:20"
    assert sanitize_timestamp("01:20") == "00:01:20"
    assert sanitize_timestamp(" 00:01:20.500 ") == "00:01:20.500"
    print("sanitize_timestamp checks passed")

    assert find_persistent_face({}, 22) is None
    assert find_persistent_face({(0, 0): [{"time": 0.0}]}, 22) is None
    print("find_persistent_face edge-case checks passed")

    vtt_path = BASE_DIR / "work" / "sub.en.vtt"
    if vtt_path.exists():
        lines = parse_vtt(vtt_path)
        assert lines and lines[0].startswith("[")
        print(f"parse_vtt passed ({len(lines)} clean lines)")

    converted_path = BASE_DIR / "work" / "converted_clip.mp4"
    if converted_path.exists():
        result = detect_facecam(converted_path)
        assert len(result["detections"]) > 0
        print(f"detect_facecam passed ({len(result['detections'])} detections)")
        print(f"Frame dimensions: {result['frame_w']}x{result['frame_h']}")
        print(f"Total samples: {result['total_samples']}")

        grid = group_faces_by_grid(
            result["detections"], result["frame_w"], result["frame_h"]
        )
        persistent = find_persistent_face(grid, result["total_samples"])
        assert persistent is not None
        print(
            f"find_persistent_face passed: {persistent['cell']} "
            f"({persistent['frame_count']}/{result['total_samples']} frames)"
        )


if __name__ == "__main__":
    run_checks()