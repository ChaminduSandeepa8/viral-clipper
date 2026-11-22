from src.renderer import download_clip
from src.renderer import convert_video
from pathlib import Path
url = "https://www.youtube.com/watch?v=OIeLbmyraRQ"

clip = {
    "start_time": "00:00:37:190",
    "end_time": "00:01:20:950"
}

# result = download_clip(url, clip)

# print("Downloaded clip:", result)

BASE_DIR = Path(__file__).resolve().parent
input_path = BASE_DIR / "work" / "raw_clip.mp4"
convert_result = convert_video(input_path)
print(convert_result)