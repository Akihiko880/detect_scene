import json
from pathlib import Path
import cv2
from module.load_data import load_videos
DATA_DIR = Path("data")

def get_video_metadata(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if fps else 0
    cap.release()

    return { "duration": round(duration, 2), "fps": round(fps, 2), "frame_count": frame_count, "width": width, "height": height, "resolution": f"{width}x{height}" }


def export_metadata(json_file: str, orientation: str):
    videos = load_videos(json_file)
    videos = [ video for video in videos if video["orientation"] == orientation ]
    metadata = []
    for video in videos:
        video_path = DATA_DIR / orientation / f"{video['id']}.mp4"
        if not video_path.exists():
            print(f"[NOT FOUND] {video_path}")
            continue
        try:
            info = get_video_metadata(video_path)
            metadata.append({ "id": video["id"], "orientation": orientation, "path": str(video_path), **info })
            print(f"[OK] {video['id']}")
        except Exception as e: print(f"[ERROR] {video['id']}: {e}")
    output = DATA_DIR / f"{orientation}_metadata.json"

    with open(output, "w", encoding="utf-8") as f:
        json.dump( metadata, f, indent=4, ensure_ascii=False )
    print(f"\nSaved -> {output}")

    return metadata