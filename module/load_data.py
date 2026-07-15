import json

def load_videos(json_file: str):
    with open(json_file, "r", encoding="utf-8") as f:
        return json.load(f)["videos"]


def load_video_segments(video: dict, fps: float, total_frames: int):
    if clips := video.get("clips"):
        return clips
    duration = total_frames / fps if fps > 0 else 0.0
    return [ { "id": f"full_{video['id']}", "start": 0.0, "end": duration } ]