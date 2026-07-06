import json

def load_videos(json_file: str):
    with open(json_file, "r", encoding="utf-8") as f:
        return json.load(f)["videos"]