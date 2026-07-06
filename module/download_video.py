from pathlib import Path
from yt_dlp import YoutubeDL
from module.load_data import load_videos

DATA_DIR = Path("data")

def download_video(url: str, save_path: Path):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    ydl_opts = { "format": "bestvideo+bestaudio/best", "merge_output_format": "mp4", "outtmpl": str(save_path.with_suffix("")), "quiet": True, "noprogress": True, "overwrites": True, }
    with YoutubeDL(ydl_opts) as ydl: ydl.download([url])

def download_all(json_file: str):
    videos = load_videos(json_file)

    for video in videos:
        url = video["url"]
        orientation = video["orientation"]
        save_dir = DATA_DIR / orientation
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / f"{video['id']}.mp4"
        if save_path.exists():
            print(f"[SKIP] {save_path.name}")
            continue
        try:
            print(f"[DOWNLOAD] {save_path.name}")
            download_video(url, save_path)
            print(f"    -> Saved to {save_path}")
        except Exception as e:
            print(f"[ERROR] {save_path.name}: {e}")