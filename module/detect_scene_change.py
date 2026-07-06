import json
from pathlib import Path
import cv2
from tqdm import tqdm
from module.load_data import load_videos

DATA_DIR = Path("data")

def detect_scene_changes( video_path: Path, threshold: float = 0.2, sample_every: int = 1, batch_size: int = 9000, overlap: int = 50, position: int = 1 ):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    results = []
    batch_start = 0
    batch_idx = 0

    with tqdm(total=total_frames, desc=video_path.name, unit="frame", leave=False, position=position) as pbar:
        while batch_start < total_frames:
            batch_end = min(batch_start + batch_size, total_frames) 
            if batch_idx > 0 and (batch_end - batch_start) <= overlap:
                pbar.update(batch_end - batch_start)
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, batch_start)
            prev_hist = None
            scene_changes = []
            frame_id = batch_start

            while frame_id < batch_end:
                ret, frame = cap.read()
                if not ret:
                    pbar.update(batch_end - frame_id)
                    break

                if frame_id % sample_every == 0:
                    frame = cv2.resize(frame, (320, 180))
                    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                    hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
                    cv2.normalize(hist, hist)

                    if prev_hist is not None:
                        similarity = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
                        if similarity < threshold:
                            scene_changes.append({ "frame": frame_id, "time": round(frame_id / fps, 2), "similarity": round(similarity, 3), })
                    prev_hist = hist

                frame_id += 1
                pbar.update(1)
            results.append({ "batch": batch_idx, "start_frame": batch_start, "end_frame": frame_id - 1, "scene_changes": scene_changes })
            batch_idx += 1
            
            if batch_end >= total_frames:
                break
                
            batch_start = batch_end - overlap
            if batch_start < 0:
                batch_start = 0

    cap.release()
    return results

def analyze_dataset( json_file: str, orientation: str, threshold: float = 0.70, sample_every: int = 1, ):
    videos = load_videos(json_file)
    videos = [v for v in videos if v["orientation"] == orientation]
    results = []
    
    for video in tqdm(videos, desc=f"Scene Detection ({orientation})", position=0):
        video_path = DATA_DIR / orientation / f"{video['id']}.mp4"
        if not video_path.exists():
            print(f"Missing: {video_path}")
            continue

        try:
            scenes = detect_scene_changes(video_path, threshold, sample_every, position=1)
            result = { "id": video["id"], "orientation": orientation, "scene_count": sum(len(b["scene_changes"]) for b in scenes), "scene_changes": scenes }
            scene_dir = DATA_DIR / "scene"
            scene_dir.mkdir(exist_ok=True)
            with open(scene_dir / f"{video['id']}.json", "w", encoding="utf-8") as f:
                json.dump(result, f, indent=4, ensure_ascii=False)
            results.append(result) 
        except Exception as e:
            print(f"\nError processing {video['id']}: {e}")
            
    output = DATA_DIR / f"{orientation}_scene.json"
    with open(output, "w", encoding="utf-8") as f:
        json.dump({ "summary": { "orientation": orientation, "count": len(results), "threshold": threshold, "sample_every": sample_every, }, "videos": results, }, f, indent=4, ensure_ascii=False)
        
    print(f"\nSaved -> {output}")