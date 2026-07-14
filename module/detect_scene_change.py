import json
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
from module.load_data import load_videos
DATA_DIR = Path("data")

def detect_scene_changes( video_path: Path, threshold: float, sample_every: int, position: int, start_sec: float, end_sec: float, video_id: str = None, clip_id: str = None, export_dir: Path = None, method: str = None, ):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    start_frame = int(start_sec * fps)
    end_frame = int(end_sec * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    prev_gray = None
    prev_hist = None
    scene_changes = []
    desc = f"{video_path.name} [{start_sec}s-{end_sec}s] ({method.upper()})"

    with tqdm(total=end_frame - start_frame, desc=desc, unit="frame", leave=False, position=position) as pbar:
        frame_id = start_frame
        while frame_id < end_frame:
            ret, frame = cap.read()
            if not ret: break
            if frame_id % sample_every == 0:
                is_scene_change = False
                sim_val = 0.0

                if method == "ssim":
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    gray = gray.astype(np.float32) / 255.0

                    if prev_gray is not None:
                        similarity, _ = ssim( prev_gray, gray, data_range=1.0, full=True )
                        sim_val = round(similarity, 3)
                        if similarity < threshold: is_scene_change = True
                    prev_gray = gray

                elif method == "hist":
                    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                    hist = cv2.calcHist( [hsv], [0, 1], None, [50, 60], [0, 180, 0, 256] )
                    cv2.normalize(hist, hist)

                    if prev_hist is not None:
                        similarity = cv2.compareHist( prev_hist, hist, cv2.HISTCMP_CORREL )
                        sim_val = round(similarity, 3)

                        if similarity < threshold: is_scene_change = True

                    prev_hist = hist

                if is_scene_change:
                    time_sec = round(frame_id / fps, 2)

                    scene_changes.append({ "frame": frame_id, "time": time_sec, "similarity": sim_val, "method": method })
                    if export_dir:
                        safe_time = str(time_sec).replace(".", "p")
                        filename = ( f"{video_id}_{clip_id}" f"_frame_{frame_id}" f"_time_{safe_time}s" f"_sim_{sim_val}.jpg" )
                        cv2.imwrite(str(export_dir / filename), frame)

            frame_id += 1
            pbar.update(1)

    cap.release()
    return { "start_frame": start_frame, "end_frame": end_frame - 1, "scene_count": len(scene_changes), "scene_changes": scene_changes, }

def analyze_dataset( json_file: str, orientation: str, threshold: float = 0.65, sample_every: int = 1, method: str = "ssim" ):
    raw_data = load_videos(json_file)
    if isinstance(raw_data, dict) and "videos" in raw_data: videos = raw_data["videos"]
    else: videos = raw_data
    videos = [v for v in videos if v.get("orientation") == orientation]
    results = []
    export_base_dir = DATA_DIR / "scene_frames" / orientation / method
    export_base_dir.mkdir(parents=True, exist_ok=True)
    
    for video in tqdm(videos, desc=f"Scene Detection ({orientation}) - {method.upper()}", position=0):
        video_id = video["id"]
        video_path = DATA_DIR / orientation / f"{video_id}.mp4"
        clips = video.get("clips", [])
        if not clips:
            cap = cv2.VideoCapture(str(video_path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            duration = round(total_frames / fps, 2)
            clips = [{ "id": f"full_{video_id}", "start": 0, "end": duration }]
        video_results = { "id": video_id, "orientation": orientation, "method": method, "clips_analysis": [] }
        for clip in clips:
            clip_id = clip.get("id", f"clip_{video_id}")
            start_sec = clip.get("start", 0)
            end_sec = clip.get("end", 0)           
            try:
                scenes = detect_scene_changes( video_path, threshold=threshold, sample_every=sample_every, start_sec=start_sec, end_sec=end_sec, position=1, video_id=video_id, clip_id=clip_id, export_dir=export_base_dir, method=method )
                clip_result = { "clip_id": clip_id, "start_sec": start_sec, "end_sec": end_sec, "scene_count": scenes["scene_count"], "scene_changes": scenes["scene_changes"], "end_frame": scenes["end_frame"], }
                video_results["clips_analysis"].append(clip_result)
                
            except Exception as e:
                print(f"\nError processing {video_id} - {clip_id}: {e}")
        
        scene_dir = DATA_DIR / "scene"
        scene_dir.mkdir(exist_ok=True)
        with open(scene_dir / f"{video_id}_scenes_{method}.json", "w", encoding="utf-8") as f:
            json.dump(video_results, f, indent=4, ensure_ascii=False)
        results.append(video_results)
    
    output = DATA_DIR / f"{orientation}_clips_scene_{method}_test1.json"
    with open(output, "w", encoding="utf-8") as f:
        json.dump({ "summary": { "orientation": orientation, "count": len(results), "threshold": threshold, "sample_every": sample_every, "method": method }, "videos": results, }, f, indent=4, ensure_ascii=False)
    
    print(f"\nSaved JSON -> {output}")
    print(f"Saved Frames -> {export_base_dir}")