import json
import numpy as np
from pathlib import Path
import cv2
from tqdm import tqdm
from module.load_data import load_videos

DATA_DIR = Path("data")

# Ngưỡng mặc định khuyến nghị cho từng method
DEFAULT_THRESHOLDS = {
    "sam": 0.30,   # radian (~17 độ) - cân bằng giữa độ nhạy và nhiễu
    "hist": 0.60   # correlation histogram (từ -1 đến 1, < 0.6 coi là khác biệt lớn)
}

# Thời gian cooldown để tránh báo trùng cắt cảnh (giây)
COOLDOWN_SEC = 0.5


def detect_scene_changes(
    video_path: Path, 
    threshold: float = None,  # Nếu None, tự chọn theo method
    sample_every: int = 1, 
    batch_size: int = 9000, 
    overlap: int = 50, 
    position: int = 1, 
    start_sec: float = None, 
    end_sec: float = None,
    method: str = "sam",
    cooldown_sec: float = COOLDOWN_SEC
):
    # Tự chọn threshold mặc định nếu không truyền vào
    if threshold is None:
        threshold = DEFAULT_THRESHOLDS.get(method, 0.30)
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
        
    total_frames_in_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    start_frame = int(start_sec * fps) if start_sec is not None else 0
    end_frame = int(end_sec * fps) if end_sec is not None else total_frames_in_video
    
    start_frame = max(0, min(start_frame, total_frames_in_video))
    end_frame = max(start_frame, min(end_frame, total_frames_in_video))
    
    results = []
    batch_start = start_frame
    batch_idx = 0

    clip_frame_count = end_frame - start_frame
    desc = f"{video_path.name} [{start_sec}s-{end_sec}s] ({method.upper()}, th={threshold})"
    
    with tqdm(total=clip_frame_count, desc=desc, unit="frame", leave=False, position=position) as pbar:
        while batch_start < end_frame:
            batch_end = min(batch_start + batch_size, end_frame) 
            
            if batch_idx > 0 and (batch_end - batch_start) <= overlap:
                pbar.update(batch_end - batch_start)
                break
                
            cap.set(cv2.CAP_PROP_POS_FRAMES, batch_start)
            
            prev_hist = None
            prev_frame_flat = None
            
            scene_changes = []
            frame_id = batch_start
            
            # >>> BIẾN COOLDOWN: lưu thời điểm cắt cảnh gần nhất <<<
            last_scene_change_time = -999.0

            while frame_id < batch_end:
                ret, frame = cap.read()
                if not ret:
                    pbar.update(batch_end - frame_id)
                    break

                if frame_id % sample_every == 0:
                    frame_resized = cv2.resize(frame, (320, 180))
                    
                    is_scene_change = False
                    current_metric = 0.0

                    if method == "sam":
                        current_flat = frame_resized.astype(np.float32).flatten()
                        
                        if prev_frame_flat is not None:
                            dot_product = np.dot(prev_frame_flat, current_flat)
                            norm_prev = np.linalg.norm(prev_frame_flat)
                            norm_curr = np.linalg.norm(current_flat)
                            
                            if norm_prev == 0 or norm_curr == 0:
                                angle_rad = np.pi
                            else:
                                cos_theta = dot_product / (norm_prev * norm_curr)
                                cos_theta = np.clip(cos_theta, -1.0, 1.0)
                                angle_rad = np.arccos(cos_theta)
                            
                            # >>> ÉP VỀ float PYTHON ĐỂ TRÁNH LỖI JSON <<<
                            current_metric = round(float(angle_rad), 4)
                            if angle_rad > threshold:
                                is_scene_change = True
                                
                        prev_frame_flat = current_flat

                    elif method == "hist":
                        hsv = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2HSV)
                        hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
                        cv2.normalize(hist, hist)

                        if prev_hist is not None:
                            similarity = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
                            current_metric = round(float(similarity), 4)
                            if similarity < threshold:
                                is_scene_change = True
                                
                        prev_hist = hist

                    if is_scene_change:
                        current_time = round(frame_id / fps, 2)
                        
                        # >>> KIỂM TRA COOLDOWN: chỉ ghi nhận nếu đủ thời gian chờ <<<
                        if (current_time - last_scene_change_time) >= cooldown_sec:
                            scene_changes.append({ 
                                "frame": int(frame_id), 
                                "time": current_time, 
                                "metric": current_metric,
                                "method": method
                            })
                            last_scene_change_time = current_time

                frame_id += 1
                pbar.update(1)
            
            results.append({ 
                "batch": batch_idx, 
                "start_frame": batch_start, 
                "end_frame": frame_id - 1, 
                "scene_changes": scene_changes 
            })
            batch_idx += 1
            
            if batch_end >= end_frame:
                break
                
            batch_start = batch_end - overlap
            if batch_start < start_frame:
                batch_start = start_frame

    cap.release()
    return results


def analyze_dataset(json_file: str, orientation: str, threshold: float = None, 
                    sample_every: int = 1, method: str = "sam"):
    raw_data = load_videos(json_file)
    
    if isinstance(raw_data, dict) and "videos" in raw_data:
        videos = raw_data["videos"]
    else:
        videos = raw_data

    videos = [v for v in videos if v.get("orientation") == orientation]
    results = []
    
    # Hiển thị threshold thực tế đang dùng
    actual_threshold = threshold if threshold is not None else DEFAULT_THRESHOLDS.get(method, 0.30)
    
    for video in tqdm(videos, desc=f"Scene Detection ({orientation}) - {method.upper()} (th={actual_threshold})", position=0):
        video_id = video["id"]
        video_path = DATA_DIR / orientation / f"{video_id}.mp4"
        
        if not video_path.exists():
            print(f"Missing: {video_path}")
            continue
            
        clips = video.get("clips", [])
        if not clips:
            print(f"Skipping {video_id}: No clips defined")
            continue

        video_results = { 
            "id": video_id, 
            "orientation": orientation, 
            "method": method,
            "threshold": actual_threshold,
            "cooldown_sec": COOLDOWN_SEC,
            "clips_analysis": [] 
        }
        
        for clip in clips:
            clip_id = clip.get("id", f"clip_{video_id}_unknown")
            start_sec = clip.get("start", 0)
            end_sec = clip.get("end", None)
            
            try:
                scenes = detect_scene_changes( 
                    video_path, 
                    threshold=threshold, 
                    sample_every=sample_every, 
                    start_sec=start_sec, 
                    end_sec=end_sec, 
                    position=1,
                    method=method
                )
                
                clip_result = { 
                    "clip_id": clip_id, 
                    "start_sec": start_sec, 
                    "end_sec": end_sec, 
                    "scene_count": sum(len(b["scene_changes"]) for b in scenes), 
                    "scene_changes": scenes 
                }
                video_results["clips_analysis"].append(clip_result)
                
            except Exception as e: 
                print(f"\nError processing {video_id} - {clip_id}: {e}")
        
        scene_dir = DATA_DIR / "scene"
        scene_dir.mkdir(exist_ok=True)
        with open(scene_dir / f"{video_id}_scenes_{method}.json", "w", encoding="utf-8") as f:
            json.dump(video_results, f, indent=4, ensure_ascii=False)
            
        results.append(video_results)
            
    output = DATA_DIR / f"{orientation}_clips_scene_{method}.json"
    with open(output, "w", encoding="utf-8") as f:
        json.dump({ 
            "summary": { 
                "orientation": orientation, 
                "count": len(results), 
                "threshold": actual_threshold,
                "cooldown_sec": COOLDOWN_SEC,
                "sample_every": sample_every,
                "method": method
            }, 
            "videos": results, 
        }, f, indent=4, ensure_ascii=False)
        
    print(f"\nSaved -> {output}")