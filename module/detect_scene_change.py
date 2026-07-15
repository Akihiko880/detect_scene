import json
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
from module.load_data import load_videos, load_video_segments
from module.ana_frames import  extract_scene_frames
from module.feature_detection import detect_scene_segment
from module.extract_features import video_information, feature_extraction, visualize_frame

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


def run_scene_detect( json_file: str, orientation: str, threshold: float = 27.0, ):
    videos = load_videos(json_file)
    videos = [v for v in videos if v["orientation"] == orientation]
    results = []
    scene_dir = DATA_DIR / "scene"
    scene_dir.mkdir(parents=True, exist_ok=True)

    dashboard_dir = DATA_DIR / "scene_dashboard" / orientation
    dashboard_dir.mkdir(parents=True, exist_ok=True)

    output_file = scene_dir / f"{orientation}_scene_detect.json"

    for video in tqdm(videos, desc="Scene Detection", unit="video"):
        video_path = DATA_DIR / orientation / f"{video['id']}.mp4"
        info = video_information(video_path)

        print("\n" + "=" * 70)
        print(f"Video : {video['id']}")
        print(f"FPS   : {info['fps']:.2f}")
        print(f"Size  : {info['width']} x {info['height']}")
        print("=" * 70)

        segments = load_video_segments( video, info["fps"], info["num_frames"] )
        video_result = { "video_id": video["id"], "orientation": orientation, "clips": [] }
        for segment in segments:

            print( f"\nProcessing {segment['id']} " f"({segment['start']:.2f}s -> {segment['end']:.2f}s)" )

            start_frame = int(segment["start"] * info["fps"])
            end_frame = int(segment["end"] * info["fps"])
            scene_list = detect_scene_segment( video_path=video_path, fps=info["fps"], start_frame=start_frame, end_frame=end_frame, threshold=threshold )
            scenes = []
            for scene_id, (start_tc, end_tc) in enumerate(scene_list):
                scene = { "scene_id": scene_id, "start_frame": start_tc.get_frames(), "end_frame": end_tc.get_frames(), 
                         "start_time": round(start_tc.get_seconds(), 3), "end_time": round(end_tc.get_seconds(), 3), }
                prev_frame, frame, next_frame = extract_scene_frames( video_path, scene["start_frame"] )
                features = feature_extraction( frame, prev_frame )
                features["frame_id"] = scene["start_frame"]
                features["timestamp"] = scene["start_time"]
                save_path = ( dashboard_dir / video["id"] / segment["id"] / f"scene_{scene_id:03d}.jpg" )
                visualize_frame( prev_frame, frame, next_frame, features, save_path, )
                scene["features"] = features
                scenes.append(scene)

            print(f"Detected {len(scenes)} scenes")
            video_result["clips"].append({ "clip_id": segment["id"], "start": segment["start"], "end": segment["end"], "start_frame": start_frame, "end_frame": end_frame, "scene_count": len(scenes), "scenes": scenes, })
        results.append(video_result)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump( { "summary": { "orientation": orientation, "threshold": threshold, "videos": len(results), }, "videos": results, }, f, indent=4, ensure_ascii=False, )
    print(f"\nSaved JSON -> {output_file}")

    print(f"Saved Dashboard -> {dashboard_dir}")

    return results