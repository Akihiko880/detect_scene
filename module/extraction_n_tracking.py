# module/extraction_n_tracking.py
import json
from pathlib import Path
import cv2
from .focus_analyzer import FocusAnalyzer
from .shot_planner import ShotPlanner


def run_person_pipeline(json_file: str, orientation: str, clips_only: bool = False):
    """
    Pipeline xử lý person detection và tracking
    
    Args:
        json_file: Đường dẫn file JSON config
        orientation: "horizontal" hoặc "vertical"
        clips_only:
            - True:  Chỉ xử lý videos CÓ clips
            - False: Chỉ xử lý videos KHÔNG CÓ clips
    """
    mode_str = "CÓ clips" if clips_only else "KHÔNG CÓ clips"
    print(f"--- Pipeline: {orientation} | Mode: {mode_str} ---")
    
    with open(json_file, "r", encoding="utf-8") as f:
        config = json.load(f)
    
    analyzer = FocusAnalyzer()
    all_results = []
    
    for video_config in config["videos"]:
        if video_config["orientation"] != orientation: continue
        
        # Kiểm tra video có clips hay không
        has_clips = "clips" in video_config and len(video_config["clips"]) > 0
        
        # SWITCH: Lọc theo mode
        if clips_only != has_clips:
            print(f"  [SKIP] {video_config['id']} (has_clips={has_clips}, mode={mode_str})")
            continue
        
        video_id = video_config["id"]
        video_path = Path("data") / orientation / f"{video_id}.mp4"
        
        if not video_path.exists():
            print(f"  [WARNING] Video không tồn tại: {video_path}")
            continue
        
        # Đọc metadata
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        
        print(f"\n[Processing Video ID: {video_id}]")
        print(f"  Resolution: {width}x{height} | {fps:.2f} FPS | {total_frames} frames")
        
        # Chuẩn bị clips info
        clips_info = []
        if has_clips:
            for clip in video_config["clips"]:
                clips_info.append({ "id": clip["id"], "start_frame": int(clip["start"] * fps), "end_frame": int(clip["end"] * fps), "start_time": clip["start"], "end_time": clip["end"] })
        else:
            clips_info = [{ "id": "full_video", "start_frame": 0, "end_frame": total_frames, "start_time": 0.0, "end_time": total_frames / fps }]
        print(f"  Số clips: {len(clips_info)}")
        
        # STREAMING MODE: Vừa detect vừa hiển thị
        clips_focus = analyzer.run_streaming(video_path, fps, total_frames, clips_info)
        
        # Xử lý từng clip
        video_result = {
            "id": video_id,
            "fps": fps,
            "width": width,
            "height": height,
            "clips": []
        }
        
        for clip_info in clips_info:
            clip_id = clip_info["id"]
            focus = clips_focus[clip_id]
            
            print(f"\n  [Clip: {clip_id}]")
            print(f"    Time: {clip_info['start_time']:.1f}s - {clip_info['end_time']:.1f}s")
            print(f"    -> {len(focus)} frames có focus.")
            
            planner = ShotPlanner( frame_width=width, frame_height=height, min_shot_duration=15, dual_threshold=0.85, small_bbox_threshold=0.20 )
            
            timeline = planner.run(focus)
            
            print(f"    -> {len(timeline)} shots planned.")
            
            video_result["clips"].append({ "id": clip_id, "start_time": clip_info["start_time"], "end_time": clip_info["end_time"], 
                                          "start_frame": clip_info["start_frame"], "end_frame": clip_info["end_frame"], "focus": focus, "timeline": timeline })
        
        print(f"\n  ✓ Hoàn tất video {video_id}")
        all_results.append(video_result)
    
    print("\n--- Hoàn tất pipeline ---")
    return all_results