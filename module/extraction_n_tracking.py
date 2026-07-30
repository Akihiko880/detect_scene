import json
from pathlib import Path
import cv2
from .focus_analyzer import FocusAnalyzer
from collections import Counter
def run_person_pipeline(json_file: str, orientation: str, clips_only: bool = False):
    mode_str = "CÓ clips" if clips_only else "KHÔNG CÓ clips"
    print(f"\n{'='*60}")
    print(f"--- Pipeline Phân tích: {orientation.upper()} | Mode: {mode_str} ---")
    print(f"{'='*60}")
    
    with open(json_file, "r", encoding="utf-8") as f:
        config = json.load(f)
    
    analyzer = FocusAnalyzer()
    all_results = []

    for video_idx, video_config in enumerate(config["videos"], start=1):
        if video_config["orientation"] != orientation:
            continue
            
        has_clips = "clips" in video_config and len(video_config["clips"]) > 0
        if clips_only != has_clips:
            continue

        video_id = video_config["id"] 
        video_path = Path("data") / orientation / f"{video_id}.mp4"

        if not video_path.exists():
            print(f"  [⚠️ WARNING] Video không tồn tại: {video_path}")
            continue

        # Đọc metadata video
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        print(f"\n[🎬 Processing Video ID: {video_id}]")
        print(f"  Resolution: {width}x{height} | {fps:.2f} FPS | {total_frames} frames")

        # === ĐỌC FILE SCENE JSON ===
        video_idx_str = f"{video_idx:03d}"
        scene_filename = f"video_{video_idx_str}_shots.json" 
        scene_json_path = Path("data") / "scene_clips" / orientation / scene_filename
        
        clip_scenes_map = {}
        if scene_json_path.exists():
            with open(scene_json_path, "r", encoding="utf-8") as f:
                scene_data = json.load(f)
                if isinstance(scene_data, dict):
                    if "videos" in scene_data and isinstance(scene_data["videos"], list) and len(scene_data["videos"]) > 0:
                        first_video = scene_data["videos"][0]
                        if "clips" in first_video and isinstance(first_video["clips"], list):
                            for clip_data in first_video["clips"]:
                                clip_id = clip_data.get("id")
                                scenes = clip_data.get("scenes", [])
                                if clip_id and scenes:
                                    clip_scenes_map[clip_id] = scenes
                    else:
                        for key in ["shots", "scenes", "clips"]:
                            if key in scene_data and isinstance(scene_data[key], list) and (scene_data[key] and "shot_id" in scene_data[key][0]):
                                clip_scenes_map["__global__"] = scene_data[key]
                                break

        clips_info = []
        if has_clips:
            for clip in video_config["clips"]:
                clip_id = clip["id"]
                clip_start_frame = int(clip["start"] * fps)
                clip_end_frame = int(clip["end"] * fps)
                
                local_scenes = clip_scenes_map.get(clip_id, [])
                clip_scenes = []
                for scene in local_scenes:
                    global_start = clip_start_frame + scene["start_frame"]
                    global_end = min(clip_start_frame + scene["end_frame"], clip_end_frame)
                    if global_start < global_end:  
                        clip_scenes.append({ 
                            "scene_id": scene.get("shot_id", len(clip_scenes) + 1), 
                            "start_frame": global_start, 
                            "end_frame": global_end 
                        })
                
                if not clip_scenes:
                    clip_scenes = [{ "scene_id": 1, "start_frame": clip_start_frame, "end_frame": clip_end_frame }]
                    
                clips_info.append({ 
                    "id": clip_id, 
                    "start_frame": clip_start_frame, 
                    "end_frame": clip_end_frame, 
                    "start_time": clip["start"], 
                    "end_time": clip["end"], 
                    "scenes": clip_scenes 
                })
        else: 
            global_scenes = clip_scenes_map.get("__global__", [])
            fallback_scenes = [{"scene_id": i + 1, "start_frame": s["start_frame"], "end_frame": s["end_frame"]} for i, s in enumerate(global_scenes)] if global_scenes else []
            clips_info = [{ 
                "id": "full_video", 
                "start_frame": 0, 
                "end_frame": total_frames, 
                "start_time": 0.0, 
                "end_time": total_frames / fps, 
                "scenes": fallback_scenes 
            }]
            
        # ==========================================
        # 1. CHẠY FOCUS ANALYZER (CHỈ PHÂN TÍCH)
        # ==========================================
        print("  [⚙️ INFO] Đang chạy Focus Analyzer (AI Analysis)...")
        clips_focus = analyzer.run_streaming(video_path, total_frames, clips_info) 
        
        video_result = {"id": video_id, "fps": fps, "width": width, "height": height, "clips": []}

        # ✅ XUẤT JSON THEO TỪNG CLIP NGAY SAU KHI XONG
        print(f"\n  [📄 Export JSON per Clip]")
        for clip_info in clips_info:
            clip_id = clip_info["id"]
            focus = clips_focus.get(clip_id, [])
            
            print(f"    → Clip {clip_id}: {len(focus)} scenes")
            
            # ✅ XUẤT JSON CHO TỪNG CLIP
            export_clip_json( video_id=video_id, clip_info=clip_info, focus_data=focus, fps=fps, output_dir="output/scene_analysis" )
            print(f"\n  [📊 Export Clip JSON]")
            video_result["clips"].append({ "id": clip_id, "start_time": clip_info["start_time"], "end_time": clip_info["end_time"], "start_frame": clip_info["start_frame"], "end_frame": clip_info["end_frame"], "focus": focus })
        # ==========================================
        # 2. EXPORT SUMMARY TỔNG HỢP (CUỐI CÙNG)
        # ==========================================
        print(f"\n  [📊 Export Summary JSON]")
        video_result["orientation"] = orientation  
        summary_path = export_summary_json( video_result=video_result, output_dir="output/scene_analysis" )
        
        print(f"      ✅ Đã xuất summary: {summary_path}")
        print(f"\n  [🎉 Hoàn tất video {video_id}]")
        all_results.append(video_result)

    print(f"\n{'='*60}")
    print("--- 🏆 HOÀN TẤT TOÀN BỘ PIPELINE PHÂN TÍCH ---")
    print(f"{'='*60}")
    return all_results


def export_clip_json(video_id: str, clip_info: dict, focus_data: list, fps: float, output_dir: str):
    """Xuất JSON cho từng clip với cấu trúc đơn giản"""
    clip_id = clip_info["id"]
    
    # Tạo thư mục output
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    scenes_list = []
    
    for scene_focus in focus_data:
        scene_id = scene_focus.get("scene_id", 0)
        start_frame = scene_focus.get("start_frame", 0)
        end_frame = scene_focus.get("end_frame", 0)
        scene_class = scene_focus.get("scene_class", "Unknown")
        
        # Tính thời gian
        start_time_sec = int(start_frame / fps) if fps > 0 else 0
        end_time_sec = int(end_frame / fps) if fps > 0 else 0
        
        # Format end_time thành string (timecode)
        end_time_str = f"{end_time_sec // 60:02d}:{end_time_sec % 60:02d}"
        
        scene_obj = { "shot_id": scene_id, "clip_id": clip_id, "start_frame": start_frame, "end_frame": end_frame, "start_time": start_time_sec, "end_time": end_time_str, "scene_class": scene_class }
        scenes_list.append(scene_obj)
    
    # Xuất file JSON cho clip này
    clip_filename = f"{video_id}_{clip_id}.json"
    clip_path = out_dir / clip_filename
    
    with open(clip_path, "w", encoding="utf-8") as f:
        json.dump(scenes_list, f, ensure_ascii=False, indent=2)
    
    print(f"      ✅ Đã xuất: {clip_filename} ({len(scenes_list)} scenes)")


def export_summary_json(video_result: dict, output_dir: str) -> str:
    """Xuất file summary tổng hợp cho toàn bộ video"""
    video_id = video_result["id"]
    orientation = video_result.get("orientation", "unknown")
    fps = video_result.get("fps", 30)
    
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    all_scenes = []
    scene_class_counter = {}
    
    for clip in video_result.get("clips", []):
        clip_id = clip["id"]
        
        for scene_focus in clip.get("focus", []):
            scene_id = scene_focus.get("scene_id", 0)
            start_frame = scene_focus.get("start_frame", 0)
            end_frame = scene_focus.get("end_frame", 0)
            scene_class = scene_focus.get("scene_class", "Unknown")
            
            start_time_sec = int(start_frame / fps) if fps > 0 else 0
            end_time_sec = int(end_frame / fps) if fps > 0 else 0
            end_time_str = f"{end_time_sec // 60:02d}:{end_time_sec % 60:02d}"
            
            scene_obj = {
                "shot_id": scene_id,
                "clip_id": clip_id,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "start_time": start_time_sec,
                "end_time": end_time_str,
                "scene_class": scene_class
            }
            
            all_scenes.append(scene_obj)
            scene_class_counter[scene_class] = scene_class_counter.get(scene_class, 0) + 1
    
    summary = {
        "video_id": video_id,
        "orientation": orientation,
        "fps": fps,
        "resolution": {
            "width": video_result.get("width"),
            "height": video_result.get("height")
        },
        "total_scenes": len(all_scenes),
        "total_clips": len(video_result.get("clips", [])),
        "scene_classes_distribution": scene_class_counter,
        "scenes": all_scenes
    }
    
    summary_filename = f"{video_id}_summary.json"
    summary_path = out_dir / summary_filename
    
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    return str(summary_path)