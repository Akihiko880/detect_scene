# module/extraction_n_tracking.py
import json
from pathlib import Path
import cv2
from .focus_analyzer import FocusAnalyzer
from .shot_planner import ShotPlanner
from .video_exporter import VideoExporter

def run_person_pipeline(json_file: str, orientation: str, clips_only: bool = False, export_video: bool = True, export_preview: bool = True, export_cropped: bool = True):
    mode_str = "CÓ clips" if clips_only else "KHÔNG CÓ clips"
    print(f"--- Pipeline: {orientation} | Mode: {mode_str} ---")

    with open(json_file, "r", encoding="utf-8") as f:
        config = json.load(f)

    analyzer = FocusAnalyzer()
    exporter = VideoExporter(output_dir="output", target_aspect=9/16, crop_smooth_alpha=0.3)
    all_results = []

    for video_config in config["videos"]:
        if video_config["orientation"] != orientation:
            continue
            
        has_clips = "clips" in video_config and len(video_config["clips"]) > 0
        if clips_only != has_clips:
            print(f"  [SKIP] {video_config['id']} (has_clips={has_clips}, mode={mode_str})")
            continue

        video_id = video_config["id"]
        video_path = Path("data") / orientation / f"{video_id}.mp4"

        if not video_path.exists():
            print(f"  [WARNING] Video không tồn tại: {video_path}")
            continue

        # Đọc metadata video
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        print(f"\n[Processing Video ID: {video_id}]")
        print(f"  Resolution: {width}x{height} | {fps:.2f} FPS | {total_frames} frames")

        # ✅ 1. LOAD FILE JSON SCENE ĐÃ TẠO TỪ run_scene_detect
        scene_json_path = Path("data") / "scene_clips" / orientation / video_id / f"{video_id}_summary.json"
        scene_data = {}
        if scene_json_path.exists():
            with open(scene_json_path, "r", encoding="utf-8") as f:
                scene_data = json.load(f)
            print(f"  [OK] Đã load scene data từ: {scene_json_path.name}")
        else:
            print("  [WARNING] Không tìm thấy scene JSON. Sẽ fallback về crop toàn bộ clip.")

        # Chuẩn bị clips info
        clips_info = []
        if has_clips:
            clips_info.extend({ "id": clip["id"], "start_frame": int(clip["start"] * fps), "end_frame": int(clip["end"] * fps), "start_time": clip["start"], "end_time": clip["end"], } for clip in video_config["clips"])
        else: clips_info = [{"id": "full_video", "start_frame": 0, "end_frame": total_frames, "start_time": 0.0, "end_time": total_frames / fps}]
            
        print(f"  Số clips cần xử lý: {len(clips_info)}")

        # Chạy Focus Analyzer
        print("Before analyzer")
        clips_focus = analyzer.run_streaming(video_path, fps, total_frames, clips_info)
        print("After analyzer")
        video_result = {"id": video_id, "fps": fps, "width": width, "height": height, "clips": []}

        for clip_info in clips_info:
            clip_id = clip_info["id"]
            focus = clips_focus.get(clip_id, [])

            print(f"\n  [Clip: {clip_id}] | Frames có focus: {len(focus)}")

            # ✅ 2. LẤY DANH SÁCH SCENE BOUNDARIES CHO CLIP NÀY
            clip_scene_data = next((c for c in scene_data.get("clips", []) if c["id"] == clip_id), None)
            
            if clip_scene_data and "scene" in clip_scene_data and len(clip_scene_data["scene"]) > 0:
                scene_boundaries = clip_scene_data["scene"]
                print(f"    -> Phát hiện {len(scene_boundaries)} scenes trong clip này.")
            else:
                # Fallback: Nếu không có scene data, coi toàn bộ clip là 1 scene duy nhất
                scene_boundaries = [{
                    "scene_id": 0, 
                    "start_frame": clip_info["start_frame"], 
                    "end_frame": clip_info["end_frame"]
                }]
                print("    -> Không có scene data, dùng mặc định 1 scene cho toàn bộ clip.")

            # ✅ 3. ÁP DỤNG LOGIC "1 SCENE = 1 GÓC CROP"
            planner = ShotPlanner(
                frame_width=width, 
                frame_height=height, 
                min_shot_duration=15, 
                # dual_threshold=0.85, 
                # small_bbox_threshold=0.20, 
                enable_visualization=True
            )
            
            # Thay vì gọi planner.run(focus), ta gọi hàm mới đã viết ở trên
            timeline = apply_scene_consistent_crop(focus, planner, scene_boundaries)
            print(f"    -> Đã lập kế hoạch cho {len(timeline)} frames (gói trong {len(scene_boundaries)} scenes).")

            video_result["clips"].append({ "id": clip_id, "start_time": clip_info["start_time"], "end_time": clip_info["end_time"], "start_frame": clip_info["start_frame"], "end_frame": clip_info["end_frame"], "focus": focus, "timeline": timeline })

        if export_video:
            print(f"\n  [Export Video]")
            export_result = exporter.export(
                video_path=video_path, video_id=video_id, orientation=orientation, fps=fps,
                clips_info=clips_info, clips_focus=clips_focus, planner=planner,
                export_preview=export_preview, export_cropped=export_cropped
            )
            video_result["export"] = export_result

        print(f"\n  ✓ Hoàn tất video {video_id}")
        all_results.append(video_result)

    print("\n--- Hoàn tất pipeline ---")
    return all_results

def apply_scene_consistent_crop(focus_data: list, planner, scene_boundaries: list) -> list:
    result_timeline = []
    
    for scene in scene_boundaries:
        scene_id = scene.get("scene_id", 0)
        start_frame = scene.get("start_frame", 0)
        end_frame = scene.get("end_frame", 0)
        
        scene_frames = [f for f in focus_data if start_frame <= f.get("frame", 0) <= end_frame]
        if not scene_frames:
            continue
            
        mid_idx = len(scene_frames) // 2
        representative_frame = scene_frames[mid_idx]
        
        # ✅ DEBUG: Xem frame đại diện đang có case gì
        print(f"  [DEBUG Pipeline] Scene {scene_id}: Chọn frame {representative_frame.get('frame')} làm đại diện. Case: {representative_frame.get('case')}")
        
        crop_region = planner.plan_crop(representative_frame)
        
        # 4. Gán vùng crop cố định này cho TẤT CẢ frame trong scene
        for f_data in scene_frames:
            result_timeline.append({ "frame": f_data.get("frame"), "scene_id": scene_id,
                "crop": { "x1": crop_region.x1, "y1": crop_region.y1, "x2": crop_region.x2, "y2": crop_region.y2 },
                "strategy": crop_region.strategy, "confidence": crop_region.confidence, "focus_case": f_data.get("case", "unknown") })
            
    result_timeline.sort(key=lambda x: x["frame"])
    return result_timeline