import json
from pathlib import Path
import cv2
from .focus_analyzer import FocusAnalyzer
from .shot_planner import ShotPlanner 
from .video_exporter import VideoExporter

def run_person_pipeline(json_file: str, orientation: str, clips_only: bool = False, export_video: bool = True, export_preview: bool = True, export_cropped: bool = True):
    mode_str = "CÓ clips" if clips_only else "KHÔNG CÓ clips"
    print(f"--- Pipeline: {orientation} | Mode: {mode_str} ---")

    # === 1. ĐỌC MAIN JSON (Chứa videos, clips và scenes lồng bên trong) ===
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

        # === 2. CHUẨN BỊ CLIPS INFO (ĐỌC TRỰC TIẾP KEY "scenes" TỪ JSON) ===
        clips_info = []
        if has_clips:
            for clip in video_config["clips"]: clips_info.append({ "id": clip["id"], "start_frame": int(clip["start"] * fps), "end_frame": int(clip["end"] * fps), "start_time": clip["start"], "end_time": clip["end"], "scenes": clip.get("scenes", []) })
        else: 
            clips_info = [{
                "id": "full_video", "start_frame": 0, "end_frame": total_frames, "start_time": 0.0, "end_time": total_frames / fps, "scenes": [] }]
            
        # Chạy Focus Analyzer
        print("  [INFO] Đang chạy Focus Analyzer...")
        clips_focus = analyzer.run_streaming(video_path, fps, total_frames, clips_info, sample_frames_per_scene=25)
        
        video_result = {"id": video_id, "fps": fps, "width": width, "height": height, "clips": []}

        # Khởi tạo Planner 1 lần duy nhất cho video này (tối ưu hiệu năng)
        planner = ShotPlanner(frame_width=width, frame_height=height, min_shot_duration=15, enable_visualization=True)

        for clip_info in clips_info:
            clip_id = clip_info["id"]
            focus = clips_focus.get(clip_id, [])
            clip_start_frame = clip_info["start_frame"]
            clip_end_frame = clip_info["end_frame"]

            print(f"\n  [Clip: {clip_id}] | Frames: {clip_start_frame} -> {clip_end_frame} | Focus: {len(focus)}")

            # === 3. LOGIC XỬ LÝ SCENES TỪ KEY "scenes" ===
            clip_scenes = []
            raw_scenes = clip_info.get("scenes", [])
            
            if raw_scenes:
                for shot in raw_scenes:
                    s_start = shot["start_frame"]
                    s_end = shot["end_frame"]

                    # Bỏ qua nếu shot nằm hoàn toàn trước clip
                    if s_end < clip_start_frame:
                        continue
                    # Dừng nếu shot nằm hoàn toàn sau clip (do shots đã được sắp xếp tăng dần)
                    if s_start > clip_end_frame:
                        break

                    # Lấy phần giao nhau (Intersection) để đảm bảo không bị lệch frame
                    intersect_start = max(s_start, clip_start_frame)
                    intersect_end = min(s_end, clip_end_frame)

                    clip_scenes.append({ "scene_id": shot.get("shot_id", len(clip_scenes)), "start_frame": intersect_start, "end_frame": intersect_end })
                print(f"    -> Đọc thành công {len(clip_scenes)} scenes từ key 'scenes' trong JSON.")
            
            # Fallback: Nếu không có scene data
            if not clip_scenes:
                clip_scenes = [{ "scene_id": 0, "start_frame": clip_start_frame, "end_frame": clip_end_frame }]
                print("    -> Fallback: Không có data scenes, dùng 1 scene mặc định cho toàn bộ clip.")

            # Gọi hàm crop dựa trên scenes đã lọc
            timeline = apply_scene_consistent_crop(focus, planner, clip_scenes)
            print(f"    -> Đã lập kế hoạch crop cho {len(timeline)} frames theo {len(clip_scenes)} scenes.")

            # Lưu kết quả của clip vào video_result
            video_result["clips"].append({ 
                "id": clip_id, 
                "start_time": clip_info["start_time"], 
                "end_time": clip_info["end_time"], 
                "start_frame": clip_start_frame, 
                "end_frame": clip_end_frame, 
                "focus": focus, 
                "timeline": timeline 
            })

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
    
    # focus_data bây giờ là danh sách các scene_summary
    for scene_summary in focus_data:
        scene_id = scene_summary.get("scene_id", 0)
        start_frame = scene_summary.get("start_frame", 0)
        end_frame = scene_summary.get("end_frame", 0)
        
        # Lấy kết quả phân tích từ frame đại diện
        rep_focus = scene_summary.get("representative_focus", {})
        scene_class = scene_summary.get("scene_class", "Unknown")
        
        if not rep_focus:
            continue
            
        # Lập kế hoạch crop dựa trên frame đại diện này
        crop_region = planner.plan_crop(rep_focus)
        
        # Gán vùng crop cố định này cho TOÀN BỘ khoảng frame của scene
        # (Chúng ta không cần loop từng frame nữa, chỉ cần lưu range để VideoExporter dùng)
        result_timeline.append({
            "start_frame": start_frame,
            "end_frame": end_frame,
            "scene_id": scene_id,
            "scene_class": scene_class,
            "crop": { "x1": crop_region.x1, "y1": crop_region.y1, "x2": crop_region.x2, "y2": crop_region.y2 },
            "strategy": crop_region.strategy, 
            "confidence": crop_region.confidence, 
            "focus_case": rep_focus.get("case", "unknown")
        })
            
    result_timeline.sort(key=lambda x: x["start_frame"])
    return result_timeline