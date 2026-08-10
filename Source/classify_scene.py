import json
from pathlib import Path
import cv2
from detecting_human import HumanDetection
# import argparse
def seconds_to_timecode(seconds: float) -> str:
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m:02d}:{s:05.2f}"
def run_person_pipeline(video_path: str, json_file: str, output_dir: str = None):
    print("/n{'='*60}")
    print("--- Pipeline Phân tích: SINGLE VIDEO MODE ---")
    print("{'='*60}")
    if not Path(json_file).exists():
        print(f"File JSON không tồn tại: {json_file}")
        return
    with open(json_file, "r", encoding="utf-8") as f: config = json.load(f)
    video_name = config.get("video_name", Path(video_path).stem)
    scenes_from_json = config.get("scene", [])
    if not Path(video_path).exists():
        print(f"Video không tồn tại: {video_path}")
        return
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Không thể mở video: {video_path}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    print(f"/n[ Processing Video: {video_name}]")
    print(f"  Path: {video_path}")
    print(f"  Resolution: {width}x{height} | {fps:.2f} FPS | {total_frames} frames")
    print(f"  Số lượng scenes nạp từ JSON: {len(scenes_from_json)}")

    # 3. Chuẩn bị dữ liệu cho Analyzer (Coi toàn bộ video là 1 clip lớn)
    clip_scenes = []
    clip_scenes.extend(
        { "scene_id": scene.get("shot_id", i + 1), "start_frame": scene.get("start_frame", 0), "end_frame": scene.get("end_frame", total_frames), }
        for i, scene in enumerate(scenes_from_json)
    )
    # Fallback nếu JSON không có scene
    if not clip_scenes: return
    clips_info = [{ "id": video_name, "start_frame": 0, "end_frame": total_frames, "start_time": 0.0, "end_time": total_frames / fps, "scenes": clip_scenes }]
    analyzer = HumanDetection()
    clips_focus = analyzer.run_streaming( Path(video_path), total_frames, clips_info)
    video_result = { "id": video_name, "fps": fps, "width": width, "height": height, "orientation": "single_video", "clips": [] }
    # 5. Xuất JSON
    print("/n  [📄 Export JSON per Clip]")
    for clip_info in clips_info:
        clip_id = clip_info["id"]
        focus = clips_focus.get(clip_id, [])

        print(f"    → Clip {clip_id}: {len(focus)} scenes")
        video_result["clips"].append({
        "id": clip_id,
        "start_time": clip_info["start_time"],
        "end_time": clip_info["end_time"],
        "start_frame": clip_info["start_frame"],
        "end_frame": clip_info["end_frame"],
        "scenes": focus
    })

    print("/n  [Export Summary JSON]")
    summary_path = export_summary_json(video_result=video_result, output_dir=output_dir)

    print(f"      ✅ Đã xuất summary: {summary_path}")
    print(f"/n  [🎉 Hoàn tất video {video_name}]")
    print(f"/n{'='*60}")
    print("--- 🏆 HOÀN TẤT PIPELINE PHÂN TÍCH ---")
    print(f"{'='*60}")

def export_summary_json( video_result: dict, output_dir: str ) -> str:
    """Xuất toàn bộ kết quả phân tích video thành một JSON duy nhất."""

    video_id = video_result["id"]
    video_id = Path(video_id).stem
    fps = video_result.get( "fps", 30 )
    out_dir = Path(output_dir)
    out_dir.mkdir( parents=True, exist_ok=True )
    all_scenes = []
    scene_class_counter = {}

    for clip in video_result.get( "clips", [] ):
        clip_id = clip["id"]
        for scene_data in clip.get( "scenes", [] ):
            scene_summary = scene_data.get( "scene_summary", {} )
            details = scene_data.get( "details", [] )
            scene_id = scene_summary.get( "scene_id", 0 )
            start_frame = scene_summary.get( "start_frame", 0 )
            end_frame = scene_summary.get( "end_frame", 0 )
            scene_class = scene_summary.get( "scene_class", "Unknown" )
            start_time_sec = ( round(start_frame / fps, 2) if fps > 0 else 0.0 )
            end_time_sec = ( round(end_frame / fps, 2) if fps > 0 else 0.0 )
            start_time_str = seconds_to_timecode( start_time_sec )
            end_time_str = seconds_to_timecode( end_time_sec )
            scene_obj = {
                "scene_summary": {
                    "scene_id": scene_id,
                    "clip_id": clip_id,
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "start_time": start_time_str,
                    "end_time": end_time_str,
                    "scene_class": scene_class,
                    "confidence": scene_summary.get( "confidence", 0.0 ),
                    "shot_class": scene_summary.get("shot_class", "others"),
                    "recommended_crop": scene_summary.get(
                        "recommended_crop",
                        "blurred_padding"
                    ),
                    "target_bbox": scene_summary.get(
                        "target_bbox",
                        []
                    )
                    # "scene_classifier_frames": scene_summary.get( "scene_classifier_frames", [] )
                },

                "details": details
            }

            all_scenes.append( scene_obj )
            scene_class_counter[ scene_class ] = ( scene_class_counter.get( scene_class, 0 ) + 1 )
    summary = {
        "video_id": video_id,
        "fps": fps,
        "resolution": { "width": video_result.get( "width" ), "height": video_result.get( "height" ) },
        "total_scenes": len( all_scenes ),
        "total_clips": len( video_result.get( "clips", [] ) ),
        "scene_classes_distribution":
            scene_class_counter,
        "scenes": all_scenes
    }
    print(summary)
    summary_filename = ( f"{video_id}_summary.json" )
    summary_path = ( out_dir / summary_filename )
    with open( summary_path, "w", encoding="utf-8" ) as f:
        json.dump( summary, f, ensure_ascii=False, indent=2 )
    return str(summary_path)

if __name__ == "__main__":
    run_person_pipeline( video_path="C:/project/VNPT/pipeline-demo-smart-framing/trimmed0.mp4", json_file="C:/project/VNPT/pipeline-demo-smart-framing/scene_detect/trimmed0_sd.json", output_dir="output" )
    # parser = argparse.ArgumentParser(description="Pipeline phân tích single video.")
    # parser.add_argument("--video_path", type=str, required=True, help="Đường dẫn file video (VD: data/video.mp4)")
    # parser.add_argument("--json_file", type=str, required=True, help="Đường dẫn file JSON scene (VD: data/video_sd.json)")
    # parser.add_argument("--output_dir", type=str, default="output/scene_analysis", help="Thư mục xuất kết quả")
    
    # args = parser.parse_args()
    
    # run_person_pipeline( video_path=args.video_path, json_file=args.json_file, output_dir=args.output_dir )