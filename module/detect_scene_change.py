import json
import subprocess
from pathlib import Path
from tqdm import tqdm

from module.load_data import load_videos, load_video_segments
from module.feature_detection import detect_scene_segment
from module.extract_features import video_information, feature_extraction
from module.shot_detection_2 import advanced_shot_detection

DATA_DIR = Path("data")

def run_scene_detect(json_file: str, orientation: str, threshold: float = 27.0):
    videos = load_videos(json_file)
    videos = [v for v in videos if v["orientation"] == orientation]
    results = []

    # 1. Thư mục chứa JSON tổng hợp
    scene_dir = DATA_DIR / "scene"
    scene_dir.mkdir(parents=True, exist_ok=True)
    output_file = scene_dir / f"{orientation}_scene_detect.json"

    # 2. Thư mục gốc chứa Video Clips
    base_video_dir = DATA_DIR / "scene_clips" / orientation
    base_video_dir.mkdir(parents=True, exist_ok=True)

    for video in tqdm(videos, desc="Scene Detection", unit="video"):
        video_id = video['id']
        video_path = DATA_DIR / orientation / f"{video_id}.mp4"
        info = video_information(str(video_path))

        print("\n" + "=" * 70)
        print(f"Video : {video_id}")
        print(f"FPS   : {info['fps']:.2f}")
        print(f"Size  : {info['width']} x {info['height']}")
        print("=" * 70)

        # ✅ Tạo thư mục riêng cho video này
        video_dir = base_video_dir / video_id
        video_dir.mkdir(parents=True, exist_ok=True)

        # Gọi 1 lần cho toàn video để lấy danh sách shots (phục vụ tính năng khác nếu cần)
        shots = advanced_shot_detection(str(video_path))

        segments = load_video_segments(video, info["fps"], info["num_frames"])
        video_result = { "id": video_id, "orientation": orientation, "clips": [] }
        for segment in segments:
            clip_id = segment['id']
            print(f"\nProcessing {clip_id} ({segment['start']:.2f}s -> {segment['end']:.2f}s)")

            # ✅ Tạo thư mục riêng cho clip này
            clip_dir = video_dir / clip_id
            clip_dir.mkdir(parents=True, exist_ok=True)

            start_frame = int(segment["start"] * info["fps"])
            end_frame = int(segment["end"] * info["fps"])

            scene_list = detect_scene_segment( video_path=str(video_path), fps=info["fps"], start_frame=start_frame, end_frame=end_frame, threshold=threshold )
            scenes = []
            for scene_id, (start_tc, end_tc) in enumerate(scene_list):
                start_sec = start_tc.get_seconds()
                end_sec = end_tc.get_seconds()
                
                scene = { "scene_id": scene_id, "start_frame": start_tc.get_frames(), "end_frame": end_tc.get_frames(), "start_time": round(start_sec, 3), "end_time": round(end_sec, 3), }
                # ✅ Tên file video đầu ra
                video_filename = f"scene_{scene_id:03d}.mp4"
                save_path = clip_dir / video_filename
                extract_scene_video(str(video_path), start_sec, end_sec, str(save_path))
                # scene["video_path"] = f"{video_id}/{clip_id}/{video_filename}"
                scenes.append(scene)

            print(f"✅ Exported {len(scenes)} video scenes in {clip_id}")

            video_result["clips"].append({ "id": clip_id, "scene": scenes })
        results.append(video_result)

        video_json_path = video_dir / f"{video_id}_summary.json"
        with open(video_json_path, "w", encoding="utf-8") as f:
            json.dump(video_result, f, indent=4, ensure_ascii=False)

    print(f"✅ Saved Video Clips -> {base_video_dir}")

    return results

def extract_scene_video(input_path: str, start_sec: float, end_sec: float, output_path: str):
    """
    Cắt đoạn video có âm thanh sử dụng FFmpeg.
    -ss: thời điểm bắt đầu (sau -i để cắt chính xác từng frame, dù chậm hơn chút nhưng đảm bảo đúng cảnh)
    -t: độ dài đoạn cắt
    -c:v libx264 -c:a aac: mã hóa lại video và audio để đảm bảo file nhẹ và tương thích cao
    """
    duration = end_sec - start_sec
    cmd = [
        "ffmpeg", "-y",                  # -y: ghi đè nếu file đã tồn tại
        "-i", input_path,                 # File đầu vào
        "-ss", str(start_sec),            # Thời điểm bắt đầu
        "-t", str(duration),              # Thời lượng
        "-c:v", "libx264",                # Codec video
        "-c:a", "aac",                    # Codec audio (giữ âm thanh)
        "-loglevel", "error",             # Chỉ hiện lỗi, ẩn log rườm rà
        output_path                       # File đầu ra
    ]
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] FFmpeg failed for {input_path}: {e}")
    except FileNotFoundError:
        print("[ERROR] Không tìm thấy FFmpeg. Vui lòng cài đặt FFmpeg vào hệ thống.")