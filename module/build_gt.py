import os
import cv2
import json
from scenedetect import open_video, SceneManager
from scenedetect.detectors import AdaptiveDetector

def advanced_shot_detection(video_path):
    """
    Quét video bằng THUẦN AdaptiveDetector, bỏ qua bộ lọc tương đồng màu sắc.
    Trả về danh sách dạng LIST chứa DICT (Sẵn sàng để chuyển sang JSON)
    """
    if not os.path.exists(video_path):
        print(f"[ERROR] File không tồn tại: {video_path}")
        return []

    # 1. Khởi tạo video và Scene Manager
    video = open_video(video_path)
    scene_manager = SceneManager()

    # 2. Sử dụng cấu hình AdaptiveDetector thuần túy của bạn
    scene_manager.add_detector(AdaptiveDetector(
        adaptive_threshold=3.0, 
        min_scene_len="0.8s", 
        window_width=15
    ))

    # 3. Tiến hành phân tích video
    print(f"[INFO] Đang quét video bằng AdaptiveDetector...")
    scene_manager.detect_scenes(video)

    # 4. Lấy trực tiếp kết quả gốc từ thuật toán (Không qua hậu xử lý)
    raw_scenes = scene_manager.get_scene_list()

    if not raw_scenes:
        print(f"[WARNING] Không tìm thấy shot nào trong video: {video_path}")
        return []

    # 5. CHUẨN HÓA CẤU TRÚC ĐỂ LƯU ĐƯỢC VÀO JSON TRỰC TIẾP
    json_ready_shots = []
    json_ready_shots.extend( { "shot_id": i + 1, "start_frame": scene[0].frame_num, "frame": scene[1].frame_num, "start_time": scene[0].get_timecode(), "end_time": scene[1].get_timecode(), } for i, scene in enumerate(raw_scenes) )
    print(f"[SUCCESS] {video_path}: Đã bóc tách thành công {len(json_ready_shots)} shot sạch (Thuần Adaptive)!")
    return json_ready_shots
if __name__ == "__main__":
    video_path = "data/horizontal/video_012.mp4"
    shot_cuts = advanced_shot_detection( video_path=video_path, )
    
    result = {
        "video_id": os.path.splitext(os.path.basename(video_path))[0],
        "video_path": video_path,
        "shot_count": len(shot_cuts),
        "shot_cuts": shot_cuts,
    }
    output_json_path = "video_012_gt_shots.json"

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)

    print("=" * 60)
    print(f"Saved -> {output_json_path}")
