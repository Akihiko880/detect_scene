import os
import cv2
import json
from scenedetect import open_video, SceneManager
from scenedetect.detectors import AdaptiveDetector

def calculate_frame_similarity(cap, frame_idx_1, frame_idx_2):
    """
    So sánh HSV Histogram giữa 2 frame sử dụng lại VideoCapture object có sẵn để tối ưu tốc độ.
    """
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx_1)
    ret1, frame1 = cap.read()
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx_2)
    ret2, frame2 = cap.read()
    
    if not ret1 or not ret2 or frame1 is None or frame2 is None:
        return 0.0
        
    hsv1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2HSV)
    hsv2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2HSV)
    
    hist1 = cv2.calcHist([hsv1], [0, 1], None, [180, 256], [0, 180, 0, 256])
    hist2 = cv2.calcHist([hsv2], [0, 1], None, [180, 256], [0, 180, 0, 256])
    
    cv2.normalize(hist1, hist1, 0, 1, cv2.NORM_MINMAX)
    cv2.normalize(hist2, hist2, 0, 1, cv2.NORM_MINMAX)
    
    similarity = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
    return similarity

def advanced_shot_detection(video_path, output_dir="scene_detect", sim_threshold=0.75):
    """
    Phát hiện scene, gộp shot nhiễu và xuất file JSON dạng <video_name>_sd.json vào thư mục scene_detect.
    """
    # Xử lý đường dẫn file
    video_path = video_path.strip('"\'') # Tách dấu ngoặc bọc nếu người dùng kéo thả file vào terminal
    if not os.path.exists(video_path):
        print(f"[ERROR] File không tồn tại: {video_path}")
        return None

    # Tách lấy tên video và tên không có đuôi mở rộng
    video_name = os.path.basename(video_path)             # VD: 7_origin_clip_002.mp4
    base_name = os.path.splitext(video_name)[0]          # VD: 7_origin_clip_002

    video = open_video(video_path)
    scene_manager = SceneManager()
    scene_manager.add_detector(AdaptiveDetector(adaptive_threshold=3.0, min_scene_len="0.8s", window_width=15))
    scene_manager.detect_scenes(video)
    raw_scenes = scene_manager.get_scene_list()

    if not raw_scenes:
        print(f"[WARN] Không tìm thấy scene nào trong {video_name}")
        final_scenes = []
    else:
        # Giữ lại 1 instance VideoCapture duy nhất cho toàn bộ quá trình gộp shot
        cap = cv2.VideoCapture(video_path)
        final_scenes = []
        current_scene = raw_scenes[0]
        
        for next_scene in raw_scenes[1:]:
            end_frame_of_current = current_scene[1].frame_num - 1
            start_frame_of_next = next_scene[0].frame_num
            
            similarity = calculate_frame_similarity(cap, end_frame_of_current, start_frame_of_next)
            
            if similarity >= sim_threshold:
                current_scene = (current_scene[0], next_scene[1])
            else:
                final_scenes.append(current_scene)
                current_scene = next_scene
                
        final_scenes.append(current_scene)
        cap.release()

    # Chuẩn hóa cấu trúc theo format JSON yêu cầu
    json_ready_shots = []
    for i, scene in enumerate(final_scenes):
        json_ready_shots.append({
            "shot_id": i + 1,
            "start_frame": scene[0].frame_num,
            "end_frame": scene[1].frame_num,
            "start_time": scene[0].get_timecode(),
            "end_time": scene[1].get_timecode()
        })
        
    output_data = {
        "video_name": video_name,
        "scene": json_ready_shots
    }

    # Tự động tạo thư mục đầu ra và xuất file JSON
    os.makedirs(output_dir, exist_ok=True)
    json_filename = f"{base_name}_sd.json"
    output_json_path = os.path.join(output_dir, json_filename)

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=4)
        
    print(f"[SUCCESS] Đã lưu kết quả tại: {output_json_path}")
    return output_data

# if __name__ == "__main__":
#     # Nhập input đường dẫn trực tiếp từ terminal
#     user_video_path = input("Mời nhập đường dẫn file video: ")
#     advanced_shot_detection(user_video_path, sim_threshold=0.85)