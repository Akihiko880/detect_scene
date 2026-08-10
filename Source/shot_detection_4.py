import os
import cv2
import json
import numpy as np
import mediapipe as mp

# Khởi tạo MediaPipe Face Detection toàn cục
mp_face_detection = mp.solutions.face_detection

def create_face_detector():
    return mp_face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=0.35
    )
    
def classify_shot_content(video_path, start_frame, end_frame, detector):
    """
    Trích xuất keyframes (25%, 50%, 75%) và phân loại shot dựa trên số mặt phát hiện được.
    """
    duration = end_frame - start_frame
    if duration <= 0:
        return "others", "blurred_padding"

    # Lấy mẫu 3 frame tiêu biểu
    sample_indices = [
        start_frame + int(duration * 0.25),
        start_frame + int(duration * 0.50),
        start_frame + int(duration * 0.75)
    ]

    cap = cv2.VideoCapture(video_path)
    face_counts = []

    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = detector.process(rgb_frame)
        face_counts.append(len(results.detections) if results.detections else 0)

    cap.release()

    if not face_counts:
        avg_faces = 0
    else:
        avg_faces = int(round(np.mean(face_counts)))

    # Logic gán tag phân loại
    if avg_faces == 0:
        return "others", "blurred_padding"
    elif avg_faces == 1:
        return "studio_1_person", "hard_cut_face_tracking"
    elif avg_faces == 2:
        return "studio_2_persons", "group_crop"
    else:
        return "group_people", "group_crop"

def classify_existing_scenes(video_path, input_dir="scene_detect", output_dir="scene_classifier_mp"):
    """
    Đọc JSON đã detect sẵn từ `input_dir`, tiến hành phân loại và lưu JSON mới vào `output_dir`.
    """
    video_path = video_path.strip('"\'')
    if not os.path.exists(video_path):
        print(f"[ERROR] Video không tồn tại: {video_path}")
        return

    # Tách thông tin file
    video_name = os.path.basename(video_path)
    base_name = os.path.splitext(video_name)[0]
    
    # Đường dẫn file JSON đầu vào (từ bước Scene Detect)
    input_json_path = os.path.join(input_dir, f"{base_name}_sd.json")
    
    if not os.path.exists(input_json_path):
        print(f"[ERROR] Không tìm thấy file JSON scene detect tại: {input_json_path}")
        print("Hãy đảm bảo bạn đã chạy phase scene detect cho video này trước!")
        return

    # 1. Đọc dữ liệu JSON cũ
    with open(input_json_path, "r", encoding="utf-8") as f:
        sd_data = json.load(f)

    scenes = sd_data.get("scene", [])
    if not scenes:
        print(f"[WARN] File JSON {input_json_path} không có shot nào để phân loại.")
        return

    print(f"[START] Đang phân loại {len(scenes)} shots cho video: {video_name}")

    # 2. Tiến hành phân loại
    detector = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.35)
    classified_scenes = []

    for item in scenes:
        s_frame = item["start_frame"]
        e_frame = item["end_frame"]
        
        shot_class, crop_method = classify_shot_content(video_path, s_frame, e_frame, detector)

        # Clone dict cũ và gán thêm trường dữ liệu phân loại
        updated_item = item.copy()
        updated_item["shot_class"] = shot_class
        updated_item["recommended_crop"] = crop_method
        classified_scenes.append(updated_item)

    detector.close()

    # 3. Xuất kết quả ra file JSON mới
    output_data = {
        "video_name": video_name,
        "scene": classified_scenes
    }

    os.makedirs(output_dir, exist_ok=True)
    output_json_path = os.path.join(output_dir, f"{base_name}_sd.json")

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=4)

    print(f"[SUCCESS] Hoàn tất phân loại! Kết quả đã lưu tại: {output_json_path}")

if __name__ == "__main__":
    user_video_path = input("Mời nhập đường dẫn file video: ")
    classify_existing_scenes(user_video_path)