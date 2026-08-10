import os
import json
import numpy as np
from pathlib import Path
from collections import Counter

# Tự động xác định thư mục gốc dự án (D:\) từ file nằm trong Source/
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "source" else SCRIPT_DIR

# --- CẤU HÌNH NGƯỠNG (THRESHOLDS) ---
MIN_BBOX_AREA = 3000          # Diện tích pixel tối thiểu (loại BBox nhỏ/xa/nhiễu)
MIN_BBOX_HEIGHT = 40          # Chiều cao tối thiểu của BBox người
MAX_VERTICAL_CROP_WIDTH = 650 # Chiều rộng tối đa cho Group Crop (Khung 9:16)


def is_valid_person(person):
    """Kiểm tra BBox có đủ kích thước hợp lệ không."""
    bbox = person.get("bbox", [])
    if len(bbox) < 4:
        return False
    
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    area = width * height

    return area >= MIN_BBOX_AREA and height >= MIN_BBOX_HEIGHT and width >= 20


def filter_valid_persons(persons):
    """Lọc danh sách người chỉ giữ lại các BBox hợp lệ."""
    if not persons:
        return []
    return [p for p in persons if is_valid_person(p)]


def calculate_bbox_union_and_areas(persons):
    """Tính Union BBox và diện tích các chủ thể trong frame."""
    if not persons:
        return None, 0, []

    x1_min = min(p["bbox"][0] for p in persons)
    y1_min = min(p["bbox"][1] for p in persons)
    x2_max = max(p["bbox"][2] for p in persons)
    y2_max = max(p["bbox"][3] for p in persons)

    union_width = x2_max - x1_min
    areas = [(p["bbox"][2] - p["bbox"][0]) * (p["bbox"][3] - p["bbox"][1]) for p in persons]
    union_bbox = [int(x1_min), int(y1_min), int(x2_max), int(y2_max)]
    
    return union_bbox, union_width, areas


def decide_crop_method_for_shot(shot_frames, scene_class_hint=""):
    """
    Quyết định chiến lược crop dựa trên Majority Voting (Thống kê số đông)
    từ dữ liệu YOLO/CLIP của từng frame.
    """
    if not shot_frames:
        if "Class 4" in scene_class_hint or "others" in scene_class_hint:
            return "blurred_padding", None
        return "hard_cut_face_tracking", None

    frame_stats = []
    for frame in shot_frames:
        raw_persons = frame.get("all_persons", frame.get("person", []))
        valid_persons = filter_valid_persons(raw_persons)
        count = len(valid_persons)
        frame_stats.append((count, valid_persons, frame))

    counts = [item[0] for item in frame_stats]
    if not counts:
        return "blurred_padding", None

    count_counts = Counter(counts)
    dominant_count, _ = count_counts.most_common(1)[0]

    if dominant_count == 0:
        return "blurred_padding", None

    candidate_frames = [item for item in frame_stats if item[0] == dominant_count]
    rep_persons = candidate_frames[len(candidate_frames) // 2][1]

    if dominant_count == 1:
        target_bbox = [int(v) for v in rep_persons[0]["bbox"]]
        return "hard_cut_face_tracking", target_bbox

    else:  # dominant_count >= 2 người
        union_bbox, union_width, areas = calculate_bbox_union_and_areas(rep_persons)
        total_area = sum(areas)

        if union_width <= MAX_VERTICAL_CROP_WIDTH:
            return "group_crop", union_bbox

        max_idx = int(np.argmax(areas))
        if total_area > 0 and (areas[max_idx] / total_area) >= 0.50:
            target_bbox = [int(v) for v in rep_persons[max_idx]["bbox"]]
            return "hard_cut_face_tracking", target_bbox

        else:
            return "blurred_padding", None


def find_frame_detail_file(frame_dir: Path, shot_id):
    """Tìm file JSON frame detail linh hoạt trong thư mục tương ứng."""
    if not frame_dir.exists():
        return None

    str_id = str(shot_id)
    patterns = [
        f"scene_{str_id}_frames.json",
        f"scene_{int(str_id):02d}_frames.json" if str_id.isdigit() else "",
        f"scene_{int(str_id):03d}_frames.json" if str_id.isdigit() else "",
        f"*{str_id}_frames.json"
    ]
    
    for pat in patterns:
        if not pat: 
            continue
        matches = list(frame_dir.glob(pat))
        if matches:
            return matches[0]
            
    return None


def extract_scenes_from_summary(summary_data):
    """Bóc tách danh sách các shot/scene từ JSON đầu vào."""
    if isinstance(summary_data, list):
        return summary_data, "list"
    
    if isinstance(summary_data, dict):
        if "scenes" in summary_data:
            return summary_data["scenes"], "dict_scenes"
        elif "shots" in summary_data:
            return summary_data["shots"], "dict_shots"
        else:
            for key, val in summary_data.items():
                if isinstance(val, list):
                    return val, key
                    
    return [], None


def resolve_file_paths(video_input_path: str):
    """
    Tự động suy ra đường dẫn theo đúng cây thư mục project:
    - Input: D:\...\Sample\7_origin_clip_003_cut.mp4
    - Summary: D:\scene_classifier_mp\7_origin_clip_003_cut_sd.json
    - Details: D:\frame_details\7_origin_clip_003_cut\
    """
    video_path = Path(video_input_path.strip('"').strip("'"))
    video_stem = video_path.stem  # Ví dụ: "7_origin_clip_003_cut"

    # 1. Tìm trong scene_classifier_mp/
    mp_dir = BASE_DIR / "scene_classifier_mp"
    summary_json_path = mp_dir / f"{video_stem}_sd.json"
    
    if not summary_json_path.exists():
        # Fallback thử tên không có đuôi _sd hoặc tìm gần đúng
        alt_summary = mp_dir / f"{video_stem}.json"
        if alt_summary.exists():
            summary_json_path = alt_summary
        else:
            matches = list(mp_dir.glob(f"*{video_stem}*.json"))
            if matches:
                summary_json_path = matches[0]

    # 2. Tìm trong frame_details/
    frame_details_dir = BASE_DIR / "frame_details" / video_stem
    if not frame_details_dir.exists():
        # Fallback thử bỏ bớt đuôi nếu thư mục đặt tên khác
        alt_stem = video_stem.replace("_cut", "").replace("_sd", "")
        alt_dir = BASE_DIR / "frame_details" / alt_stem
        if alt_dir.exists():
            frame_details_dir = alt_dir

    return video_stem, summary_json_path, frame_details_dir


def process_video_pipeline_from_video(video_input_path: str):
    video_stem, summary_json_path, frame_details_dir = resolve_file_paths(video_input_path)

    if not summary_json_path or not summary_json_path.exists():
        print(f"❌ Không tìm thấy file JSON Summary tương ứng tại: {summary_json_path}")
        return

    print(f"🎬 Video Input: {video_input_path}")
    print(f"📂 File Summary phát hiện: {summary_json_path}")
    print(f"📁 Folder Frame Details: {frame_details_dir}")

    with open(summary_json_path, 'r', encoding='utf-8') as f:
        summary_data = json.load(f)

    scenes, data_structure_type = extract_scenes_from_summary(summary_data)
    
    if not scenes:
        print("❌ Không tìm thấy danh sách scenes/shots trong file JSON!")
        return

    print(f"📌 Đã tìm thấy {len(scenes)} shots. Đang phân loại crop...")

    for idx, scene in enumerate(scenes):
        shot_id = scene.get("shot_id", idx + 1)
        scene_class_hint = scene.get("scene_class", scene.get("shot_class", ""))

        frame_detail_file = find_frame_detail_file(frame_details_dir, shot_id)
        
        shot_frames = []
        if frame_detail_file and frame_detail_file.exists():
            with open(frame_detail_file, 'r', encoding='utf-8') as ff:
                shot_frames = json.load(ff)

        crop_method, target_bbox = decide_crop_method_for_shot(shot_frames, scene_class_hint)

        scene["recommended_crop"] = crop_method
        scene["target_bbox"] = target_bbox

    # Lưu kết quả ra D:\scene_classifier_final\{video_stem}.json
    output_dir = BASE_DIR / "scene_classifier_final"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_json_path = output_dir / f"{video_stem}.json"

    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(summary_data, f, indent=4, ensure_ascii=False)
        
    print(f"✅ Đã phân loại thành công và lưu kết quả tại: {output_json_path}")


if __name__ == "__main__":
    user_video_path = input("Mời nhập đường dẫn file video gốc: ")
    process_video_pipeline_from_video(user_video_path)