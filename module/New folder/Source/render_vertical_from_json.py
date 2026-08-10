import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
import json
import subprocess

# --- IMPORT CÁC MODULE CẮT DỌC ---
from smart_vertical_crop_3 import smart_vertical_crop_split_screen_v2
from smart_vertical_crop_4 import smart_vertical_crop_hard_cut_v2
from smart_vertical_crop_5 import convert_horizontal_to_blurred_padded_vertical
from smart_vertical_crop_group import smart_vertical_crop_group

# BẢNG MÁP METHOD JSON -> HÀM CẮT TƯƠNG ỨNG
CROP_DISPATCHER = {
    "hard_cut_face_tracking": smart_vertical_crop_hard_cut_v2,
    "split_screen": smart_vertical_crop_split_screen_v2,
    "blurred_padding": convert_horizontal_to_blurred_padded_vertical,
    "group_crop": smart_vertical_crop_group,
}

def run_ffmpeg_command(cmd):
    """Hàm hỗ trợ thực thi lệnh FFmpeg"""
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        print(f"[FFmpeg ERROR] {result.stderr}")
        return False
    return True

def trim_raw_shot_ffmpeg(input_video, start_time, end_time, output_shot_path):
    """Cắt nhanh 1 đoạn shot từ video gốc bằng FFmpeg"""
    cmd = [
        "ffmpeg", "-y",
        "-ss", start_time,
        "-to", end_time,
        "-i", input_video,
        "-c:v", "libx264", "-an",
        output_shot_path
    ]
    return run_ffmpeg_command(cmd)

def concat_shots_and_merge_master_audio(shot_files_list, raw_master_video, output_final_video):
    """Nối trực tiếp danh sách shot và ghép nguyên bản Audio từ video gốc"""
    cmd = ["ffmpeg", "-y"]
    
    for f in shot_files_list:
        cmd.extend(["-i", f])
        
    master_idx = len(shot_files_list)
    cmd.extend(["-i", raw_master_video])
    
    filter_v = "".join([f"[{i}:v]" for i in range(len(shot_files_list))])
    filter_v += f"concat=n={len(shot_files_list)}:v=1:a=0[v]"
    
    cmd.extend([
        "-filter_complex", filter_v,
        "-map", "[v]",
        "-map", f"{master_idx}:a:0?",
        "-c:v", "libx264",
        "-c:a", "aac",
        "-shortest",
        output_final_video
    ])
    
    return run_ffmpeg_command(cmd)

def process_pipeline(video_path, json_path=None, output_dir="output_videos"):
    """
    Đọc video gốc và file JSON phân loại tương ứng, thực hiện cắt từng shot và ghép thành video dọc hoàn chỉnh.
    """
    video_path = video_path.strip('"\'')
    if not os.path.exists(video_path):
        print(f"[ERROR] Không tìm thấy video gốc: {video_path}")
        return

    video_name = os.path.basename(video_path)
    base_name = os.path.splitext(video_name)[0]

    # Nếu không chỉ định sẵn json_path, tự động tìm trong thư mục scene_classifier_final
    if json_path is None:
        json_path = os.path.join("scene_classifier_final", f"{base_name}.json")

    if not os.path.exists(json_path):
        print(f"[ERROR] Không tìm thấy file JSON phân loại tại: {json_path}")
        return

    # Đọc dữ liệu JSON chuẩn mới
    with open(json_path, "r", encoding="utf-8") as f:
        json_data = json.load(f)

    shots = json_data.get("scene", [])
    if not shots:
        print(f"[WARN] File JSON {json_path} không có shot nào để xử lý.")
        return

    temp_dir = "temp_processing"
    os.makedirs(temp_dir, exist_ok=True)

    print(f"\n[START] Tiến hành xử lý Pipeline ghép video dọc cho: {video_name}")
    cropped_shot_files = []

    for shot in shots:
        shot_id = shot["shot_id"]
        start_time = shot["start_time"].replace(",", ".")
        end_time = shot["end_time"].replace(",", ".")
        method = shot.get("recommended_crop", "blurred_padding")
        target_bbox = shot.get("target_bbox", None)

        print(f"---> Shot {shot_id}/{len(shots)} [{start_time} -> {end_time}] | Method: {method}")

        raw_shot_temp = os.path.join(temp_dir, f"shot_{shot_id}_raw.mp4")
        crop_shot_temp = os.path.join(temp_dir, f"shot_{shot_id}_crop.mp4")

        # BƯỚC 1: Trích shot ngắn từ video gốc
        trim_raw_shot_ffmpeg(video_path, start_time, end_time, raw_shot_temp)

        # BƯỚC 2: Gọi Module Crop tương ứng xử lý
        crop_function = CROP_DISPATCHER.get(method, convert_horizontal_to_blurred_padded_vertical)
        
        try:
            crop_function(raw_shot_temp, crop_shot_temp, target_bbox=target_bbox)
        except TypeError:
            crop_function(raw_shot_temp, crop_shot_temp)

        cropped_shot_files.append(crop_shot_temp)

    # BƯỚC 3: Ghép tất cả các Shot + Audio gốc
    os.makedirs(output_dir, exist_ok=True)
    output_video_path = os.path.join(output_dir, f"{base_name}_vertical.mp4")

    print(f"\n[INFO] Đang nối {len(cropped_shot_files)} shot và lồng audio gốc bằng FFmpeg...")
    if concat_shots_and_merge_master_audio(cropped_shot_files, video_path, output_video_path):
        print(f"\n[SUCCESS] Xuất video dọc hoàn chỉnh thành công: {output_video_path}")

    # BƯỚC 4: Dọn dẹp thư mục tạm
    for file in os.listdir(temp_dir):
        file_p = os.path.join(temp_dir, file)
        if os.path.isfile(file_p):
            os.remove(file_p)
    os.rmdir(temp_dir)

if __name__ == "__main__":
    user_video_path = input("Mời nhập đường dẫn file video gốc: ")
    process_pipeline(user_video_path)