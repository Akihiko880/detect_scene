import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
import sys
import time
from pathlib import Path

# --- THIẾT LẬP THƯ MỤC GỐC DỰ ÁN ---
CURRENT_DIR = Path(__file__).resolve().parent
if (CURRENT_DIR / "Source").exists():
    BASE_DIR = CURRENT_DIR
    sys.path.append(str(CURRENT_DIR / "Source"))
else:
    BASE_DIR = CURRENT_DIR.parent
    sys.path.append(str(CURRENT_DIR))

# --- IMPORT CÁC MODULE TRONG SOURCE ---
try:
    from Source.shot_detection_2 import advanced_shot_detection
    from Source.classify_scene import run_person_pipeline
    from Source.shot_detection_4 import classify_existing_scenes
    from Source.smart_vertical_crop_v6 import process_video_pipeline_from_video
    from Source.render_vertical_from_json import process_pipeline as render_vertical_pipeline
except ImportError as e:
    print(f"❌ Lỗi Import Module: {e}")
    print("💡 Hãy đảm bảo các file code nằm trong thư mục Source/ và main.py nằm đúng vị trí.")
    sys.exit(1)


def main():
    print("=" * 60)
    print("🚀 PIPELINE TỰ ĐỘNG CHUYỂN ĐỔI VIDEO DỌC 9:16 🚀")
    print("=" * 60)

    user_input = input("\nMời nhập đường dẫn file video gốc: ").strip().strip('"').strip("'")
    if not user_input:
        print("❌ Đường dẫn không hợp lệ!")
        return

    video_path = Path(user_input)
    if not video_path.exists():
        print(f"❌ File video không tồn tại: {video_path}")
        return

    video_stem = video_path.stem
    start_total_time = time.time()

    print(f"\n🎬 Bắt đầu xử lý cho Video: {video_path.name}")
    print(f"📂 Thư mục làm việc chính: {BASE_DIR}\n")

    # =========================================================================
    # BƯỚC 1: Phân tách Shot & Phát hiện đối tượng theo từng Frame
    # =========================================================================
    print("📌 [BƯỚC 1/4] Shot Detection (V2) & Detect Human Frame Details")
    print("------------------------------------------------------------")

    step1_start = time.time()

    # 1.1 Chạy Shot Detection 2
    print("👉 Đang chạy Shot Detection 2 (similarity threshold = 0.85)...")
    advanced_shot_detection(str(video_path), sim_threshold=0.85)

    scene_detect_json = BASE_DIR / "scene_detect" / f"{video_stem}_sd.json"
    if not scene_detect_json.exists():
        # Fallback kiểm tra nếu file tạo ra không có đuôi _sd
        alt_sd_json = BASE_DIR / "scene_detect" / f"{video_stem}.json"
        if alt_sd_json.exists():
            scene_detect_json = alt_sd_json
        else:
            print(f"❌ Không tìm thấy file JSON kết quả Shot Detect tại: {scene_detect_json}")
            return

    # 1.2 Chạy Person Pipeline để lưu frame details
    frame_details_dir = BASE_DIR / "frame_details" 
    frame_details_dir.mkdir(parents=True, exist_ok=True)

    print(f"👉 Đang phân tích vị trí con người (YOLO/Mediapipe) vào folder: {frame_details_dir}...")
    run_person_pipeline(
        video_path=str(video_path),
        json_file=str(scene_detect_json),
        output_dir=str(frame_details_dir)
    )
    print(f"⏱️ Hoàn thành Bước 1 trong {time.time() - step1_start:.2f}s\n")

    # =========================================================================
    # BƯỚC 2: Phân loại Scene / Shot bằng CLIP & YOLO (Multi-process)
    # =========================================================================
    # print("------------------------------------------------------------")
    # print("📌 [BƯỚC 2/4] Classify Existing Scenes (CLIP/YOLO MP)")
    # print("------------------------------------------------------------")
    # step2_start = time.time()

    # print("👉 Đang phân loại ngữ cảnh Shot (Shot Detection 4)...")
    # classify_existing_scenes(str(video_path))

    # scene_classifier_mp_json = BASE_DIR / "scene_classifier_mp" / f"{video_stem}_sd.json"
    # if not scene_classifier_mp_json.exists():
    #     print(f"⚠️ Cảnh báo: Không tìm thấy file {scene_classifier_mp_json}. Pipeline sẽ tự fallback.")

    # print(f"⏱️ Hoàn thành Bước 2 trong {time.time() - step2_start:.2f}s\n")

    # =========================================================================
    # BƯỚC 3: Tổng hợp dữ liệu & Quyết định phương pháp Crop (Final Classifier)
    # =========================================================================
    # print("------------------------------------------------------------")
    # print("📌 [BƯỚC 3/4] Tổng hợp dữ liệu & Quyết định Crop Method (V6)")
    # print("------------------------------------------------------------")
    # step3_start = time.time()

    # print("👉 Đang quyết định thuật toán Crop cho từng shot...")
    # process_video_pipeline_from_video(str(video_path))

    # final_json_path = BASE_DIR / "scene_classifier_final" / f"{video_stem}.json"
    # if not final_json_path.exists():
    #     print(f"❌ Lỗi: File cấu hình cuối cùng chưa được tạo: {final_json_path}")
    #     return

    # print(f"⏱️ Hoàn thành Bước 3 trong {time.time() - step3_start:.2f}s\n")

    # =========================================================================
    # BƯỚC 4: Cắt dựng & Render Video Dọc hoàn chỉnh bằng FFmpeg
    # =========================================================================
    print("------------------------------------------------------------")
    print("📌 [BƯỚC 4/4] Render Video Vertical 9:16 & GHÉP AUDIO")
    print("------------------------------------------------------------")
    step4_start = time.time()

    print("👉 Đang tiến hành Render Video Dọc...")
    render_vertical_pipeline(str(video_path))

    output_video_path = BASE_DIR / "output_videos" / f"{video_stem}_vertical.mp4"

    print(f"⏱️ Hoàn thành Bước 4 trong {time.time() - step4_start:.2f}s\n")

    # =========================================================================
    # HOÀN THÀNH
    # =========================================================================
    total_elapsed = time.time() - start_total_time
    print("=" * 60)
    print("🎉 TẤT CẢ CÁC BƯỚC ĐÃ HOÀN THÀNH THÀNH CÔNG!")
    print(f"⏱️ Tổng thời gian thực thi: {total_elapsed / 60:.2f} phút ({total_elapsed:.2f} giây)")
    if output_video_path.exists():
        print(f"🎬 Video Output hoàn chỉnh: {output_video_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()