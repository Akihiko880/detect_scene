
import os
from tqdm import tqdm
import cv2
import json
import time
from pathlib import Path
from scenedetect import open_video, SceneManager
from scenedetect.detectors import AdaptiveDetector
from .evaluator import GroundTruth, Prediction, EventInterval, evaluate 
from .metrics import ShotMetrics
def calculate_frame_similarity(video_path, frame_idx_1, frame_idx_2):
    """
    Hàm trích xuất 2 frame và so sánh độ tương đồng màu sắc (HSV Histogram)
    Để loại bỏ nhiễu do đèn nháy hoặc camera rung lắc
    """
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx_1)
    ret, frame1 = cap.read()
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx_2)
    ret, frame2 = cap.read()
    cap.release()
    
    if frame1 is None or frame2 is None:
        return 0.0
        
    hsv1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2HSV)
    hsv2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2HSV)
    
    hist1 = cv2.calcHist([hsv1], [0, 1], None, [180, 256], [0, 180, 0, 256])
    hist2 = cv2.calcHist([hsv2], [0, 1], None, [180, 256], [0, 180, 0, 256])
    
    cv2.normalize(hist1, hist1, 0, 1, cv2.NORM_MINMAX)
    cv2.normalize(hist2, hist2, 0, 1, cv2.NORM_MINMAX)
    
    similarity = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
    return similarity


def advanced_shot_detection(video_path, sim_threshold=0.75):
    """
    Quét video bằng AdaptiveDetector và lọc nhiễu bằng Histogram
    Trả về danh sách dạng LIST chứa DICT (Đã sẵn sàng để chuyển sang JSON)
    """
    if not os.path.exists(video_path):
        print(f"[ERROR] File không tồn tại: {video_path}")
        return []

    video = open_video(video_path)
    scene_manager = SceneManager()

    # Sử dụng AdaptiveDetector với ngưỡng thích ứng và độ dài cảnh tối thiểu
    scene_manager.add_detector(AdaptiveDetector( adaptive_threshold=3.0, min_scene_len="0.8s", window_width=15 ))
    # ✅ 1. Bật progress bar có sẵn của scenedetect (dùng tqdm ngầm)
    scene_manager.detect_scenes(video, show_progress=True)
    raw_scenes = scene_manager.get_scene_list()

    if not raw_scenes:
        return []

    final_scenes = []
    current_scene = raw_scenes[0]

    # ✅ 2. Thêm tqdm cho vòng lặp gộp shot để theo dõi tiến độ
    for next_scene in tqdm(raw_scenes[1:], desc="Đang gộp shot tương đồng", unit="scene", leave=False):
        end_frame_of_current = current_scene[1].frame_num - 1
        start_frame_of_next = next_scene[0].frame_num

        similarity = calculate_frame_similarity(video_path, end_frame_of_current, start_frame_of_next)

        if similarity >= sim_threshold:
            # Độ tương đồng cao -> Gộp shot
            current_scene = (current_scene[0], next_scene[1])
        else:
            final_scenes.append(current_scene)
            current_scene = next_scene

    # Đừng quên thêm scene cuối cùng
    final_scenes.append(current_scene)
    
    # ✅ Tối ưu lại cách tạo list (gọn hơn .extend)
    json_ready_shots = [ { "shot_id": i + 1, "start_frame": scene[0].frame_num, "end_frame": scene[1].frame_num, "start_time": scene[0].get_timecode(), "end_time": scene[1].get_timecode(), } 
                        for i, scene in enumerate(final_scenes) ]
    
    print(f"[SUCCESS] {video_path}: Đã bóc tách thành công {len(json_ready_shots)} shot sạch!")
    return json_ready_shots
def load_ground_truth_from_json(gt_json_path: str) -> GroundTruth:
    """
    Đọc file GT JSON của bạn và chuyển đổi sang định dạng GroundTruth mà module scoring yêu cầu.
    """
    with open(gt_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Giả sử JSON của bạn là một list chứa các dict, hoặc là dict có key chứa list cuts
    # Điều chỉnh key "cuts" hoặc "shot_cuts" tùy theo cấu trúc thực tế trong file JSON của bạn
    if isinstance(data, list):
        cuts_list = data
    else:
        # Fallback nếu data là dict chứa key 'cuts' hoặc 'shot_cuts'
        cuts_list = data.get("cuts", data.get("shot_cuts", []))

    # Trích xuất danh sách số nguyên frame (1-based theo yêu cầu của scoring module)
    hard_cuts = [int(cut["frame"]) for cut in cuts_list if "frame" in cut]
    
    return GroundTruth(hard_cuts=hard_cuts, fades=[], category="test")

if __name__ == "__main__":
    video_path_str = "data/horizontal/video_012.mp4"
    video_path = Path(video_path_str)
    video_id = video_path.stem
    gt_json_path = "video_012_gt_shots.json"
    pred_json_path = "video_012_shots.json"

    # 1. Đo thời gian xử lý
    start_time = time.time()
    
    # 2. Chạy thuật toán
    shots = advanced_shot_detection(video_path=video_path_str, sim_threshold=0.85)
    
    elapsed_time = time.time() - start_time

    # 3. Lưu Prediction ra JSON (để debug hoặc xem lại)
    result = { "video_id": video_id, "video_path": video_path_str, "shot_count": len(shots), "shots": shots, }
    with open(pred_json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)
    print(f"Saved Prediction -> {pred_json_path}")

    # ==========================================================
    # 4. CHUẨN BỊ DỮ LIỆU CHO MODULE SCORING
    # ==========================================================
    
    # A. Load Ground Truth
    ground_truth = load_ground_truth_from_json(gt_json_path)
    
    # B. Chuyển đổi danh sách shots thành danh sách các điểm cắt (cut frames)
    # Điểm cắt chính là frame kết thúc của một shot (hoặc frame bắt đầu của shot tiếp theo)
    # Ta lấy end_frame của tất cả các shot, trừ shot cuối cùng.
    predicted_cuts = [shot["end_frame"] for shot in shots[:-1]]
    
    print(f"Ground Truth cuts: {ground_truth.hard_cuts}")
    print(f"Predicted cuts   : {predicted_cuts}")

    # C. Tạo object Prediction
    prediction = Prediction( predicted_cuts=predicted_cuts, ground_truth=ground_truth, elapsed=elapsed_time )
    # D. Gọi hàm evaluate (yêu cầu dict {Path: Prediction})
    predictions_dict = {video_path: prediction}
    tolerance_frames = 2 # Dung sai 2 frame theo chuẩn TRECVID

    benchmark_result = evaluate(predictions=predictions_dict, tolerance=tolerance_frames)

    # 5. In kết quả đánh giá
    print("\n" + "=" * 60)
    print(f"KẾT QUẢ ĐÁNH GIÁ (Tolerance: {tolerance_frames} frames)")
    print(f"Tổng thời gian xử lý: {benchmark_result.elapsed_total:.4f} giây")
    
    hard_metrics = benchmark_result.hard_cuts
    print("\n--- Kết quả Hard Cuts ---")
    print(f"Matched (Phát hiện đúng)   : {hard_metrics.matched}")
    print(f"False Positives (Báo nhầm) : {hard_metrics.false_positives}")
    print(f"False Negative (Bỏ sót)            : {hard_metrics.missed}")
    print(f"Precision                  : {hard_metrics.precision * 100:.2f}%")
    print(f"Recall                     : {hard_metrics.recall * 100:.2f}%")
    print(f"F1 Score                   : {hard_metrics.f1 * 100:.2f}%")
    print(f"Mean Abs Offset (Sai lệch TB): {benchmark_result.mean_abs_offset_hard_cuts:.2f} frames")
    metric = ShotMetrics(tolerance=3)
    report = metric.evaluate( gt_json_path, pred_json_path )

    print(report)