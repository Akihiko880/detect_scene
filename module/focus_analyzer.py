# module/focus_analyzer.py
import math
import cv2
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO
from typing import List, Dict, Optional
from collections import Counter 
# from module.scene_classifier import SceneClassifier
from module.face_detector import FaceDetector
from module.scene_classifier import SceneClassifier
import numpy as np

class FocusAnalyzer:
    def __init__(self, weight="weights/yolo11x.pt", conf=0.35, tracker="botsort.yaml"):
        self.model = YOLO(weight)
        self.conf = conf
        self.tracker = tracker
        self.scene_classifier = SceneClassifier()
        self.face_detector = FaceDetector(model_selection=1)
        
        # Case thresholds
        self.AREA_THRESHOLD = 0.3
        self.SCORE_RATIO_THRESHOLD = 0.8

    def _is_valid_person(self, person, frame_shape):
        """
        Kiểm tra xem BBox người có thỏa mãn:
        1. Đủ khuôn mặt (Detect được Face và nằm gọn trong BBox người).
        2. Góc quay tối thiểu từ Ngực -> Đầu (Tỉ lệ chiều cao khuôn mặt / Chiều cao BBox).
        """
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = person["bbox"]
        person_w = x2 - x1
        person_h = y2 - y1
        
        # 0. BKiểm tra diện tích tối thiểu cơ bản (để tránh nhiễu quá nhỏ)
        if (person_w * person_h) / (w * h) < 0.02:
            return False

        # 1. BẮT BUỘC PHẢI CÓ KHIẾN DIỆN FACE (Đủ mặt)
        face = person.get("face")
        if not face or "bbox" not in face:
            return False  # Không thấy mặt (quay lưng, bị che mặt,...) -> Bỏ qua

        fx1, fy1, fx2, fy2 = face["bbox"]
        face_h = fy2 - fy1

        # 2. KIỂM TRA ĐIỀU KIỆN TỪ NGỰC ĐẾN ĐẦU
        # Theo tỉ lệ cơ thể người tiêu chuẩn trong điện ảnh:
        # - Từ ĐẦU đến NGỰC: Chiều cao mặt chiếm khoảng 35% - 65% tổng chiều cao BBox.
        # - Nếu mặt quá nhỏ so với BBox (< 20%): Đây là quay toàn thân xa hoặc lấy cả chân.
        # - Nếu mặt quá to so với BBox (> 80%): Đây là Extreme Close-up (chỉ có mắt/mũi/miệng) -> Loại theo yêu cầu của bạn.
        
        face_to_body_ratio = face_h / person_h if person_h > 0 else 0
        
        # Ngưỡng chấp nhận: Từ Close-up (mặt to) đến Toàn thân/Bán thân tối thiểu từ ngực
        if 0.15 <= face_to_body_ratio <= 0.75:
            return True

        return False

    def analyze(self, frame, persons):
        """Analyze frame với editorial taxonomy + face detection"""
        h, w = frame.shape[:2]

        # 1. Detect faces VÀ match với persons
        faces = self.face_detector.detect(frame)
        persons = self.face_detector.match_faces_to_persons(faces, persons) if persons else []
        # valid_persons = [ p for p in persons if ((p["bbox"][2] - p["bbox"][0]) * (p["bbox"][3] - p["bbox"][1])) / (w * h) > 0.03 ]
        valid_persons = persons
        num_persons = len(valid_persons)
        # print(f"analizer nhận diện được số người trong scene này là {num_persons} người")

        # 2. Get editorial tags
        editorial_tags = self.scene_classifier.get_tags(frame)
        editorial_summary = self.scene_classifier.get_editorial_summary(frame)

        composition_tags = editorial_tags.get("composition", [])
        program_tags = editorial_tags.get("program_type", [])
        env_tag = editorial_tags.get("environment", "indoor")
        shot_tags = editorial_tags.get("shot_type", [])

        # --- TRƯỜNG HỢP 0 NGƯỜI ---
        if num_persons == 0:
            if "graphic display" in composition_tags or "documents" in composition_tags:
                sub_case = "presentation_or_text"
            elif "landscape" in composition_tags:
                sub_case = "scenery_architecture"
            else:
                sub_case = "object_focus"
                
            return {
                "case": "no_person",
                "sub_case": sub_case,
                "environment": env_tag,
                "editorial_tags": editorial_tags
            }

        # --- TRƯỜNG HỢP 1 NGƯỜI ---
        if num_persons == 1:
            best_person = valid_persons[0]
            if any("close up" in tag for tag in shot_tags):
                case = "single_person_close_up"
            elif any("medium" in tag for tag in shot_tags):
                case = "single_person_medium"
            else: case = "single_person_wide"

            return { "case": case, "environment": env_tag,"person": best_person, "all_persons": valid_persons, "track_id": best_person["track_id"], "bbox": best_person["bbox"], "editorial_tags": editorial_tags, "editorial_summary": editorial_summary, "_best_person": best_person }

        # --- TRƯỜNG HỢP >= 2 NGƯỜI ---
        else:
            # Xác định case dựa trên tags
            if "two persons talking" in composition_tags:
                if any("interview" in tag or "news" in tag or "podcast" in tag for tag in program_tags):
                    case = "two_hosts_interview"
                else:
                    case = "two_persons_general"
            elif num_persons == 2:
                return { "case": "two_speakers", "environment": env_tag, "person": valid_persons[:2], "all_persons": valid_persons, "editorial_tags": editorial_tags, "editorial_summary": editorial_summary }
            else: case = "multiple_persons"

            # ✅ VẪN TÍNH TOÁN best_person (để dành cho tương lai), NHƯNG KHÔNG DÙNG NÓ ĐỂ LỌC BỎ NGƯỜI KHÁC
            best_person = self._select_focus_person(valid_persons, editorial_tags, frame)

            persons_to_pass = valid_persons[:2] 

            return {
                "case": case,
                "person": persons_to_pass,      # ✅ LUÔN LÀ LIST KHI >= 2 NGƯỜI
                "all_persons": valid_persons,   # List đầy đủ tất cả người (kể cả người nhỏ)
                "track_id": [p["track_id"] for p in persons_to_pass],
                "bbox": [p["bbox"] for p in persons_to_pass],
                "editorial_tags": editorial_tags,
                "editorial_summary": editorial_summary,
                "_best_person": best_person     # ✅ Lưu lại best person (dict hoặc list) cho tương lai
            }
    
    def _select_focus_person(self, persons, editorial_tags, frame):
        """Chọn person focus dựa trên editorial tags + face info"""
        h, w = frame.shape[:2]
        
        scored_persons = []
        for person in persons:
            score = self._calc_person_score(person, editorial_tags, frame)
            scored_persons.append((person, score))
        
        scored_persons.sort(key=lambda x: x[1], reverse=True)
        top_person, top_score = scored_persons[0]
        
        if len(scored_persons) >= 2:
            second_person, second_score = scored_persons[1]
            
            if second_score >= top_score * self.SCORE_RATIO_THRESHOLD:
                if self._persons_close(top_person, second_person, w):
                    composition_tags = editorial_tags.get("composition", [])
                    program_tags = editorial_tags.get("program_type", [])
                    
                    is_two_hosts = ( "two persons talking" in composition_tags and any("interview" in tag or "news" in tag for tag in program_tags) )
                    
                    if is_two_hosts:
                        return [top_person, second_person]
        
        return top_person

    def _calc_person_score(self, person, editorial_tags, frame):
        """✅ FIX 2: Tính điểm với face-aware scoring"""
        x1, y1, x2, y2 = person["bbox"]
        h, w = frame.shape[:2]
        
        # Area score (0.30)
        area = (x2 - x1) * (y2 - y1)
        area_ratio = area / (w * h)
        area_score = min(area_ratio * 2, 1.0)
        
        # Center score (0.10)
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        distance = math.sqrt((cx - w/2) ** 2 + (cy - h/2) ** 2)
        max_distance = math.sqrt((w/2) ** 2 + (h/2) ** 2)
        center_score = 1 - distance / max_distance
        
        # Scene context bonus
        program_tags = editorial_tags.get("program_type", [])
        environment_tags = editorial_tags.get("environment", [])
        
        if any("news" in tag for tag in program_tags):
            center_score *= 1.3
        if any("studio" in tag for tag in environment_tags):
            center_score *= 1.2
        
        # ✅ Face score (0.30)
        face_score = 0.0
        face = person.get("face")
        if face:
            # Face detected → bonus lớn
            face_score += 0.5
            
            # Face ở giữa person bbox → bonus thêm
            face_bbox = face["bbox"]
            face_cx = (face_bbox[0] + face_bbox[2]) / 2
            face_cy = (face_bbox[1] + face_bbox[3]) / 2
            person_cx = (x1 + x2) / 2
            person_cy = (y1 + y2) / 2
            face_center_dist = math.sqrt((face_cx - person_cx)**2 + (face_cy - person_cy)**2)
            max_face_dist = math.sqrt((x2 - x1)**2 + (y2 - y1)**2) / 2
            if max_face_dist > 0:
                face_center_score = 1 - (face_center_dist / max_face_dist)
                face_score += 0.3 * max(0, face_center_score)
            
            # Face lớn (close-up) → bonus
            if face.get("face_size_ratio", 0) > 0.05:
                face_score += 0.2
        
        # Confidence score (0.20)
        conf_score = person.get("score", 0.5)
        
        # ✅ Weights mới: area=0.30, center=0.10, face=0.30, conf=0.20
        # Tổng face_score tối đa = 1.0, normalize về 0-1
        face_score = min(face_score, 1.0)
        
        return 0.30 * area_score + 0.10 * center_score + 0.30 * face_score + 0.20 * conf_score

    def _persons_close(self, person1, person2, frame_width):
        """Check nếu 2 người gần nhau"""
        x1_1, _, x2_1, _ = person1["bbox"]
        x1_2, _, x2_2, _ = person2["bbox"]
        
        center1 = (x1_1 + x2_1) / 2
        center2 = (x1_2 + x2_2) / 2
        distance = abs(center1 - center2)
        
        return distance < frame_width * 0.6

    def _map_frame_to_business_class(self, editorial_tags: dict, num_persons: int) -> str:
        """Map tags của CLIP và số người của YOLO thành Business Class cho 1 frame"""
        winners = editorial_tags.get("_winners", {})
        env_label = winners.get("environment", {}).get("label", "").lower()
        comp_label = winners.get("composition", {}).get("label", "").lower()

        # Xác định Môi trường (Indoor vs Outdoor) từ CLIP
        is_indoor = any(x in env_label for x in ["indoor", "studio", "room", "newsroom"])
        env_str = "Indoor" if is_indoor else "Outdoor"

        # --- NHÓM 1: KHÔNG CÓ NGƯỜI (num_persons == 0) ---
        if num_persons == 0:
            if any(x in comp_label for x in ["abstract", "blurry", "unrecognizable"]):
                return "Class 5: Unknown"
            elif any(x in comp_label for x in ["objects", "products", "machinery", "documents", "slides"]):
                return "Class 4: Vật thể / Cảnh quan"
            else:
                return "Class 4: Vật thể / Cảnh quan"

        # --- NHÓM 2: 1 NGƯỜI NÓI (num_persons == 1) ---
        elif num_persons == 1:
            return f"Class 1: 1 người nói - {env_str}"

        # --- NHÓM 3: 2 NGƯỜI NÓI (num_persons == 2) ---
        elif num_persons == 2:
            return f"Class 2: 2 người nói - {env_str}"

        # --- NHÓM 4: NHÓM NGƯỜI / ĐÔNG NGƯỜI (num_persons >= 3) ---
        else:
            return f"Class 3: Nhóm người - {env_str}"
        
    def _get_dominant_scene_class(self, clip_focus_results: list) -> str:
        """Tìm class xuất hiện nhiều nhất trong toàn bộ scene/clip"""
        if not clip_focus_results:
            return "Class 5: Unknown"
            
        # Lấy danh sách tất cả các class đã được map của từng frame
        classes = [res.get("business_class", "Unknown") for res in clip_focus_results if res]
        
        if not classes:
            return "Class 5: Unknown"
            
        # Đếm tần suất xuất hiện
        counter = Counter(classes)
        dominant_class, count = counter.most_common(1)[0]
        
        # Kiểm tra độ ổn định: Nếu class chiếm đa số < 40% tổng số frame, coi như không ổn định
        stability_ratio = count / len(classes)
        if stability_ratio < 0.4:
            return "Class 5: Unknown (Không ổn định)"
            
        return dominant_class
    
    def run_streaming(self, video_path: Path, fps: float, total_frames: int, clips_info: Optional[List[Dict]] = None, sample_frames_per_scene: int = 25):
        """STREAMING MODE"""
        cv2.namedWindow("Focus Analyzer", cv2.WINDOW_NORMAL)
        delay = max(1, int(1000 / fps))
        
        if not clips_info:
            clips_info = [{"id": "full_video", "start_frame": 0, "end_frame": total_frames}]
        
        clips_focus = {clip["id"]: [] for clip in clips_info}
        
        min_start_frame = min(clip["start_frame"] for clip in clips_info)
        max_end_frame = max(clip["end_frame"] for clip in clips_info)
        
        # ✅ FIX 4: Chỉ mở VideoCapture 1 lần
        cap = cv2.VideoCapture(str(video_path))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, min_start_frame)
        
        print(f"[Detect Range] Frame {min_start_frame} → {max_end_frame} (bỏ qua {min_start_frame} frames đầu, {total_frames - max_end_frame} frames cuối)")
        
        frame_to_clip = {}
        use_sampling = sample_frames_per_scene is not None and sample_frames_per_scene > 0
        for clip in clips_info:
            clip_id = clip["id"]
            raw_scenes = clip.get("scenes", [])
            
            # Fallback nếu không có scene: coi toàn bộ clip là 1 scene
            if not raw_scenes:
                raw_scenes = [{"scene_id": 0, "start_frame": clip["start_frame"], "end_frame": clip["end_frame"]}]
            
            for scene in raw_scenes:
                scene_id = scene["scene_id"]
                start_frame = scene["start_frame"]
                end_frame = scene["end_frame"]
                scene_length = end_frame - start_frame
                
                if scene_length <= 0:
                    continue

                # Xác định các frame cần lấy mẫu
                if use_sampling and scene_length > sample_frames_per_scene:
                    # Lấy mẫu trải đều (ví dụ: scene 100 frame, sample 5 -> lấy frame 0, 20, 40, 60, 80 của scene)
                    step = max(1, scene_length // sample_frames_per_scene)
                    sample_frames = [start_frame + (i * step) for i in range(sample_frames_per_scene)]
                else:
                    # Scene quá ngắn hoặc tắt sampling: lấy tất cả hoặc frame đầu
                    sample_frames = [start_frame]

                scene_sample_results = []

                for target_frame in sample_frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                    ret, frame = cap.read()
                    if not ret:
                        continue

                    # 1. Detect persons
                    results = self.model.track(frame, persist=False, tracker=self.tracker, classes=[0], conf=self.conf, verbose=False)
                    detections = []
                    if results[0].boxes is not None:
                        for box in results[0].boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                            track_id = int(box.id.item()) if box.id is not None else None
                            detections.append({
                                "track_id": track_id,
                                "bbox": [x1, y1, x2, y2],
                                "score": float(box.conf.item())
                            })
                    
                    # 2. Analyze
                    focus_result = self.analyze(frame, detections)
                    if focus_result:
                        num_persons = len(focus_result.get("all_persons", []))
                        focus_result["business_class"] = self._map_frame_to_business_class(
                            focus_result.get("editorial_tags", {}), num_persons
                        )
                        focus_result["frame"] = target_frame
                        scene_sample_results.append(focus_result)
                        time_str = f"{clip.get('start_time', 0):.1f}s - {clip.get('end_time', 0):.1f}s"
                        # Hiển thị (Optional: chỉ hiện khi sampling để xem đang xử lý frame nào)
                        display_frame = self._draw_results(
                            frame.copy(), 
                            detections, 
                            focus_result,
                            video_name=video_path.stem,       # Tên video (ví dụ: video_001)
                            clip_id=clip_id,                  # ID clip (ví dụ: clip_001)
                            scene_id=scene_id,                # ID scene (ví dụ: 1)
                            time_range=time_str,              # Khoảng thời gian của clip
                            current_frame=target_frame        # Frame đang xử lý
                        )
                        cv2.imshow("Focus Analyzer (Sampling Mode)", display_frame)
                        if cv2.waitKey(1) == ord('q'):
                            cap.release()
                            cv2.destroyAllWindows()
                            return clips_focus

                # 3. Tổng hợp kết quả cho TOÀN BỘ scene này
                if scene_sample_results:
                    dominant_class = self._get_dominant_scene_class(scene_sample_results)
                    
                    # Tạo timeline giả lập cho TẤT CẢ frames trong scene dựa trên kết quả mẫu
                    # Lấy frame đại diện tốt nhất (thường là frame ở giữa các mẫu)
                    best_sample = scene_sample_results[len(scene_sample_results) // 2]
                    
                    # Tạo 1 entry đại diện cho toàn bộ scene để ShotPlanner xử lý
                    scene_summary = {
                        "scene_id": scene_id,
                        "start_frame": start_frame,
                        "end_frame": end_frame,
                        "scene_class": dominant_class,
                        "representative_focus": best_sample,
                        "sample_frames": [r["frame"] for r in scene_sample_results]
                    }
                    clips_focus[clip_id].append(scene_summary)
        
        pbar = tqdm(range(min_start_frame, max_end_frame), 
                    desc=video_path.stem, total=max_end_frame - min_start_frame)
        
        for frame_id in pbar:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect persons
            results = self.model.track( frame, persist=True, tracker=self.tracker, classes=[0], conf=self.conf, verbose=False )
            detections = []
            if results[0].boxes is not None:
                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    track_id = int(box.id.item()) if box.id is not None else None
                    detections.append({
                        "track_id": track_id,
                        "bbox": [x1, y1, x2, y2],
                        "score": float(box.conf.item())
                    })
            
            # Analyze (bao gồm face detection bên trong)
            focus_result = self.analyze(frame, detections)
            if focus_result:
                num_persons = len(focus_result.get("all_persons", []))
                focus_result["business_class"] = self._map_frame_to_business_class(
                    focus_result.get("editorial_tags", {}), 
                    num_persons
                )
            frame = self._draw_results(frame, detections, focus_result)           
            # Lưu kết quả
            if focus_result and frame_id in frame_to_clip:
                clip_id = frame_to_clip[frame_id]
                focus_result["frame"] = frame_id
                clips_focus[clip_id].append(focus_result)
            
            # Hiển thị
            cv2.imshow("Focus Analyzer", frame)
            key = cv2.waitKey(delay)
            if key == ord("q"):
                break
            elif key == ord("s"):
                cv2.waitKey(0)
        
        # ✅ FIX 6: Release tất cả resources
        cap.release()
        cv2.destroyAllWindows()
        self.face_detector.close()
        for clip_id, focus_list in clips_focus.items():
            dominant_class = self._get_dominant_scene_class(focus_list)
            for frame_res in focus_list:
                frame_res["scene_class"] = dominant_class
        
        return clips_focus

    def run_batch(self, video_data: Dict):
        """BATCH MODE"""
        cv2.namedWindow("Focus Analyzer", cv2.WINDOW_NORMAL)
        fps = video_data.get("fps", 30)
        delay = max(1, int(1000 / fps))
        focus = []
        
        for frame_data in tqdm(video_data["frames"], desc="Analyzing"):
            frame = frame_data["image"].copy()
            detections = frame_data["detections"]
            
            focus_result = self.analyze(frame, detections)
            frame = self._draw_results(frame, detections, focus_result)
            
            if focus_result:
                focus_result["frame"] = frame_data["frame"]
                focus.append(focus_result)
            
            cv2.imshow("Focus Analyzer", frame)
            key = cv2.waitKey(delay)
            if key == ord("q"):
                break
            elif key == ord("s"):
                cv2.waitKey(0)
        
        cv2.destroyAllWindows()
        self.face_detector.close()
        dominant_class = self._get_dominant_scene_class(focus)
        for frame_res in focus:
            frame_res["scene_class"] = dominant_class
            
        return focus
    
    def _generate_preview_frame(self, original_frame_with_boxes: np.ndarray, crop_region) -> np.ndarray:
        """
        Tạo ảnh preview dạng Side-by-Side: [Gốc 16:9 có box] | [Thành phẩm 9:16]
        """
        h, w = original_frame_with_boxes.shape[:2]
        target_h = h
        target_w = int(h * (9 / 16))
        
        # Tạo khung đen làm nền cho phần preview (tránh lỗi lệch kích thước)
        preview_crop = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        
        # --- XỬ LÝ THEO LAYOUT ---
        if crop_region.layout == "split_vertical":
            # Layout chia đôi: Lấy top và bottom, resize rồi ghép dọc
            top = crop_region.top_crop
            bot = crop_region.bottom_crop
            
            top_img = original_frame_with_boxes[top["y1"]:top["y2"], top["x1"]:top["x2"]]
            bot_img = original_frame_with_boxes[bot["y1"]:bot["y2"], bot["x1"]:bot["x2"]]
            
            # Resize mỗi nửa chiếm 50% chiều cao của khung preview
            top_resized = cv2.resize(top_img, (target_w, target_h // 2), interpolation=cv2.INTER_AREA)
            bot_resized = cv2.resize(bot_img, (target_w, target_h // 2), interpolation=cv2.INTER_AREA)
            
            # Ghép dọc (Vertical Stack)
            preview_crop[:target_h//2, :] = top_resized
            preview_crop[target_h//2:, :] = bot_resized
            
            # Vẽ đường kẻ chia cách ở giữa để dễ nhìn
            cv2.line(preview_crop, (0, target_h//2), (target_w, target_h//2), (255, 255, 255), 2)
            
        else:
            # Layout đơn (single): Crop bình thường và resize
            x1, y1, x2, y2 = crop_region.x1, crop_region.y1, crop_region.x2, crop_region.y2
            cropped = original_frame_with_boxes[y1:y2, x1:x2]
            resized = cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_AREA)
            preview_crop[:, :] = resized
        
        # --- THÊM NHÃN (LABEL) ---
        cv2.putText(original_frame_with_boxes, "ORIGINAL (16:9)", (15, 35), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(preview_crop, f"PREVIEW (9:16) - {crop_region.strategy}", (15, 35), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # --- GHÉP NGANG (Horizontal Stack) ---
        # Đảm bảo cả 2 đều có 3 channels (BGR)
        if len(original_frame_with_boxes.shape) == 2:
            original_frame_with_boxes = cv2.cvtColor(original_frame_with_boxes, cv2.COLOR_GRAY2BGR)
            
        final_display = np.hstack((original_frame_with_boxes, preview_crop))
        
        # Vẽ một đường kẻ dọc ngăn cách 2 khung cho đẹp
        cv2.line(final_display, (w, 0), (w, h), (255, 255, 255), 3)
        
        return final_display
    
    def _draw_results(self, frame, detections, focus_result, video_name="Unknown", clip_id="Unknown", scene_id="Unknown", time_range="00:00 - 00:00", current_frame=0):
        """Vẽ kết quả phân tích kèm thông tin ngữ cảnh chi tiết"""
        h, w = frame.shape[:2]
        
        # ✅ 1. VẼ THANH THÔNG TIN NGỮ CẢNH Ở ĐẦU FRAME (Info Bar)
        # Vẽ nền đen mờ để chữ dễ đọc
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 95), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Dòng 1: Tên Video
        cv2.putText(frame, f"VIDEO: {video_name}", (15, 25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Dòng 2: Clip và Scene
        cv2.putText(frame, f"CLIP: {clip_id}  |  SCENE: {scene_id}", (15, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Dòng 3: Thời gian và Frame hiện tại
        cv2.putText(frame, f"TIME: {time_range}  |  FRAME: {current_frame}", (15, 75), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # ✅ 2. VẼ CÁC DETECTIONS (Giữ nguyên logic cũ của bạn, đã sửa lỗi KeyError)
        for person in detections:
            x1, y1, x2, y2 = person["bbox"]
            color = (0, 255, 0)
            thick = 2
            
            focus_person = focus_result.get("person") if focus_result else None
            
            if focus_person:
                if isinstance(focus_person, list):
                    if person["track_id"] in focus_result.get("track_id", []):
                        color = (0, 0, 255) # Màu đỏ cho người được focus
                        thick = 4
                else:
                    if person["track_id"] == focus_person.get("track_id"):
                        color = (0, 0, 255) # Màu đỏ cho người được focus
                        thick = 4
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
            
            label = f'ID {person["track_id"]}'
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Vẽ face bbox nếu có
            face = person.get("face")
            if face:
                fb = face["bbox"]
                cv2.rectangle(frame, (fb[0], fb[1]), (fb[2], fb[3]), (255, 0, 255), 2)
                direction = face.get("direction", "?")
                cv2.putText(frame, f'Face {direction}', (fb[0], fb[1] - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
        
        # ✅ 3. VẼ KẾT QUẢ PHÂN TÍCH (Focus Result)
        if focus_result:
            case = focus_result.get("case", "Unknown")
            cv2.putText(frame, f'FRAME CASE: {case}', (20, 120), # Dời xuống 1 chút để tránh Info Bar
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            
            # Logic hiển thị Scene Class
            scene_class = focus_result.get("scene_class")
            frame_class = focus_result.get("business_class", "Đang phân tích...")
            display_class = scene_class if scene_class else f"{frame_class} (Live)"
            
            cv2.putText(frame, f'SCENE CLASS: {display_class}', (20, frame.shape[0] - 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            summary = focus_result.get("editorial_summary", "")
            if summary:
                cv2.putText(frame, f'EDITORIAL: {summary}', (20, 145), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            # Top tags (Bắt đầu từ y_offset = 170 để không chạm vào Info Bar)
            tags = focus_result.get("editorial_tags", {})
            winners = tags.get("_winners", {})
            y_offset = 170 
            
            for group in ["environment", "composition", "shot_type", "program_type", "editorial_purpose", "scene_attributes"]:
                group_tags = tags.get(group, [])
                if not group_tags:
                    continue
                
                if group in winners:
                    w_info = winners[group]
                    color = (0, 255, 0)
                    text = f'{group}: {w_info["label"]} [{w_info["score"]:.2f}]'
                else:
                    color = (0, 255, 255)
                    text = f'{group}: {", ".join(group_tags[:3])}'
                
                cv2.putText(frame, text, (20, y_offset), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                y_offset += 20
               
        return frame