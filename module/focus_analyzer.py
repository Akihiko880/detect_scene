# module/focus_analyzer.py
import math
import cv2
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO
from typing import List, Dict, Optional, Union
from module.scene_classifier import SceneClassifier
from module.shot_planner import ShotPlanner
from module.face_detector import FaceDetector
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

    def analyze(self, frame, persons):
        """Analyze frame với editorial taxonomy + face detection"""
        h, w = frame.shape[:2]

        # 1. Detect faces VÀ match với persons
        faces = self.face_detector.detect(frame)
        persons = self.face_detector.match_faces_to_persons(faces, persons) if persons else []
        
        # ✅ KHÔNG LỌC NGƯỜI NHỎ NỮA: Giữ lại tất cả để ShotPlanner tự quyết định layout
        # valid_persons = self._filter_significant_persons(persons) # <-- Bỏ qua bước lọc này
        valid_persons = persons 
        
        num_persons = len(valid_persons)
        print(f"analizer nhận diện được số người trong scene này là {num_persons} người")

        # 2. Get editorial tags
        editorial_tags = self.scene_classifier.get_tags(frame)
        editorial_summary = self.scene_classifier.get_editorial_summary(frame)

        composition_tags = editorial_tags.get("composition", [])
        program_tags = editorial_tags.get("program_type", [])
        shot_tags = editorial_tags.get("shot_type", [])

        # --- TRƯỜNG HỢP 0 NGƯỜI ---
        if num_persons == 0:
            return {
                "case": "no_person",
                "person": None,
                "all_persons": [],
                "track_id": None,
                "bbox": None,
                "editorial_tags": editorial_tags,
                "editorial_summary": editorial_summary,
            }

        # --- TRƯỜNG HỢP 1 NGƯỜI ---
        if num_persons == 1:
            best_person = valid_persons[0]
            if any("close up" in tag for tag in shot_tags):
                case = "single_person_close_up"
            elif any("medium" in tag for tag in shot_tags):
                case = "single_person_medium"
            else:
                case = "single_person_wide"

            return {
                "case": case,
                "person": best_person,          # Vẫn là dict (1 người)
                "all_persons": valid_persons,   # List chứa 1 người
                "track_id": best_person["track_id"],
                "bbox": best_person["bbox"],
                "editorial_tags": editorial_tags,
                "editorial_summary": editorial_summary,
                "_best_person": best_person     # ✅ Lưu lại để tận dụng sau này
            }

        # --- TRƯỜNG HỢP >= 2 NGƯỜI ---
        else:
            # Xác định case dựa trên tags
            if "two persons talking" in composition_tags:
                if any("interview" in tag or "news" in tag or "podcast" in tag for tag in program_tags):
                    case = "two_hosts_interview"
                else:
                    case = "two_persons_general"
            elif num_persons == 2:
                case = "two_persons_general"
            else:
                case = "multiple_persons"

            # ✅ VẪN TÍNH TOÁN best_person (để dành cho tương lai), NHƯNG KHÔNG DÙNG NÓ ĐỂ LỌC BỎ NGƯỜI KHÁC
            best_person = self._select_focus_person(valid_persons, editorial_tags, frame)
            
            # ✅ QUAN TRỌNG: Truyền LIST người vào key "person" để ShotPlanner thấy đủ số lượng
            # Giới hạn tối đa 2 người cho key "person" để kích hoạt logic Split/Dual của ShotPlanner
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
                    
                    is_two_hosts = (
                        "two persons talking" in composition_tags and
                        any("interview" in tag or "news" in tag for tag in program_tags)
                    )
                    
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

    def run_streaming(self, video_path: Path, fps: float, total_frames: int, clips_info: Optional[List[Dict]] = None):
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
        for clip in clips_info:
            for frame_id in range(clip["start_frame"], clip["end_frame"]):
                frame_to_clip[frame_id] = clip["id"]
        
        pbar = tqdm(range(min_start_frame, max_end_frame), 
                    desc=video_path.stem, total=max_end_frame - min_start_frame)
        
        planner = ShotPlanner(frame_width=w, frame_height=h, enable_visualization=True)
        
        for frame_id in pbar:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect persons
            results = self.model.track(
                frame, persist=True, tracker=self.tracker, 
                classes=[0], conf=self.conf, verbose=False
            )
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
            
            # Plan crop
            crop_region = planner.plan_crop(focus_result)
            
            # Vẽ
            frame = self._draw_results(frame, detections, focus_result)
            frame = planner.visualize(frame, crop_region, focus_result)
            # 4. ✅ TẠO PREVIEW SIDE-BY-SIDE (Thay thế cho việc vẽ rời rạc cũ)
            # Bước 4a: Vẽ bounding box và vùng crop (nét đứt) lên khung gốc
            frame_vis = self._draw_results(frame.copy(), detections, focus_result)
            frame_vis = planner.visualize(frame_vis, crop_region, focus_result)
            
            # Bước 4b: Ghép khung gốc với khung thành phẩm 9:16
            final_display = self._generate_preview_frame(frame_vis, crop_region)
            # Lưu kết quả
            if focus_result and frame_id in frame_to_clip:
                clip_id = frame_to_clip[frame_id]
                focus_result["frame"] = frame_id
                clips_focus[clip_id].append(focus_result)
            
            # Hiển thị
            cv2.imshow("Focus Analyzer", final_display)
            key = cv2.waitKey(delay)
            if key == ord("q"):
                break
            elif key == ord("s"):
                cv2.waitKey(0)
        
        # ✅ FIX 6: Release tất cả resources
        cap.release()
        cv2.destroyAllWindows()
        self.face_detector.close()
        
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
        return focus
    
    def _generate_preview_frame(self, original_frame_with_boxes: np.ndarray, crop_region) -> np.ndarray:
        """
        Tạo ảnh preview dạng Side-by-Side: [Gốc 16:9 có box] | [Thành phẩm 9:16]
        """
        h, w = original_frame_with_boxes.shape[:2]
        
        # Tính kích thước khung preview 9:16 dựa trên chiều cao của khung gốc
        # Để khi ghép ngang (hstack) thì 2 khung bằng chiều cao nhau, trông rất cân đối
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
    def _draw_results(self, frame, detections, focus_result):
        """✅ FIX 3: Vẽ editorial tags - indent đúng"""
        # Vẽ tất cả detections
        for person in detections:
            x1, y1, x2, y2 = person["bbox"]
            color = (0, 255, 0)
            thick = 2
            
            if focus_result and focus_result["person"]:
                if isinstance(focus_result["person"], list):
                    if person["track_id"] in focus_result["track_id"]:
                        color = (0, 0, 255)
                        thick = 4
                else:
                    if person["track_id"] == focus_result["track_id"]:
                        color = (0, 0, 255)
                        thick = 4
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
            
            label = f'ID {person["track_id"]}'
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # ✅ Vẽ face bbox nếu có
            face = person.get("face")
            if face:
                fb = face["bbox"]
                cv2.rectangle(frame, (fb[0], fb[1]), (fb[2], fb[3]), (255, 0, 255), 2)
                direction = face.get("direction", "?")
                cv2.putText(frame, f'Face {direction}', (fb[0], fb[1] - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
        
        # ✅ FIX 3: Toàn bộ block trong if focus_result
        if focus_result:
            case = focus_result["case"]
            cv2.putText(frame, f'CASE: {case}', (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            summary = focus_result["editorial_summary"]
            cv2.putText(frame, f'EDITORIAL: {summary}', (20, 70), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            
            # Metadata temporal consistency
            meta = focus_result["editorial_tags"].get("_meta", {})
            if meta:
                cache_status = "CACHED" if meta.get("cache_hit") else "COMPUTED"
                shot_status = "NEW SHOT" if meta.get("is_new_shot") else "CONT"
                diff = meta.get("frame_diff", 0)
                frames = meta.get("frames_since_change", 0)
                
                meta_text = f'{cache_status} | {shot_status} | diff={diff:.3f} | stable={frames}'
                color = (0, 255, 255) if meta.get("cache_hit") else (0, 255, 0)
                cv2.putText(frame, meta_text, (20, frame.shape[0] - 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Top tags
            tags = focus_result["editorial_tags"]
            winners = tags.get("_winners", {})
            y_offset = 100
            
            # ✅ FIX 3: Vòng for nằm TRONG if focus_result
            for group in ["environment", "composition", "shot_type", 
                          "program_type", "editorial_purpose", "scene_attributes"]:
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
        
        # ✅ FIX 5: Xóa code rác ở cuối
        
        return frame