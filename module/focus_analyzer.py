# module/focus_analyzer.py
import cv2
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO
from typing import List, Dict, Optional
from collections import deque 
# from module.face_detector import FaceDetector
from module.scene_classifier import SceneClassifier
import numpy as np

class FocusAnalyzer:
    def __init__(self, weight="weights/yolo11x.pt", conf=0.50, tracker="botsort.yaml"):
        self.model = YOLO(weight)
        self.conf = conf
        self.tracker = tracker
        self.scene_classifier = SceneClassifier()
        # self.face_detector = FaceDetector(model_selection=1)
        self.person_count_history = []
        self.AREA_THRESHOLD = 0.3
        self.SCORE_RATIO_THRESHOLD = 0.8
        self.person_count_history = deque(maxlen=5)
    
    def analyze(self, frame, persons, cached_editorial_tags: Optional[Dict] = None, cached_editorial_summary: str = ""):
        # faces = self.face_detector.detect(frame)
        # matched_persons = self.face_detector.match_faces_to_persons(faces, persons) if persons else []
        current_raw_count = len(persons)
        self.person_count_history.append(current_raw_count)
        smoothed_num_persons = int(np.median(list(self.person_count_history)))
        # 3. Get editorial tags
        if cached_editorial_tags is not None:
            editorial_tags = cached_editorial_tags
            editorial_summary = cached_editorial_summary
        else:
            editorial_tags = self.scene_classifier.get_tags(frame)
            editorial_summary = self.scene_classifier.get_editorial_summary(frame)

        composition_tags = editorial_tags.get("composition", [])
        env_tag = editorial_tags.get("environment", "indoor")

        if smoothed_num_persons == 0:
            if "graphic display" in composition_tags or "documents" in composition_tags:
                sub_case = "presentation_or_text"
            elif "landscape" in composition_tags:
                sub_case = "scenery_architecture"
            else:
                sub_case = "object_focus"
            return { "case": "no_person", "sub_case": sub_case, "environment": env_tag, "editorial_tags": editorial_tags, "all_persons": [] }

        # --- TRƯỜNG HỢP 1 NGƯỜI (Dùng smoothed_num_persons) ---
        if smoothed_num_persons == 1:
            best_person = persons[0] if persons else None
            if not best_person: # Fallback nếu danh sách rỗng do lỗi hiếm gặp
                return { "case": "no_person", "environment": env_tag, "editorial_tags": editorial_tags, "all_persons": [] }

            return { 
                # "case": case, 
                "environment": env_tag, "person": best_person, "all_persons": persons, 
                "track_id": best_person.get("track_id"), "bbox": best_person.get("bbox"), 
                "editorial_tags": editorial_tags, "editorial_summary": editorial_summary, "_best_person": best_person 
            }
            
        else:
            if not persons:
                return { "case": "no_person", "sub_case": "object_focus", "environment": env_tag, "editorial_tags": editorial_tags, "all_persons": [] }
            if "two persons talking" in composition_tags:
                case = "two_persons_general"
            elif smoothed_num_persons == 2: case = "two_speakers"
            else: case = "multiple_persons"
            # best_person = self._select_focus_person(persons, editorial_tags, frame)
            persons_to_pass = persons[:2] 

            return { 
                "case": case, "person": persons_to_pass, "all_persons": persons, 
                "track_id": [p.get("track_id") for p in persons_to_pass], 
                "bbox": [p.get("bbox") for p in persons_to_pass], 
                "editorial_tags": editorial_tags, "editorial_summary": editorial_summary,
            }
    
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
        elif num_persons == 1:
            return f"Class 1: 1 người - {env_str}"

        # --- NHÓM 3: 2 NGƯỜI NÓI (num_persons == 2) ---
        elif num_persons == 2:
            return f"Class 2: 2 người - {env_str}"

        # --- NHÓM 4: NHÓM NGƯỜI / ĐÔNG NGƯỜI (num_persons >= 3) ---
        else:
            return f"Class 3: Nhóm người - {env_str}"
    
    def _smooth_num_persons(self, num_persons_list: List[int], window_size: int = 5) -> List[int]:
        if len(num_persons_list) < window_size:
            return num_persons_list
        
        smoothed = []
        # Padding ở 2 đầu để giữ nguyên độ dài
        padded = [num_persons_list[0]] * (window_size // 2) + num_persons_list + [num_persons_list[-1]] * (window_size // 2)       
        for i in range(len(num_persons_list)):
            window = padded[i : i + window_size]
            smoothed.append(int(np.median(window)))
            
        return smoothed
    
    def _get_dominant_scene_class(self, scene_sample_results: list) -> str:
        """
        Kết luận Label cuối cùng cho Scene dựa trên cơ chế Bỏ phiếu có trọng số (Weighted Voting).
        """
        if not scene_sample_results:
            return "Class 5: Unknown"

        class_votes = {}
        total_confidence = 0.0

        for res in scene_sample_results:
            # 1. Lấy số người (đã được hàm analyze làm mượt bằng deque)
            num_persons = len(res.get("all_persons", []))
            
            # 2. Map số người + tags thành Class Label tạm thời
            class_label = self._map_frame_to_business_class(res.get("editorial_tags", {}), num_persons)

            weight = 0.5  # Điểm cơ bản
            best_person = res.get("_best_person")
            
            if best_person:
                if isinstance(best_person, dict):
                    weight = best_person.get("score", 0.5)
                    if best_person.get("face"): 
                        weight = min(weight * 1.2, 1.0) 
                elif isinstance(best_person, list) and len(best_person) > 0:
                    weight = max(p.get("score", 0.5) for p in best_person)
                    if any(p.get("face") for p in best_person): 
                        weight = min(weight * 1.2, 1.0)

            # 4. Cộng dồn phiếu bầu cho Class đó
            class_votes[class_label] = class_votes.get(class_label, 0.0) + weight
            total_confidence += weight

        # 5. Tìm Class có tổng trọng số cao nhất (Argmax)
        if not class_votes:
            return "Class 5: Unknown"
            
        dominant_class = max(class_votes, key=class_votes.get)
        dominant_score = class_votes[dominant_class]
        
        # 6. Kiểm tra độ ổn định (Stability Check) - Giống như ngưỡng Activation
        # Nếu class thắng cuộc không chiếm ít nhất 50% tổng "niềm tin", coi như scene hỗn loạn
        stability_ratio = dominant_score / total_confidence if total_confidence > 0 else 0
        
        if stability_ratio < 0.50: 
            return "Class 5: Unknown (Không ổn định)"
            
        return dominant_class

    def run_streaming(self, video_path: Path, total_frames: int, clips_info: Optional[List[Dict]] = None, json_output_dir: Optional[str] = None):
        if not clips_info:
            clips_info = [{"id": "full_video", "start_frame": 0, "end_frame": total_frames}]

        clips_focus = {clip["id"]: [] for clip in clips_info}
        min_start_frame = min(clip["start_frame"] for clip in clips_info)
        max_end_frame = max(clip["end_frame"] for clip in clips_info)
        
        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, min_start_frame)
        print(f"[Detect Range] Frame {min_start_frame} → {max_end_frame}")       
        for clip in clips_info:
            clip_id = clip["id"]
            raw_scenes = clip.get("scenes", []) or [{"shot_id": 0, "start_frame": clip["start_frame"], "end_frame": clip["end_frame"]}]
            
            for scene in raw_scenes:
                scene_id = scene.get("scene_id", scene.get("shot_id", 0))
                start_frame = scene["start_frame"]
                end_frame = start_frame + 49
                
                self.person_count_history.clear()
                scene_length = end_frame - start_frame + 1
                num_groups = 5  
                scene_classifier_frames = [start_frame] 
                group_size = scene_length // num_groups
                for i in range(num_groups):
                    group_start = start_frame + i * group_size
                    group_end = group_start + group_size - 1
                    middle_frame = (group_start + group_end) // 2
                    scene_classifier_frames.append(middle_frame)
                
                scene_classifier_frames.append(end_frame)  
                scene_classifier_frames = sorted(list(set(scene_classifier_frames)))
                
                print(f"  [Scene {scene_id}] YOLO: {scene_length} frames | Scene Classifier: {len(scene_classifier_frames)} frames")
                print(f"    → Scene Classifier frames: {scene_classifier_frames}")
                person_frames = range(start_frame, end_frame + 1)
                scene_sample_results = []
                cached_editorial_tags = None
                cached_editorial_summary = ""
                
                for target_frame in tqdm(person_frames, desc=f"Scene {scene_id}", leave=False):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                    ret, frame = cap.read()
                    if not ret: continue
                    results = self.model.track(frame, persist=False, tracker=self.tracker, classes=[0], 
                                            conf=self.conf, iou=0.45, verbose=False)
                    detections = []
                    if results[0].boxes is not None:
                        for box in results[0].boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                            detections.append({
                                "track_id": int(box.id.item()) if box.id is not None else None,
                                "bbox": [x1, y1, x2, y2], "score": float(box.conf.item())
                            })
                    if target_frame in scene_classifier_frames:
                        cached_editorial_tags = self.scene_classifier.get_tags(frame)
                        cached_editorial_summary = self.scene_classifier.get_editorial_summary(frame)
                    
                    focus_result = self.analyze(frame, detections, cached_editorial_tags, cached_editorial_summary)
                    
                    if focus_result:
                        num_persons = len(focus_result["all_persons"])
                        focus_result["business_class"] = self._map_frame_to_business_class( focus_result["editorial_tags"], num_persons )
                        focus_result["frame"] = target_frame
                        scene_sample_results.append(focus_result)
                
                # Tổng hợp kết quả scene
                if scene_sample_results:
                    dominant_class = self._get_dominant_scene_class(scene_sample_results)
                    scene_summary = { "scene_id": scene_id, "clip_id": clip_id, "start_frame": start_frame, "end_frame": end_frame, "scene_class": dominant_class, "total_frames_analyzed": len(scene_sample_results), "scene_classifier_frames": scene_classifier_frames }
                    clips_focus[clip_id].append(scene_summary)
                    
                    if json_output_dir:
                        self._export_scene_json_immediately(scene_summary, json_output_dir, video_path.stem)
        
        cap.release()
        self.face_detector.close()
        return clips_focus