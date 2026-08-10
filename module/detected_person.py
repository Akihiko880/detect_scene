# module/focus_analyzer.py
import json

import cv2
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO
from typing import List, Dict, Optional
from collections import deque 
from module.scene_aggregator import SceneAggregator
from module.scene_classifier import SceneClassifier
import numpy as np

class HumanDetection:
    def __init__(self, weight="weights/yolo11x.pt", conf=0.80, tracker="botsort.yaml"):
        self.model = YOLO(weight)
        self.conf = conf
        self.tracker = tracker
        self.scene_classifier = SceneClassifier()
        self.scene_aggregator = SceneAggregator(stability_threshold=0.65)
        self.person_count_history = deque(maxlen=5)
        self.MIN_SINGLE_PERSON_AREA = 0.04
        self.MIN_PAIR_PERSON_AREA = 0.025
        self.min_scene_len = 50
    def _compute_bbox_area_ratio(self, bbox, frame_w, frame_h) -> float:
        """Tính tỉ lệ diện tích bbox so với toàn bộ frame"""
        x1, y1, x2, y2 = bbox
        bbox_w = max(0, x2 - x1)
        bbox_h = max(0, y2 - y1)
        return (bbox_w * bbox_h) / (frame_w * frame_h + 1e-6)
    
    def analyze(self, frame, persons, cached_editorial_tags: Optional[Dict] = None, cached_editorial_summary: str = ""):
        frame_h, frame_w = frame.shape[:2]
        current_raw_count = len(persons)
        self.person_count_history.append(current_raw_count)
        smoothed_num_persons = int(np.median(list(self.person_count_history)))

        all_persons_info = [{"bbox": p.get("bbox"), "score": p.get("score")} for p in persons]

        if cached_editorial_tags is not None:
            editorial_tags = cached_editorial_tags
            editorial_summary = cached_editorial_summary
        else:
            editorial_tags = self.scene_classifier.get_tags(frame)
            editorial_summary = self.scene_classifier.get_editorial_summary(frame)

        composition_tags = editorial_tags.get("composition", [])
        env_tag = editorial_tags.get("environment", "indoor")

        # --- TRƯỜNG HỢP KHÔNG CÓ NGƯỜI ---
        if smoothed_num_persons == 0:
            if "graphic display" in composition_tags or "documents" in composition_tags:
                sub_case = "presentation_or_text"
            elif "landscape" in composition_tags: 
                sub_case = "scenery_architecture"
            else: 
                sub_case = "object_focus"
            return { "case": "no_person", "sub_case": sub_case, "environment": env_tag, "editorial_tags": editorial_tags, "detected_person_count": current_raw_count, "all_persons": all_persons_info }

        # --- TRƯỜNG HỢP 1 NGƯỜI ---
        if smoothed_num_persons == 1:
            best_person = persons[0] if persons else None
            if not best_person:
                return { "case": "no_person", "environment": env_tag, "editorial_tags": editorial_tags, "detected_person_count": current_raw_count, "all_persons": all_persons_info }

            area_ratio = self._compute_bbox_area_ratio(best_person["bbox"], frame_w, frame_h)
            if area_ratio < self.MIN_SINGLE_PERSON_AREA:
                return { 
                    "case": "no_person", "sub_case": "person_too_small_for_crop", "environment": env_tag, 
                    "editorial_tags": editorial_tags, "detected_person_count": current_raw_count, "all_persons": all_persons_info,
                    "debug_info": f"Single person area {area_ratio:.4f} < {self.MIN_SINGLE_PERSON_AREA}"
                }
            return { "case": "one_person", "environment": env_tag, "person": best_person, "all_persons": all_persons_info, "editorial_tags": editorial_tags, "editorial_summary": editorial_summary, "_best_person": best_person, "detected_person_count": current_raw_count }

        elif smoothed_num_persons == 2:
            if not persons:
                return { "case": "no_person", "sub_case": "object_focus", "environment": env_tag, "editorial_tags": editorial_tags, "detected_person_count": current_raw_count, "all_persons": all_persons_info }

            # Sắp xếp người theo diện tích bbox giảm dần (ưu tiên người to nhất)
            persons_sorted = sorted(persons, key=lambda p: self._compute_bbox_area_ratio(p["bbox"], frame_w, frame_h), reverse=True)

            p1_ratio = self._compute_bbox_area_ratio(persons_sorted[0]["bbox"], frame_w, frame_h)
            p2_ratio = self._compute_bbox_area_ratio(persons_sorted[1]["bbox"], frame_w, frame_h) if len(persons_sorted) > 1 else 0.0

            # 1. Cả 2 đều quá nhỏ cho một cặp đôi
            if p1_ratio < self.MIN_PAIR_PERSON_AREA and p2_ratio < self.MIN_PAIR_PERSON_AREA:
                return { 
                    "case": "no_person", "sub_case": "persons_too_small_for_crop", "environment": env_tag, 
                    "editorial_tags": editorial_tags, "detected_person_count": current_raw_count, "all_persons": all_persons_info,
                    "debug_info": f"Both persons area ({p1_ratio:.4f}, {p2_ratio:.4f}) < {self.MIN_PAIR_PERSON_AREA}"
                }
            # 2. Người thứ 2 quá nhỏ, thử hạ cấp xuống 1 người
            elif p2_ratio < self.MIN_PAIR_PERSON_AREA:
                # ---> FIX: KIỂM TRA PHỤ: Người to nhất (p1) có đủ lớn để đứng 1 mình không?
                if p1_ratio < self.MIN_SINGLE_PERSON_AREA:
                    return { 
                        "case": "no_person", "sub_case": "persons_too_small_for_crop", "environment": env_tag, 
                        "editorial_tags": editorial_tags, "detected_person_count": current_raw_count, "all_persons": all_persons_info,
                        "debug_info": f"Degraded to 1 person, but P1 area {p1_ratio:.4f} is still < MIN_SINGLE ({self.MIN_SINGLE_PERSON_AREA})"
                    }
                # Nếu p1 đủ lớn, mới chính thức hạ cấp
                return { 
                    "case": "one_person", "environment": env_tag, "person": persons_sorted[0], 
                    "all_persons": all_persons_info, "editorial_tags": editorial_tags, 
                    "editorial_summary": editorial_summary, "_best_person": persons_sorted[0], 
                    "detected_person_count": current_raw_count,
                    "debug_info": f"Degraded to one_person. P2 area {p2_ratio:.4f} < {self.MIN_PAIR_PERSON_AREA}, but P1 is valid ({p1_ratio:.4f})"
                }
            # 3. Cả 2 đều đủ lớn
            else:
                if ( "two persons talking" in composition_tags or "interview" in composition_tags ): case = "two_speakers"
                else: case = "two_persons_general"
                return { 
                    "case": case, "person": persons_sorted[:2], "all_persons": all_persons_info, 
                    "editorial_tags": editorial_tags, "editorial_summary": editorial_summary, "detected_person_count": current_raw_count 
                }

        else:
            if not persons:
                return { "case": "no_person", "sub_case": "object_focus", "environment": env_tag, "editorial_tags": editorial_tags, "detected_person_count": current_raw_count, "all_persons": all_persons_info }

            # Sắp xếp người theo diện tích bbox giảm dần (ưu tiên người to nhất)
            persons_sorted = sorted(persons, key=lambda p: self._compute_bbox_area_ratio(p["bbox"], frame_w, frame_h), reverse=True)

            p1_ratio = self._compute_bbox_area_ratio(persons_sorted[0]["bbox"], frame_w, frame_h)
            p2_ratio = self._compute_bbox_area_ratio(persons_sorted[1]["bbox"], frame_w, frame_h) if len(persons_sorted) > 1 else 0.0

            # Kiểm tra phụ: Ngay cả người to nhất cũng không đủ lớn để crop 1 người?
            if p1_ratio < self.MIN_SINGLE_PERSON_AREA:
                return { 
                    "case": "no_person", "sub_case": "crowd_too_far", "environment": env_tag, 
                    "editorial_tags": editorial_tags, "detected_person_count": current_raw_count, "all_persons": all_persons_info,
                    "debug_info": f"Largest person in crowd has area {p1_ratio:.4f} < {self.MIN_SINGLE_PERSON_AREA}"
                }

            # Nếu đám đông có người đủ lớn, nhưng người thứ 2 không đủ lớn để tạo thành cặp đôi đẹp
            if p2_ratio < self.MIN_PAIR_PERSON_AREA:
                # Hạ cấp đám đông xuống còn focus vào 1 người to nhất
                return { 
                    "case": "one_person", "environment": env_tag, "person": persons_sorted[0], 
                    "all_persons": all_persons_info, "editorial_tags": editorial_tags, 
                    "editorial_summary": editorial_summary, "_best_person": persons_sorted[0], 
                    "detected_person_count": current_raw_count,
                    "debug_info": f"Crowd degraded to one_person. P2 area {p2_ratio:.4f} < {self.MIN_PAIR_PERSON_AREA}"
                }

            # Đám đông có ít nhất 2 người đủ lớn để tạo thành trọng tâm
            case = "multiple_persons"
            return { 
                "case": case, "person": persons_sorted[:2], "all_persons": all_persons_info, 
                "editorial_tags": editorial_tags, "editorial_summary": editorial_summary, 
                "detected_person_count": current_raw_count 
            }
                
    def run_streaming(self, video_path: Path, total_frames: int, clips_info: Optional[List[Dict]] = None, json_output_dir: Optional[str] = None):
        if not clips_info: 
            clips_info = [{"id": "full_video", "start_frame": 0, "end_frame": total_frames}]
        
        clips_focus = {clip["id"]: [] for clip in clips_info}
        min_start_frame = min(clip["start_frame"] for clip in clips_info)
        max_end_frame = max(clip["end_frame"] for clip in clips_info)

        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, min_start_frame)
        print(f"[Detect Range] Frame {min_start_frame} → {max_end_frame}")
        
        num_groups = 5
        for clip in clips_info:
            clip_id = clip["id"]
            raw_scenes = clip.get("scenes", []) or [{"shot_id": 0, "start_frame": clip["start_frame"], "end_frame": clip["end_frame"]}]
            
            for scene in raw_scenes:
                scene_id = scene.get("scene_id", scene.get("shot_id", 0))
                start_frame = scene["start_frame"]
                end_frame = scene["end_frame"] 
                if start_frame > end_frame: continue

                self.person_count_history.clear()
                scene_length = end_frame - start_frame + 1
                if scene_length > self.min_scene_len:
                    print(f"scene {scene_id} này có số lượng frames > 50")
                    scene_classifier_frames = [start_frame]
                    group_size = scene_length // num_groups
                    scene_length = scene["start_frame"] + 50
                    for i in range(num_groups):
                        group_start = start_frame + i * group_size
                        group_end = group_start + group_size - 1
                        middle_frame = (group_start + group_end) // 2
                        scene_classifier_frames.append(middle_frame)
                    scene_classifier_frames.append(end_frame)
                    scene_classifier_frames = sorted(list(set(scene_classifier_frames)))
                else: 
                    print(f"scene {scene_id} này có số lượng frames < 50; cụ thể là {scene_length} frames")
                    scene_classifier_frames = list(range(start_frame,end_frame))
                print(f"  [Scene {scene_id}] YOLO: {scene_length} frames | Scene Classifier: {len(scene_classifier_frames)} frames")
                
                person_frames = range(start_frame, end_frame + 1)
                scene_sample_results = []
                cached_editorial_tags = None
                cached_editorial_summary = ""

                for target_frame in tqdm(person_frames, desc=f"Scene {scene_id}", leave=False):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                    ret, frame = cap.read()
                    if not ret: continue
                    results = self.model.track(frame, persist=False, tracker=self.tracker, classes=[0], conf=self.conf, iou=0.45, verbose=False)
                    detections = []
                    if results[0].boxes is not None:
                        for box in results[0].boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                            detections.append({ "bbox": [x1, y1, x2, y2], "score": float(box.conf.item()) })
                    if target_frame in scene_classifier_frames:
                        cached_editorial_tags = self.scene_classifier.get_tags(frame)
                        cached_editorial_summary = self.scene_classifier.get_editorial_summary(frame)

                    frame_result = self.analyze(frame, detections, cached_editorial_tags, cached_editorial_summary)
                    frame_result["frame_number"] = target_frame
                    scene_sample_results.append(frame_result)

                if scene_sample_results:
                    scene_summary = self.scene_aggregator.aggregate(scene_sample_results)
                    scene_summary["scene_id"] = scene_id
                    scene_summary["clip_id"] = clip_id
                    scene_summary["start_frame"] = start_frame
                    scene_summary["end_frame"] = end_frame
                    scene_summary["scene_classifier_frames"] = scene_classifier_frames
                    clips_focus[clip_id].append(scene_summary)
                
                # print(scene_sample_results)
                if scene_sample_results:
                    final_label = scene_summary.get("scene_class", "Unknown")
                    confidence = scene_summary.get("confidence", 0.0)
                    total_frames = len(scene_sample_results)
                    
                    # In ra log gọn gàng, dễ đọc
                    tqdm.write(f"\n✅ [Scene {scene_id} Done] Frames: {total_frames} | Label: {final_label} | Conf: {confidence:.2f}")
                else:
                    tqdm.write(f"\n⚠️ [Scene {scene_id}] Không có frame nào được xử lý (scene_sample_results rỗng).")
                
                if json_output_dir and scene_sample_results:
                    export_dir = Path(json_output_dir)
                    export_dir.mkdir(parents=True, exist_ok=True)
                    
                    # Đặt tên file: ten_video_clipID_sceneID_frames.json
                    safe_video_name = video_path.stem # Ví dụ: video_001
                    filename = f"{safe_video_name}_{clip_id}_scene_{scene_id}_frames.json"
                    filepath = export_dir / filename
                    
                    with open(filepath, "w", encoding="utf-8") as f:
                        json.dump(scene_sample_results, f, ensure_ascii=False, indent=2)
                    
                    # In log gọn gàng bằng tqdm.write để không bị đè lên progress bar
                    final_label = scene_summary.get("scene_class", "Unknown")
                    tqdm.write(f"[Scene {scene_id}] Đã lưu {len(scene_sample_results)} frames → {filename} | Label: {final_label}")

        cap.release()
        return clips_focus
