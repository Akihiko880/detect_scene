# module/focus_analyzer.py
import math
import cv2
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO
from typing import List, Dict, Optional


class FocusAnalyzer:
    def __init__(self, weight="weights/yolo11x.pt", conf=0.35, tracker="botsort.yaml"):
        self.model = YOLO(weight)
        self.conf = conf
        self.tracker = tracker

    def analyze(self, frame, persons):
        h, w = frame.shape[:2]
        cx_frame = w / 2
        cy_frame = h / 2
        if not persons: return None

        best = None
        best_score = -1

        for person in persons:
            x1, y1, x2, y2 = person["bbox"]
            area = (x2 - x1) * (y2 - y1)
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            distance = math.sqrt((cx - cx_frame) ** 2 + (cy - cy_frame) ** 2)
            max_distance = math.sqrt(cx_frame ** 2 + cy_frame ** 2)
            center_score = 1 - distance / max_distance
            score = (area * 0.6 + center_score * 100000 * 0.4)

            if score > best_score:
                best_score = score
                best = person
        
        return {"person": best, "track_id": best["track_id"], "bbox": best["bbox"], "score": best_score}

    def run_streaming(self, video_path: Path, fps: float, total_frames: int, 
                      clips_info: Optional[List[Dict]] = None):
        """
        STREAMING MODE: Chỉ detect frames trong clips (tối ưu thời gian)
        
        Args:
            video_path: Đường dẫn video
            fps: FPS của video
            total_frames: Tổng số frame
            clips_info: Danh sách clips cần xử lý
                [{"id": "clip_001", "start_frame": 0, "end_frame": 375}, ...]
        """
        cv2.namedWindow("Focus Analyzer", cv2.WINDOW_NORMAL)
        delay = max(1, int(1000 / fps))
        
        # Nếu không có clips info → xử lý toàn bộ video
        if not clips_info:
            clips_info = [{"id": "full_video", "start_frame": 0, "end_frame": total_frames}]
        
        # Tạo dict để lưu kết quả theo clip
        clips_focus = {clip["id"]: [] for clip in clips_info}
        
        # TÌM RANGE CẦN DETECT
        min_start_frame = min(clip["start_frame"] for clip in clips_info)
        max_end_frame = max(clip["end_frame"] for clip in clips_info)
        
        print(f"  [Detect Range] Frame {min_start_frame} → {max_end_frame} "
              f"(bỏ qua {min_start_frame} frames đầu, {total_frames - max_end_frame} frames cuối)")
        
        # Mở video và seek đến min_start_frame
        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, min_start_frame)
        
        # Tạo set để check nhanh frame có thuộc clip nào không
        frame_to_clip = {}
        for clip in clips_info:
            for frame_id in range(clip["start_frame"], clip["end_frame"]):
                frame_to_clip[frame_id] = clip["id"]
        
        # Process từng frame trong range
        pbar = tqdm(
            range(min_start_frame, max_end_frame),
            desc=video_path.stem,
            total=max_end_frame - min_start_frame
        )
        
        for frame_id in pbar:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect frame này
            results = self.model.track(
                frame, persist=True, tracker=self.tracker,
                classes=[0], conf=self.conf, verbose=False
            )
            
            # Extract detections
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
            
            focus_result = self.analyze(frame, detections)
            
            # Vẽ bounding boxes
            for person in detections:
                x1, y1, x2, y2 = person["bbox"]
                color = (0, 255, 0)
                thick = 2
                
                if focus_result and person["track_id"] == focus_result["track_id"]:
                    color = (0, 0, 255)
                    thick = 4
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
                
                label = f'ID {person["track_id"]}'
                (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            if focus_result:
                focus_label = f'FOCUS -> ID {focus_result["track_id"]} (Score: {focus_result["score"]:.0f})'
                cv2.putText(frame, focus_label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                
                # Lưu kết quả vào clip tương ứng (nếu frame thuộc clip)
                if frame_id in frame_to_clip:
                    clip_id = frame_to_clip[frame_id]
                    focus_result["frame"] = frame_id
                    clips_focus[clip_id].append(focus_result)
            
            # Hiển thị frame
            cv2.imshow("Focus Analyzer", frame)
            key = cv2.waitKey(delay)
            if key == ord("q"):
                break
            elif key == ord("s"):
                cv2.waitKey(1)
        
        cap.release()
        cv2.destroyAllWindows()
        return clips_focus

    def run_batch(self, video_data: Dict):
        """
        BATCH MODE: Analyze frames đã có sẵn (không detect lại)
        """
        cv2.namedWindow("Focus Analyzer", cv2.WINDOW_NORMAL)
        fps = video_data.get("fps", 30)
        delay = max(1, int(1000 / fps))
        focus = []
        
        for frame_data in tqdm(video_data["frames"], desc="Analyzing"):
            frame = frame_data["image"].copy()
            detections = frame_data["detections"]
            
            focus_result = self.analyze(frame, detections)
            
            # Vẽ bounding boxes
            for person in detections:
                x1, y1, x2, y2 = person["bbox"]
                color = (0, 255, 0)
                thick = 2
                
                if focus_result and person["track_id"] == focus_result["track_id"]:
                    color = (0, 0, 255)
                    thick = 4
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
                
                label = f'ID {person["track_id"]}'
                (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            if focus_result:
                focus_label = f'FOCUS -> ID {focus_result["track_id"]} (Score: {focus_result["score"]:.0f})'
                cv2.putText(frame, focus_label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                
                focus_result["frame"] = frame_data["frame"]
                focus.append(focus_result)
            
            cv2.imshow("Focus Analyzer", frame)
            key = cv2.waitKey(delay)
            if key == ord("q"):
                break
            elif key == ord("s"):
                cv2.waitKey(1)
        
        cv2.destroyAllWindows()
        return focus