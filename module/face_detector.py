# module/face_detector.py - Version mới dùng Tasks API
import cv2
import numpy as np
from typing import List, Dict
import mediapipe as mp


class FaceDetector:
    def __init__(
        self,
        model_selection: int = 1,
        min_detection_confidence: float = 0.5
    ):
        """
        Args:
            model_selection: 0 = short-range, 1 = full-range
            min_detection_confidence: Ngưỡng confidence (0-1)
        """
        # ✅ Dùng Tasks API mới
        BaseOptions = mp.tasks.BaseOptions
        FaceDetectorMp = mp.tasks.vision.FaceDetector
        FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
        VisionRunningMode = mp.tasks.vision.RunningMode
        
        # Download model nếu chưa có
        import urllib.request
        from pathlib import Path
        
        model_path = Path("weights/blaze_face_short_range.tflite")
        if not model_path.exists():
            model_path.parent.mkdir(parents=True, exist_ok=True)
            url = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
            print(f"  [FaceDetector] Downloading model to {model_path}...")
            urllib.request.urlretrieve(url, str(model_path))
        
        options = FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=VisionRunningMode.IMAGE,
            min_detection_confidence=min_detection_confidence
        )
        
        self.detector = FaceDetectorMp.create_from_options(options)
        
        self.RIGHT_EYE = 0
        self.LEFT_EYE = 1
        self.NOSE_TIP = 2
        self.MOUTH_CENTER = 3
        self.RIGHT_EAR = 4
        self.LEFT_EAR = 5
    
    def detect(self, frame: np.ndarray) -> List[Dict]:
        """Detect faces trong frame"""
        h, w = frame.shape[:2]
        
        # Convert BGR → RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Detect
        result = self.detector.detect(mp_image)
        
        faces = []
        if not result.detections:
            return faces
        
        for detection in result.detections:
            # Extract bbox
            bbox = detection.bounding_box
            x1 = bbox.origin_x
            y1 = bbox.origin_y
            x2 = x1 + bbox.width
            y2 = y1 + bbox.height
            
            # Clamp
            x1 = max(0, min(x1, w))
            y1 = max(0, min(y1, h))
            x2 = max(0, min(x2, w))
            y2 = max(0, min(y2, h))
            
            # Extract keypoints
            keypoints = {}
            kp_names = ["right_eye", "left_eye", "nose_tip", 
                        "mouth_center", "right_ear", "left_ear"]
            
            for i, kp in enumerate(detection.keypoints):
                kx = int(kp.x * w)
                ky = int(kp.y * h)
                keypoints[kp_names[i]] = (kx, ky)
            
            # Calculate direction
            direction = self._calculate_direction(keypoints)
            
            # Face size ratio
            face_area = (x2 - x1) * (y2 - y1)
            frame_area = w * h
            face_size_ratio = face_area / frame_area
            
            faces.append({
                "bbox": [x1, y1, x2, y2],
                "confidence": detection.categories[0].score,
                "keypoints": keypoints,
                "direction": direction,
                "face_size_ratio": face_size_ratio
            })
        
        return faces
    
    def _calculate_direction(self, keypoints: Dict) -> str:
        """Tính hướng face"""
        if not all(k in keypoints for k in ["right_eye", "left_eye", "right_ear", "left_ear"]):
            return "unknown"
        
        re_x, _ = keypoints["right_eye"]
        le_x, _ = keypoints["left_eye"]
        rear_x, _ = keypoints["right_ear"]
        lear_x, _ = keypoints["left_ear"]
        
        right_side = abs(re_x - rear_x)
        left_side = abs(le_x - lear_x)
        
        if left_side == 0 or right_side == 0:
            return "unknown"
        
        ratio = right_side / left_side
        
        if ratio < 0.7:
            return "right"
        elif ratio > 1.3:
            return "left"
        else:
            return "front"
    
    def match_faces_to_persons(self, faces: List[Dict], persons: List[Dict]) -> List[Dict]:
        """Match faces với persons dựa trên IoU"""
        enriched_persons = []
        
        for person in persons:
            person_bbox = person["bbox"]
            best_face = None
            best_iou = 0
            
            for face in faces:
                iou = self._calculate_iou(person_bbox, face["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_face = face
            
            person_with_face = person.copy()
            if best_iou > 0.3:
                person_with_face["face"] = best_face
            else:
                person_with_face["face"] = None
            
            enriched_persons.append(person_with_face)
        
        return enriched_persons
    
    def _calculate_iou(self, bbox1: List[int], bbox2: List[int]) -> float:
        """Tính IoU giữa 2 bboxes"""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    
    def close(self):
        """Release resources"""
        self.detector.close()