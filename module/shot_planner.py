# module/shot_planner.py
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class CropRegion:
    """Vùng crop 9:16 từ frame 16:9"""
    x1: int
    y1: int
    x2: int
    y2: int
    strategy: str
    confidence: float


class ShotPlanner:
    def __init__( self, frame_width: int, frame_height: int, target_aspect: float = 9/16, min_shot_duration: int = 15, dual_threshold: float = 0.85, small_bbox_threshold: float = 0.20, enable_visualization: bool = True ):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.target_aspect = target_aspect
        self.min_shot_duration = min_shot_duration
        self.dual_threshold = dual_threshold
        self.small_bbox_threshold = small_bbox_threshold
        self.enable_visualization = enable_visualization
        
        # Tính kích thước crop 9:16
        self.crop_width = int(frame_height * target_aspect)
        self.crop_height = frame_height
        
        print(f"  [ShotPlanner] Frame: {frame_width}x{frame_height} → Crop: {self.crop_width}x{self.crop_height}")
    
    def plan_crop(self, focus_result: Dict) -> CropRegion:
        """Lập kế hoạch crop cho 1 frame"""
        case = focus_result.get("case", "unknown")
        if case == "no_person" or case not in [
            "single_person_close_up",
            "single_person_medium",
            "single_person_wide",
            "two_hosts_interview",
            "two_persons_general",
            "multiple_persons",
        ]: return self._strategy_center_crop(focus_result)
        elif case in [
            "single_person_close_up",
            "single_person_medium",
            "single_person_wide",
        ] or case not in ["two_hosts_interview", "two_persons_general"]: return self._strategy_subject_tracking(focus_result)
        else: return self._strategy_dual_subject(focus_result)
    
    def _strategy_center_crop(self, focus_result: Dict) -> CropRegion:
        """Strategy 1: Center crop"""
        x_center = self.frame_width // 2
        x1 = x_center - self.crop_width // 2
        x2 = x1 + self.crop_width
        
        return CropRegion( x1=x1, y1=0, x2=x2, y2=self.crop_height, strategy="center_crop", confidence=0.5 )
    def _strategy_subject_tracking(self, focus_result: Dict) -> CropRegion:
        """
        Strategy 2: Subject tracking
        Crop theo subject chính
        """
        person = focus_result.get("person")
        if isinstance(person, list):
            if not person: return self._strategy_center_crop(focus_result)
            # Chọn người có bbox lớn hơn (gần camera hơn)
            person = max(person, key=lambda p: (p["bbox"][2] - p["bbox"][0]) * (p["bbox"][3] - p["bbox"][1]))
        if not person: return self._strategy_center_crop(focus_result)       
        bbox = person["bbox"]
        x1_p, y1_p, x2_p, y2_p = bbox
        person_cx = (x1_p + x2_p) / 2
        
        # Tính vị trí crop để person ở giữa
        x1_crop = int(person_cx - self.crop_width / 2)
        x1_crop = max(0, min(x1_crop, self.frame_width - self.crop_width))
        x2_crop = x1_crop + self.crop_width
        
        # Confidence dựa trên diện tích
        person_area = (x2_p - x1_p) * (y2_p - y1_p)
        frame_area = self.frame_width * self.frame_height
        area_ratio = person_area / frame_area
        confidence = min(area_ratio * 3, 1.0)
        
        return CropRegion( x1=x1_crop, y1=0, x2=x2_crop, y2=self.crop_height, strategy="subject_tracking", confidence=confidence )
    
    def _strategy_dual_subject(self, focus_result: Dict) -> CropRegion:
        """
        Strategy 3: Dual subject
        - Nếu 2 người gần nhau → crop rộng giữ cả 2
        - Nếu 2 người xa nhau → fallback về subject_tracking với người lớn hơn
        """
        persons = focus_result.get("person")
        if not isinstance(persons, list) or len(persons) < 2: return self._strategy_subject_tracking(focus_result)
        p1, p2 = persons[0], persons[1]
        bbox1 = p1["bbox"]
        bbox2 = p2["bbox"]
        
        # Tính khoảng cách giữa 2 người
        cx1 = (bbox1[0] + bbox1[2]) / 2
        cx2 = (bbox2[0] + bbox2[2]) / 2
        distance = abs(cx1 - cx2)
        
        # Nếu khoảng cách < crop_width → giữ cả 2
        if distance < self.crop_width * 0.8:
            center_x = (cx1 + cx2) / 2
            x1_crop = int(center_x - self.crop_width / 2)
            x1_crop = max(0, min(x1_crop, self.frame_width - self.crop_width))
            x2_crop = x1_crop + self.crop_width
            
            return CropRegion( x1=x1_crop, y1=0, x2=x2_crop, y2=self.crop_height, strategy="dual_subject", confidence=0.9 )
        else:
            # ✅ FIX: 2 người quá xa → chọn người LỚN HƠN (gần camera hơn)
            # Tạo focus_result "giả" với single person để tránh crash
            larger_person = max(persons, key=lambda p: (p["bbox"][2] - p["bbox"][0]) * (p["bbox"][3] - p["bbox"][1]))
            
            single_focus = { **focus_result, "person": larger_person, "track_id": larger_person["track_id"], "bbox": larger_person["bbox"] }
            return self._strategy_subject_tracking(single_focus)
    
    def run(self, focus_data: List[Dict]) -> List[Dict]:
        """Lập kế hoạch shot cho toàn bộ clip"""
        timeline = []
        for frame_data in focus_data:
            frame_id = frame_data.get("frame", 0)
            crop = self.plan_crop(frame_data)       
            timeline_entry = { "frame": frame_id, "crop": { "x1": crop.x1, "y1": crop.y1, "x2": crop.x2, "y2": crop.y2 }, "strategy": crop.strategy, "confidence": crop.confidence, "focus_case": frame_data.get("case", "unknown") }
            timeline.append(timeline_entry)
        
        return timeline
    
    def visualize(self, frame: np.ndarray, crop: CropRegion, focus_result: Dict) -> np.ndarray:
        """Vẽ visualization lên frame"""
        if not self.enable_visualization:
            return frame
        
        frame_vis = frame.copy()
        
        # Vẽ crop region (dashed)
        self._draw_dashed_rect( frame_vis, (crop.x1, crop.y1), (crop.x2, crop.y2), color=(255, 255, 0), thickness=2, dash_length=10 )
        # Vẽ subject bbox (solid)
        person = focus_result.get("person")
        if person:
            if isinstance(person, list):
                for p in person:
                    bbox = p["bbox"]
                    cv2.rectangle(frame_vis, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
            else:
                bbox = person["bbox"]
                cv2.rectangle(frame_vis, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
        
        # Strategy label
        strategy_text = f"Strategy: {crop.strategy} ({crop.confidence:.2f})"
        cv2.putText( frame_vis, strategy_text, (crop.x1 + 10, crop.y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2 )
        return frame_vis
    
    def _draw_dashed_rect( self, img: np.ndarray, pt1: Tuple[int, int], pt2: Tuple[int, int], color: Tuple[int, int, int], thickness: int, dash_length: int ):
        """Vẽ rectangle với nét đứt"""
        x1, y1 = pt1
        x2, y2 = pt2
        
        lines = [ ((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1)) ]
        
        for start, end in lines: self._draw_dashed_line(img, start, end, color, thickness, dash_length)
    
    def _draw_dashed_line( self, img: np.ndarray, pt1: Tuple[int, int], pt2: Tuple[int, int], color: Tuple[int, int, int], thickness: int, dash_length: int ):
        dist = np.linalg.norm(np.array(pt2) - np.array(pt1))
        if dist == 0: return
        num_dashes = int(dist / dash_length)
        
        for i in range(num_dashes):
            start_frac = i / num_dashes
            end_frac = min((i + 0.5) / num_dashes, 1.0)
            
            start_pt = ( int(pt1[0] + (pt2[0] - pt1[0]) * start_frac), int(pt1[1] + (pt2[1] - pt1[1]) * start_frac) )
            end_pt = ( int(pt1[0] + (pt2[0] - pt1[0]) * end_frac), int(pt1[1] + (pt2[1] - pt1[1]) * end_frac) )
            cv2.line(img, start_pt, end_pt, color, thickness)