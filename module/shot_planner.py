# module/shot_planner.py
import math
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from collections import defaultdict


@dataclass
class SubjectScore:
    """Điểm chi tiết của một subject"""
    track_id: int
    area_score: float = 0.0        # 0.35 - Diện tích bbox
    center_score: float = 0.0      # 0.05 - Gần giữa màn hình
    temporal_score: float = 0.0    # 0.15 - Liên tục theo thời gian
    face_score: float = 0.0        # 0.15 - Chất lượng face (预留)
    motion_score: float = 0.0      # 0.10 - Đang chuyển động (预留)
    saliency_score: float = 0.0    # 0.10 - Vùng nổi bật (预留)
    speaking_score: float = 0.0    # 0.25 - Đang nói (预留)
    
    # Trọng số mặc định (có thể override)
    weights: Dict[str, float] = field(default_factory=lambda: { "area": 0.35, "center": 0.05, "temporal": 0.15, "face": 0.15, "motion": 0.10, "saliency": 0.10, "speaking": 0.25, })
    
    @property
    def final_score(self) -> float:
        """Tính tổng điểm có trọng số"""
        return ( self.weights["area"] * self.area_score + self.weights["center"] * self.center_score + self.weights["temporal"] * self.temporal_score + self.weights["face"] * self.face_score + self.weights["motion"] * self.motion_score + self.weights["saliency"] * self.saliency_score + self.weights["speaking"] * self.speaking_score )


@dataclass
class CropBox:
    """Crop box 9:16"""
    x1: int
    y1: int
    x2: int
    y2: int
    strategy: str  # "single", "dual", "group", "saliency", "center"
    
    @property
    def width(self): return self.x2 - self.x1
    
    @property
    def height(self): return self.y2 - self.y1
    
    @property
    def ratio(self): return self.width / self.height if self.height > 0 else 0
    
    def to_dict(self):
        return { "x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2, "strategy": self.strategy }


class SubjectScorer:
    """
    Tính điểm cho từng subject dựa trên nhiều feature.
    Hiện tại dùng: area, center, temporal.
    Dễ dàng mở rộng thêm: face, motion, saliency, speaking.
    """
    
    def __init__(self, frame_width: int, frame_height: int):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.frame_area = frame_width * frame_height
        
        # Track temporal: đếm số frame liên tục mỗi track_id xuất hiện
        self.track_history: Dict[int, int] = defaultdict(int)
        self.last_frame_tracks: Dict[int, int] = {}  # track_id -> last_frame_seen
        self.max_temporal = 30  # normalize: 30 frames liên tục = điểm tối đa
    
    def compute_area_score(self, bbox: List[int]) -> float:
        """
        Diện tích bbox / diện tích frame, normalize về [0, 1]
        """
        x1, y1, x2, y2 = bbox
        area = (x2 - x1) * (y2 - y1)
        # Normalize: 50% diện tích frame = điểm 1.0
        return min(1.0, area / (self.frame_area * 0.5))
    
    def compute_center_score(self, bbox: List[int]) -> float:
        """
        Khoảng cách từ tâm bbox đến tâm frame, normalize về [0, 1]
        """
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        
        frame_cx = self.frame_width / 2
        frame_cy = self.frame_height / 2
        
        distance = math.sqrt((cx - frame_cx) ** 2 + (cy - frame_cy) ** 2)
        max_distance = math.sqrt(frame_cx ** 2 + frame_cy ** 2)
        
        return 1 - (distance / max_distance)
    
    def compute_temporal_score(self, track_id: int, current_frame: int) -> float:
        """
        Đếm số frame liên tục track_id xuất hiện
        """
        # Nếu track_id không xuất hiện ở frame trước → reset
        if track_id not in self.last_frame_tracks:
            self.track_history[track_id] = 1
        else:
            last_frame = self.last_frame_tracks[track_id]
            if current_frame - last_frame <= 1:
                self.track_history[track_id] += 1
            else:
                self.track_history[track_id] = 1
        
        self.last_frame_tracks[track_id] = current_frame
        
        # Normalize về [0, 1]
        return min(1.0, self.track_history[track_id] / self.max_temporal)
    
    def score(self, person: Dict, current_frame: int) -> SubjectScore:
        """Tính điểm đầy đủ cho một person"""
        track_id = person["track_id"]
        bbox = person["bbox"]
        
        score = SubjectScore(track_id=track_id)
        score.area_score = self.compute_area_score(bbox)
        score.center_score = self.compute_center_score(bbox)
        score.temporal_score = self.compute_temporal_score(track_id, current_frame)
        
        # 预留: face_score, motion_score, saliency_score, speaking_score
        # Sẽ được fill bởi các module khác nếu có
        if "face_score" in person:
            score.face_score = person["face_score"]
        if "motion_score" in person:
            score.motion_score = person["motion_score"]
        if "saliency_score" in person:
            score.saliency_score = person["saliency_score"]
        if "speaking_score" in person:
            score.speaking_score = person["speaking_score"]
        
        return score


class CropComputer:
    """
    Tính toán crop box 9:16 dựa trên chiến lược
    """
    
    def __init__(self, frame_width: int, frame_height: int, target_ratio: float = 9/16):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.target_ratio = target_ratio  # 9:16 = 0.5625
    
    def _clamp(self, x1, y1, x2, y2) -> Tuple[int, int, int, int]:
        """Giữ crop box trong frame"""
        x1 = max(0, min(x1, self.frame_width))
        y1 = max(0, min(y1, self.frame_height))
        x2 = max(0, min(x2, self.frame_width))
        y2 = max(0, min(y2, self.frame_height))
        return int(x1), int(y1), int(x2), int(y2)
    
    def _fit_ratio(self, cx, cy, width, height) -> Tuple[int, int, int, int]:
        """
        Từ tâm (cx, cy) và kích thước mong muốn, 
        điều chỉnh để đúng tỉ lệ 9:16 và nằm trong frame
        """
        # Ưu tiên giữ height, tính width theo ratio
        if width / height > self.target_ratio:
            # Quá rộng → giảm width
            width = height * self.target_ratio
        else:
            # Quá cao → giảm height
            height = width / self.target_ratio
        
        x1 = cx - width / 2
        y1 = cy - height / 2
        x2 = cx + width / 2
        y2 = cy + height / 2
        
        # Clamp vào frame
        if x1 < 0:
            x2 -= x1
            x1 = 0
        if y1 < 0:
            y2 -= y1
            y1 = 0
        if x2 > self.frame_width:
            x1 -= (x2 - self.frame_width)
            x2 = self.frame_width
        if y2 > self.frame_height:
            y1 -= (y2 - self.frame_height)
            y2 = self.frame_height
        
        return self._clamp(x1, y1, x2, y2)
    
    def crop_single(self, bbox: List[int], padding: float = 0.3) -> CropBox:
        """
        Case 1: Crop theo 1 người
        padding: mở rộng thêm 30% quanh bbox
        """
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        
        # Mở rộng với padding
        crop_w = w * (1 + padding)
        crop_h = h * (1 + padding)
        
        # Điều chỉnh theo tỉ lệ 9:16
        rx, ry, rx2, ry2 = self._fit_ratio(cx, cy, crop_w, crop_h)
        return CropBox(rx, ry, rx2, ry2, strategy="single")
    
    def crop_dual(self, bbox1: List[int], bbox2: List[int], padding: float = 0.15) -> CropBox:
        """
        Case 3: Crop theo 2 người (2 MC)
        """
        # Bao bbox của cả 2 người
        x1 = min(bbox1[0], bbox2[0])
        y1 = min(bbox1[1], bbox2[1])
        x2 = max(bbox1[2], bbox2[2])
        y2 = max(bbox1[3], bbox2[3])
        
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        
        crop_w = w * (1 + padding)
        crop_h = h * (1 + padding)
        
        rx, ry, rx2, ry2 = self._fit_ratio(cx, cy, crop_w, crop_h)
        return CropBox(rx, ry, rx2, ry2, strategy="dual")
    
    def crop_group(self, bboxes: List[List[int]], padding: float = 0.1) -> CropBox:
        """
        Crop theo nhóm nhiều người
        """
        x1 = min(b[0] for b in bboxes)
        y1 = min(b[1] for b in bboxes)
        x2 = max(b[2] for b in bboxes)
        y2 = max(b[3] for b in bboxes)
        
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        
        crop_w = w * (1 + padding)
        crop_h = h * (1 + padding)
        
        rx, ry, rx2, ry2 = self._fit_ratio(cx, cy, crop_w, crop_h)
        return CropBox(rx, ry, rx2, ry2, strategy="group")
    
    def crop_center(self) -> CropBox:
        """
        Case 5 (fallback): Crop giữa frame
        """
        cx = self.frame_width / 2
        cy = self.frame_height / 2
        
        # Ưu tiên giữ toàn bộ height
        crop_h = self.frame_height
        crop_w = crop_h * self.target_ratio
        
        rx, ry, rx2, ry2 = self._fit_ratio(cx, cy, crop_w, crop_h)
        return CropBox(rx, ry, rx2, ry2, strategy="center")
    
    def crop_saliency(self, saliency_center: Tuple[float, float], saliency_size: Tuple[float, float]) -> CropBox:
        """
        Case 5: Crop theo vùng nổi bật (saliency)
        """
        cx, cy = saliency_center
        w, h = saliency_size
        
        rx, ry, rx2, ry2 = self._fit_ratio(cx, cy, w, h)
        return CropBox(rx, ry, rx2, ry2, strategy="saliency")


class ShotPlanner:
    """
    Lên kế hoạch crop theo SHOT (không phải frame) để tránh rung.
    Xử lý 5 case:
    - Case 1: 1 người nổi bật → crop đơn
    - Case 2: Nhiều người, 1 người trội → crop đơn
    - Case 3: 2 người điểm gần nhau → crop kép (zoom out)
    - Case 4: Bbox < 20% → không crop sát
    - Case 5: Không có người → saliency hoặc center
    """
    
    def __init__(self, frame_width: int = 1920, frame_height: int = 1080, min_shot_duration: int = 15, dual_threshold: float = 0.85, small_bbox_threshold: float = 0.20):
        """
        Args:
            frame_width, frame_height: Kích thước frame gốc
            min_shot_duration: Số frame tối thiểu để coi là 1 shot (tránh rung)
            dual_threshold: Nếu top2_score / top1_score > threshold → crop dual
            small_bbox_threshold: Nếu area < threshold → không crop sát (Case 4)
        """
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.min_shot_duration = min_shot_duration
        self.dual_threshold = dual_threshold
        self.small_bbox_threshold = small_bbox_threshold
        
        self.scorer = SubjectScorer(frame_width, frame_height)
        self.crop_computer = CropComputer(frame_width, frame_height)
        
        # Shot state
        self.current_shot_track: Optional[int] = None
        self.candidate_track: Optional[int] = None
        self.candidate_count: int = 0
        self.shot_scores: Dict[int, List[float]] = defaultdict(list)
    
    def _select_strategy(self, scores: List[SubjectScore], persons: Dict[int, Dict]) -> Tuple[str, CropBox]:
        """
        Chọn chiến lược crop dựa trên điểm số
        """
        if not scores:
            # Case 5: Không có người
            return "center", self.crop_computer.crop_center()
        
        # Sắp xếp theo điểm giảm dần
        sorted_scores = sorted(scores, key=lambda s: s.final_score, reverse=True)
        top1 = sorted_scores[0]
        
        # Case 4: Bbox quá nhỏ → không crop sát
        top1_person = persons[top1.track_id]
        top1_area_ratio = ((top1_person["bbox"][2] - top1_person["bbox"][0]) * 
                           (top1_person["bbox"][3] - top1_person["bbox"][1])) / \
                          (self.frame_width * self.frame_height)
        
        if top1_area_ratio < self.small_bbox_threshold:
            # Crop nhẹ, không sát
            return "single", self.crop_computer.crop_single( top1_person["bbox"], padding=0.8 )
        
        # Case 3: 2 người điểm gần nhau → crop dual
        if len(sorted_scores) >= 2:
            top2 = sorted_scores[1]
            if top2.final_score > 0 and (top2.final_score / top1.final_score) > self.dual_threshold:
                # Kiểm tra khoảng cách giữa 2 người
                bbox1 = persons[top1.track_id]["bbox"]
                bbox2 = persons[top2.track_id]["bbox"]
                distance = math.sqrt( ((bbox1[0] + bbox1[2]) / 2 - (bbox2[0] + bbox2[2]) / 2) ** 2 + ((bbox1[1] + bbox1[3]) / 2 - (bbox2[1] + bbox2[3]) / 2) ** 2 )
                # Nếu 2 người đủ gần để crop chung
                if distance < self.frame_width * 0.7:
                    return "dual", self.crop_computer.crop_dual(bbox1, bbox2)
        
        # Case 1 & 2: 1 người nổi bật
        return "single", self.crop_computer.crop_single(persons[top1.track_id]["bbox"])
    
    def _update_shot(self, top_track_id: int) -> Optional[int]:
        """
        Cập nhật shot hiện tại (logic temporal smoothing)
        """
        if self.current_shot_track is None:
            self.current_shot_track = top_track_id
            return self.current_shot_track
        
        if top_track_id == self.current_shot_track:
            # Vẫn cùng subject → reset candidate
            self.candidate_track = None
            self.candidate_count = 0
            return self.current_shot_track
        
        # Subject khác → bắt đầu đếm candidate
        if self.candidate_track != top_track_id:
            self.candidate_track = top_track_id
            self.candidate_count = 1
        else:
            self.candidate_count += 1
        
        # Nếu candidate đủ duration → chuyển shot
        if self.candidate_count >= self.min_shot_duration:
            self.current_shot_track = self.candidate_track
            self.candidate_track = None
            self.candidate_count = 0
        
        return self.current_shot_track
    
    def run(self, focus_list: List[Dict]) -> List[Dict]:
        """
        Input: focus_list từ FocusAnalyzer
        Output: timeline với crop box cho từng frame
        """
        if not focus_list:
            return []
        
        # Lấy frame size từ bbox đầu tiên (ước lượng)
        # Trong thực tế nên truyền từ video metadata
        timeline = []
        
        # Group theo shot để tính điểm trung bình
        shots_data = []
        current_shot_frames = []
        current_shot_tracks = set()
        
        for frame_data in focus_list:
            frame_id = frame_data["frame"]
            track_id = frame_data["track_id"]
            
            # Tính điểm cho subject của frame này
            # (focus_list đã có subject được chọn, nhưng ta cần điểm của TẤT CẢ persons)
            # Ở đây giả sử focus_list chỉ có 1 person/frame (từ FocusAnalyzer)
            # Nếu muốn đầy đủ, cần truyền detections gốc
            
            # Đơn giản hóa: dùng score có sẵn
            score = SubjectScore(track_id=track_id)
            score.area_score = min(1.0, frame_data.get("score", 0) / 100000)
            score.center_score = 0.5  # placeholder
            score.temporal_score = 0.5  # placeholder
            
            current_shot_frames.append((frame_id, track_id, score, frame_data))
            current_shot_tracks.add(track_id)
            
            # Kiểm tra chuyển shot (dựa trên track_id thay đổi liên tục)
            if len(current_shot_frames) >= self.min_shot_duration:
                # Kết thúc shot
                shots_data.append({ "frames": current_shot_frames, "tracks": current_shot_tracks })
                current_shot_frames = []
                current_shot_tracks = set()
        
        # Shot cuối cùng
        if current_shot_frames:
            shots_data.append({ "frames": current_shot_frames, "tracks": current_shot_tracks })
        
        # Xử lý từng shot
        for shot in shots_data:
            # Tính điểm trung bình cho mỗi track trong shot
            track_avg_scores: Dict[int, List[float]] = defaultdict(list)
            track_persons: Dict[int, Dict] = {}
            
            for frame_id, track_id, score, frame_data in shot["frames"]:
                track_avg_scores[track_id].append(score.final_score)
                track_persons[track_id] = frame_data  # lấy person data cuối cùng
            
            # Tính điểm trung bình
            avg_scores = []
            for track_id, scores in track_avg_scores.items():
                avg_score = sum(scores) / len(scores)
                s = SubjectScore(track_id=track_id)
                s.area_score = avg_score
                avg_scores.append(s)
            
            # Chọn chiến lược crop cho cả shot
            strategy, crop_box = self._select_strategy(avg_scores, track_persons)
            
            # Áp dụng crop box cho tất cả frames trong shot
            for frame_id, track_id, score, frame_data in shot["frames"]:
                timeline.append({ "frame": frame_id, "focus_track": track_id, "strategy": strategy, "crop": crop_box.to_dict(), "bbox": frame_data["bbox"], "score": frame_data["score"] })
        
        return timeline