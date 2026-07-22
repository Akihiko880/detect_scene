# module/shot_planner.py
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

@dataclass
class CropRegion:
    """Vùng crop, hỗ trợ cả layout đơn và layout chia đôi (split)"""
    layout: str          # "single" hoặc "split_vertical"
    strategy: str        # Tên chiến thuật (ví dụ: "subject_tracking", "split_studio")
    confidence: float
    
    # Dành cho layout "single" (tương thích ngược)
    x1: int = 0
    y1: int = 0
    x2: int = 0
    y2: int = 0
    
    # Dành cho layout "split_vertical"
    top_crop: Optional[Dict[str, int]] = None
    bottom_crop: Optional[Dict[str, int]] = None
    
class ShotPlanner:
    def __init__( self, frame_width: int, frame_height: int, target_aspect: float = 9/16, min_shot_duration: int = 15, enable_visualization: bool = True ):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.target_aspect = target_aspect
        self.min_shot_duration = min_shot_duration
        self.enable_visualization = enable_visualization
        
        # Kích thước crop chuẩn 9:16 (dành cho single subject)
        self.crop_width = int(frame_height * target_aspect)
        self.crop_height = frame_height
        self._ema_state = {
            "top_w": None, "top_cx": None, "top_cy": None,
            "bot_w": None, "bot_cx": None, "bot_cy": None
        }
        self.ema_alpha = 0.3
        
        print(f"  [ShotPlanner] Frame: {frame_width}x{frame_height} → Standard Crop: {self.crop_width}x{self.crop_height}")
    def _apply_ema(self, key: str, new_value: float) -> float:
        """Hàm hỗ trợ làm mượt giá trị theo thời gian"""
        if self._ema_state[key] is None:
            self._ema_state[key] = new_value
            return new_value
        
        smoothed = (self.ema_alpha * new_value) + ((1 - self.ema_alpha) * self._ema_state[key])
        self._ema_state[key] = smoothed
        return smoothed
    def plan_crop(self, focus_result: Dict) -> CropRegion:
        """Quyết định layout và chiến lược crop dựa trên taxonomy và focus data"""
        persons = focus_result.get("person", [])
        if not isinstance(persons, list):
            persons = [persons] if persons else []
            
        case = focus_result.get("case", "unknown")
        taxonomy = focus_result.get("taxonomy", {})
        num_persons = len(persons)
        print(f"số người trong scene này là {num_persons}")
        if num_persons > 0:
            bbox_info = [f"ID:{p.get('track_id')} Area:{(p['bbox'][2]-p['bbox'][0])*(p['bbox'][3]-p['bbox'][1])}" for p in persons]
            print(f"  [DEBUG Planner] Case: '{case}' | Số người: {num_persons} | BBoxes: {bbox_info}")
        
        # --- CASE 2: Hai người trong Studio/Podcast (Ưu tiên cao nhất) ---
        if num_persons == 2 and self._is_studio_interview(taxonomy, case):
            if self.enable_visualization:
                print("[Planner] 🎯 Detected Studio Interview (2 persons) -> Using SPLIT_VERTICAL")
            return self._strategy_split_vertical(focus_result, persons)
            
        # --- CASE 1: Một người ---
        elif num_persons == 1 or case in ["single_person_close_up", "single_person_medium", "single_person_wide"]:
            target_person = persons[0] if persons else None
            return self._strategy_subject_tracking(focus_result, target_person)
            
        # --- CASE 4: Hai người ngoài trời / tự nhiên (Fallback) ---
        elif num_persons == 2:
            if self.enable_visualization:
                print("[Planner] 🌳 Detected Multi-person (Non-studio) -> Using DUAL_SUBJECT or LARGEST PERSON")
            return self._strategy_dual_subject(focus_result, persons)
            
        # --- Fallback: Không có người hoặc không xác định ---
        else: return self._strategy_center_crop(focus_result)

    def _is_studio_interview(self, taxonomy: Dict, case: str) -> bool:
        case = case.lower()
        if case in ( "two_hosts_interview", "two_persons_studio", "podcast_interview", "studio_setting" ): return True
        comp = [x.lower() for x in taxonomy.get("composition", [])]
        env  = [x.lower() for x in taxonomy.get("environment", [])]
        prog = [x.lower() for x in taxonomy.get("program_type", [])]

        has_two_people = any( "two persons talking" in t for t in comp )
        is_studio = any(
            x in t
            for t in env
            for x in [ "studio setting", "indoor scene" ] )
        is_formal = any(
            x in t
            for t in prog
            for x in [ "interview session", "podcast recording", "news broadcast", "press conference" ]
        )

        return has_two_people and (is_studio or is_formal)

    def _calculate_dynamic_crop_width(self, person: Dict, is_top: bool) -> int:
        """
        Tính chiều rộng crop tối ưu: Ưu tiên Head+Shoulder, có EMA để tránh jitter.
        """
        face = person.get("face")
        bbox = person["bbox"]
        person_w = bbox[2] - bbox[0]
        
        # ✅ BƯỚC 3 & 6: Estimate Head Size thông minh
        if face:
            face_w = face["bbox"][2] - face["bbox"][0]
            # Nếu face quá lớn (cận cảnh), dùng person_w để tránh zoom quá mức
            if face_w > person_w * 0.6:
                feature_w = person_w * 0.45 # Head + Shoulder
            else:
                feature_w = face_w / 0.35 # Face chiếm 35% width
        else:
            feature_w = person_w * 0.45 # Fallback: Head + Shoulder chiếm 45% width
            
        raw_crop_w = feature_w
        
        # ✅ BƯỚC 11: Áp dụng EMA cho chiều rộng để tránh zoom in/out liên tục
        key = "top_w" if is_top else "bot_w"
        smooth_crop_w = self._apply_ema(key, raw_crop_w)
        
        # Clamp tuyệt đối
        MIN_CROP = int(self.frame_width * 0.45)
        MAX_CROP = int(self.frame_width * 0.75)
        
        return int(max(MIN_CROP, min(MAX_CROP, smooth_crop_w)))

    def _strategy_split_vertical(self, focus_result: Dict, persons: List[Dict]) -> CropRegion:
        """
        Decision Tree thông minh cho 2 người trong Studio/Podcast.
        Áp dụng Face-Based Framing và Synchronized Zoom để đảm bảo cân đối tuyệt đối.
        """
        p1, p2 = persons[0], persons[1]
        
        # 1. Tính toán diện tích
        area1 = (p1["bbox"][2] - p1["bbox"][0]) * (p1["bbox"][3] - p1["bbox"][1])
        area2 = (p2["bbox"][2] - p2["bbox"][0]) * (p2["bbox"][3] - p2["bbox"][1])
        frame_area = self.frame_width * self.frame_height
        
        larger_area = max(area1, area2)
        smaller_area = min(area1, area2)
        larger_p = p1 if area1 > area2 else p2
        
        area_ratio = smaller_area / larger_area if larger_area > 0 else 0
        
        # 2. Tính khoảng cách giữa 2 tâm
        cx1 = (p1["bbox"][0] + p1["bbox"][2]) / 2
        cx2 = (p2["bbox"][0] + p2["bbox"][2]) / 2
        center_distance = abs(cx1 - cx2)
        
        # 3. Ngưỡng quyết định
        AREA_RATIO_THRESHOLD = 0.40       
        DISTANCE_RATIO_THRESHOLD = 0.35   
        MIN_SPLIT_AREA_RATIO = 0.05       

        # CASE A: Chênh lệch quá lớn (1 người nói, 1 người nghe ở xa/background)
        if area_ratio < AREA_RATIO_THRESHOLD:
            if self.enable_visualization:
                print(f"  [Split Logic] ❌ Area ratio {area_ratio:.2f} < {AREA_RATIO_THRESHOLD}. Fallback: Follow Largest Person.")
            return self._strategy_subject_tracking(focus_result, larger_p)
            
        # CASE B: Hai người ngồi rất gần nhau
        if center_distance < self.frame_width * DISTANCE_RATIO_THRESHOLD:
            if self.enable_visualization:
                print(f"  [Split Logic] ❌ Distance {center_distance:.0f}px < {int(self.frame_width * DISTANCE_RATIO_THRESHOLD)}px. Fallback: Crop Together (Dual).")
            return self._strategy_dual_subject(focus_result, persons)
            
        # CASE C: Hai người đều quá nhỏ
        if (smaller_area / frame_area) < MIN_SPLIT_AREA_RATIO:
            if self.enable_visualization:
                print(f"  [Split Logic] ❌ Persons too small ({(smaller_area/frame_area)*100:.1f}%). Fallback: Crop Together (Dual).")
            return self._strategy_dual_subject(focus_result, persons)
        
        # CASE D: ✅ ĐỦ ĐIỀU KIỆN -> SYNCHRONIZED DYNAMIC SPLIT VERTICAL
        if self.enable_visualization:
            print("  [Split Logic] ✅ Conditions met! Executing SYNCHRONIZED DYNAMIC SPLIT_VERTICAL.")
            
        half_height = self.frame_height // 2
        crop_h = half_height # Chiều cao mỗi nửa cố định để đảm bảo tỉ lệ 50/50 khi ghép
        
        persons_sorted = sorted(persons, key=lambda p: (p["bbox"][0] + p["bbox"][2]) / 2)
        p_top, p_bottom = persons_sorted[0], persons_sorted[1]

        # --- BƯỚC 1 & 7: Tính raw width và Synchronize ---
        raw_top_w = self._calculate_dynamic_crop_width(p_top, is_top=True)
        raw_bot_w = self._calculate_dynamic_crop_width(p_bottom, is_top=False)
        
        avg_w = (raw_top_w + raw_bot_w) // 2
        LIMIT_RATIO = 0.15
        
        sync_top_w = int(max(avg_w * (1 - LIMIT_RATIO), min(raw_top_w, avg_w * (1 + LIMIT_RATIO))))
        sync_bot_w = int(max(avg_w * (1 - LIMIT_RATIO), min(raw_bot_w, avg_w * (1 + LIMIT_RATIO))))
        
        # --- BƯỚC 2, 3, 8, 9, 11: Dynamic Y, Headroom, Eye-line & EMA ---
        def calculate_crop_xy(person, sync_w, is_top_person: bool):
            bbox = person["bbox"]
            face = person.get("face")
            
            # 1. Xác định tâm X (Ưu tiên Face)
            raw_cx = (face["bbox"][0] + face["bbox"][2]) / 2 if face else (bbox[0] + bbox[2]) / 2
            smooth_cx = self._apply_ema("top_cx" if is_top_person else "bot_cx", raw_cx)
            
            # 2. Xác định tâm Y (Ưu tiên Face)
            raw_cy = (face["bbox"][1] + face["bbox"][3]) / 2 if face else (bbox[1] + bbox[3]) / 2

            headroom_offset = crop_h * 0.15 
            target_cy = raw_cy + headroom_offset
            
            smooth_cy = self._apply_ema("top_cy" if is_top_person else "bot_cy", target_cy)
            
            # 3. Tính toán X1, Y1
            x1 = int(smooth_cx - (sync_w / 2))
            y1 = int(smooth_cy - (crop_h / 2))
            
            # 4. Clamp để không tràn ra ngoài video gốc
            x1 = max(0, min(x1, self.frame_width - sync_w))
            y1 = max(0, min(y1, self.frame_height - crop_h)) # Cho phép crop Y trượt tự do trong khung gốc
            
            return {
                "x1": x1, "y1": y1, 
                "x2": x1 + sync_w, "y2": y1 + crop_h
            }

        top_crop = calculate_crop_xy(p_top, sync_top_w, is_top_person=True)
        bottom_crop = calculate_crop_xy(p_bottom, sync_bot_w, is_top_person=False)

        if self.enable_visualization:
            print(f"    -> Synced Widths: Top={sync_top_w}px, Bot={sync_bot_w}px")
            print(f"    -> Top Y-Range: [{top_crop['y1']}, {top_crop['y2']}] | Bot Y-Range: [{bottom_crop['y1']}, {bottom_crop['y2']}]")

        return CropRegion( 
            layout="split_vertical", 
            strategy="split_studio_pro", 
            confidence=0.98, 
            top_crop=top_crop, 
            bottom_crop=bottom_crop 
        )
    
    def _strategy_subject_tracking(self, focus_result: Dict, person: Optional[Dict]) -> CropRegion:
        """Case 1: Một người (hoặc fallback từ các case khác)"""
        if not person:
            return self._strategy_center_crop(focus_result)
            
        bbox = person["bbox"]
        person_cx = (bbox[0] + bbox[2]) / 2
        
        x1_crop = int(person_cx - self.crop_width / 2)
        x1_crop = max(0, min(x1_crop, self.frame_width - self.crop_width))
        
        person_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        confidence = min((person_area / (self.frame_width * self.frame_height)) * 3, 1.0)
        
        return CropRegion(
            layout="single",
            strategy="subject_tracking",
            confidence=confidence,
            x1=x1_crop, y1=0, 
            x2=x1_crop + self.crop_width, y2=self.crop_height
        )
    
    def _strategy_dual_subject(self, focus_result: Dict, persons: List[Dict]) -> CropRegion:
        """Case 4: Hai người ngoài trời / tự nhiên. Cố gắng nhét cả 2 vào 1 khung 9:16."""
        if len(persons) < 2:
            return self._strategy_subject_tracking(focus_result, persons[0] if persons else None)
            
        p1, p2 = persons[0], persons[1]
        cx1 = (p1["bbox"][0] + p1["bbox"][2]) / 2
        cx2 = (p2["bbox"][0] + p2["bbox"][2]) / 2
        distance = abs(cx1 - cx2)
        
        # Nếu 2 người đủ gần để cùng nằm trong khung 9:16
        if distance < self.crop_width * 0.8:
            center_x = (cx1 + cx2) / 2
            x1_crop = int(center_x - self.crop_width / 2)
            x1_crop = max(0, min(x1_crop, self.frame_width - self.crop_width))
            
            return CropRegion( layout="single", strategy="dual_subject_together", confidence=0.9, x1=x1_crop, y1=0, x2=x1_crop + self.crop_width, y2=self.crop_height )
        else:
            # Quá xa nhau -> Fallback về người lớn hơn (gần camera hơn)
            larger_person = max(persons, key=lambda p: (p["bbox"][2] - p["bbox"][0]) * (p["bbox"][3] - p["bbox"][1]))
            return self._strategy_subject_tracking(focus_result, larger_person)

    def _strategy_center_crop(self, focus_result: Dict) -> CropRegion:
        """Fallback cuối cùng"""
        x_center = self.frame_width // 2
        x1 = x_center - self.crop_width // 2
        return CropRegion( layout="single", strategy="center_crop", confidence=0.5, x1=x1, y1=0, x2=x1 + self.crop_width, y2=self.crop_height )
    
    def run(self, focus_data: List[Dict]) -> List[Dict]:
        """Lập kế hoạch shot cho toàn bộ clip, áp dụng làm mượt (smoothing)"""
        raw_timeline = []
        for frame_data in focus_data:
            frame_id = frame_data.get("frame", 0)
            crop = self.plan_crop(frame_data)
            
            raw_timeline.append({
                "frame": frame_id,
                "crop": crop, # Lưu nguyên object CropRegion để exporter dễ đọc
                "focus_case": frame_data.get("case", "unknown")
            })
        
        return self._smooth_timeline(raw_timeline)

    def _smooth_timeline(self, raw_timeline: List[Dict], window_size: int = 5) -> List[Dict]:
        """Làm mượt tọa độ để chống rung khung hình (chỉ áp dụng cho layout 'single')"""
        smoothed = []
        n = len(raw_timeline)
        
        for i, entry in enumerate(raw_timeline):
            crop = entry["crop"]
            
            # Chỉ làm mượt nếu là layout đơn (split_vertical đã cố định tương đối rồi)
            if crop.layout == "single":
                start_idx = max(0, i - window_size // 2)
                end_idx = min(n, i + window_size // 2 + 1)
                
                window_x1 = [raw_timeline[j]["crop"].x1 for j in range(start_idx, end_idx)]
                smooth_x1 = int(sum(window_x1) / len(window_x1))
                
                # Tạo object CropRegion mới đã làm mượt
                smooth_crop = CropRegion(
                    layout=crop.layout, strategy=crop.strategy, confidence=crop.confidence,
                    x1=smooth_x1, y1=crop.y1, 
                    x2=smooth_x1 + self.crop_width, y2=crop.y2
                )
                entry["crop"] = smooth_crop
                
            smoothed.append({
                "frame": entry["frame"],
                "layout": crop.layout,
                "strategy": crop.strategy,
                "confidence": crop.confidence,
                "crop": {
                    "x1": crop.x1, "y1": crop.y1, "x2": crop.x2, "y2": crop.y2,
                    "top_crop": crop.top_crop, "bottom_crop": crop.bottom_crop
                },
                "focus_case": entry["focus_case"]
            })
            
        return smoothed
    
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