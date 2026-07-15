import cv2
import numpy as np
from collections import deque
from pathlib import Path

from scenedetect.detector import SceneDetector
from scenedetect.scene_manager import SceneManager
from scenedetect.backends.opencv import VideoStreamCv2
from scenedetect.frame_timecode import FrameTimecode
from scenedetect.detectors import ContentDetector
from skimage.metrics import structural_similarity as ssim
from module.extract_features import feature_extraction

def compute_ssim(prev_frame, frame):

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    score = ssim( prev_gray, gray, data_range=255 )

    return float(score)
# ============================================================
# 1. ADAPTIVE SSIM DETECTOR (Kiến trúc bạn yêu cầu)
# ============================================================
class AdaptiveSSIMDetector(SceneDetector):
    def __init__( self, window_size: int = 30, adaptive_ratio_threshold: float = 2.5, min_ssim_absolute: float = 0.3, cooldown_frames: int = 15, resize_dim: tuple = (320, 180), ):
        super().__init__()
        self.window_size = window_size
        self.adaptive_ratio_threshold = adaptive_ratio_threshold
        self.min_ssim_absolute = min_ssim_absolute
        self.cooldown_frames = cooldown_frames
        self.resize_dim = resize_dim
        
        # Cửa sổ trượt lưu ΔSSIM
        self.delta_ssim_history = deque(maxlen=window_size)
        
        # Trạng thái
        self.prev_gray = None
        self.frames_since_last_cut = 0
        
        # Debug info (có thể truy cập từ bên ngoài)
        self.last_ratio = 0.0
        self.last_rolling_mean = 0.0
        self.last_rolling_std = 0.0

    def process_frame(self, frame_num: int, frame_img: np.ndarray) -> list:
        """
        Luồng xử lý:
        1. Resize + Grayscale
        2. Tính SSIM với frame trước
        3. Tính ΔSSIM = 1 - SSIM (biến "độ giống" thành "độ khác biệt")
        4. Cập nhật rolling window
        5. Tính Adaptive Ratio = (ΔSSIM - μ) / (σ + ε)
        6. Quyết định cắt cảnh
        """
        # 1. Preprocessing
        frame_small = cv2.resize(frame_img, self.resize_dim)
        gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY).astype(np.float32)

        cuts = []

        if self.prev_gray is not None:
            # 2. Tính SSIM
            current_ssim = compute_ssim(self.prev_gray, gray)

            # 3. Tính ΔSSIM (độ khác biệt)
            delta_ssim = 1.0 - current_ssim

            # 4. Cập nhật rolling window
            self.delta_ssim_history.append(delta_ssim)

            # 5. Tính Adaptive Ratio khi đã có đủ dữ liệu
            if len(self.delta_ssim_history) >= self.window_size:
                self._extracted_from_process_frame_29( delta_ssim, current_ssim, cuts, frame_num )
        # Cập nhật trạng thái
        self.prev_gray = gray.copy()
        self.frames_since_last_cut += 1

        return cuts

    # TODO Rename this here and in `process_frame`
    def _extracted_from_process_frame_29(self, delta_ssim, current_ssim, cuts, frame_num):
        rolling_mean = np.mean(self.delta_ssim_history)
        rolling_std = np.std(self.delta_ssim_history)

        # Lưu để debug
        self.last_rolling_mean = rolling_mean
        self.last_rolling_std = rolling_std

        # Adaptive Ratio = Z-Score của ΔSSIM
        adaptive_ratio = (delta_ssim - rolling_mean) / (rolling_std + 1e-5)
        self.last_ratio = adaptive_ratio

        # 6. Quyết định cắt cảnh
        # Điều kiện: Ratio vượt ngưỡng HOẶC SSIM cực thấp (chắc chắn là cut)
        is_cut = ( adaptive_ratio > self.adaptive_ratio_threshold or current_ssim < self.min_ssim_absolute ) # Áp dụng cooldown
        if is_cut and self.frames_since_last_cut >= self.cooldown_frames:
            cuts.append(frame_num)
            self.frames_since_last_cut = 0

    def post_process(self, frame_num: int) -> list:
        return []


# ============================================================
# 2. ADAPTIVE MULTI-FEATURE DETECTOR (Kết hợp SSIM + 7 features)
# ============================================================
class AdaptiveMultiFeatureDetector(SceneDetector):
    """
    Kết hợp kiến trúc Adaptive SSIM với 7 features khác.
    Logic: 
    - SSIM dùng Adaptive Ratio (Z-score)
    - Các features khác cũng dùng Z-score
    - Cần ít nhất N features cùng báo động mới coi là cut
    """
    
    def __init__( self, window_size: int = 30, adaptive_ratio_threshold: float = 2.5, min_features_to_trigger: int = 2, cooldown_frames: int = 15, resize_dim: tuple = (320, 180), ):
        super().__init__()
        self.window_size = window_size
        self.adaptive_ratio_threshold = adaptive_ratio_threshold
        self.min_features_to_trigger = min_features_to_trigger
        self.cooldown_frames = cooldown_frames
        self.resize_dim = resize_dim
        
        # Cửa sổ trượt cho TẤT CẢ features (bao gồm cả delta_ssim)
        self.history = { "luminance": deque(maxlen=window_size), "contrast": deque(maxlen=window_size), "entropy": deque(maxlen=window_size), "sharpness": deque(maxlen=window_size), "colorfulness": deque(maxlen=window_size), "edge_density": deque(maxlen=window_size), "delta_ssim": deque(maxlen=window_size), }
        
        self.prev_frame = None
        self.prev_features = None
        self.frames_since_last_cut = 0

    def process_frame(self, frame_num: int, frame_img: np.ndarray) -> list:
        # 1. Trích xuất features (đã có SSIM bên trong)
        current_features = feature_extraction(frame_img, self.prev_frame)
        cuts = []
        if self.prev_features is not None:
            self._extracted_from_process_frame_6(current_features, cuts, frame_num)
        self.prev_frame = frame_img.copy()
        self.prev_features = current_features
        self.frames_since_last_cut += 1

        return cuts

    # TODO Rename this here and in `process_frame`
    def _extracted_from_process_frame_6(self, current_features, cuts, frame_num):
        anomaly_count = 0
        trigger_reasons = []

        # 2. Tính delta cho từng feature
        deltas = {}
        for key in current_features:
            if key == "ssim":
                deltas["delta_ssim"] = 1.0 - current_features[key]
            else:
                deltas[key] = abs(current_features[key] - self.prev_features[key])

        # 3. Tính Adaptive Ratio (Z-score) cho từng delta
        for key, delta in deltas.items():
            self.history[key].append(delta)

            if len(self.history[key]) >= self.window_size:
                mean_val = np.mean(self.history[key])
                std_val = max(np.std(self.history[key]), 1e-5)

                adaptive_ratio = (delta - mean_val) / std_val

                if adaptive_ratio > self.adaptive_ratio_threshold:
                    anomaly_count += 1
                    trigger_reasons.append(f"{key}(R:{adaptive_ratio:.1f})")

        # 4. Quyết định: Cần >= N features cùng báo động
        is_cut = anomaly_count >= self.min_features_to_trigger

        # 5. Cooldown
        if is_cut and self.frames_since_last_cut >= self.cooldown_frames:
            cuts.append(frame_num)
            self.frames_since_last_cut = 0

    def post_process(self, frame_num: int) -> list:
        return []


# ============================================================
# 3. HÀM DETECT_SCENE_SEGMENT (Cập nhật)
# ============================================================
def detect_scene_segment( video_path: Path, fps: float, start_frame: int, end_frame: int, mode: str = "adaptive_multi", window_size: int = 30, adaptive_ratio_threshold: float = 2.5, threshold: float = 27.0, frame_skip: int = 1, ):
    """
    Phát hiện chuyển cảnh với 3 mode:
    - "adaptive_ssim": Chỉ dùng SSIM với Adaptive Ratio (nhanh, chính xác)
    - "adaptive_multi": Kết hợp SSIM + 7 features (chậm, rất chính xác)
    - "content": Dùng ContentDetector mặc định của PySceneDetect (nhanh nhất)
    """
    video = VideoStreamCv2(str(video_path))
    scene_manager = SceneManager()
    
    if mode == "adaptive_ssim":
        detector = AdaptiveSSIMDetector( window_size=window_size, adaptive_ratio_threshold=adaptive_ratio_threshold, )
    elif mode == "adaptive_multi":
        detector = AdaptiveMultiFeatureDetector( window_size=window_size, adaptive_ratio_threshold=adaptive_ratio_threshold, min_features_to_trigger=2, )
    elif mode == "content":
        detector = ContentDetector(threshold=threshold)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    
    scene_manager.add_detector(detector)
    
    start_time = FrameTimecode(start_frame, fps)
    end_time = FrameTimecode(end_frame, fps)
    video.seek(start_time)
    
    scene_manager.detect_scenes( video=video, end_time=end_time, frame_skip=frame_skip, show_progress=True, )
    
    return scene_manager.get_scene_list()