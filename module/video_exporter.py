# module/video_exporter.py
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm
from .shot_planner import ShotPlanner, CropRegion


class CropSmoother:
    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self.last_x1: Optional[float] = None
    
    def smooth(self, x1: int) -> int:
        if self.last_x1 is None:
            self.last_x1 = float(x1)
            return x1
        
        smoothed = self.alpha * x1 + (1 - self.alpha) * self.last_x1
        self.last_x1 = smoothed
        return int(smoothed)
    
    def reset(self):
        self.last_x1 = None


class VideoExporter:
    def __init__(
        self,
        output_dir: str = "output",
        target_aspect: float = 9/16,
        crop_smooth_alpha: float = 0.3,
        codec: str = "mp4v"
    ):
        self.output_dir = Path(output_dir)
        self.target_aspect = target_aspect
        self.crop_smooth_alpha = crop_smooth_alpha
        self.codec = codec
    
    def export(
        self,
        video_path: Path,
        video_id: str,
        orientation: str,
        fps: float,
        clips_info: List[Dict],
        clips_focus: Dict[str, List[Dict]],
        planner: ShotPlanner,
        export_preview: bool = True,
        export_cropped: bool = True
    ):
        video_output_dir = self.output_dir / orientation / video_id
        video_output_dir.mkdir(parents=True, exist_ok=True)
        
        preview_path = video_output_dir / f"{video_id}_preview.mp4" if export_preview else None
        cropped_path = video_output_dir / f"{video_id}_cropped.mp4" if export_cropped else None
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {video_path}")
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        crop_width = int(height * self.target_aspect)
        crop_height = height
        
        print(f"\n  [Export] Video: {video_id}")
        print(f"    Source: {width}x{height} @ {fps:.2f} FPS")
        print(f"    Crop: {crop_width}x{crop_height}")
        print(f"    Total frames: {total_frames}")
        if preview_path:
            print(f"    Preview: {preview_path}")
        if cropped_path:
            print(f"    Cropped: {cropped_path}")
        
        # ✅ Tạo frame_to_clip mapping
        frame_to_clip = {}
        frame_to_focus_idx = {}
        for clip_info in clips_info:
            clip_id = clip_info["id"]
            focus_list = clips_focus.get(clip_id, [])
            for idx, focus_data in enumerate(focus_list):
                frame_id = focus_data.get("frame", 0)
                frame_to_clip[frame_id] = clip_id
                frame_to_focus_idx[frame_id] = idx
        
        print(f"    Frames with focus data: {len(frame_to_clip)}")
        
        # ✅ Tìm range cần export
        min_frame = min(clip["start_frame"] for clip in clips_info)
        max_frame = max(clip["end_frame"] for clip in clips_info)
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, min_frame)
        
        # Khởi tạo VideoWriters
        preview_writer = None
        cropped_writer = None
        
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        
        if preview_path:
            preview_writer = cv2.VideoWriter(
                str(preview_path), fourcc, fps, (width, height)
            )
            if not preview_writer.isOpened():
                raise RuntimeError(f"Cannot create preview video: {preview_path}")
        
        if cropped_path:
            cropped_writer = cv2.VideoWriter(
                str(cropped_path), fourcc, fps, (crop_width, crop_height)
            )
            if not cropped_writer.isOpened():
                raise RuntimeError(f"Cannot create cropped video: {cropped_path}")
        
        crop_smoother = CropSmoother(alpha=self.crop_smooth_alpha)
        last_clip_id = None
        
        pbar = tqdm(
            range(min_frame, max_frame),
            desc=f"Exporting {video_id}",
            total=max_frame - min_frame,
            leave=False
        )
        
        frames_written = 0
        frames_with_focus = 0
        frames_without_focus = 0
        
        for frame_id in pbar:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Lấy focus_result cho frame này
            clip_id = frame_to_clip.get(frame_id)
            focus_idx = frame_to_focus_idx.get(frame_id)
            
            # ✅ Nếu frame có focus data
            if clip_id is not None and focus_idx is not None:
                focus_data = clips_focus[clip_id][focus_idx]
                frames_with_focus += 1
                
                # Reset smoother khi sang clip mới
                if clip_id != last_clip_id:
                    crop_smoother.reset()
                    last_clip_id = clip_id
                
                # Plan crop
                crop_region = planner.plan_crop(focus_data)
                
                # Smooth crop position
                smoothed_x1 = crop_smoother.smooth(crop_region.x1)
                smoothed_x2 = smoothed_x1 + crop_region.crop_width if hasattr(crop_region, 'crop_width') else smoothed_x1 + (crop_region.x2 - crop_region.x1)
                
                # Clamp
                smoothed_x1 = max(0, min(smoothed_x1, width - crop_width))
                smoothed_x2 = smoothed_x1 + crop_width
                
                # Tạo CropRegion đã smooth
                smoothed_crop = CropRegion(
                    x1=smoothed_x1,
                    y1=crop_region.y1,
                    x2=smoothed_x2,
                    y2=crop_region.y2,
                    strategy=crop_region.strategy,
                    confidence=crop_region.confidence
                )
                
                # Vẽ overlay lên frame gốc
                frame_with_overlay = planner.visualize(frame, smoothed_crop, focus_data)
                
            # ✅ Nếu frame KHÔNG có focus data → dùng center crop mặc định
            else:
                frames_without_focus += 1
                
                # Center crop
                x_center = width // 2
                x1_crop = x_center - crop_width // 2
                x1_crop = max(0, min(x1_crop, width - crop_width))
                x2_crop = x1_crop + crop_width
                
                smoothed_crop = CropRegion(
                    x1=x1_crop,
                    y1=0,
                    x2=x2_crop,
                    y2=crop_height,
                    strategy="center_crop_fallback",
                    confidence=0.5
                )
                
                # Vẽ overlay đơn giản (chỉ có crop region)
                frame_with_overlay = frame.copy()
                planner._draw_dashed_rect(
                    frame_with_overlay,
                    (smoothed_crop.x1, smoothed_crop.y1),
                    (smoothed_crop.x2, smoothed_crop.y2),
                    color=(255, 255, 0),
                    thickness=2,
                    dash_length=10
                )
                
                # Thêm label
                cv2.putText(
                    frame_with_overlay,
                    "NO FOCUS DATA (Center Crop)",
                    (smoothed_crop.x1 + 10, smoothed_crop.y1 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )
            
            # Ghi preview video
            if preview_writer:
                preview_writer.write(frame_with_overlay)
            
            # Crop và ghi cropped video
            if cropped_writer:
                try:
                    cropped_frame = frame_with_overlay[
                        smoothed_crop.y1:smoothed_crop.y2,
                        smoothed_crop.x1:smoothed_crop.x2
                    ]
                    
                    # Validate và resize nếu cần
                    if cropped_frame.size == 0:
                        print(f"\n    [WARNING] Frame {frame_id}: Empty crop")
                        continue
                    
                    if cropped_frame.shape[0] != crop_height or cropped_frame.shape[1] != crop_width:
                        cropped_frame = cv2.resize(cropped_frame, (crop_width, crop_height))
                    
                    if cropped_frame.dtype != np.uint8:
                        cropped_frame = cropped_frame.astype(np.uint8)
                    
                    cropped_writer.write(cropped_frame)
                    
                except Exception as e:
                    print(f"\n    [ERROR] Frame {frame_id}: {e}")
                    raise
            
            frames_written += 1
        
        # Release
        cap.release()
        if preview_writer:
            preview_writer.release()
        if cropped_writer:
            cropped_writer.release()
        
        print(f"    ✓ Exported {frames_written} frames")
        print(f"      - With focus data: {frames_with_focus}")
        print(f"      - Without focus (center crop): {frames_without_focus}")
        if preview_path:
            print(f"    ✓ Preview: {preview_path}")
        if cropped_path:
            print(f"    ✓ Cropped: {cropped_path}")
        
        return {
            "preview": str(preview_path) if preview_path else None,
            "cropped": str(cropped_path) if cropped_path else None,
            "frames_written": frames_written,
            "frames_with_focus": frames_with_focus,
            "frames_without_focus": frames_without_focus
        }