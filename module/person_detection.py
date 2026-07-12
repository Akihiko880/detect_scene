# module/person_detection.py
import json
from pathlib import Path
import cv2
from tqdm import tqdm
from ultralytics import YOLO


class HumanDetector:
    def __init__(self, weight="weights/yolo11x.pt", conf=0.35, tracker="botsort.yaml"):
        self.model = YOLO(weight)
        self.conf = conf
        self.tracker = tracker

    def detect_video(self, video_path: Path, clips_info: list = None):
        """
        Args:
            video_path: Đường dẫn video
            clips_info: Danh sách clips cần xử lý
                [{"id": "clip_001", "start": 0.0, "end": 12.5}, ...]
                Nếu None → xử lý toàn bộ video
        """
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        
        print(f"[INFO] {video_path.name} | {width}x{height} | {fps:.2f} FPS | {total} frames")
        
        # Nếu không có clips info → xử lý toàn bộ video
        if not clips_info:
            clips_info = [{"id": "full_video", "start": 0.0, "end": total / fps}]
        
        # Convert time sang frame number
        clips_with_frames = []
        for clip in clips_info:
            start_frame = int(clip["start"] * fps)
            end_frame = int(clip["end"] * fps)
            clips_with_frames.append({ "id": clip["id"], "start_frame": start_frame, "end_frame": end_frame, "start_time": clip["start"], "end_time": clip["end"] }) 
        all_frames = []
        results = self.model.track( source=str(video_path), stream=True, persist=True, tracker=self.tracker, classes=[0], conf=self.conf, verbose=False )
        
        for frame_id, result in enumerate(tqdm(results, desc=video_path.stem, total=total)):
            detections = []
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    track_id = int(box.id.item()) if box.id is not None else None
                    detections.append({ "track_id": track_id, "bbox": [x1, y1, x2, y2], "score": float(box.conf.item()) })
            all_frames.append({ "frame": frame_id, "image": result.orig_img, "detections": detections })
        # Tách frames theo clips
        clips_data = []
        for clip_info in clips_with_frames:
            clip_frames = [ f for f in all_frames if clip_info["start_frame"] <= f["frame"] < clip_info["end_frame"] ]
            
            clips_data.append({ "id": clip_info["id"], "start_frame": clip_info["start_frame"], "end_frame": clip_info["end_frame"], 
                "start_time": clip_info["start_time"], "end_time": clip_info["end_time"], "frames": clip_frames })
        return { "path": str(video_path), "fps": fps, "width": width, "height": height, "clips": clips_data }

def detect_all(config_file: str, orientation: str):
    detector = HumanDetector()
    with open(config_file, "r", encoding="utf-8") as f: config = json.load(f)
    
    videos = []
    for video in config["videos"]:
        if video["orientation"] != orientation: continue
        video_path = Path("data") / orientation / f"{video['id']}.mp4"

        clips_info = video.get("clips", None)
        result = detector.detect_video(video_path, clips_info)
        result["id"] = video["id"]
        videos.append(result)

    return videos