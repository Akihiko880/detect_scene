from ultralytics import YOLO
import cv2
from pathlib import Path
from module.load_data import load_videos
from module.detected_person import FocusAnalyzer
DATA_DIR = Path("data")

class PersonDetector:
    def __init__(self, model_name: str = "yolo11n.pt", conf: float = 0.4):
        self.model = YOLO(model_name)
        self.conf = conf
        self.analyzer = FocusAnalyzer()

    def detect(self, frame):
        results = self.model( frame, classes=[0], conf=self.conf, verbose=False, )
        detections = []

        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append({ "bbox": [ int(x1), int(y1), int(x2), int(y2) ], "confidence": float(box.conf[0]), })
        return detections

    def detect_video(self, video_path):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Cannot open video: {video_path}")
            return
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cv2.namedWindow("Person Detection", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Person Detection", width, height)

        while True:
            ret, frame = cap.read()
            if not ret: break
            persons = self.detect(frame)
            focus = self.analyzer.analyze(frame, persons)
            focus_person = focus["person"] if focus else None
            for person in persons:
                x1, y1, x2, y2 = person["bbox"]
                color = (255, 121, 0)
                thickness =6
                if person is focus_person:
                    color = (255, 251, 0)
                    thickness = 4
                print(focus)
                print(persons)
                cv2.rectangle( frame, (x1, y1), (x2, y2), color,thickness, )
                cv2.putText( frame, f'{person["confidence"]:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, )
            cv2.imshow("Person Detection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:     break
        cap.release()
        cv2.destroyAllWindows()

    def detect_dataset(self, json_file, orientation: str,):
        videos = load_videos(json_file)
        videos = [v for v in videos if v["orientation"] == orientation]
        for video in videos:
            video_path = DATA_DIR / video["orientation"] / f"{video['id']}.mp4"
            if not video_path.exists():
                print(f"Missing: {video_path}")
                continue
            print(f"Processing: {video['id']}")
            self.detect_video(video_path)
