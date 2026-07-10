import json
from pathlib import Path

import cv2
from tqdm import tqdm
from ultralytics import YOLO


class HumanDetector:

    def __init__(
        self,
        weight="weights/yolo11x.pt",
        conf=0.35,
        tracker="botsort.yaml",
    ):
        self.model = YOLO(weight)
        self.conf = conf
        self.tracker = tracker

    def detect_video( self, video_path: Path, show=True, save_video=False, output_video=None, ):

        cap = cv2.VideoCapture(str(video_path))

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        cap.release()

        print(
            f"[INFO] {video_path.name} | "
            f"{width}x{height} | "
            f"{fps:.2f} FPS | "
            f"{total} frames"
        )

        writer = None

        if save_video:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(output_video),
                fourcc,
                fps,
                (width, height),
            )

        detections = []

        results = self.model.track(
            source=str(video_path),
            stream=True,
            persist=True,
            tracker=self.tracker,
            classes=[0],
            conf=self.conf,
            verbose=False,
        )

        delay = max(1, int(1000 / fps))

        pbar = tqdm(total=total, desc=video_path.stem)

        for frame_id, result in enumerate(results):

            frame = result.orig_img

            frame_result = {
                "frame": frame_id,
                "detections": []
            }

            if result.boxes is not None:

                for box in result.boxes:

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0].cpu().numpy()
                    )

                    score = float(box.conf.item())

                    track_id = None

                    if box.id is not None:
                        track_id = int(box.id.item())

                    frame_result["detections"].append({
                        "track_id": track_id,
                        "bbox": [x1, y1, x2, y2],
                        "score": score
                    })

            detections.append(frame_result)

            vis = result.plot()

            if show:
                cv2.imshow("Human Tracking", vis)
                cv2.namedWindow( "Human Tracking", cv2.WINDOW_NORMAL )
                cv2.resizeWindow( "Human Tracking", 800, 1400 )
                key = cv2.waitKey(delay)

                if key == ord("q"):
                    break

            if writer is not None:
                writer.write(vis)

            pbar.update(1)

        pbar.close()

        if writer is not None:
            writer.release()

        cv2.destroyAllWindows()

        return detections
    
def detect_all(config_file: str, orientation: str):

    detector = HumanDetector()

    with open(config_file, "r", encoding="utf-8") as f:
        config = json.load(f)

    output_dir = Path("output") / orientation / "detections"
    output_dir.mkdir(parents=True, exist_ok=True)

    for video in config["videos"]:

        if video["orientation"] != orientation:
            continue

        video_id = video["id"]

        video_path = Path("data") / orientation / f"{video_id}.mp4"

        detections = detector.detect_video(
            video_path,
            show=True,
            save_video=False,
        )

        with open( output_dir / f"{video_id}.json", "w", encoding="utf-8", ) as f:
            json.dump( detections, f, indent=4, ensure_ascii=False, )