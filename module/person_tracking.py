from ultralytics import YOLO


class HumanTracker:

    def __init__(self, weight="weights/yolo11x.pt"):
        self.model = YOLO(weight)

    def track(self, video):
        return self.model.track( source=video, persist=True, tracker="botsort.yaml", classes=[0] )