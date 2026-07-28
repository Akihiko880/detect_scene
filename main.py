from module.download_video import download_all
from module.video_info import export_metadata
from module.detect_scene_change import run_scene_detect
from module.extraction_n_tracking import run_person_pipeline
from module.detect_person import PersonDetector
from module.ana_frames import analyst_frames
from module.classify_scene import classify
JSON_FILE = "config/data.json"

def main():
    # download_all(JSON_FILE)
    # export_metadata(JSON_FILE, "horizontal")
    # export_metadata(JSON_FILE, "vertical")
    # run_scene_detect(JSON_FILE, "horizontal")
    # run_scene_detect(JSON_FILE, "vertical")
    # detector = PersonDetector()
    # detector.detect_dataset(JSON_FILE, "vertical")
    # detector.detect_dataset(JSON_FILE, "vertical")
    # analyst_frames(JSON_FILE, "horizontal")
    run_person_pipeline(JSON_FILE, "horizontal", clips_only=True,export_video= True, export_preview = True, export_cropped = True)
    # run_person_pipeline(JSON_FILE, "vertical", clips_only=False)
    # classify(JSON_FILE,"horizontal")
if __name__ == "__main__":
    main()