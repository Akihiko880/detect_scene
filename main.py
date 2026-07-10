from module.download_video import download_all
from module.video_info import export_metadata
from module.detect_scene_change import analyze_dataset
from module.extraction_n_tracking import run_person_pipeline
JSON_FILE = "config/data.json"

def main():
    # download_all(JSON_FILE)
    # export_metadata(JSON_FILE, "horizontal")
    # export_metadata(JSON_FILE, "vertical")
    # analyze_dataset(JSON_FILE, "horizontal")
    # analyze_dataset(JSON_FILE, "vertical")
    run_person_pipeline(JSON_FILE, "vertical")

if __name__ == "__main__":
    main()