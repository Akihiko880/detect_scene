import cv2
import json
from pathlib import Path
from module.load_data import load_videos, load_video_segments
import numpy as np
from skimage.metrics import structural_similarity as ssim
from scipy.stats import entropy as en
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from module.feature_detection import detect_scene_segment
from tqdm import tqdm
from module.extract_features import video_information
DATA_DIR = Path("data")

# def analyst_frames(json_file: str, orientation: str):
#     videos = load_videos(json_file)
#     videos = [ video for video in videos if video["orientation"] == orientation ]
#     results = []

#     for video in videos:

#         video_path = DATA_DIR / orientation / f"{video['id']}.mp4"

#         info = video_information(video_path)

#         print(f"\nVideo : {video['id']}")
#         print(f"Frames : {info['num_frames']}")
#         print(f"FPS    : {info['fps']:.2f}")
#         print(f"Size   : {info['width']} x {info['height']}")

#         cap = cv2.VideoCapture(str(video_path))

#         segments = load_video_segments( video, info["fps"], info["num_frames"] )
#         video_result = { "video_id": video["id"], "orientation": orientation, "fps": info["fps"], "width": info["width"], "height": info["height"], "num_frames": int(info["num_frames"]), "clips": [] }
        
#         for segment in segments:
#             print("Bắt đầu phân tích")
#             start_frame = int(segment["start"] * info["fps"])
#             end_frame = int(segment["end"] * info["fps"])
#             print(f"frame bắt đầu {start_frame} và frame cuối {end_frame} của segment")
#             cap.set( cv2.CAP_PROP_POS_FRAMES, start_frame )
#             ret, frame = cap.read()

#             prev_frame = None
#             frame_id = start_frame

#             clip_features = []
#             total_frames = end_frame - start_frame + 1
#             with tqdm(total=total_frames, desc= f"{video['id']}| {segment['id']}",unit= "frame",leave=False) as pbar:
#                 while ret and frame_id <= end_frame:

#                     ret_next, next_frame = cap.read()

#                     features = feature_extraction( frame, prev_frame )
#                     features["frame_id"] = frame_id
#                     features["timestamp"] = frame_id / info["fps"]

#                     clip_features.append(features)
#                     # visualize_frame( prev_frame, frame, next_frame, features, Path("analysis") / video["id"] / segment["id"] / f"frame_{frame_id:06d}.jpg" )
#                     prev_frame = frame
#                     frame = next_frame
#                     ret = ret_next
#                     frame_id += 1
#                     pbar.update(1)

#             video_result["clips"].append( { "clip_id": segment["id"], "start": segment["start"], "end": segment["end"], "start_frame": start_frame, "end_frame": end_frame, "features": clip_features, } )
#             # print(f"thông tin video: {video_result}")
#             scene_list = detect_scene_segment( video_path=video_path, fps=info["fps"], start_frame=start_frame, end_frame=end_frame, threshold=27.0, )

#             print(f"Found {len(scene_list)} scenes")
#         cap.release()

#         results.append(video_result)
    
#     return results

def extract_scene_frames( video_path: Path, frame_id: int, ):
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_id = max(0, min(frame_id, total_frames - 1))
    # -------------------------
    # Previous Frame
    # -------------------------
    prev_frame = None
    if frame_id > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id - 1)
        ret, prev_frame = cap.read()
        if not ret: prev_frame = None
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ret, frame = cap.read()
    if not ret:
        cap.release()
        return None, None, None
    next_frame = None
    if frame_id < total_frames - 1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id + 1)
        ret, next_frame = cap.read()
        if not ret: next_frame = None
    cap.release()
    return prev_frame, frame, next_frame
