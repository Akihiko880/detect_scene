import os
import cv2
import numpy as np

def smart_vertical_crop_group(video_path, output_path, target_bbox=None):
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ [Group Crop] Không thể mở video: {video_path}")
        return

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0 or np.isnan(fps):
        fps = 25.0

    target_w = int(orig_h * (9 / 16))
    if target_w % 2 != 0: 
        target_w += 1
    target_w = min(target_w, orig_w)

    if target_bbox and len(target_bbox) == 4:
        x1, y1, x2, y2 = target_bbox
        center_x = (x1 + x2) // 2
    else:
        center_x = orig_w // 2

    half_w = target_w // 2
    x_start = max(0, min(center_x - half_w, orig_w - target_w))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (target_w, orig_h))

    if not out.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(output_path, fourcc, fps, (target_w, orig_h))

    if not out.isOpened():
        cap.release()
        print(f"❌ [Group Crop] Không thể khởi tạo VideoWriter: {output_path}")
        return

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: 
            break

        cropped_frame = frame[0:orig_h, x_start:x_start+target_w]

        if cropped_frame.shape[1] != target_w or cropped_frame.shape[0] != orig_h:
            cropped_frame = cv2.resize(cropped_frame, (target_w, orig_h))

        out.write(cropped_frame)

    cap.release()
    out.release()
    print(f"✅ [Group Crop] Xuất file thành công: {output_path}")