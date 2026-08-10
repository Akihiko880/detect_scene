import os
import cv2
import numpy as np

def convert_horizontal_to_blurred_padded_vertical(
    video_path, 
    output_path, 
    target_bbox=None,
    blur_kernel=(99, 99),
    darken_factor=0.75
):
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ [Blurred Padding] Không thể mở file: {video_path}")
        return

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or np.isnan(fps):
        fps = 25.0

    # Tự động tính target_w và target_h theo orig_h đồng bộ với các hàm khác
    target_h = orig_h
    target_w = int(orig_h * (9 / 16))
    if target_w % 2 != 0: target_w += 1

    scaled_w = target_w
    scaled_h = int(target_w * (orig_h / orig_w))
    if scaled_h % 2 != 0: scaled_h += 1

    y_offset = (target_h - scaled_h) // 2

    scale_bg = max(target_w / orig_w, target_h / orig_h)
    bg_w = int(orig_w * scale_bg)
    bg_h = int(orig_h * scale_bg)
    
    bg_x_start = (bg_w - target_w) // 2
    bg_y_start = (bg_h - target_h) // 2

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (target_w, target_h))

    if not out.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(output_path, fourcc, fps, (target_w, target_h))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        bg_resized = cv2.resize(frame, (bg_w, bg_h))
        bg_cropped = bg_resized[bg_y_start : bg_y_start + target_h, bg_x_start : bg_x_start + target_w]
        blurred_bg = cv2.GaussianBlur(bg_cropped, blur_kernel, 0)
        
        if darken_factor < 1.0:
            blurred_bg = (blurred_bg * darken_factor).astype(np.uint8)

        resized_frame = cv2.resize(frame, (scaled_w, scaled_h))
        
        h_crop = min(scaled_h, target_h - y_offset)
        w_crop = min(scaled_w, target_w)
        blurred_bg[y_offset : y_offset + h_crop, 0 : w_crop] = resized_frame[:h_crop, :w_crop]

        out.write(blurred_bg)

    cap.release()
    out.release()
    print(f"✅ [Blurred Padding] Xuất file thành công: {output_path}")