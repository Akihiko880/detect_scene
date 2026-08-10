import os
import cv2
import numpy as np
import mediapipe as mp

def smart_vertical_crop_split_screen_v2(video_path, output_path, target_bbox=None):
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ [Split-Screen] Không thể mở video: {video_path}")
        return

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or np.isnan(fps):
        fps = 25.0

    target_w = int(orig_h * (9 / 16))
    if target_w % 2 != 0: target_w += 1
    target_w = min(target_w, orig_w)
    
    target_h = orig_h
    half_h = target_h // 2

    mp_face_detection = mp.solutions.face_detection
    detector = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.3)

    detected_mcs = []
    frame_count = 0
    sample_rate = 2 

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        if frame_count % sample_rate == 0:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            det_results = detector.process(rgb_frame)

            if det_results and det_results.detections:
                for detection in det_results.detections:
                    bbox = detection.location_data.relative_bounding_box
                    face_cx = int((bbox.xmin + bbox.width / 2) * orig_w)
                    face_cy = int((bbox.ymin + bbox.height / 2) * orig_h)
                    face_h = int(bbox.height * orig_h)

                    matched = False
                    for mc in detected_mcs:
                        if abs(mc["center_x"] - face_cx) < 120:
                            mc["x_history"].append(face_cx)
                            mc["y_history"].append(face_cy)
                            mc["h_history"].append(face_h)
                            mc["center_x"] = np.mean(mc["x_history"])
                            mc["center_y"] = np.mean(mc["y_history"])
                            mc["face_h"] = np.mean(mc["h_history"])
                            matched = True
                            break
                    if not matched:
                        detected_mcs.append({
                            "center_x": face_cx,
                            "center_y": face_cy,
                            "face_h": face_h,
                            "x_history": [face_cx],
                            "y_history": [face_cy],
                            "h_history": [face_h]
                        })

        frame_count += 1

    detector.close()
    detected_mcs.sort(key=lambda item: item["center_x"])
    is_split_screen = len(detected_mcs) >= 2

    def clamp(n, minn, maxn):
        return max(minn, min(n, maxn))

    if is_split_screen:
        def get_zoom_crop_box(mc_info):
            cx = int(mc_info["center_x"])
            cy = int(mc_info["center_y"])
            fh = int(mc_info["face_h"])

            crop_h = int(clamp(fh * 4.2, 550, 720)) 
            crop_w = int(crop_h * (target_w / half_h))
            crop_cy = cy + int(fh * 0.7)

            x_start = max(0, min(cx - crop_w // 2, orig_w - crop_w))
            y_start = max(0, min(crop_cy - crop_h // 2, orig_h - crop_h))
            return x_start, y_start, crop_w, crop_h

        x1, y1, w1, h1 = get_zoom_crop_box(detected_mcs[0])
        x2, y2, w2, h2 = get_zoom_crop_box(detected_mcs[1])
    else:
        # Fallback về target_bbox nếu không phát hiện đủ người
        if target_bbox and len(target_bbox) == 4:
            cx = (target_bbox[0] + target_bbox[2]) // 2
        else:
            cx = int(detected_mcs[0]["center_x"]) if detected_mcs else orig_w // 2
        x_start = max(0, min(cx - target_w // 2, orig_w - target_w))

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (target_w, target_h))

    if not out.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(output_path, fourcc, fps, (target_w, target_h))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        if is_split_screen:
            crop1 = frame[y1:y1+h1, x1:x1+w1]
            top_half = cv2.resize(crop1, (target_w, half_h))

            crop2 = frame[y2:y2+h2, x2:x2+w2]
            bottom_half = cv2.resize(crop2, (target_w, half_h))

            combined_frame = np.vstack([top_half, bottom_half])
            cv2.line(combined_frame, (0, half_h), (target_w, half_h), (255, 255, 255), 2)
        else:
            combined_frame = frame[0:orig_h, x_start:x_start+target_w]

        out.write(combined_frame)

    cap.release()
    out.release()
    print(f"✅ [Split-Screen] Xuất file thành công: {output_path}")