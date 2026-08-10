import os
import cv2
import numpy as np
import mediapipe as mp

def smart_vertical_crop_hard_cut_v2(video_path, output_path, target_bbox=None):
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    mp_face_detection = mp.solutions.face_detection
    mp_face_mesh = mp.solutions.face_mesh

    detector = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.3)
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.2)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ [Hard Cut] Không thể mở video input: {video_path}")
        return

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0 or np.isnan(fps):
        fps = 25.0

    target_w = int(orig_h * (9 / 16))
    if target_w % 2 != 0: target_w += 1
    target_w = min(target_w, orig_w)

    mc_centers = {}
    raw_frame_lips = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        det_results = detector.process(rgb_frame)
        current_frame_data = {}

        if det_results and det_results.detections:
            for detection in det_results.detections:
                bbox = detection.location_data.relative_bounding_box
                x_min = int(bbox.xmin * orig_w)
                y_min = int(bbox.ymin * orig_h)
                w = int(bbox.width * orig_w)
                h = int(bbox.height * orig_h)
                nose_x = x_min + w // 2

                pad_x, pad_y = int(w * 0.2), int(h * 0.2)
                crop_x1, crop_y1 = max(0, x_min - pad_x), max(0, y_min - pad_y)
                crop_x2, crop_y2 = min(orig_w, x_min + w + pad_x), min(orig_h, y_min + h + pad_y)
                
                face_roi = rgb_frame[crop_y1:crop_y2, crop_x1:crop_x2]
                
                if face_roi.size > 0:
                    mesh_results = face_mesh.process(face_roi)
                    if mesh_results and mesh_results.multi_face_landmarks:
                        lm = mesh_results.multi_face_landmarks[0].landmark
                        roi_h = crop_y2 - crop_y1
                        
                        face_h = abs(lm[10].y - lm[152].y) * roi_h
                        lip_dist = abs(lm[13].y - lm[14].y) * roi_h
                        norm_lip_dist = lip_dist / face_h if face_h > 0 else 0

                        mc_id = None
                        for existing_id, cx in mc_centers.items():
                            if abs(cx - nose_x) < 150:
                                mc_id = existing_id
                                break
                        
                        if mc_id is None:
                            mc_id = len(mc_centers)
                            mc_centers[mc_id] = nose_x

                        current_frame_data[mc_id] = norm_lip_dist

        raw_frame_lips.append(current_frame_data)

    detector.close()
    face_mesh.close()

    total_actual_frames = len(raw_frame_lips)
    if total_actual_frames == 0:
        cap.release()
        return

    window_size = int(fps * 0.8)
    min_hold_frames = int(fps * 1.2)
    raw_speakers = []

    for f in range(total_actual_frames):
        start_f = max(0, f - window_size // 2)
        end_f = min(total_actual_frames, f + window_size // 2)
        
        best_mc_id = None
        max_var = -1
        
        for mc_id in mc_centers:
            lip_sub = [raw_frame_lips[i].get(mc_id, 0.0) for i in range(start_f, end_f)]
            var = np.std(lip_sub) if len(lip_sub) > 0 else 0
            
            if var > max_var and var > 0.003:
                max_var = var
                best_mc_id = mc_id
        
        raw_speakers.append(mc_centers[best_mc_id] if best_mc_id is not None else None)

    default_center_x = orig_w // 2
    if target_bbox and len(target_bbox) == 4:
        x1, y1, x2, y2 = target_bbox
        default_center_x = (x1 + x2) // 2

    first_speaker_x = next((x for x in raw_speakers if x is not None), None)
    if first_speaker_x is None:
        first_speaker_x = mc_centers[0] if len(mc_centers) > 0 else default_center_x

    frame_speakers = []
    current_speaker_x = first_speaker_x

    for x in raw_speakers:
        if x is not None:
            current_speaker_x = x
        frame_speakers.append(current_speaker_x)

    final_x_targets = []
    current_x = frame_speakers[0]
    hold_count = 0

    for f in range(total_actual_frames):
        target_x = frame_speakers[f]
        if target_x != current_x:
            if hold_count >= min_hold_frames:
                current_x = target_x
                hold_count = 0
            else:
                hold_count += 1
        else:
            hold_count += 1
        final_x_targets.append(current_x)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (target_w, orig_h))

    if not out.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(output_path, fourcc, fps, (target_w, orig_h))

    f = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or f >= total_actual_frames: break

        center_x = int(final_x_targets[f])
        half_w = target_w // 2
        
        x_start = max(0, min(center_x - half_w, orig_w - target_w))
        x_end = x_start + target_w

        cropped_frame = frame[0:orig_h, x_start:x_end]
        if cropped_frame.shape[1] != target_w or cropped_frame.shape[0] != orig_h:
            cropped_frame = cv2.resize(cropped_frame, (target_w, orig_h))
        cropped_frame = np.ascontiguousarray(cropped_frame)
        out.write(cropped_frame)
        f += 1

    cap.release()
    out.release()
    print(f"✅ [Hard Cut] Xuất file thành công: {output_path}")