import time
from pathlib import Path

import cv2
import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort

from detector import YOLODetector, parse_classes
from reid import FeatureExtractor


def clip_bbox(x1, y1, x2, y2, width, height):
    x1 = max(0, min(int(x1), width - 1))
    y1 = max(0, min(int(y1), height - 1))
    x2 = max(0, min(int(x2), width - 1))
    y2 = max(0, min(int(y2), height - 1))
    return x1, y1, x2, y2


def process_camera(cam_id, source, config, global_ids, logger):
    detector = YOLODetector(config.model)
    tracker = DeepSort(max_age=config.max_age)
    extractor = FeatureExtractor(config.device)
    class_filter = parse_classes(config.classes)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] {cam_id}: cannot open source {source}")
        return

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{cam_id}_global_id.mp4"
    fps = cap.get(cv2.CAP_PROP_FPS) or config.fps

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (config.width, config.height),
    )

    track_history = {}
    track_hits = {}
    pending_global_ids = {}
    frame_idx = 0
    print(f"[INFO] {cam_id}: started source={source}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_idx += 1
            frame = cv2.resize(frame, (config.width, config.height))
            frame_time = time.time()
            detections = detector.detect(frame, config.conf, class_filter)
            tracks = tracker.update_tracks(detections, frame=frame)

            for track in tracks:
                if not track.is_confirmed():
                    continue

                local_id = track.track_id
                x1, y1, x2, y2 = map(int, track.to_ltrb())
                x1, y1, x2, y2 = clip_bbox(x1, y1, x2, y2, config.width, config.height)
                if x2 <= x1 or y2 <= y1:
                    continue

                class_id = getattr(track, "det_class", None)
                if class_id is None:
                    try:
                        class_id = int(track.last_detection.class_idx)
                    except Exception:
                        class_id = -1
                class_name = detector.names.get(int(class_id), "object")

                center = (int((x1 + x2) / 2), int(y2))
                speed_pps = 0.0
                if local_id in track_history:
                    previous_center, previous_time = track_history[local_id]
                    dt = frame_time - previous_time
                    if dt > 0:
                        speed_pps = np.linalg.norm(np.array(center) - np.array(previous_center)) / dt
                track_history[local_id] = (center, frame_time)

                crop = frame[y1:y2, x1:x2]
                feature = extractor.extract(crop)

                track_key = str(local_id)
                track_hits[track_key] = track_hits.get(track_key, 0) + 1
                if track_hits[track_key] >= config.min_hits_for_global:
                    global_id, similarity, is_new = global_ids.assign(cam_id, local_id, class_name, feature)
                    pending_global_ids[track_key] = global_id
                    logger.log_feature(global_id, local_id, cam_id, class_name, similarity, feature)
                    logger.log_match(global_ids.last_match_event)
                else:
                    global_id = pending_global_ids.get(track_key)
                    similarity = 0.0
                    is_new = True

                logger.log_track(
                    frame_idx,
                    cam_id,
                    global_id if global_id is not None else "",
                    local_id,
                    class_name,
                    (x1, y1, x2, y2),
                    speed_pps,
                    similarity,
                )

                color = (40, 220, 80) if not is_new else (0, 180, 255)
                id_label = f"G{global_id}" if global_id is not None else "G?"
                label = f"{id_label} | {cam_id}-L{local_id} | {class_name} | {speed_pps:.1f}px/s"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    label,
                    (x1, max(18, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )

            writer.write(frame)
            if config.display:
                cv2.imshow(cam_id, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        writer.release()
        if config.display:
            cv2.destroyWindow(cam_id)
        print(f"[INFO] {cam_id}: saved {output_path}")
