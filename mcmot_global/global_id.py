import csv
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np


def cosine_similarity(left, right):
    left_norm = np.linalg.norm(left)
    right_norm = np.linalg.norm(right)
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return float(np.dot(left, right) / (left_norm * right_norm))


class GlobalIDManager:
    def __init__(
        self,
        match_threshold=0.72,
        update_alpha=0.2,
        gallery_size=8,
        same_camera_match=False,
    ):
        self.match_threshold = match_threshold
        self.update_alpha = update_alpha
        self.gallery_size = gallery_size
        self.same_camera_match = same_camera_match
        self.lock = threading.Lock()
        self.next_global_id = 1
        self.track_map = {}
        self.gallery = {}
        self.last_match_event = None

    def assign(self, cam_id, local_track_id, class_name, feature):
        key = (cam_id, str(local_track_id))
        with self.lock:
            self.last_match_event = None
            if key in self.track_map:
                global_id = self.track_map[key]
                self._update_gallery(global_id, cam_id, class_name, feature)
                return global_id, 1.0, False

            global_id, score = self._best_match(cam_id, class_name, feature)
            is_new = False
            if global_id is None or score < self.match_threshold:
                global_id = self.next_global_id
                self.next_global_id += 1
                self.gallery[global_id] = {
                    "centroid": feature.copy() if feature is not None else None,
                    "features": self._new_feature_queue(feature),
                    "class": class_name,
                    "cameras": {cam_id},
                    "tracks": {key},
                    "last_seen": time.time(),
                }
                is_new = True
            else:
                self._update_gallery(global_id, cam_id, class_name, feature)
                self.last_match_event = {
                    "global_id": global_id,
                    "local_id": local_track_id,
                    "camera": cam_id,
                    "class": class_name,
                    "similarity": score,
                    "time": time.time(),
                }

            self.track_map[key] = global_id
            self.gallery[global_id]["tracks"].add(key)
            return global_id, score, is_new

    def _best_match(self, cam_id, class_name, feature):
        if feature is None:
            return None, 0.0

        best_id = None
        best_score = 0.0
        for global_id, item in self.gallery.items():
            if item["centroid"] is None:
                continue
            if item["class"] != class_name:
                continue
            if not self.same_camera_match and cam_id in item["cameras"]:
                continue

            score = self._gallery_score(feature, item)
            if score > best_score:
                best_id = global_id
                best_score = score

        return best_id, best_score

    def _update_gallery(self, global_id, cam_id, class_name, feature):
        item = self.gallery[global_id]
        item["cameras"].add(cam_id)
        item["class"] = class_name
        item["last_seen"] = time.time()

        if feature is None:
            return
        item["features"].append(feature.copy())
        if item["centroid"] is None:
            item["centroid"] = feature.copy()
            return

        updated = (1 - self.update_alpha) * item["centroid"] + self.update_alpha * feature
        norm = np.linalg.norm(updated)
        item["centroid"] = updated / norm if norm > 0 else updated

    def _new_feature_queue(self, feature):
        queue = deque(maxlen=self.gallery_size)
        if feature is not None:
            queue.append(feature.copy())
        return queue

    def _gallery_score(self, feature, item):
        centroid_score = cosine_similarity(feature, item["centroid"])
        sample_scores = [cosine_similarity(feature, sample) for sample in item["features"]]
        best_sample_score = max(sample_scores) if sample_scores else 0.0
        return max(centroid_score, best_sample_score)


class MultiCSVLogger:
    def __init__(self, features_path, tracks_path, matches_path):
        self.features_path = Path(features_path)
        self.tracks_path = Path(tracks_path)
        self.matches_path = Path(matches_path)
        for output_path in (self.features_path, self.tracks_path, self.matches_path):
            output_path.parent.mkdir(parents=True, exist_ok=True)

        self.lock = threading.Lock()
        with self.features_path.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(
                ["global_id", "local_id", "camera", "class", "similarity", "time", "feature"]
            )
        with self.tracks_path.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(
                [
                    "frame",
                    "time",
                    "camera",
                    "global_id",
                    "local_id",
                    "class",
                    "x1",
                    "y1",
                    "x2",
                    "y2",
                    "speed_pps",
                    "similarity",
                ]
            )
        with self.matches_path.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(["time", "global_id", "camera", "local_id", "class", "similarity"])

    def log_feature(self, global_id, local_id, cam_id, class_name, similarity, feature):
        if feature is None:
            return
        with self.lock:
            with self.features_path.open("a", newline="", encoding="utf-8") as file:
                csv.writer(file).writerow(
                    [global_id, local_id, cam_id, class_name, similarity, time.time(), feature.tolist()]
                )

    def log_track(self, frame_idx, cam_id, global_id, local_id, class_name, bbox, speed_pps, similarity):
        x1, y1, x2, y2 = bbox
        with self.lock:
            with self.tracks_path.open("a", newline="", encoding="utf-8") as file:
                csv.writer(file).writerow(
                    [
                        frame_idx,
                        time.time(),
                        cam_id,
                        global_id,
                        local_id,
                        class_name,
                        x1,
                        y1,
                        x2,
                        y2,
                        speed_pps,
                        similarity,
                    ]
                )

    def log_match(self, match_event):
        if not match_event:
            return
        with self.lock:
            with self.matches_path.open("a", newline="", encoding="utf-8") as file:
                csv.writer(file).writerow(
                    [
                        match_event["time"],
                        match_event["global_id"],
                        match_event["camera"],
                        match_event["local_id"],
                        match_event["class"],
                        match_event["similarity"],
                    ]
                )
