from pathlib import Path

from ultralytics import YOLO


COCO_CLASSES = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "motorcycle": 3,
    "bus": 5,
    "truck": 7,
}


def parse_classes(class_names):
    class_ids = set()
    for name in class_names:
        key = str(name).strip().lower()
        if key == "all":
            return None
        if key.isdigit():
            class_ids.add(int(key))
            continue
        if key not in COCO_CLASSES:
            valid = ", ".join(sorted(COCO_CLASSES))
            raise ValueError(f"Unknown class '{name}'. Valid classes: {valid}, all, or numeric ids")
        class_ids.add(COCO_CLASSES[key])
    return class_ids


class YOLODetector:
    def __init__(self, model_path):
        self.model = YOLO(str(Path(model_path)))

    @property
    def names(self):
        return self.model.names

    def detect(self, frame, conf_threshold, class_filter):
        results = self.model(frame, conf=conf_threshold, verbose=False)[0]
        detections = []

        for box in results.boxes:
            class_id = int(box.cls[0].item())
            if class_filter is not None and class_id not in class_filter:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            confidence = float(box.conf[0].item())
            detections.append(([x1, y1, x2 - x1, y2 - y1], confidence, class_id))

        return detections
