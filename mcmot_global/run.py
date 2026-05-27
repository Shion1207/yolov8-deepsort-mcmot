import argparse
import threading
from pathlib import Path

import torch

from config_loader import apply_config_defaults
from global_id import GlobalIDManager, MultiCSVLogger
from video_worker import process_camera


BASE_DIR = Path(__file__).resolve().parents[1]


def resolve_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def parse_sources(source_args):
    sources = {}
    for item in source_args:
        if "=" not in item:
            raise ValueError(f"Invalid source '{item}'. Use cam_id=path_or_camera_index")
        cam_id, source = item.split("=", 1)
        cam_id = cam_id.strip()
        source = source.strip()
        if not cam_id or not source:
            raise ValueError(f"Invalid source '{item}'. Use cam_id=path_or_camera_index")
        sources[cam_id] = int(source) if source.isdigit() else str(resolve_path(source))
    return sources


def build_parser():
    parser = argparse.ArgumentParser(description="YOLOv8 + DeepSORT + ReID Global ID MCMOT pipeline")
    parser.add_argument("--config", default="mcmot_global/configs/default.toml", help="TOML config path")
    parser.add_argument("--source", action="append", help="Camera source, format cam_id=video_path_or_index")
    parser.add_argument("--model", help="YOLO model path, relative to AGV_Autonomos_Swarm_LAB")
    parser.add_argument("--classes", nargs="+", help="Classes to track: person, car, all, ...")
    parser.add_argument("--conf", type=float, help="YOLO confidence threshold")
    parser.add_argument("--match-threshold", type=float, help="Cosine threshold for cross-camera ID match")
    parser.add_argument("--same-camera-match", action="store_true", default=None, help="Allow matching IDs in same camera")
    parser.add_argument("--max-age", type=int, help="DeepSORT max_age")
    parser.add_argument("--min-hits-for-global", type=int, help="Frames before assigning a Global ID")
    parser.add_argument("--gallery-size", type=int, help="Number of ReID samples kept per Global ID")
    parser.add_argument("--update-alpha", type=float, help="Gallery centroid update alpha")
    parser.add_argument("--width", type=int, help="Output width")
    parser.add_argument("--height", type=int, help="Output height")
    parser.add_argument("--fps", type=float, help="Fallback FPS")
    parser.add_argument("--output-dir", help="Output folder")
    parser.add_argument("--features", help="CSV feature log")
    parser.add_argument("--tracks", help="CSV track log")
    parser.add_argument("--matches", help="CSV cross-camera match event log")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cpu or cuda")
    parser.add_argument("--display", action="store_true", default=None, help="Show OpenCV windows")
    return parser


def main():
    parser = build_parser()
    config = apply_config_defaults(parser.parse_args())

    config.model = str(resolve_path(config.model))
    config.output_dir = str(resolve_path(config.output_dir))
    config.features = str(resolve_path(config.features))
    config.tracks = str(resolve_path(config.tracks))
    config.matches = str(resolve_path(config.matches))

    sources = parse_sources(config.source)
    global_ids = GlobalIDManager(
        match_threshold=config.match_threshold,
        update_alpha=config.update_alpha,
        gallery_size=config.gallery_size,
        same_camera_match=config.same_camera_match,
    )
    logger = MultiCSVLogger(config.features, config.tracks, config.matches)

    threads = []
    for cam_id, source in sources.items():
        thread = threading.Thread(
            target=process_camera,
            args=(cam_id, source, config, global_ids, logger),
        )
        thread.start()
        threads.append(thread)

    for thread in threads:
        thread.join()

    print("[INFO] Done. Videos, tracks.csv, global_matches.csv, and global_features.csv are in the output folder.")


if __name__ == "__main__":
    main()
