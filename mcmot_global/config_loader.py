import tomllib
from argparse import Namespace
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]


def resolve_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def load_toml_config(config_path):
    with Path(config_path).open("rb") as file:
        return tomllib.load(file)


def sources_from_config(config):
    sources = []
    for source in config.get("sources", []):
        cam_id = str(source["id"])
        value = str(source["path"])
        sources.append(f"{cam_id}={value}")
    return sources


def apply_config_defaults(args):
    config_path = resolve_path(args.config)
    config = load_toml_config(config_path)

    pipeline = config.get("pipeline", {})
    tracker = config.get("tracker", {})
    video = config.get("video", {})
    reid = config.get("reid", {})
    io = config.get("io", {})

    defaults = Namespace(
        model=pipeline.get("model", "yolov8n.pt"),
        classes=pipeline.get("classes", ["person"]),
        conf=pipeline.get("confidence", 0.5),
        match_threshold=pipeline.get("match_threshold", 0.72),
        same_camera_match=pipeline.get("same_camera_match", False),
        max_age=tracker.get("max_age", 15),
        min_hits_for_global=tracker.get("min_hits_for_global", 3),
        width=video.get("width", 640),
        height=video.get("height", 360),
        fps=video.get("fps", 25.0),
        display=video.get("display", False),
        gallery_size=reid.get("gallery_size", 8),
        update_alpha=reid.get("update_alpha", 0.2),
        output_dir=io.get("output_dir", "outputs_global"),
        features=io.get("features_csv", "outputs_global/global_features.csv"),
        tracks=io.get("tracks_csv", "outputs_global/tracks.csv"),
        matches=io.get("matches_csv", "outputs_global/global_matches.csv"),
        source=sources_from_config(config),
    )

    for key, value in vars(defaults).items():
        current = getattr(args, key, None)
        if current is None:
            setattr(args, key, value)

    return args
