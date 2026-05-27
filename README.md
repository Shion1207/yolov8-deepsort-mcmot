# MCMOT Global ID Pipeline

![MCMOT pipeline](docs/pipeline.svg)

Pipeline:

```text
Multi-Camera Inputs
        v
YOLOv8 Detection
        v
DeepSORT Tracking
        v
ResNet18 ReID
        v
Global ID Association
        v
Outputs & Logging
```

YOLOv8 detects objects in each camera stream. DeepSORT keeps a local track ID per
camera. ResNet18 extracts appearance features from each tracked crop, then
`GlobalIDManager` compares ReID galleries across cameras with cosine similarity
to assign a shared Global ID.

Folder structure:

```text
mcmot_global/
  configs/default.toml      # Pipeline configuration
  detector.py               # YOLOv8 detection wrapper
  reid.py                   # ResNet18 feature extractor
  global_id.py              # Cross-camera Global ID manager and CSV loggers
  video_worker.py           # Per-camera processing loop
  run.py                    # Main entrypoint
docs/
  pipeline.svg              # Pipeline diagram for GitHub README
```

Run from the project root:

```powershell
python mcmot_global\run.py --display
```

Default sources:

```text
cam1=cam0_RLC.mp4
cam2=cam1_RLC.mp4
```

Place your input videos in the project root or update `mcmot_global/configs/default.toml`.

Track vehicles:

```powershell
python mcmot_global\run.py --classes car motorcycle bus truck --display
```

Use a custom config:

```powershell
python mcmot_global\run.py --config mcmot_global\configs\default.toml --display
```

Tune Global ID matching:

```powershell
python mcmot_global\run.py --match-threshold 0.75 --min-hits-for-global 5 --gallery-size 12 --display
```

Outputs:

```text
outputs_global/
```

Output files:

```text
cam1_global_id.mp4          # Video with Global ID labels
cam2_global_id.mp4
tracks.csv                  # Frame-level local/global track log
global_features.csv         # ReID feature log
global_matches.csv          # Cross-camera match events
```

Label format:

```text
G3 | cam1-L7 | person | 42.5px/s
```

Meaning:

```text
G3       = Global ID shared across cameras
cam1-L7  = Local DeepSORT ID 7 in camera 1
person   = YOLO class
42.5px/s = Approximate pixel speed
```
