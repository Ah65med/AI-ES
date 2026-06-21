# Smart City Traffic Monitoring System

A multi-module AI pipeline for intelligent urban traffic monitoring. The
system combines computer vision, audio classification, and graph-based
pathfinding to detect incidents, identify emergency sounds, and route
emergency vehicles through a city road network.

Built as an Artificial Intelligence course project.

## Contributors

- [@hassan](https://github.com/hassan-069)
- [@ahmed](https://github.com/Ah65med)
- [@neha](https://github.com/nehalq)
- [@shayan](https://github.com/sfxdeve)

## Modules

### Module 1 — Object Detection (`module1-object-classifier.ipynb`)
Detects vehicles on road footage using two approaches side by side:

- **Haar Cascade** — classical computer vision using a pre-trained `cars.xml`
  cascade classifier. Draws blue bounding boxes around detected cars.
- **YOLOv8x** — deep learning object detection using Ultralytics YOLOv8.
  Detects and labels all objects with confidence scores in red.

Both models process the same input road video and write their outputs to
separate files for comparison.

### Module 2 — Sound Classification (`module2-sound-classifier.ipynb`)
Classifies urban audio events using Google's YAMNet model (loaded via
TensorFlow Hub). Detects three categories of city sound events:

| Category | Sounds Detected |
|---|---|
| `emergency_siren` | Siren, Police car siren, Ambulance siren |
| `blockage_honk` | Vehicle horn / toot |
| `crash` | Breaking / impact sounds |

Each audio file is analyzed frame by frame. Detections above configurable
confidence thresholds trigger alerts.

### Module 3 — Path Analysis (`module3-path-analysis.ipynb`)
Models Karachi's road network as a directed graph using NetworkX, with 15
real city landmarks as nodes (Clifton Beach, Saddar, Empress Market, Port
Grand, Gulshan, etc.). Each edge carries distance, duration, and traffic
weight attributes.

Implements two graph traversal algorithms from scratch:

- **BFS** — explores neighbors level by level, finds shortest path by
  duration/distance
- **DFS** — explores depth-first using a stack, compared against BFS results

Routes are visualized on a 2D coordinate map of the city.

## Project Structure
ccp/

├── src/

│   ├── module1-object-classifier.ipynb

│   ├── module2-sound-classifier.ipynb

│   ├── module3-path-analysis.ipynb

│   └── cars.xml                  # Haar Cascade car classifier

├── inputs/

│   ├── road.mp4                  # Input road footage

│   ├── police-siren.mp3

│   ├── ambulance.wav

│   ├── car-horn.wav

│   ├── truck-horn.wav

│   └── accident.mp3

└── outputs/

├── haar_video.mp4            # Haar Cascade detection output

└── yolo_video.mp4            # YOLOv8 detection output

CCP Report.pdf

## Requirements

```bash
pip install opencv-python ultralytics tensorflow tensorflow-hub librosa networkx matplotlib
```

## Setup

The YOLOv8 model weights (`yolov8x.pt`) are not included in this repo due
to file size. They are downloaded automatically the first time you run
Module 1:

```python
from ultralytics import YOLO
model = YOLO('yolov8x.pt')  # auto-downloads on first run
```

Place the downloaded file inside `src/` before running the notebook, or
let Ultralytics handle it automatically.

## Running the Project

Open each notebook in Jupyter and run the cells in order:

```bash
jupyter notebook
```

Make sure your working directory is set to `src/` when running Modules 1
and 2, as they reference input/output paths relatively.
