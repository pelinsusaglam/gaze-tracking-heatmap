# Gaze Tracking & Attention Heatmap

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-FaceLandmarker-0097A7)](https://developers.google.com/mediapipe)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A real-time webcam gaze-tracking and attention-monitoring application built with Python and MediaPipe. It tracks iris movement, 3D head pose, and Eye Aspect Ratio (EAR) to record valid on-screen gaze points and exports a Gaussian-smoothed attention heatmap (`gaze_heatmap.png`) at the end of the session.

## Example Output

At the end of a session, all valid gaze points (`looking=True`) are smoothed with a Gaussian filter and exported as a high-resolution heatmap:

![Sample Gaze Tracking Heatmap Output](assets/sample_heatmap.png)

> The sample output above visualizes 940 gaze points across a 1920×1080 screen, highlighting the most focused regions in bright yellow.

## Features

- **9-Point Interactive Calibration:** Full-screen animated calibration maps normalized iris ratios to screen pixel coordinates (saved to `calibration.npz` for reuse).
- **Real-Time Attention Detection:**
  - **Head Pose Estimation:** Computes Pitch, Yaw, and Roll from the 3D facial transformation matrix and pauses gaze recording when the user looks away.
  - **Eye Aspect Ratio (EAR):** Monitors blink/closure duration and flags prolonged eye closure (`>= 2.0s`).
  - **Iris Offset Filtering:** Detects extreme iris deviations from the geometric eye-frame center.
- **Live HUD Overlay:** Displays real-time attention status (`BAKIYOR` / `BAKMIYOR`), head pose angles, EAR, predicted screen coordinates, and session timers on the camera feed.
- **Cross-Platform Support:** Automatically detects primary screen resolution on macOS, Windows, and Linux.

## How It Works

1. **Calibration:** During the 9-point calibration, normalized horizontal and vertical iris ratios `(h, v)` are collected for both eyes and fitted to screen coordinates using least-squares linear regression.
2. **Gaze Tracking & Filtering:** For each video frame, MediaPipe `FaceLandmarker` extracts 478 face/iris landmarks. Gaze coordinates are recorded only while the user is actively looking at the screen.
3. **Heatmap Generation:** Pressing `ESC` aggregates the recorded gaze points onto a screen-sized matrix, applies `scipy.ndimage.gaussian_filter`, and saves the visualization via `matplotlib`.

## Tech Stack

| Library | Purpose |
|---------|---------|
| **MediaPipe** | Face landmark detection, iris tracking, and 3D head pose matrix |
| **OpenCV** | Webcam capture, calibration UI, and live HUD rendering |
| **NumPy** | Matrix operations and least-squares linear regression model |
| **SciPy** | Gaussian smoothing for heatmap density estimation |
| **Matplotlib** | Heatmap visualization and PNG export |

## Installation

```bash
# Clone the repository
git clone https://github.com/pelinsusaglam/gaze-tracking-heatmap.git
cd gaze-tracking-heatmap

# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
python heatmap.py
```

### Optional CLI Arguments

```bash
python heatmap.py --camera 0 --output output.png --recalibrate --no-open
```

- `--camera`: Camera device index (default: `0`)
- `--model`: Path to the `face_landmarker.task` model file
- `--calib-file`: Path to the calibration file (default: `calibration.npz`)
- `--output`: Output heatmap PNG path (default: `gaze_heatmap.png`)
- `--recalibrate`: Ignore existing calibration and run a new 9-point calibration
- `--no-open`: Do not automatically open the generated heatmap image

### Controls

- If an existing calibration is found, press **`E`** to reuse it, **`Y`** to recalibrate, or **`ESC`** to exit.
- During tracking, press **`ESC`** to end the session and generate the heatmap.

## Tests

Run the unit tests for core math, attention logic, and heatmap generation:

```bash
python3 -m unittest discover -s tests -v
```

## Requirements

- Python 3.8+
- Webcam
- `face_landmarker.task` model file (included in the repository root)
