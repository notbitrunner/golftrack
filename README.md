# OpenGolfSim Pen Swing Tracker

An **object-based** computer vision swing tracker for mini-golf pen swings. It tracks your pen as a physical object through your camera using OpenCV tracking algorithms (CSRT/KCF/MOSSE), converts the motion into golf shot data, and sends it to [OpenGolfSim](https://help.opengolfsim.com/) via the Developer API (TCP port 3111).

## How it works

1. **Select the pen as an object** — Start the camera, then click **Select Object** and drag a box around your pen tip in the video feed. The tracker locks onto it.
2. **Object tracking** — CSRT (most accurate), KCF (faster), or MOSSE (fastest) follows the pen across frames with Kalman filtering + median outlier rejection + position locking.
3. **Fallback re-acquisition** — If the tracker loses the pen, HSV color detection re-acquires it and re-initializes the object tracker automatically.
4. **Swing detection** — Speed thresholds detect swing start, impact (peak speed), and follow-through.
5. **Physics mapping** — Peak swing speed → club speed → ball speed; swing plane → launch angle; swing path → horizontal launch & spin axis.
6. **OpenGolfSim integration** — Shot data is sent over TCP to OpenGolfSim Desktop, which simulates the shot and returns carry/total/lateral results.

## Files

| File | Purpose |
|------|---------|
| `main.py` | PyQt6 GUI — object selection, two-point tracking, calibration wizard, swing stats, shot results |
| `ogs_client.py` | TCP client for OpenGolfSim Developer API (port 3111) |
| `object_tracker.py` | Object-based tracker (CSRT/KCF/MOSSE) + optical flow fallback + Kalman + median |
| `swing_detector.py` | Swing detection with face angle from two-point tracking |
| `physics_mapper.py` | Maps swing metrics + face angle to OpenGolfSim shot parameters |
| `config.yaml` | Configuration (tracker algo, backend, HSV fallback, physics, calibration) |
| `requirements.txt` | Python dependencies |
| `README.md` | Setup & usage instructions |

## Installation

```bash
cd golftrack
pip install -r requirements.txt
python main.py
```

## Setup OpenGolfSim

1. Install and launch **OpenGolfSim Desktop**.
2. Enable the Developer API (TCP port `3111`).
3. In the tracker, click **Connect to OpenGolfSim**.

## Using the tracker

### Object tracking (recommended)

1. Click **Start Camera**.
2. Hold your pen in the camera view.
3. Click **Select Object (drag on pen)** — your cursor becomes a crosshair.
4. **Click and drag a box around the pen tip** in the video feed. A yellow box marks the selection.
5. The tracker locks on and shows `LOCKED` with a yellow prediction zone around the pen.
6. Make a mini-golf pen swing — the tracker detects it and sends the shot to OpenGolfSim.
7. View results in the **Shot Result** panel (carry, total, lateral, height).

### Without selecting an object (HSV fallback)

Click on the pen tip in the video feed to calibrate the HSV fallback color. The tracker uses color detection to find the pen without an explicit object selection.

### Backend selection

| Backend | Description |
|---------|-------------|
| **CPU** | OpenCV legacy trackers (CSRT/KCF/MOSSE) — always available |
| **GPU (CUDA)** | OpenCV CUDA trackers — only if OpenCV built with CUDA |
| **NPU (OpenVINO)** | Intel NPU inference via OpenVINO — requires `pip install openvino` + an IR model (.xml + .bin) |

## Tracking Accuracy Improvements

### Optical Flow Fallback
When the object tracker briefly loses the pen (occlusion, fast motion), Lucas-Kanade optical flow bridges the gap for several frames instead of immediately falling back to HSV color detection. This prevents tracking drops during the swing.

### Two-Point Tracking (Face Angle)
Select both the pen **tip** and **grip end** as separate ROIs. The tracker follows both points, enabling real face angle measurement at impact:

| Without two-point | With two-point |
|-------------------|----------------|
| Spin axis guessed from swing path | Spin axis from actual pen face angle |
| Less accurate shot shape | Draw/fade based on real face angle |

To enable: check **Two-point tracking**, then select TIP ROI, then select GRIP END ROI.

### Auto-Calibration Wizard
The pixels-to-mph conversion factor is environment-specific (camera distance, lens, lighting). The calibration wizard walks you through:

1. **Measure swing speed** — make a normal pen swing while watching the px/s readout
2. **Enter known club speed** — estimate your actual swing speed (gentle putt: 15-25 mph, normal chip: 25-40 mph, full swing: 40-60 mph)
3. **Applies calibration factor** — corrects all future ball speed estimates

Click **Calibration Wizard** in the Object Tracker Configuration panel.

### Kalman + Median Filtering
- **Kalman filter** predicts pen position between frames, reducing jitter
- **Median filter** rejects single-frame outlier spikes
- **Position locking** rejects detections outside a radius of the last good position
- **Jump rejection** ignores teleport-like single-frame movements

## Intel NPU (OpenVINO) Setup

The NPU backend uses OpenVINO to run object detection on Intel NPU hardware. Detection results feed into the Kalman filter for smooth tracking.

### Prerequisites

```bash
pip install openvino
```

You also need an **OpenVINO IR model** (`.xml` + `.bin`) trained to detect pens or small objects. If you don't have one, you can convert any ONNX/PyTorch/TensorFlow detection model with the OpenVINO Model Converter:

```bash
mo --model model.onnx --output_dir models/
```

### Configuration

In `config.yaml` or the UI:

```yaml
object_tracking:
  backend: "npu"
  openvino_model_xml: "models/pen_detection.xml"
  openvino_device: "NPU"     # NPU / CPU / GPU / AUTO
  openvino_confidence: 0.5
```

### In the UI

1. Select **NPU (OpenVINO)** from the Backend dropdown
2. Enter the path to your `.xml` model file in **OpenVINO model XML**
3. The tracker will run detection on the NPU each frame and smooth results with Kalman + median filtering
4. If OpenVINO isn't installed or the model isn't found, it falls back to CPU tracking automatically


### Algorithm selection

| Algorithm | Best for |
|-----------|----------|
| **CSRT** | Best accuracy, handles scale/rotation changes well |
| **KCF** | Faster, good for smooth motion |
| **MOSSE** | Fastest, lowest CPU usage |

### Without a webcam (demo mode)

Click **Demo Shot (test OGS connection)** to send a test shot to OpenGolfSim and verify the connection works. Use the **Manual Shot Tester** to send custom shot values.

## Controls

| Control | What it does |
|---------|-------------|
| Connect to OpenGolfSim | TCP connect to port 3111 |
| Start Camera | Open webcam |
| Select Object | Enable click-drag ROI selection on the video feed |
| Click on video feed | Calibrate HSV fallback color at click point |
| Show HSV fallback mask | Debug view: red = detected fallback color |
| Auto-send shots | Automatically send detected swings to OGS |
| Demo Shot | Send a test shot without camera |
| Manual Shot Tester | Send custom shot values |

## Configuration (`config.yaml`)

Key sections:

```yaml
object_tracking:
  algorithm: "csrt"        # csrt / kcf / mosse
  backend: "cpu"           # cpu / gpu / npu
  lock_window_px: 120      # Position lock radius
  jump_reject_px: 60       # Max single-frame jump (rejects teleport noise)
  kalman_process_noise: 2.0   # Higher = more responsive
  kalman_measurement_noise: 8.0 # Higher = smoother
  hsv_lower: [40, 100, 100]   # Fallback color calibration
  hsv_upper: [80, 255, 255]
```

## OpenGolfSim API details

Sends JSON over TCP to `127.0.0.1:3111`:
- `{"type": "device", "status": "ready"}` — marks the launch monitor ready
- `{"type": "shot", "unit": "imperial", "shot": {ballSpeed, verticalLaunchAngle, horizontalLaunchAngle, spinAxis, spinSpeed}}`

Receives `player` and `shot result` events displayed in the UI.

## Troubleshooting

- **Tracker won't lock**: Make sure you dragged a box tightly around the pen tip. Try CSRT for best accuracy.
- **Pen lost during swing**: The HSV fallback will re-acquire it. Calibrate the HSV color first by clicking on the pen tip.
- **Jittery tracking**: Raise **Kalman meas noise** or **Smooth (frames)**. Lower **Lock window**.
- **Camera won't start**: Close other apps using the webcam. Try a different `device_id` in `config.yaml`.
- **Can't connect to OpenGolfSim**: Confirm OpenGolfSim Desktop is running with the Developer API enabled on port 3111. Check your firewall.

## License

MIT
