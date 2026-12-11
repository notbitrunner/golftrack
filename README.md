# OpenGolfSim Pen Swing Tracker

A webcam + computer vision swing tracker for mini-golf pen swings. It detects your pen swing through your camera, converts the motion into golf shot data, and sends it to [OpenGolfSim](https://help.opengolfsim.com/) via the Developer API (TCP port 3111).

## How it works

1. **Camera tracks the pen** — HSV color detection finds a colored pen tip (or MediaPipe tracks your index finger as a proxy).
2. **Click to auto-calibrate** — Click directly on the pen tip in the camera feed; the app samples the color, computes HSV ranges, applies them instantly, and saves to `config.yaml`.
3. **Swing detection** — Speed thresholds detect swing start, impact (peak speed), and follow-through. Tuned for small mini-golf pen swings.
4. **Physics mapping** — Peak swing speed → club speed → ball speed; swing plane → launch angle; swing path → horizontal launch & spin axis.
5. **OpenGolfSim integration** — Shot data is sent over TCP to OpenGolfSim Desktop, which simulates the shot and returns carry/total/lateral results.

## Files

| File | Purpose |
|------|---------|
| `main.py` | PyQt6 GUI — video feed, click-to-calibrate, controls, shot stats, manual/demo shot testers |
| `ogs_client.py` | TCP client for OpenGolfSim Developer API (port 3111) |
| `pen_tracker.py` | Webcam capture + pen/finger tracking (OpenCV + MediaPipe) |
| `swing_detector.py` | Swing start/impact/end detection (mini-golf tuned) |
| `physics_mapper.py` | Maps swing metrics to OpenGolfSim shot parameters |
| `config.yaml` | Configuration (auto-updated with calibrated HSV values) |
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

### With a webcam (recommended)

1. Click **Start Camera**.
2. Hold a bright colored pen (neon green or orange cap works best) in the camera view.
3. **Click directly on the pen tip** in the video feed to auto-calibrate the color. A yellow crosshair marks the click point and the border turns your pen's color. HSV values are saved to `config.yaml`.
4. Toggle **Show HSV mask (debug)** to see what the tracker is detecting (red = detected area).
5. Make a mini-golf pen swing. The tracker detects it and sends the shot to OpenGolfSim.
6. View results in the **Shot Result** panel (carry, total, lateral, height).

### Without a webcam (demo mode)

Click **Demo Shot (test OGS connection)** to send a test shot to OpenGolfSim and verify the connection works. Use the **Manual Shot Tester** to send custom shot values.

## Controls

| Control | What it does |
|---------|-------------|
| Connect to OpenGolfSim | TCP connect to port 3111 |
| Start Camera | Open webcam |
| Click on video feed | Auto-calibrate pen color at click point |
| Show HSV mask | Debug view: red = detected pen color |
| Auto-send shots | Automatically send detected swings to OGS |
| Demo Shot | Send a test shot (60 mph, 15° launch) without camera |
| Manual Shot Tester | Send custom shot values |

## Calibration

- **Color tracking**: Click on your pen tip in the camera view. The app samples a 5×5 pixel neighborhood, converts to HSV, sets ranges (±35 Hue, ±80 Sat/Val), and saves to `config.yaml`.
- **MediaPipe mode**: Switch the dropdown to "MediaPipe Hand" — your index finger tip is tracked as the pen (no colored object needed).
- If detection is poor, adjust `pen_tracking.color_hsv_lower` / `color_hsv_upper` in `config.yaml` manually, or re-click to recalibrate.

## OpenGolfSim API details

Sends JSON over TCP to `127.0.0.1:3111`:
- `{"type": "device", "status": "ready"}` — marks the launch monitor ready
- `{"type": "shot", "unit": "imperial", "shot": {ballSpeed, verticalLaunchAngle, horizontalLaunchAngle, spinAxis, spinSpeed}}`

Receives `player` and `shot result` events displayed in the UI.

## Troubleshooting

- **Camera won't start**: Close other apps using the webcam. Try a different `device_id` (1, 2, etc.) in `config.yaml`.
- **Pen not detected**: Use a brightly colored pen tip. Click on it to calibrate. Enable **Show HSV mask** to verify red appears on the pen.
- **Can't connect to OpenGolfSim**: Confirm OpenGolfSim Desktop is running with the Developer API enabled on port 3111. Check your firewall.
- **Swings not detected**: Swing slower/faster — the detector looks for speed changes. Lower `swing_detection.start_speed_threshold` in `config.yaml` if needed.
- **No shot result**: Make sure **Auto-send shots** is checked and OGS shows "connected".

## License

MIT

## Notes
Tested on Windows 11 26H2, was not tested on Linux.
