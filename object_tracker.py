"""Object-Based Pen Tracking.

Uses OpenCV object tracking algorithms (CSRT, KCF, MOSSE) OR OpenVINO-based
object detection on Intel NPU/CPU/GPU for tracking a pen tip.

Features:
- Optical flow fallback when tracker loses target (bridges brief occlusions)
- Two-point tracking: pen tip + grip end for real face angle estimation
- Kalman filter + median filter for smooth position output
- Position locking + jump rejection to prevent false positives

Backends:
- CPU: OpenCV legacy trackers (always available)
- GPU: OpenCV CUDA trackers (only if OpenCV built with CUDA)
- NPU: OpenVINO object detection on Intel NPU
"""

import cv2
import numpy as np
import logging
import time
import math
import os
from typing import Optional, Tuple, List
from dataclasses import dataclass, field
from collections import deque

logger = logging.getLogger(__name__)


@dataclass
class PenPosition:
    x: float          # tip x in pixels
    y: float          # tip y in pixels
    z: float          # depth proxy (contour area or bbox area)
    timestamp: float
    confidence: float # 0..1 detection quality
    grip_x: Optional[float] = None   # grip end x
    grip_y: Optional[float] = None   # grip end y


@dataclass
class SwingMetrics:
    max_speed_px_per_frame: float
    avg_speed_px_per_frame: float
    impact_x: float
    impact_y: float
    swing_path_angle_deg: float      # horizontal swing direction
    swing_plane_angle_deg: float     # vertical swing plane at impact
    face_angle_deg: float            # pen face angle (from two-point tracking)
    duration_frames: int
    duration_seconds: float


class KalmanFilter2D:
    def __init__(self, dt=1.0 / 60.0, process_noise=2.0, measurement_noise=8.0):
        self.dt = dt
        self.state = np.zeros(4, dtype=np.float32)
        self.covariance = np.eye(4, dtype=np.float32) * 100.0
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=np.float32)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float32)
        q = process_noise
        self.Q = np.array([
            [dt**4/4, 0, dt**3/2, 0],
            [0, dt**4/4, 0, dt**3/2],
            [dt**3/2, 0, dt**2, 0],
            [0, dt**3/2, 0, dt**2],
        ], dtype=np.float32) * q
        self.R = np.eye(2, dtype=np.float32) * measurement_noise
        self.initialized = False

    def predict(self):
        self.state = self.F @ self.state
        self.covariance = self.F @ self.covariance @ self.F.T + self.Q
        return float(self.state[0]), float(self.state[1])

    def update(self, x, y):
        z = np.array([x, y], dtype=np.float32)
        if not self.initialized:
            self.state[0] = x
            self.state[1] = y
            self.initialized = True
            return x, y
        self.state = self.F @ self.state
        self.covariance = self.F @ self.covariance @ self.F.T + self.Q
        y_residual = z - self.H @ self.state
        S = self.H @ self.covariance @ self.H.T + self.R
        K = self.covariance @ self.H.T @ np.linalg.inv(S)
        self.state = self.state + K @ y_residual
        I = np.eye(4, dtype=np.float32)
        self.covariance = (I - K @ self.H) @ self.covariance
        return float(self.state[0]), float(self.state[1])


class MedianFilter:
    def __init__(self, window_size=5):
        self.window_size = max(3, window_size | 1)
        self._xs = deque(maxlen=self.window_size)
        self._ys = deque(maxlen=self.window_size)

    def update(self, x, y):
        self._xs.append(x)
        self._ys.append(y)
        xs = sorted(self._xs)
        ys = sorted(self._ys)
        mid = len(xs) // 2
        return float(xs[mid]), float(ys[mid])

    def reset(self):
        self._xs.clear()
        self._ys.clear()


def create_tracker(algorithm: str):
    alg = algorithm.lower()
    constructors = {
        "csrt": [lambda: cv2.TrackerCSRT_create(),
                 lambda: cv2.legacy.TrackerCSRT_create()],
        "kcf":  [lambda: cv2.TrackerKCF_create(),
                 lambda: cv2.legacy.TrackerKCF_create()],
        "mosse":[lambda: cv2.TrackerMOSSE_create(),
                 lambda: cv2.legacy.TrackerMOSSE_create()],
    }
    if alg not in constructors:
        raise ValueError(f"Unknown tracker algorithm: {algorithm}")
    for ctor in constructors[alg]:
        try:
            tracker = ctor()
            if tracker is not None:
                logger.info("Created tracker: %s", algorithm)
                return tracker
        except Exception as e:
            logger.debug("Tracker constructor failed: %s", e)
            continue
    raise RuntimeError(f"Could not create tracker '{algorithm}'")


def cuda_available() -> bool:
    try:
        return cv2.cuda.getCudaEnabledDeviceCount() > 0
    except Exception:
        return False


def openvino_available() -> bool:
    try:
        import openvino  # noqa: F401
        return True
    except ImportError:
        return False


class OpenVINODetector:
    def __init__(self, model_xml: str, device: str = "NPU", confidence_threshold: float = 0.5):
        self.model_xml = model_xml
        self.model_bin = model_xml.replace(".xml", ".bin")
        self.device = device
        self.confidence_threshold = confidence_threshold
        self._core = None
        self._compiled_model = None
        self._input_layer = None
        self._output_layer = None
        self._input_shape = None
        self._available = False

    def load(self) -> bool:
        try:
            from openvino.runtime import Core
        except ImportError:
            logger.warning("OpenVINO not installed. Install with: pip install openvino")
            return False
        if not os.path.exists(self.model_xml):
            logger.warning("OpenVINO model not found: %s", self.model_xml)
            return False
        if not os.path.exists(self.model_bin):
            logger.warning("OpenVINO weights not found: %s", self.model_bin)
            return False
        try:
            self._core = Core()
            available_devices = self._core.available_devices
            logger.info("OpenVINO available devices: %s", available_devices)
            if self.device not in available_devices and self.device != "AUTO":
                logger.warning("Device %s not available, falling back to CPU", self.device)
                self.device = "CPU"
            model = self._core.read_model(model=self.model_xml, weights=self.model_bin)
            self._compiled_model = self._core.compile_model(model=model, device_name=self.device)
            inputs = self._compiled_model.inputs
            outputs = self._compiled_model.outputs
            self._input_layer = inputs[0]
            self._output_layer = outputs[0]
            self._input_shape = tuple(self._input_layer.shape)
            self._available = True
            logger.info("OpenVINO detector loaded on %s: %s", self.device, self.model_xml)
            return True
        except Exception as e:
            logger.error("OpenVINO load error: %s", e)
            return False

    def detect(self, frame: np.ndarray) -> List[Tuple[float, float, float, float, float]]:
        if not self._available or self._compiled_model is None:
            return []
        try:
            n, c, h, w = self._input_shape
            resized = cv2.resize(frame, (w, h))
            input_data = resized.transpose((2, 0, 1)).astype(np.float32)
            input_data = np.expand_dims(input_data, axis=0)
            input_data = input_data / 255.0
            results = self._compiled_model([input_data])[self._output_layer]
            detections = []
            results = np.squeeze(results)
            if results.ndim == 1:
                results = results.reshape(1, -1)
            for det in results:
                if len(det) >= 5:
                    if det[0] < 1.0 and det[1] < 1.0 and det[2] > 1.0 and det[3] > 1.0:
                        x1, y1, x2, y2, conf = det[0], det[1], det[2], det[3], det[4]
                    else:
                        conf, x1, y1, x2, y2 = det[0], det[1], det[2], det[3], det[4]
                    if conf >= self.confidence_threshold:
                        detections.append((float(x1), float(y1), float(x2), float(y2), float(conf)))
            return detections
        except Exception as e:
            logger.error("OpenVINO detect error: %s", e)
            return []

    @property
    def available(self) -> bool:
        return self._available


class OpticalFlowTracker:
    """Lucas-Kanade optical flow tracker for bridging tracking gaps."""

    def __init__(self):
        self._prev_frame = None
        self._prev_points = None  # Nx1x2 float32 array
        self._params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

    def init(self, frame: np.ndarray, points: List[Tuple[float, float]]):
        """Initialize with points to track."""
        self._prev_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._prev_points = np.array(points, dtype=np.float32).reshape(-1, 1, 2)

    def update(self, frame: np.ndarray) -> Optional[List[Tuple[float, float]]]:
        """Track points in new frame. Returns list of (x, y) or None if lost."""
        if self._prev_frame is None or self._prev_points is None:
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        next_points, status, error = cv2.calcOpticalFlowPyrLK(
            self._prev_frame, gray, self._prev_points, None, **self._params
        )
        if next_points is None:
            return None
        good_new = next_points[status == 1]
        good_old = self._prev_points[status == 1]
        if len(good_new) == 0:
            return None
        self._prev_frame = gray
        # Normalize shape to (N, 2) to handle both (N,1,2) and (N,2) OpenCV outputs
        good_new = good_new.reshape(-1, 2)
        self._prev_points = good_new.reshape(-1, 1, 2)
        return [(float(p[0]), float(p[1])) for p in good_new]

    def reset(self):
        self._prev_frame = None
        self._prev_points = None


class ObjectTracker:
    def __init__(
        self,
        camera_id=0,
        width=1280,
        height=720,
        fps=60,
        algorithm="csrt",
        backend="cpu",
        min_contour_area=50,
        max_contour_area=8000,
        smooth_frames=5,
        stability_frames=3,
        lock_window_px=120.0,
        jump_reject_px=60.0,
        kalman_process_noise=2.0,
        kalman_measurement_noise=8.0,
        median_window=5,
        hsv_lower=(40, 100, 100),
        hsv_upper=(80, 255, 255),
        openvino_model_xml=None,
        openvino_device="NPU",
        openvino_confidence=0.5,
        # Two-point tracking
        two_point_tracking=False,
        grip_offset_px=40,  # expected distance from tip to grip end
    ):
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.fps = fps
        self.algorithm = algorithm
        self.backend = backend
        self.min_contour_area = min_contour_area
        self.max_contour_area = max_contour_area
        self.smooth_frames = max(1, smooth_frames)
        self.stability_frames = max(1, stability_frames)
        self.lock_window_px = lock_window_px
        self.jump_reject_px = jump_reject_px
        self.kalman_process_noise = kalman_process_noise
        self.kalman_measurement_noise = kalman_measurement_noise
        self.median_window = median_window
        self.hsv_lower = np.array(hsv_lower, dtype=np.uint8)
        self.hsv_upper = np.array(hsv_upper, dtype=np.uint8)
        self.use_mediapipe = False
        self.two_point_tracking = two_point_tracking
        self.grip_offset_px = grip_offset_px

        self._cap = None
        self._running = False
        self._positions = deque(maxlen=300)
        self._current_frame = None
        self._latest_position = None
        self._latest_mask = None

        # Object tracker state
        self._tracker = None
        self._tracker_roi = None
        self._tracker_active = False
        self._tracker_fail_count = 0
        self._max_tracker_fails = 10
        self._roi_initialized = False

        # NPU/OpenVINO state
        self._ov_detector = None
        self._ov_model_xml = openvino_model_xml
        self._ov_device = openvino_device
        self._ov_confidence = openvino_confidence

        # Optical flow fallback (tip)
        self._flow_tracker = OpticalFlowTracker()
        self._flow_active = False
        self._flow_points = []  # [(x, y), ...] points being tracked by flow

        # Optical flow for grip end (two-point tracking)
        self._flow_tracker_grip = OpticalFlowTracker()
        self._flow_active_grip = False
        self._flow_points_grip = []
        self._grip_kalman = KalmanFilter2D(
            dt=1.0 / fps,
            process_noise=kalman_process_noise,
            measurement_noise=kalman_measurement_noise,
        )

        # ROI selection state
        self._selecting_roi = False
        self._roi_start = None
        self._roi_rect = None
        self._selecting_grip = False
        self._grip_roi = None

        # Filters
        self._kalman = KalmanFilter2D(
            dt=1.0 / fps,
            process_noise=kalman_process_noise,
            measurement_noise=kalman_measurement_noise,
        )
        self._median = MedianFilter(window_size=median_window)
        self._kalman_grip = KalmanFilter2D(
            dt=1.0 / fps,
            process_noise=kalman_process_noise,
            measurement_noise=kalman_measurement_noise,
        )

        # Temporal stability
        self._stable_count = 0
        self._last_good_pos = None
        self._locked = False

        # Tracker init state
        self._init_failed = False

        # HSV fallback - multi-point calibration
        self._hsv_samples = []  # list of (h, s, v) tuples from user clicks
        self._ema_x = None
        self._ema_y = None

        # Size consistency tracking
        self._size_history = deque(maxlen=10)
        self._expected_size = None

        # Callbacks
        self.on_frame = None
        self.on_position = None
        self.on_roi_selected = None

    # ------------------------------------------------------------------ #
    # Camera
    # ------------------------------------------------------------------ #
    def start(self) -> bool:
        try:
            self._cap = cv2.VideoCapture(self.camera_id)
            if not self._cap.isOpened():
                logger.error("Cannot open camera %s", self.camera_id)
                return False
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_FPS, self.fps)
            try:
                self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            except Exception:
                pass
            self._running = True
            self._positions.clear()
            self._current_frame = None
            self._latest_position = None
            self._tracker = None
            self._tracker_roi = None
            self._tracker_active = False
            self._tracker_fail_count = 0
            self._roi_initialized = False
            self._selecting_roi = False
            self._roi_start = None
            self._roi_rect = None
            self._kalman = KalmanFilter2D(
                dt=1.0 / self.fps,
                process_noise=self.kalman_process_noise,
                measurement_noise=self.kalman_measurement_noise,
            )
            self._kalman_grip = KalmanFilter2D(
                dt=1.0 / self.fps,
                process_noise=self.kalman_process_noise,
                measurement_noise=self.kalman_measurement_noise,
            )
            self._median.reset()
            self._flow_tracker.reset()
            self._flow_active = False
            self._flow_points = []
            self._flow_tracker_grip.reset()
            self._flow_active_grip = False
            self._flow_points_grip = []
            self._stable_count = 0
            self._last_good_pos = None
            self._locked = False
            self._ema_x = None
            self._ema_y = None

            if self.backend == "npu":
                self._init_openvino()

            logger.info("Camera started on device %s (backend=%s, algo=%s)",
                        self.camera_id, self.backend, self.algorithm)
            return True
        except Exception as e:
            logger.error("Camera start error: %s", e)
            return False

    def _init_openvino(self):
        if self._ov_detector is not None:
            return
        if not openvino_available():
            logger.warning("OpenVINO not installed. NPU backend requires: pip install openvino")
            return
        if not self._ov_model_xml or not os.path.exists(self._ov_model_xml):
            logger.warning("OpenVINO model XML not provided or not found: %s", self._ov_model_xml)
            return
        self._ov_detector = OpenVINODetector(
            model_xml=self._ov_model_xml,
            device=self._ov_device,
            confidence_threshold=self._ov_confidence,
        )
        if not self._ov_detector.load():
            self._ov_detector = None
            logger.warning("OpenVINO detector failed to load, falling back to CPU tracking")

    def stop(self):
        self._running = False
        if self._cap:
            self._cap.release()
            self._cap = None

    # ------------------------------------------------------------------ #
    # ROI selection
    # ------------------------------------------------------------------ #
    def start_roi_selection(self):
        self._selecting_roi = True
        self._roi_start = None
        self._roi_rect = None
        logger.info("ROI selection started - click and drag on the pen tip")

    def start_two_point_roi(self):
        """Select tip ROI first, then grip ROI."""
        self._selecting_roi = True
        self._roi_start = None
        self._roi_rect = None
        self._selecting_grip = False
        self._grip_roi = None
        logger.info("Two-point ROI: drag on pen TIP first")

    def cancel_roi_selection(self):
        self._selecting_roi = False
        self._roi_start = None
        self._roi_rect = None
        self._selecting_grip = False
        self._grip_roi = None

    def set_roi_from_rect(self, x, y, w, h):
        self._tracker_roi = (int(x), int(y), int(w), int(h))
        self._roi_initialized = True
        self._init_failed = False
        self._init_tracker()
        self._selecting_roi = False
        self._roi_rect = None

    def set_grip_roi_from_rect(self, x, y, w, h):
        self._grip_roi = (int(x), int(y), int(w), int(h))
        self._selecting_grip = False

    def _init_tracker(self):
        if self._init_failed:
            return
        if not self._roi_initialized or self._tracker_roi is None:
            return
        if self._tracker_active:
            return
        if self._current_frame is None:
            logger.warning("Cannot init tracker: no frame available")
            return
        try:
            self._tracker = create_tracker(self.algorithm)
            x, y, w, h = self._tracker_roi
            fh, fw = self._current_frame.shape[:2]
            x = max(0, min(x, fw - 1))
            y = max(0, min(y, fh - 1))
            w = max(1, min(w, fw - x))
            h = max(1, min(h, fh - y))
            self._tracker_roi = (x, y, w, h)
            ok = self._tracker.init(self._current_frame, (x, y, w, h))
            if ok:
                self._init_failed = False
                self._tracker_active = True
                self._tracker_fail_count = 0
                cx = x + w / 2
                cy = y + h / 2
                self._locked = True
                self._stable_count = self.stability_frames
                self._last_good_pos = PenPosition(
                    x=float(cx), y=float(cy), z=float(w * h),
                    timestamp=time.time(), confidence=1.0
                )
                self._kalman = KalmanFilter2D(
                    dt=1.0 / self.fps,
                    process_noise=self.kalman_process_noise,
                    measurement_noise=self.kalman_measurement_noise,
                )
                self._kalman_grip = KalmanFilter2D(
                    dt=1.0 / self.fps,
                    process_noise=self.kalman_process_noise,
                    measurement_noise=self.kalman_measurement_noise,
                )
                self._median.reset()
                self._ema_x = cx
                self._ema_y = cy
                # Initialize optical flow with tip point
                self._flow_tracker.init(self._current_frame, [(cx, cy)])
                self._flow_points = [(cx, cy)]
                self._flow_active = True
                logger.info("Tracker initialized at ROI %s", self._tracker_roi)
            else:
                logger.warning("Tracker init failed - ROI may be invalid or frame empty")
                self._tracker_active = False
                self._init_failed = True
        except Exception as e:
            logger.error("Tracker init error: %s", e)
            self._tracker_active = False
            self._init_failed = True

    # ------------------------------------------------------------------ #
    # Frame processing
    # ------------------------------------------------------------------ #
    def read_frame(self) -> bool:
        if not self._running or not self._cap:
            return False
        ret, frame = self._cap.read()
        if not ret:
            return False
        self._current_frame = frame
        pos = self._detect_pen(frame)
        if pos is not None:
            self._latest_position = pos
            self._positions.append(pos)
            if self.on_position:
                self.on_position(pos)
        else:
            self._latest_position = None
        if self.on_frame:
            self.on_frame(frame, pos)
        return True

    def _detect_pen(self, frame: np.ndarray, now: Optional[float] = None) -> Optional[PenPosition]:
        if now is None:
            now = time.time()

        # ---- NPU / OpenVINO backend ----
        if self.backend == "npu" and self._ov_detector is not None and self._ov_detector.available:
            return self._detect_npu(frame, now)

        # ---- CPU/GPU: OpenCV object tracker + optical flow fallback ----
        # Primary: object tracker
        if self._tracker_active and self._tracker is not None:
            ok, bbox = self._tracker.update(frame)
            if ok:
                x, y, w, h = [float(v) for v in bbox]
                cx = x + w / 2
                cy = y + h / 2

                if self._last_good_pos is not None:
                    jump = math.hypot(cx - self._last_good_pos.x, cy - self._last_good_pos.y)
                    if jump > self.jump_reject_px * 2:
                        ok = False

            if ok:
                self._tracker_fail_count = 0
                self._tracker_roi = (int(x), int(y), int(w), int(h))
                self._flow_tracker.init(frame, [(cx, cy)])  # re-init flow with new position
                self._flow_active = True

                # Two-point tracking: track grip end via optical flow
                grip_x = grip_y = None
                if self.two_point_tracking and self._grip_roi is not None:
                    gx, gy, gw, gh = self._grip_roi
                    grip_cx = gx + gw / 2
                    grip_cy = gy + gh / 2
                    if not self._flow_active_grip:
                        self._flow_tracker_grip.init(frame, [(grip_cx, grip_cy)])
                        self._flow_points_grip = [(grip_cx, grip_cy)]
                        self._flow_active_grip = True
                    else:
                        grip_flow = self._flow_tracker_grip.update(frame)
                        if grip_flow:
                            grip_cx, grip_cy = grip_flow[0]
                        grip_x, grip_y = float(grip_cx), float(grip_cy)

                return self._finalize_position(cx, cy, w * h, now, 1.0,
                                               grip_x=grip_x, grip_y=grip_y)
            else:
                self._tracker_fail_count += 1

        # Fallback 1: Optical flow (bridges brief tracker loss)
        if self._flow_active and self._flow_points:
            flow_points = self._flow_tracker.update(frame)
            if flow_points:
                cx, cy = flow_points[0]
                # Validate flow point against last good position
                if self._last_good_pos is not None:
                    jump = math.hypot(cx - self._last_good_pos.x, cy - self._last_good_pos.y)
                    if jump > self.jump_reject_px * 3:
                        self._flow_active = False
                    else:
                        self._tracker_fail_count += 1
                        # Also track grip during flow fallback
                        grip_x = grip_y = None
                        if self.two_point_tracking and self._flow_active_grip:
                            grip_flow = self._flow_tracker_grip.update(frame)
                            if grip_flow:
                                grip_x, grip_y = float(grip_flow[0][0]), float(grip_flow[0][1])
                        return self._finalize_position(cx, cy, 0, now, 0.6,
                                                       grip_x=grip_x, grip_y=grip_y)
                else:
                    grip_x = grip_y = None
                    if self.two_point_tracking and self._flow_active_grip:
                        grip_flow = self._flow_tracker_grip.update(frame)
                        if grip_flow:
                            grip_x, grip_y = float(grip_flow[0][0]), float(grip_flow[0][1])
                    return self._finalize_position(cx, cy, 0, now, 0.6,
                                                   grip_x=grip_x, grip_y=grip_y)
            else:
                self._flow_active = False

        # Fallback 2: HSV color detection (re-acquire if tracker lost target)
        if not self._tracker_active or self._tracker_fail_count >= self._max_tracker_fails:
            if not self._tracker_active:
                logger.warning("Tracker lost target, switching to HSV fallback")
                self._tracker_active = False
                self._tracker = None
                self._roi_initialized = False
            pos = self._detect_via_color(frame, now)
            if pos is not None:
                sz = 40
                x = int(pos.x - sz / 2)
                y = int(pos.y - sz / 2)
                self._tracker_roi = (max(0, x), max(0, y), sz, sz)
                self._roi_initialized = True
                self._init_tracker()
                return pos
            self._stable_count = max(0, self._stable_count - 1)
            if self._stable_count <= 0:
                self._last_good_pos = None
                self._locked = False
                self._tracker_active = False
                self._tracker = None
                self._flow_active = False
            return None

        return None

    def _detect_npu(self, frame: np.ndarray, now: float) -> Optional[PenPosition]:
        detections = self._ov_detector.detect(frame)
        if detections:
            best = None
            best_score = -1
            for (x1, y1, x2, y2, conf) in detections:
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                area = (x2 - x1) * (y2 - y1)
                if self._last_good_pos is not None:
                    dist = math.hypot(cx - self._last_good_pos.x, cy - self._last_good_pos.y)
                    score = conf * (1.0 / (1.0 + dist / 100.0))
                else:
                    score = conf * min(1.0, area / 1000.0)
                if score > best_score:
                    best_score = score
                    best = (cx, cy, area, conf)
            if best is not None:
                cx, cy, area, conf = best
                return self._finalize_position(cx, cy, area, now, conf)
        self._stable_count = max(0, self._stable_count - 1)
        if self._stable_count <= 0:
            self._last_good_pos = None
            self._locked = False
        return None

    def _finalize_position(self, cx: float, cy: float, area: float,
                           now: float, conf: float,
                           grip_x: Optional[float] = None,
                           grip_y: Optional[float] = None) -> Optional[PenPosition]:
        """Apply Kalman + median filtering and temporal stability."""
        kal_x, kal_y = self._kalman.update(cx, cy)
        med_x, med_y = self._median.update(kal_x, kal_y)

        # Also filter grip position if provided
        grip_med_x = grip_med_y = None
        if grip_x is not None and grip_y is not None:
            gkx, gky = self._kalman_grip.update(grip_x, grip_y)
            grip_med_x, grip_med_y = gkx, gky

        self._stable_count += 1
        if self._stable_count < self.stability_frames:
            if self._last_good_pos is not None:
                return PenPosition(
                    x=self._last_good_pos.x,
                    y=self._last_good_pos.y,
                    z=self._last_good_pos.z,
                    timestamp=now,
                    confidence=conf * 0.5,
                    grip_x=self._last_good_pos.grip_x,
                    grip_y=self._last_good_pos.grip_y,
                )
            return None

        self._locked = True
        self._last_good_pos = PenPosition(
            x=float(med_x), y=float(med_y), z=float(area),
            timestamp=now, confidence=conf,
            grip_x=grip_med_x, grip_y=grip_med_y,
        )
        return self._last_good_pos

    def add_hsv_sample(self, frame: np.ndarray, x: int, y: int):
        """Sample HSV color at a point (user click on pen). Multi-point calibration."""
        half = 3
        h, w = frame.shape[:2]
        x0 = max(0, x - half)
        y0 = max(0, y - half)
        x1 = min(w, x + half + 1)
        y1 = min(h, y + half + 1)
        neighborhood = frame[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
        mean_bgr = neighborhood.mean(axis=0)
        bgr_pixel = np.uint8([[mean_bgr]])
        hsv_pixel = cv2.cvtColor(bgr_pixel, cv2.COLOR_BGR2HSV)[0][0]
        h, s, v = int(hsv_pixel[0]), int(hsv_pixel[1]), int(hsv_pixel[2])
        self._hsv_samples.append((h, s, v))
        # Keep only last 10 samples
        if len(self._hsv_samples) > 10:
            self._hsv_samples = self._hsv_samples[-10:]
        # Recompute HSV ranges from samples with tight tolerances
        self._update_hsv_from_samples()
        return h, s, v

    def _update_hsv_from_samples(self):
        """Compute HSV ranges from sampled points with tight tolerances."""
        if not self._hsv_samples:
            return
        hs = [s[0] for s in self._hsv_samples]
        ss = [s[1] for s in self._hsv_samples]
        vs = [s[2] for s in self._hsv_samples]
        h_mean, s_mean, v_mean = sum(hs) / len(hs), sum(ss) / len(ss), sum(vs) / len(vs)
        h_std = (sum((h - h_mean) ** 2 for h in hs) / len(hs)) ** 0.5
        s_std = (sum((s - s_mean) ** 2 for s in ss) / len(ss)) ** 0.5
        v_std = (sum((v - v_mean) ** 2 for v in vs) / len(vs)) ** 0.5
        # Use 2x std dev for tolerance, with minimums to avoid zero-width ranges
        h_tol = max(8, int(h_std * 2) + 2)
        s_tol = max(20, int(s_std * 2) + 5)
        v_tol = max(20, int(v_std * 2) + 5)
        # Hue wraps at 179/0, handle simply by clamping
        self.hsv_lower = np.array(
            [max(0, int(h_mean - h_tol)), max(0, int(s_mean - s_tol)), max(0, int(v_mean - v_tol))],
            dtype=np.uint8,
        )
        self.hsv_upper = np.array(
            [min(179, int(h_mean + h_tol)), min(255, int(s_mean + s_tol)), min(255, int(v_mean + v_tol))],
            dtype=np.uint8,
        )

    def _detect_via_color(self, frame: np.ndarray, now: float) -> Optional[PenPosition]:
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        mask = cv2.erode(mask, None, iterations=1)
        mask = cv2.dilate(mask, None, iterations=2)
        self._latest_mask = mask

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_score = 0.0

        search_center = None
        if self._locked and self._last_good_pos is not None:
            search_center = (self._last_good_pos.x, self._last_good_pos.y)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (self.min_contour_area <= area <= self.max_contour_area):
                continue
            # Size consistency: reject blobs that are too different from expected size
            if self._expected_size is not None:
                size_ratio = area / self._expected_size
                if size_ratio < 0.3 or size_ratio > 3.0:
                    continue
            score, conf = self._score_contour(cnt, area)
            if score <= 0.5:  # Raised threshold for stricter filtering
                continue
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            if search_center is not None:
                dist = math.hypot(cx - search_center[0], cy - search_center[1])
                if dist > self.lock_window_px:
                    continue
            if self._last_good_pos is not None:
                jump = math.hypot(cx - self._last_good_pos.x, cy - self._last_good_pos.y)
                if jump > self.jump_reject_px:
                    continue
            if score > best_score:
                best_score = score
                best = (area, conf, cx, cy)

        if best is None:
            return None
        area, conf, cx, cy = best
        # Update expected size from successful detection
        self._size_history.append(area)
        if len(self._size_history) >= 5:
            self._expected_size = sum(self._size_history) / len(self._size_history)
        return PenPosition(x=float(cx), y=float(cy), z=float(area), timestamp=now, confidence=conf)

    def _score_contour(self, cnt, area: float):
        peri = cv2.arcLength(cnt, True)
        if peri == 0:
            return 0.0, 0.0
        x, y, w, h = cv2.boundingRect(cnt)
        if w == 0 or h == 0:
            return 0.0, 0.0
        aspect = w / h if w >= h else h / w
        aspect_score = 1.0
        if aspect < 0.2 or aspect > 5.0:
            aspect_score = 0.1
        circularity = 4 * np.pi * (area / (peri * peri))
        circ_score = 1.0 - abs(circularity - 0.55) / 0.55
        circ_score = max(0.0, min(1.0, circ_score))
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            return 0.0, 0.0
        solidity = area / hull_area
        solidity_score = 1.0 if solidity >= 0.3 else solidity / 0.3
        score = (aspect_score * 0.25 + circ_score * 0.25 + solidity_score * 0.25 +
                 min(1.0, area / 500.0) * 0.25)
        return score, score

    # ------------------------------------------------------------------ #
    # ROI mouse handling
    # ------------------------------------------------------------------ #
    def on_mouse_press(self, x, y):
        if not self._selecting_roi:
            return
        self._roi_start = (x, y)
        self._roi_rect = (x, y, 0, 0)

    def on_mouse_drag(self, x, y):
        if not self._selecting_roi or self._roi_start is None:
            return
        x0, y0 = self._roi_start
        w = x - x0
        h = y - y0
        self._roi_rect = (x0, y0, w, h)

    def on_mouse_release(self, x, y):
        if not self._selecting_roi or self._roi_start is None:
            return
        x0, y0 = self._roi_start
        w = x - x0
        h = y - y0
        if w < 0:
            x0 += w
            w = -w
        if h < 0:
            y0 += h
            h = -h
        if w > 10 and h > 10:
            if getattr(self, '_selecting_grip', False):
                self.set_grip_roi_from_rect(x0, y0, w, h)
                if self.on_roi_selected:
                    self.on_roi_selected(("grip", self._grip_roi))
            else:
                self.set_roi_from_rect(x0, y0, w, h)
                if self.on_roi_selected:
                    self.on_roi_selected(("tip", self._tracker_roi))
        else:
            self.cancel_roi_selection()

    # ------------------------------------------------------------------ #
    # Debug / drawing
    # ------------------------------------------------------------------ #
    def draw_debug_mask(self, frame: np.ndarray) -> np.ndarray:
        if self._latest_mask is None:
            return frame
        overlay = frame.copy()
        overlay[self._latest_mask > 0] = [0, 0, 255]
        blended = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        cv2.putText(blended, "HSV FALLBACK MASK", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return blended

    def get_prediction(self):
        if self._locked and self._last_good_pos is not None:
            return float(self._last_good_pos.x), float(self._last_good_pos.y)
        return None

    def draw_position(self, frame: np.ndarray, pos: Optional[PenPosition], color=(0, 255, 0)):
        if self._tracker_active and self._tracker_roi is not None:
            x, y, w, h = self._tracker_roi
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.putText(frame, "TRACKER: %s" % self.algorithm.upper(),
                        (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        if self._flow_active:
            cv2.putText(frame, "OPTICAL FLOW ACTIVE", (10, frame.shape[0] - 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        if self.backend == "npu" and self._ov_detector is not None:
            cv2.putText(frame, "NPU: OpenVINO %s" % self._ov_device,
                        (frame.shape[1] - 250, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        if pos is not None:
            cx, cy = int(pos.x), int(pos.y)
            cv2.circle(frame, (cx, cy), 10, color, -1)
            cv2.circle(frame, (cx, cy), 18, color, 2)
            cv2.putText(frame, "PEN TIP (%.0f%%)" % (pos.confidence * 100),
                        (cx + 20, cy - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Draw grip end if two-point tracking
            if pos.grip_x is not None and pos.grip_y is not None:
                gx, gy = int(pos.grip_x), int(pos.grip_y)
                cv2.circle(frame, (gx, gy), 8, (255, 0, 0), -1)
                cv2.line(frame, (cx, cy), (gx, gy), (255, 0, 0), 2)
                cv2.putText(frame, "GRIP", (gx + 10, gy - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

                # Face angle line
                face_angle = math.degrees(math.atan2(-(gy - cy), (gx - cx)))
                cv2.putText(frame, "Face: %.0f deg" % face_angle,
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

            pred = self.get_prediction()
            if pred is not None:
                px, py = int(pred[0]), int(pred[1])
                cv2.circle(frame, (px, py), int(self.lock_window_px), (0, 255, 255), 1)
                cv2.circle(frame, (px, py), 6, (0, 255, 255), -1)

        pts = list(self._positions)
        for i in range(1, len(pts)):
            p1 = pts[i - 1]
            p2 = pts[i]
            if p1 is None or p2 is None:
                continue
            thickness = max(1, int(3 * (i / len(pts))))
            cv2.line(frame, (int(p1.x), int(p1.y)), (int(p2.x), int(p2.y)), color, thickness)

        col = (0, 255, 0) if self._stable_count >= self.stability_frames else (0, 255, 255)
        cv2.putText(frame, "STABLE: %d/%d" % (self._stable_count, self.stability_frames),
                    (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        lock_txt = "LOCKED" if self._locked else "SEARCHING"
        cv2.putText(frame, lock_txt, (10, frame.shape[0] - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if self._locked else (0, 165, 255), 2)
        backend_txt = "BACKEND: %s" % self.backend.upper()
        cv2.putText(frame, backend_txt, (frame.shape[1] - 220, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return frame

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #
    @property
    def latest_position(self):
        return self._latest_position

    @property
    def positions(self):
        return self._positions

    @property
    def current_frame(self):
        return self._current_frame

    @property
    def latest_mask(self):
        return self._latest_mask

    @property
    def tracker_active(self):
        return self._tracker_active

    @property
    def selecting_roi(self):
        return self._selecting_roi

    @property
    def backend_info(self) -> str:
        if self.backend == "npu":
            if openvino_available() and self._ov_detector is not None and self._ov_detector.available:
                return "NPU: OpenVINO %s active" % self._ov_device
            return "NPU: OpenVINO not available - using CPU fallback"
        elif self.backend == "gpu":
            if cuda_available():
                return "GPU: CUDA available"
            return "GPU: CUDA not available - using CPU"
        return "CPU"
