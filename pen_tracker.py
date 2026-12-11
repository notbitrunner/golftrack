"""Pen Swing Tracker - Computer Vision.

Robustly tracks a colored pen tip via webcam using:
- HSV color detection with shape scoring
- Kalman filter for prediction + noise reduction
- Median filter for outlier rejection
- Position locking + jump rejection
- Temporal stability consensus

Designed for mini-golf pen swings: small, controlled movements.
"""

import cv2
import numpy as np
import logging
import time
import math
from typing import Optional, Tuple, List
from dataclasses import dataclass, field
from collections import deque

logger = logging.getLogger(__name__)


@dataclass
class PenPosition:
    x: float          # pixels (original frame coords)
    y: float          # pixels
    z: float          # depth proxy (contour area)
    timestamp: float  # seconds
    confidence: float # 0..1 detection quality


@dataclass
class SwingMetrics:
    max_speed_px_per_frame: float
    avg_speed_px_per_frame: float
    impact_x: float
    impact_y: float
    swing_path_angle_deg: float
    swing_plane_angle_deg: float
    duration_frames: int
    duration_seconds: float


class KalmanFilter2D:
    """Simple 2D Kalman filter for position smoothing and prediction."""

    def __init__(self, dt: float = 1.0 / 60.0, process_noise: float = 1.0,
                 measurement_noise: float = 5.0):
        self.dt = dt
        # State: [x, y, vx, vy]
        self.state = np.zeros(4, dtype=np.float32)
        self.covariance = np.eye(4, dtype=np.float32) * 100.0

        # Transition matrix (constant velocity model)
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1,  0],
            [0, 0, 0,  1],
        ], dtype=np.float32)

        # Measurement matrix (we observe x, y only)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float32)

        # Process noise covariance
        q = process_noise
        self.Q = np.array([
            [dt**4/4, 0,       dt**3/2, 0],
            [0,       dt**4/4, 0,       dt**3/2],
            [dt**3/2, 0,       dt**2,   0],
            [0,       dt**3/2, 0,       dt**2],
        ], dtype=np.float32) * q

        # Measurement noise covariance
        self.R = np.eye(2, dtype=np.float32) * measurement_noise

        self.initialized = False

    def predict(self) -> Tuple[float, float]:
        """Predict next state."""
        self.state = self.F @ self.state
        self.covariance = self.F @ self.covariance @ self.F.T + self.Q
        return float(self.state[0]), float(self.state[1])

    def update(self, x: float, y: float) -> Tuple[float, float]:
        """Update with measurement and return smoothed position."""
        z = np.array([x, y], dtype=np.float32)

        if not self.initialized:
            self.state[0] = x
            self.state[1] = y
            self.initialized = True
            return x, y

        # Predict
        self.state = self.F @ self.state
        self.covariance = self.F @ self.covariance @ self.F.T + self.Q

        # Update
        y_residual = z - self.H @ self.state
        S = self.H @ self.covariance @ self.H.T + self.R
        K = self.covariance @ self.H.T @ np.linalg.inv(S)

        self.state = self.state + K @ y_residual
        I = np.eye(4, dtype=np.float32)
        self.covariance = (I - K @ self.H) @ self.covariance

        return float(self.state[0]), float(self.state[1])


class MedianFilter:
    """Median filter over recent positions to reject outlier spikes."""

    def __init__(self, window_size: int = 5):
        self.window_size = max(3, window_size | 1)  # ensure odd
        self._xs: deque = deque(maxlen=self.window_size)
        self._ys: deque = deque(maxlen=self.window_size)

    def update(self, x: float, y: float) -> Tuple[float, float]:
        self._xs.append(x)
        self._ys.append(y)
        xs = sorted(self._xs)
        ys = sorted(self._ys)
        mid = len(xs) // 2
        return float(xs[mid]), float(ys[mid])

    def reset(self):
        self._xs.clear()
        self._ys.clear()


class PenTracker:
    """Tracks a pen tip via webcam with robust filtering and position locking."""

    def __init__(
        self,
        camera_id: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 60,
        hsv_lower: Tuple[int, int, int] = (40, 100, 100),
        hsv_upper: Tuple[int, int, int] = (80, 255, 255),
        min_contour_area: int = 50,
        max_contour_area: int = 8000,
        use_mediapipe: bool = False,
        smooth_frames: int = 5,
        stability_frames: int = 3,
        min_aspect_ratio: float = 0.2,
        max_aspect_ratio: float = 5.0,
        min_solidity: float = 0.3,
        lock_window_px: float = 120.0,
        jump_reject_px: float = 60.0,
        alpha: float = 0.35,
        median_window: int = 5,
        kalman_process_noise: float = 2.0,
        kalman_measurement_noise: float = 8.0,
    ):
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.fps = fps
        self.hsv_lower = np.array(hsv_lower, dtype=np.uint8)
        self.hsv_upper = np.array(hsv_upper, dtype=np.uint8)
        self.min_contour_area = min_contour_area
        self.max_contour_area = max_contour_area
        self.use_mediapipe = use_mediapipe
        self.smooth_frames = max(1, smooth_frames)
        self.stability_frames = max(1, stability_frames)
        self.min_aspect_ratio = min_aspect_ratio
        self.max_aspect_ratio = max_aspect_ratio
        self.min_solidity = min_solidity
        self.lock_window_px = lock_window_px
        self.jump_reject_px = jump_reject_px
        self.alpha = max(0.05, min(0.95, alpha))
        self.median_window = median_window
        self.kalman_process_noise = kalman_process_noise
        self.kalman_measurement_noise = kalman_measurement_noise

        self._cap = None
        self._running = False
        self._positions = deque(maxlen=300)
        self._smoothed = deque(maxlen=smooth_frames)
        self._current_frame = None
        self._latest_position = None
        self._latest_mask = None
        self._mp_hands = None
        self.on_frame = None
        self.on_position = None

        # Temporal stability
        self._stable_count = 0
        self._last_good_pos = None
        self._locked = False

        # Filters
        self._kalman = KalmanFilter2D(
            dt=1.0 / fps,
            process_noise=kalman_process_noise,
            measurement_noise=kalman_measurement_noise,
        )
        self._median = MedianFilter(window_size=median_window)

        # EMA for fallback
        self._ema_x = None
        self._ema_y = None

    # ------------------------------------------------------------------ #
    # Camera lifecycle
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
            self._smoothed.clear()
            self._stable_count = 0
            self._last_good_pos = None
            self._locked = False
            self._kalman = KalmanFilter2D(
                dt=1.0 / self.fps,
                process_noise=self.kalman_process_noise,
                measurement_noise=self.kalman_measurement_noise,
            )
            self._median.reset()
            self._ema_x = None
            self._ema_y = None
            if self.use_mediapipe:
                try:
                    import mediapipe as mp
                    self._mp_hands = mp.solutions.hands
                except ImportError:
                    logger.warning("mediapipe not installed, falling back to color tracking")
                    self.use_mediapipe = False
            logger.info("Camera started on device %s", self.camera_id)
            return True
        except Exception as e:
            logger.error("Camera start error: %s", e)
            return False

    def stop(self):
        self._running = False
        if self._cap:
            self._cap.release()
            self._cap = None

    # ------------------------------------------------------------------ #
    # Frame capture + detection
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
        if self.use_mediapipe and self._mp_hands is not None:
            return self._detect_via_mediapipe(frame, now)
        return self._detect_via_color(frame, now)

    def _detect_via_color(self, frame: np.ndarray, now: float) -> Optional[PenPosition]:
        """HSV color blob detection with Kalman + median + position locking."""
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        mask = cv2.erode(mask, None, iterations=1)
        mask = cv2.dilate(mask, None, iterations=2)
        self._latest_mask = mask

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best = None
        best_score = 0.0

        # Predicted position from Kalman filter
        pred_x, pred_y = self._kalman.predict()
        search_center = None
        if self._locked and self._last_good_pos is not None:
            search_center = (self._last_good_pos.x, self._last_good_pos.y)
        elif self._locked:
            search_center = (pred_x, pred_y)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (self.min_contour_area <= area <= self.max_contour_area):
                continue

            score, conf = self._score_contour(cnt, area)
            if score <= 0.4:
                continue

            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]

            # Position locking: reject detections far from last good / predicted position
            if search_center is not None:
                dist = math.hypot(cx - search_center[0], cy - search_center[1])
                if dist > self.lock_window_px:
                    continue

            # Jump rejection: reject single-frame teleports
            if self._last_good_pos is not None:
                jump = math.hypot(cx - self._last_good_pos.x, cy - self._last_good_pos.y)
                if jump > self.jump_reject_px:
                    continue

            if score > best_score:
                best_score = score
                best = (cnt, area, conf, cx, cy)

        if best is None:
            # No valid detection - decay stability, return Kalman prediction if locked
            self._stable_count = max(0, self._stable_count - 1)
            if self._stable_count <= 0:
                self._last_good_pos = None
                self._locked = False
                self._kalman = KalmanFilter2D(
                    dt=1.0 / self.fps,
                    process_noise=self.kalman_process_noise,
                    measurement_noise=self.kalman_measurement_noise,
                )
                self._median.reset()
                self._ema_x = None
                self._ema_y = None
            else:
                # Still stable, return Kalman prediction as fallback
                if self._last_good_pos is not None:
                    return PenPosition(
                        x=pred_x,
                        y=pred_y,
                        z=self._last_good_pos.z,
                        timestamp=now,
                        confidence=self._last_good_pos.confidence * 0.3,
                    )
            return None

        cnt, area, conf, cx, cy = best

        # Apply Kalman filter
        kal_x, kal_y = self._kalman.update(cx, cy)

        # Apply median filter on Kalman output
        med_x, med_y = self._median.update(kal_x, kal_y)

        # Temporal stability: require N consecutive good detections
        self._stable_count += 1
        if self._stable_count < self.stability_frames:
            if self._last_good_pos is not None:
                return PenPosition(
                    x=self._last_good_pos.x,
                    y=self._last_good_pos.y,
                    z=self._last_good_pos.z,
                    timestamp=now,
                    confidence=conf * 0.5,
                )
            return None

        self._locked = True
        self._last_good_pos = PenPosition(
            x=float(med_x), y=float(med_y), z=float(area), timestamp=now, confidence=conf
        )
        return self._last_good_pos

    def _score_contour(self, cnt, area: float):
        """Score a contour 0..1 based on shape. Returns (score, confidence)."""
        peri = cv2.arcLength(cnt, True)
        if peri == 0:
            return 0.0, 0.0

        x, y, w, h = cv2.boundingRect(cnt)
        if w == 0 or h == 0:
            return 0.0, 0.0
        aspect = w / h if w >= h else h / w  # always >= 1
        aspect_score = 1.0
        if aspect < self.min_aspect_ratio or aspect > self.max_aspect_ratio:
            aspect_score = 0.1

        circularity = 4 * np.pi * (area / (peri * peri))
        # Pen tips are slightly elongated, prefer circularity between 0.3 and 0.8
        circ_score = 1.0 - abs(circularity - 0.55) / 0.55
        circ_score = max(0.0, min(1.0, circ_score))

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            return 0.0, 0.0
        solidity = area / hull_area
        solidity_score = 1.0 if solidity >= self.min_solidity else solidity / self.min_solidity

        # Size score: prefer mid-sized contours
        size_score = 1.0
        if area < self.min_contour_area * 2:
            size_score = 0.3
        elif area > self.max_contour_area * 0.8:
            size_score = 0.5

        score = (aspect_score * 0.25 + circ_score * 0.25 + solidity_score * 0.25 + size_score * 0.25)
        confidence = score
        return score, confidence

    def _detect_via_mediapipe(self, frame: np.ndarray, now: float) -> Optional[PenPosition]:
        if self._mp_hands is None:
            return None
        import mediapipe as mp
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        ) as hands:
            results = hands.process(rgb)
            if results.multi_hand_landmarks:
                lm = results.multi_hand_landmarks[0].landmark
                tip = lm[8]
                h, w, _ = frame.shape
                cx = tip.x * w
                cy = tip.y * h
                z = tip.z * 1000
                return PenPosition(x=float(cx), y=float(cy), z=float(z), timestamp=now, confidence=0.9)
        self._stable_count = max(0, self._stable_count - 1)
        if self._stable_count == 0:
            self._last_good_pos = None
            self._locked = False
        return None

    # ------------------------------------------------------------------ #
    # Debug helpers
    # ------------------------------------------------------------------ #
    def draw_debug_mask(self, frame: np.ndarray) -> np.ndarray:
        if self._latest_mask is None:
            return frame
        overlay = frame.copy()
        overlay[self._latest_mask > 0] = [0, 0, 255]
        blended = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        cv2.putText(blended, "HSV MASK (red = detected)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(blended, "Stable: %d/%d" % (self._stable_count, self.stability_frames),
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        lock_txt = "LOCKED" if self._locked else "SEARCHING"
        cv2.putText(blended, lock_txt, (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if self._locked else (0, 165, 255), 2)
        return blended

    def get_prediction(self) -> Optional[Tuple[float, float]]:
        """Get current Kalman predicted position for drawing target zone."""
        if self._locked and self._last_good_pos is not None:
            return float(self._last_good_pos.x), float(self._last_good_pos.y)
        return None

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

    def draw_position(self, frame: np.ndarray, pos: Optional[PenPosition], color=(0, 255, 0)):
        if pos is not None:
            cx, cy = int(pos.x), int(pos.y)
            cv2.circle(frame, (cx, cy), 10, color, -1)
            cv2.circle(frame, (cx, cy), 18, color, 2)
            cv2.putText(frame, "PEN TIP (%.0f%%)" % (pos.confidence * 100),
                        (cx + 20, cy - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Draw predicted/target zone circle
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
        return frame
