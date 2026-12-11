"""Pen Swing Tracker - Computer Vision.

Robustly tracks a colored pen tip via webcam using HSV color detection + shape
analysis + temporal stability filtering. Designed for mini-golf pen swings.
"""

import cv2
import numpy as np
import logging
import time
from typing import Optional, Tuple
from dataclasses import dataclass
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


class PenTracker:
    """Tracks a pen tip via webcam with robust HSV + shape + temporal filtering."""

    def __init__(
        self,
        camera_id: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 60,
        hsv_lower: Tuple[int, int, int] = (40, 100, 100),
        hsv_upper: Tuple[int, int, int] = (80, 255, 255),
        min_contour_area: int = 30,
        max_contour_area: int = 8000,
        use_mediapipe: bool = False,
        smooth_frames: int = 3,
        stability_frames: int = 2,   # require N consecutive detections
        min_aspect_ratio: float = 0.2,  # reject near-perfect circles (noise)
        max_aspect_ratio: float = 5.0,  # reject long thin noise lines
        min_solidity: float = 0.3,   # reject very irregular shapes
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

        # Temporal stability: require N consecutive frames of detection
        self._stable_count = 0
        self._last_good_pos = None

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
            self._smoothed.append(pos)
            if len(self._smoothed) >= self.smooth_frames:
                xs = [p.x for p in self._smoothed]
                ys = [p.y for p in self._smoothed]
                zs = [p.z for p in self._smoothed]
                ts = pos.timestamp
                conf = min(1.0, sum(p.confidence for p in self._smoothed) / len(self._smoothed))
                pos = PenPosition(
                    x=float(sum(xs) / len(xs)),
                    y=float(sum(ys) / len(ys)),
                    z=float(sum(zs) / len(zs)),
                    timestamp=ts,
                    confidence=conf,
                )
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
        """HSV color blob detection with shape + temporal stability filtering."""
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        mask = cv2.erode(mask, None, iterations=1)
        mask = cv2.dilate(mask, None, iterations=2)
        self._latest_mask = mask

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best = None
        best_score = 0.0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (self.min_contour_area <= area <= self.max_contour_area):
                continue

            # Shape analysis
            score, conf = self._score_contour(cnt, area)
            if score > best_score:
                best_score = score
                best = (cnt, area, conf)

        if best is None:
            # No valid detection this frame - decay stability
            self._stable_count = max(0, self._stable_count - 1)
            if self._stable_count == 0:
                self._last_good_pos = None
            return None

        cnt, area, conf = best
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            self._stable_count = max(0, self._stable_count - 1)
            return None
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]

        # Temporal stability: require N consecutive good detections
        self._stable_count += 1
        if self._stable_count < self.stability_frames:
            # Not stable yet, but return last known good if available
            if self._last_good_pos is not None:
                return PenPosition(
                    x=self._last_good_pos.x,
                    y=self._last_good_pos.y,
                    z=self._last_good_pos.z,
                    timestamp=now,
                    confidence=conf * 0.5,
                )
            return None

        self._last_good_pos = PenPosition(
            x=float(cx), y=float(cy), z=float(area), timestamp=now, confidence=conf
        )
        return self._last_good_pos

    def _score_contour(self, cnt, area: float):
        """Score a contour 0..1 based on shape. Returns (score, confidence)."""
        # Perimeter for circularity / aspect ratio
        peri = cv2.arcLength(cnt, True)
        if peri == 0:
            return 0.0, 0.0

        # Bounding box aspect ratio
        x, y, w, h = cv2.boundingRect(cnt)
        if w == 0 or h == 0:
            return 0.0, 0.0
        aspect = w / h if w >= h else h / w  # always >= 1
        aspect_score = 1.0
        if aspect < self.min_aspect_ratio or aspect > self.max_aspect_ratio:
            aspect_score = 0.1

        # Circularity: 1 = perfect circle, lower = more elongated/irregular
        circularity = 4 * np.pi * (area / (peri * peri))
        # Pen tips are usually somewhat elongated, not perfect noise circles
        circ_score = 1.0 - abs(circularity - 0.5)  # prefer mid-range
        circ_score = max(0.0, min(1.0, circ_score))

        # Solidity: area / convex hull area
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            return 0.0, 0.0
        solidity = area / hull_area
        solidity_score = 1.0 if solidity >= self.min_solidity else solidity / self.min_solidity

        # Size score: prefer mid-sized contours (not tiny noise, not huge background blobs)
        size_score = 1.0
        if area < self.min_contour_area * 2:
            size_score = 0.3

        score = (aspect_score * 0.3 + circ_score * 0.3 + solidity_score * 0.2 + size_score * 0.2)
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
        return blended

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
            cv2.circle(frame, (cx, cy), 16, color, 2)
            cv2.putText(frame, "PEN TIP (%.0f%%)" % (pos.confidence * 100),
                        (cx + 18, cy - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        pts = list(self._positions)
        for i in range(1, len(pts)):
            p1 = pts[i - 1]
            p2 = pts[i]
            if p1 is None or p2 is None:
                continue
            thickness = max(1, int(3 * (i / len(pts))))
            cv2.line(frame, (int(p1.x), int(p1.y)), (int(p2.x), int(p2.y)), color, thickness)
        # Stability indicator
        col = (0, 255, 0) if self._stable_count >= self.stability_frames else (0, 255, 255)
        cv2.putText(frame, "STABLE: %d/%d" % (self._stable_count, self.stability_frames),
                    (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        return frame
