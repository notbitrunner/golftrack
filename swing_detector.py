"""Swing Detection - analyzes pen positions to detect mini-golf pen swings.

Mini-golf pen swings are smaller and slower than full golf swings, so
thresholds are tuned accordingly. The detector looks for:
1. Speed rising above start_threshold (swing begins)
2. Peak speed near impact
3. Speed dropping back down (swing ends / follow-through)
"""

import logging
import time
import math
from typing import Optional, Callable
from dataclasses import dataclass
from collections import deque

logger = logging.getLogger(__name__)


@dataclass
class SwingEvent:
    start_time: float
    end_time: float
    duration_frames: int
    max_speed_px_per_frame: float
    avg_speed_px_per_frame: float
    impact_x: float
    impact_y: float
    swing_path_angle_deg: float      # horizontal swing direction (start -> impact)
    swing_plane_angle_deg: float     # vertical swing plane at impact
    face_angle_deg: float = 0.0      # pen face angle at impact (from two-point tracking)


class SwingDetector:
    def __init__(
        self,
        min_swing_frames: int = 6,
        start_speed_threshold: float = 8.0,      # px/s - lowered for mini-golf
        impact_speed_threshold: float = 18.0,    # px/s - lowered for mini-golf
        follow_through_frames: int = 12,
        cooldown_frames: int = 25,
    ):
        self.min_swing_frames = min_swing_frames
        self.start_speed_threshold = start_speed_threshold
        self.impact_speed_threshold = impact_speed_threshold
        self.follow_through_frames = follow_through_frames
        self.cooldown_frames = cooldown_frames

        self._positions = deque(maxlen=200)
        self._speeds = deque(maxlen=200)

        self._in_swing = False
        self._swing_start_pos = None
        self._swing_start_time = 0.0
        self._swing_frames = 0
        self._max_speed = 0.0
        self._speed_sum = 0.0
        self._impact_pos = None
        self._impact_face_angle = 0.0
        self._cooldown_counter = 0
        self.__last_event = None
        self.on_swing_detected: Optional[Callable] = None

    def update(self, position) -> Optional[SwingEvent]:
        now = time.time()
        speed = 0.0
        if len(self._positions) > 0:
            prev = self._positions[-1]
            dt = position.timestamp - prev.timestamp
            if dt > 0:
                dx = position.x - prev.x
                dy = position.y - prev.y
                dist = math.hypot(dx, dy)
                speed = dist / dt  # pixels per second
        self._positions.append(position)
        self._speeds.append(speed)

        if self._cooldown_counter > 0:
            self._cooldown_counter -= 1
            return None

        if not self._in_swing:
            if speed > self.start_speed_threshold:
                self._in_swing = True
                self._swing_start_pos = position
                self._swing_start_time = now
                self._swing_frames = 1
                self._max_speed = speed
                self._speed_sum = speed
                self._impact_pos = position
                # Capture face angle at swing start (pen address position)
                self._impact_face_angle = self._compute_face_angle(position)
            return None

        # In a swing
        self._swing_frames += 1
        self._max_speed = max(self._max_speed, speed)
        self._speed_sum += speed

        # Track impact = point near peak speed
        if speed >= self.impact_speed_threshold and speed >= self._max_speed * 0.75:
            self._impact_pos = position
            self._impact_face_angle = self._compute_face_angle(position)

        # End swing when speed drops well below threshold
        if speed < self.start_speed_threshold * 0.4 or self._swing_frames > 150:
            self._finalize_swing(now)
            self._cooldown_counter = self.cooldown_frames
            event = self.__last_event
            self.__last_event = None
            return event
        return None

    def _compute_face_angle(self, position) -> float:
        """Compute face angle from grip-to-tip vector.
        
        Face angle = angle of the pen relative to horizontal.
        0° = pen pointing straight right (square to target)
        Positive = face open (pointing up/right)
        Negative = face closed (pointing down/right)
        """
        if position.grip_x is not None and position.grip_y is not None:
            dx = position.x - position.grip_x
            dy = position.y - position.grip_y
            # In image coords, y increases downward; negate for Cartesian
            return math.degrees(math.atan2(-dy, dx))
        return 0.0

    def _finalize_swing(self, end_time: float):
        if self._swing_frames < self.min_swing_frames:
            self._in_swing = False
            return
        duration_seconds = end_time - self._swing_start_time
        avg_speed = self._speed_sum / max(1, self._swing_frames)

        # Swing path: start -> impact direction
        if self._impact_pos and self._swing_start_pos:
            dx = self._impact_pos.x - self._swing_start_pos.x
            dy = self._impact_pos.y - self._swing_start_pos.y
            path_angle = math.degrees(math.atan2(-dy, dx))
        else:
            path_angle = 0.0

        # Swing plane: vertical angle at impact
        denom = abs(self._impact_pos.x - self._swing_start_pos.x) + 1e-6
        plane_angle = math.degrees(math.atan2(-(self._impact_pos.y - self._swing_start_pos.y), denom))

        event = SwingEvent(
            start_time=self._swing_start_time,
            end_time=end_time,
            duration_frames=self._swing_frames,
            max_speed_px_per_frame=self._max_speed,
            avg_speed_px_per_frame=avg_speed,
            impact_x=self._impact_pos.x if self._impact_pos else 0.0,
            impact_y=self._impact_pos.y if self._impact_pos else 0.0,
            swing_path_angle_deg=path_angle,
            swing_plane_angle_deg=plane_angle,
            face_angle_deg=self._impact_face_angle,
        )
        self._in_swing = False
        self.__last_event = event
        if self.on_swing_detected:
            self.on_swing_detected(event)
        logger.info("Swing detected: max_speed=%.1f px/s, path=%.1f deg, plane=%.1f deg, face=%.1f deg",
                    self._max_speed, path_angle, plane_angle, self._impact_face_angle)

    @property
    def in_swing(self) -> bool:
        return self._in_swing
