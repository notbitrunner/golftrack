"""Physics Mapper - converts swing metrics to OpenGolfSim shot data."""

import math
import logging

logger = logging.getLogger(__name__)


class PhysicsMapper:
    def __init__(
        self,
        smash_factor=1.45,
        max_club_speed_mph=120.0,
        launch_angle_range=(5.0, 35.0),
        horizontal_range=(-15.0, 15.0),
        spin_axis_range=(-20.0, 20.0),
        base_spin_rpm=2500.0,
        spin_loft_factor=50.0,
        pixels_to_mph_scale=0.3,
        # Auto-calibration calibration factor (set by calibration wizard)
        speed_calibration_factor=1.0,
    ):
        self.smash_factor = smash_factor
        self.max_club_speed_mph = max_club_speed_mph
        self.launch_angle_range = launch_angle_range
        self.horizontal_range = horizontal_range
        self.spin_axis_range = spin_axis_range
        self.base_spin_rpm = base_spin_rpm
        self.spin_loft_factor = spin_loft_factor
        self.pixels_to_mph_scale = pixels_to_mph_scale
        self.speed_calibration_factor = speed_calibration_factor

    def map_swing(self, event) -> dict:
        # Club speed from peak pixel speed, with calibration factor
        club_speed_mph = min(
            event.max_speed_px_per_frame * self.pixels_to_mph_scale * self.speed_calibration_factor,
            self.max_club_speed_mph,
        )
        club_speed_mph = max(club_speed_mph, 5.0)

        # Ball speed
        ball_speed_mph = club_speed_mph * self.smash_factor

        # Vertical launch angle from swing plane
        plane_deg = event.swing_plane_angle_deg
        launch_min, launch_max = self.launch_angle_range
        vertical_launch = self._clamp(abs(plane_deg), launch_min, launch_max)

        # Horizontal launch from swing path
        path_deg = event.swing_path_angle_deg
        h_min, h_max = self.horizontal_range
        horizontal_launch = self._clamp(path_deg, h_min, h_max)

        # Spin axis from face angle at impact (more accurate than path-based)
        face_deg = event.face_angle_deg
        # Convert face angle to spin axis: open face (positive) = slice/right spin
        spin_axis = self._clamp(face_deg * 0.8, self.spin_axis_range[0], self.spin_axis_range[1])

        # Spin RPM from ball speed and launch angle (dynamic loft proxy)
        spin_rpm = self.base_spin_rpm + (vertical_launch * self.spin_loft_factor)
        # Add face-angle spin: more open/closed face = more side spin
        spin_rpm += abs(spin_axis) * 20
        spin_rpm = max(spin_rpm, 500)

        shot = {
            "ballSpeed": round(ball_speed_mph, 2),
            "verticalLaunchAngle": round(vertical_launch, 2),
            "horizontalLaunchAngle": round(horizontal_launch, 2),
            "spinAxis": round(spin_axis, 2),
            "spinSpeed": round(spin_rpm, 0),
        }

        logger.info("Mapped swing -> shot: ballSpeed=%.1f mph, vLaunch=%.1f, hLaunch=%.1f, spinAxis=%.1f, spin=%.0f rpm",
                    shot["ballSpeed"], shot["verticalLaunchAngle"],
                    shot["horizontalLaunchAngle"], shot["spinAxis"], shot["spinSpeed"])
        return shot

    def _clamp(self, value, vmin, vmax):
        return max(vmin, min(vmax, value))
