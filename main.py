"""OpenGolfSim Pen Swing Tracker - Main Application.

Object-based computer vision pen swing tracker that sends shot data to OpenGolfSim
via the Developer API (TCP port 3111).

Features:
- Object tracking (CSRT/KCF/MOSSE) with ROI selection
- Optical flow fallback when tracker loses target
- Two-point tracking: pen tip + grip end for real face angle estimation
- Kalman filter + median filter + position locking for stability
- OpenVINO NPU backend support
- Auto-calibration wizard for pixels-to-mph speed calibration
"""

import sys
import logging
import math
import yaml

import cv2
import numpy as np

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QCheckBox, QGroupBox, QGridLayout,
    QStatusBar, QMessageBox, QDoubleSpinBox, QScrollArea, QFrame, QSpinBox,
    QLineEdit, QDialog, QDialogButtonBox
)
from PyQt6.QtCore import QTimer, Qt, pyqtSignal, QObject
from PyQt6.QtGui import QImage, QPixmap, QColor, QPainter, QPen, QBrush

from ogs_client import OpenGolfSimClient
from object_tracker import ObjectTracker, KalmanFilter2D, cuda_available, openvino_available
from swing_detector import SwingDetector
from physics_mapper import PhysicsMapper

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("golftrack")


class CalibrationWizard(QDialog):
    """Step-by-step calibration: pixels-to-mph and swing thresholds."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Calibration Wizard")
        self.setMinimumWidth(450)

        self._step = 0
        self._measured_speed_px_per_s = None
        self._known_club_speed_mph = None

        layout = QVBoxLayout(self)

        self.lbl_instruction = QLabel("")
        self.lbl_instruction.setWordWrap(True)
        self.lbl_instruction.setStyleSheet("font-size: 13px; padding: 10px;")
        layout.addWidget(self.lbl_instruction)

        self.lbl_value = QLabel("")
        self.lbl_value.setStyleSheet("font-size: 12px; color: #0ff; padding: 5px;")
        layout.addWidget(self.lbl_value)

        # Input for known club speed
        self.spn_known_speed = QDoubleSpinBox()
        self.spn_known_speed.setRange(1.0, 200.0)
        self.spn_known_speed.setValue(30.0)
        self.spn_known_speed.setSuffix(" mph")
        self.spn_known_speed.setDecimals(1)
        layout.addWidget(QLabel("Your known club speed (mph):"))
        layout.addWidget(self.spn_known_speed)
        self.spn_known_speed.hide()

        self.btn_next = QPushButton("Start Calibration")
        self.btn_next.clicked.connect(self._next_step)
        layout.addWidget(self.btn_next)

        self.button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.button_box.rejected.connect(self.reject)
        layout.addWidget(self.button_box)

        self._update_step()

    def _update_step(self):
        if self._step == 0:
            self.lbl_instruction.setText(
                "Step 1: Measure your pen swing speed in pixels/second.\n"
                "Make a normal pen swing while watching the 'Max speed' readout.\n"
                "Click 'Capture Speed' when you've swung at your normal pace."
            )
            self.lbl_value.setText("")
            self.spn_known_speed.hide()
            self.btn_next.setText("Capture Speed")
        elif self._step == 1:
            self.lbl_instruction.setText(
                "Step 2: Enter your known club speed.\n"
                "If you don't know it, estimate based on your swing effort:\n"
                "  Gentle putt: 15-25 mph\n  Normal chip: 25-40 mph\n  Full swing: 40-60 mph"
            )
            self.spn_known_speed.show()
            self.btn_next.setText("Calculate Calibration")
        elif self._step == 2:
            factor = self._compute_factor()
            self.lbl_instruction.setText(
                "Calibration complete!\n"
                "Speed calibration factor: %.3f\n"
                "This will be applied to all future swing measurements."
                % factor
            )
            self.lbl_value.setText("Factor: %.3f" % factor)
            self.spn_known_speed.hide()
            self.btn_next.setText("Finish")
        else:
            self.accept()

    def _compute_factor(self):
        if self._measured_speed_px_per_s and self._known_club_speed_mph:
            # club_speed_mph = px_per_s * pixels_to_mph_scale * factor
            # factor = club_speed_mph / (px_per_s * pixels_to_mph_scale)
            base_scale = 0.3  # default pixels_to_mph_scale
            return self._known_club_speed_mph / (self._measured_speed_px_per_s * base_scale)
        return 1.0

    def set_measured_speed(self, px_per_s: float):
        self._measured_speed_px_per_s = px_per_s
        self.lbl_value.setText("Measured: %.1f px/s" % px_per_s)

    def _next_step(self):
        if self._step == 0:
            # Capture current max speed from parent
            parent = self.parent()
            if parent and hasattr(parent, '_swing_speed_px_per_s'):
                self.set_measured_speed(parent._swing_speed_px_per_s)
            self._step = 1
        elif self._step == 1:
            self._known_club_speed_mph = self.spn_known_speed.value()
            self._step = 2
        else:
            self.accept()
        self._update_step()


class VideoWidget(QWidget):
    """Custom widget that displays the camera frame, emits click coordinates
    mapped back to the original frame resolution, and supports click-drag ROI selection."""

    clicked = pyqtSignal(int, int)       # frame x, y
    roi_started = pyqtSignal(int, int)   # frame x, y (drag start)
    roi_updated = pyqtSignal(int, int)   # frame x, y (drag current)
    roi_finished = pyqtSignal(int, int)  # frame x, y (drag end)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self._pixmap = QPixmap()
        self._frame_size = (640, 480)
        self._crosshair = None
        self._calibrated_color = None
        self._roi_rect = None           # (wx, wy, ww, wh) widget coords
        self._roi_selecting = False
        self._roi_start = None
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMouseTracking(True)

    def set_frame(self, pixmap: QPixmap, frame_w: int, frame_h: int):
        self._pixmap = pixmap
        self._frame_size = (frame_w, frame_h)
        self.update()

    def set_crosshair(self, pos):
        self._crosshair = pos
        self.update()

    def set_calibrated_color(self, color: QColor):
        self._calibrated_color = color
        self.update()

    def set_roi(self, rect):
        """rect: (wx, wy, ww, wh) widget coords or None"""
        self._roi_rect = rect
        self.update()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            wx, wy = ev.position().x(), ev.position().y()
            if not self._pixmap.isNull():
                fx, fy = self._widget_to_frame(wx, wy)
                if fx is not None:
                    self.clicked.emit(fx, fy)
            if self._roi_selecting:
                self._roi_start = (wx, wy)
                self.roi_started.emit(wx, wy)
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        wx, wy = ev.position().x(), ev.position().y()
        if self._roi_selecting and self._roi_start is not None:
            x0, y0 = self._roi_start
            w = wx - x0
            h = wy - y0
            self._roi_rect = (x0, y0, w, h)
            self.roi_updated.emit(wx, wy)
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton and self._roi_selecting and self._roi_start is not None:
            x0, y0 = self._roi_start
            wx, wy = ev.position().x(), ev.position().y()
            w = wx - x0
            h = wy - y0
            self._roi_rect = (x0, y0, w, h)
            self.roi_finished.emit(wx, wy)
        super().mouseReleaseEvent(ev)

    def _widget_to_frame(self, wx, wy):
        if self._pixmap.isNull():
            return None, None
        pw, ph = self._pixmap.width(), self._pixmap.height()
        fw, fh = self._frame_size
        scale = min(self.width() / pw, self.height() / ph)
        sw = int(pw * scale)
        sh = int(ph * scale)
        ox = (self.width() - sw) // 2
        oy = (self.height() - sh) // 2
        if wx < ox or wy < oy or wx > ox + sw or wy > oy + sh:
            return None, None
        fx = int((wx - ox) / scale)
        fy = int((wy - oy) / scale)
        fx = max(0, min(fw - 1, fx))
        fy = max(0, min(fh - 1, fy))
        return fx, fy

    def paintEvent(self, ev):
        super().paintEvent(ev)
        if self._pixmap.isNull():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        pw, ph = self._pixmap.width(), self._pixmap.height()
        scale = min(self.width() / pw, self.height() / ph)
        sw = int(pw * scale)
        sh = int(ph * scale)
        ox = (self.width() - sw) // 2
        oy = (self.height() - sh) // 2

        painter.drawPixmap(ox, oy, sw, sh, self._pixmap)

        # ROI selection rectangle (widget coords)
        if self._roi_selecting and self._roi_rect is not None:
            rx, ry, rw, rh = self._roi_rect
            pen = QPen(QColor(0, 255, 255), 2, Qt.PenStyle.SolidLine)
            painter.setPen(pen)
            painter.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            painter.drawRect(int(rx), int(ry), int(rw), int(rh))

        # Crosshair at calibrated click point
        if self._crosshair is not None:
            cx, cy = self._crosshair
            pen = QPen(QColor(0, 255, 255), 2)
            painter.setPen(pen)
            painter.drawLine(int(cx - 14), int(cy), int(cx + 14), int(cy))
            painter.drawLine(int(cx), int(cy - 14), int(cx), int(cy + 14))
            painter.drawEllipse(int(cx - 6), int(cy - 6), 12, 12)

        # Calibration target in center (always visible when no crosshair)
        if self._crosshair is None:
            cx, cy = self.width() // 2, self.height() // 2
            pen = QPen(QColor(0, 255, 255, 180), 1, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawEllipse(cx - 30, cy - 30, 60, 60)
            painter.drawLine(cx - 12, cy, cx + 12, cy)
            painter.drawLine(cx, cy - 12, cy, cy + 12)

        # Border color when calibrated
        if self._calibrated_color is not None:
            pen = QPen(self._calibrated_color, 3)
            painter.setPen(pen)
            painter.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            painter.drawRect(0, 0, self.width() - 1, self.height() - 1)


class Bridge(QObject):
    frame_ready = pyqtSignal(object, object)
    swing_detected = pyqtSignal(object)
    shot_sent = pyqtSignal(dict)
    shot_result = pyqtSignal(dict)
    connected_changed = pyqtSignal(bool)
    error = pyqtSignal(str)
    calibrated = pyqtSignal(tuple, tuple)
    roi_selected = pyqtSignal(object)


class SwingTrackerApp(QMainWindow):
    def __init__(self, config_path="config.yaml"):
        super().__init__()
        self.config_path = config_path
        self.config = self._load_config(config_path)
        self.bridge = Bridge()

        # OpenGolfSim client
        ogs_cfg = self.config.get("opengolfsim", {})
        self.ogs = OpenGolfSimClient(
            host=ogs_cfg.get("host", "127.0.0.1"),
            port=ogs_cfg.get("port", 3111),
        )
        self.ogs.on_connected = self._on_ogs_connected
        self.ogs.on_disconnected = self._on_ogs_disconnected
        self.ogs.on_error = self._on_ogs_error
        self.ogs.on_player_update = self._on_player_update
        self.ogs.on_shot_result = self._on_shot_result

        # Object tracker
        cam_cfg = self.config.get("camera", {})
        track_cfg = self.config.get("object_tracking", {})
        self.tracker = ObjectTracker(
            camera_id=cam_cfg.get("device_id", 0),
            width=cam_cfg.get("width", 1280),
            height=cam_cfg.get("height", 720),
            fps=cam_cfg.get("fps", 60),
            algorithm=track_cfg.get("algorithm", "csrt"),
            backend=track_cfg.get("backend", "cpu"),
            min_contour_area=track_cfg.get("min_contour_area", 50),
            max_contour_area=track_cfg.get("max_contour_area", 8000),
            smooth_frames=track_cfg.get("smooth_frames", 5),
            stability_frames=track_cfg.get("stability_frames", 3),
            lock_window_px=track_cfg.get("lock_window_px", 120.0),
            jump_reject_px=track_cfg.get("jump_reject_px", 60.0),
            kalman_process_noise=track_cfg.get("kalman_process_noise", 2.0),
            kalman_measurement_noise=track_cfg.get("kalman_measurement_noise", 8.0),
            median_window=track_cfg.get("median_window", 5),
            hsv_lower=tuple(track_cfg.get("hsv_lower", [40, 100, 100])),
            hsv_upper=tuple(track_cfg.get("hsv_upper", [80, 255, 255])),
            openvino_model_xml=track_cfg.get("openvino_model_xml"),
            openvino_device=track_cfg.get("openvino_device", "NPU"),
            openvino_confidence=track_cfg.get("openvino_confidence", 0.5),
            two_point_tracking=track_cfg.get("two_point_tracking", False),
            grip_offset_px=track_cfg.get("grip_offset_px", 40),
        )
        # Restore saved HSV samples
        saved_samples = track_cfg.get("hsv_samples", [])
        if saved_samples:
            self.tracker._hsv_samples = [tuple(s) for s in saved_samples]
            self.tracker._update_hsv_from_samples()
        self.tracker.on_frame = self._on_tracker_frame
        self.tracker.on_position = self._on_tracker_position
        self.tracker.on_roi_selected = self._on_roi_selected

        # Swing detector
        swing_cfg = self.config.get("swing_detection", {})
        self.detector = SwingDetector(
            min_swing_frames=swing_cfg.get("min_swing_frames", 6),
            start_speed_threshold=swing_cfg.get("start_speed_threshold", 8.0),
            impact_speed_threshold=swing_cfg.get("impact_speed_threshold", 18.0),
            follow_through_frames=swing_cfg.get("follow_through_frames", 12),
            cooldown_frames=swing_cfg.get("cooldown_frames", 25),
        )
        self.detector.on_swing_detected = self._on_swing_detected

        # Physics mapper
        phys_cfg = self.config.get("physics", {})
        self.mapper = PhysicsMapper(
            smash_factor=phys_cfg.get("smash_factor", 1.45),
            max_club_speed_mph=phys_cfg.get("max_club_speed_mph", 120.0),
            launch_angle_range=tuple(phys_cfg.get("launch_angle_range", [5, 35])),
            horizontal_range=tuple(phys_cfg.get("horizontal_range", [-15, 15])),
            spin_axis_range=tuple(phys_cfg.get("spin_axis_range", [-20, 20])),
            base_spin_rpm=phys_cfg.get("base_spin_rpm", 2500.0),
            spin_loft_factor=phys_cfg.get("spin_loft_factor", 50.0),
            pixels_to_mph_scale=phys_cfg.get("pixels_to_mph_scale", 0.3),
            speed_calibration_factor=phys_cfg.get("speed_calibration_factor", 1.0),
        )

        # UI state
        self._capture_timer = QTimer()
        self._capture_timer.timeout.connect(self._tick)
        self._latest_position = None
        self._swing_count = 0
        self._current_frame = None
        self._show_mask = False
        self._swing_speed_px_per_s = 0.0  # for calibration wizard
        self._two_point_mode = False
        self._awaiting_grip_roi = False

        self._build_ui()
        self._connect_signals()

        if ogs_cfg.get("auto_connect", True):
            QTimer.singleShot(500, self._connect_ogs)

    # ------------------------------------------------------------------ #
    # Config
    # ------------------------------------------------------------------ #
    def _load_config(self, path):
        try:
            with open(path, "r") as f:
                return yaml.safe_load(f) or {}
        except FileNotFoundError:
            logger.warning("Config file %s not found, using defaults", path)
            return {}
        except Exception as e:
            logger.error("Failed to load config: %s", e)
            return {}

    def _save_config(self):
        try:
            with open(self.config_path, "w") as f:
                yaml.safe_dump(self.config, f, default_flow_style=False, sort_keys=False)
            logger.info("Config saved to %s", self.config_path)
        except Exception as e:
            logger.error("Failed to save config: %s", e)

    # ------------------------------------------------------------------ #
    # UI build
    # ------------------------------------------------------------------ #
    def _build_ui(self):
        self.setWindowTitle("OpenGolfSim Pen Swing Tracker")
        self.resize(1400, 950)

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(8, 8, 8, 8)

        # ---------- Left column: scrollable ----------
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        left_container = QWidget()
        left = QVBoxLayout(left_container)
        left.setSpacing(10)
        left.setContentsMargins(6, 6, 6, 6)

        # Video widget (clickable + drag ROI)
        self.video = VideoWidget()
        self.video.setMinimumSize(480, 360)
        self.video.setStyleSheet("background-color: #111; border: 2px solid #444;")
        self.video.clicked.connect(self._on_video_clicked)
        self.video.roi_started.connect(self._on_roi_started)
        self.video.roi_updated.connect(self._on_roi_updated)
        self.video.roi_finished.connect(self._on_roi_finished)
        left.addWidget(self.video)

        # Calibration hint
        self.lbl_hint = QLabel("Click and drag on the pen tip to select it as a tracking object")
        self.lbl_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_hint.setStyleSheet("color: #aaa; font-style: italic; padding: 6px;")
        left.addWidget(self.lbl_hint)

        # Backend / algorithm info
        self.lbl_backend = QLabel("Backend: CPU")
        self.lbl_backend.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_backend.setStyleSheet("color: #0ff; font-weight: bold; padding: 4px;")
        left.addWidget(self.lbl_backend)

        # Calibrated HSV readout + confidence
        cal_grp = QGroupBox("Calibrated HSV (fallback re-acquisition)")
        cgl = QGridLayout(cal_grp)
        cgl.setSpacing(6)
        self.lbl_hsv_h = QLabel("H: --")
        self.lbl_hsv_s = QLabel("S: --")
        self.lbl_hsv_v = QLabel("V: --")
        self.lbl_hsv_range = QLabel("Range: not calibrated")
        self.lbl_conf = QLabel("Confidence: --")
        self.lbl_conf.setStyleSheet("color: #0f0; font-weight: bold;")
        self.lbl_samples = QLabel("Samples: 0")
        self.lbl_samples.setStyleSheet("color: #0ff; font-weight: bold;")
        cgl.addWidget(self.lbl_hsv_h, 0, 0)
        cgl.addWidget(self.lbl_hsv_s, 0, 1)
        cgl.addWidget(self.lbl_hsv_v, 0, 2)
        cgl.addWidget(self.lbl_hsv_range, 1, 0, 1, 3)
        cgl.addWidget(self.lbl_conf, 2, 0, 1, 3)
        cgl.addWidget(self.lbl_samples, 2, 2, 1, 1)
        self.btn_clear_samples = QPushButton("Clear Samples")
        self.btn_clear_samples.clicked.connect(self._clear_hsv_samples)
        cgl.addWidget(self.btn_clear_samples, 3, 0, 1, 3)
        left.addWidget(cal_grp)

        # View options
        view_grp = QGroupBox("View")
        vgl = QGridLayout(view_grp)
        vgl.setSpacing(6)
        self.chk_show_trail = QCheckBox("Show pen trail")
        self.chk_show_trail.setChecked(True)
        vgl.addWidget(self.chk_show_trail, 0, 0, 1, 2)
        self.chk_show_mask = QCheckBox("Show HSV fallback mask (debug)")
        self.chk_show_mask.stateChanged.connect(self._toggle_mask)
        vgl.addWidget(self.chk_show_mask, 1, 0, 1, 2)
        self.chk_two_point = QCheckBox("Two-point tracking (tip + grip)")
        self.chk_two_point.stateChanged.connect(self._toggle_two_point)
        vgl.addWidget(self.chk_two_point, 2, 0, 1, 2)
        left.addWidget(view_grp)

        # Object tracking config
        det_grp = QGroupBox("Object Tracker Configuration")
        dgl = QGridLayout(det_grp)
        dgl.setSpacing(6)

        dgl.addWidget(QLabel("Algorithm:"), 0, 0)
        self.cbo_algo = QComboBox()
        self.cbo_algo.addItems(["CSRT (most accurate)", "KCF (faster)", "MOSSE (fastest)"])
        self.cbo_algo.currentTextChanged.connect(self._change_algorithm)
        dgl.addWidget(self.cbo_algo, 0, 1, 1, 3)

        dgl.addWidget(QLabel("Backend:"), 1, 0)
        self.cbo_backend = QComboBox()
        backends = ["CPU"]
        if cuda_available():
            backends.append("GPU (CUDA)")
        if openvino_available():
            backends.append("NPU (OpenVINO)")
        else:
            backends.append("NPU (OpenVINO - not installed)")
        self.cbo_backend.addItems(backends)
        self.cbo_backend.currentTextChanged.connect(self._change_backend)
        dgl.addWidget(self.cbo_backend, 1, 1, 1, 3)

        dgl.addWidget(QLabel("OpenVINO model XML:"), 2, 0)
        self.txt_ov_model = QLineEdit()
        self.txt_ov_model.setPlaceholderText("path/to/model.xml")
        self.txt_ov_model.setText(self.tracker._ov_model_xml or "")
        self.txt_ov_model.textChanged.connect(self._change_ov_model)
        dgl.addWidget(self.txt_ov_model, 2, 1, 1, 3)

        dgl.addWidget(QLabel("Min area:"), 3, 0)
        self.spn_min_area = QSpinBox()
        self.spn_min_area.setRange(5, 5000)
        self.spn_min_area.setValue(self.tracker.min_contour_area)
        self.spn_min_area.valueChanged.connect(lambda v: self._set_tracker("min_contour_area", v))
        dgl.addWidget(self.spn_min_area, 3, 1)

        dgl.addWidget(QLabel("Max area:"), 3, 2)
        self.spn_max_area = QSpinBox()
        self.spn_max_area.setRange(100, 50000)
        self.spn_max_area.setValue(self.tracker.max_contour_area)
        self.spn_max_area.valueChanged.connect(lambda v: self._set_tracker("max_contour_area", v))
        dgl.addWidget(self.spn_max_area, 3, 3)

        dgl.addWidget(QLabel("Stability (frames):"), 4, 0)
        self.spn_stability = QSpinBox()
        self.spn_stability.setRange(1, 10)
        self.spn_stability.setValue(self.tracker.stability_frames)
        self.spn_stability.valueChanged.connect(lambda v: self._set_tracker("stability_frames", v))
        dgl.addWidget(self.spn_stability, 4, 1)

        dgl.addWidget(QLabel("Smooth (frames):"), 4, 2)
        self.spn_smooth = QSpinBox()
        self.spn_smooth.setRange(1, 10)
        self.spn_smooth.setValue(self.tracker.smooth_frames)
        self.spn_smooth.valueChanged.connect(lambda v: self._set_tracker("smooth_frames", v))
        dgl.addWidget(self.spn_smooth, 4, 3)

        dgl.addWidget(QLabel("Lock window (px):"), 5, 0)
        self.spn_lock = QDoubleSpinBox()
        self.spn_lock.setRange(20, 500)
        self.spn_lock.setValue(self.tracker.lock_window_px)
        self.spn_lock.setDecimals(0)
        self.spn_lock.valueChanged.connect(lambda v: self._set_tracker("lock_window_px", v))
        dgl.addWidget(self.spn_lock, 5, 1)

        dgl.addWidget(QLabel("Jump reject (px):"), 5, 2)
        self.spn_jump = QDoubleSpinBox()
        self.spn_jump.setRange(10, 300)
        self.spn_jump.setValue(self.tracker.jump_reject_px)
        self.spn_jump.setDecimals(0)
        self.spn_jump.valueChanged.connect(lambda v: self._set_tracker("jump_reject_px", v))
        dgl.addWidget(self.spn_jump, 5, 3)

        dgl.addWidget(QLabel("Kalman proc noise:"), 6, 0)
        self.spn_kalman_q = QDoubleSpinBox()
        self.spn_kalman_q.setRange(0.1, 20.0)
        self.spn_kalman_q.setValue(self.tracker.kalman_process_noise)
        self.spn_kalman_q.setDecimals(1)
        self.spn_kalman_q.valueChanged.connect(lambda v: self._set_tracker("kalman_process_noise", v))
        dgl.addWidget(self.spn_kalman_q, 6, 1)

        dgl.addWidget(QLabel("Kalman meas noise:"), 6, 2)
        self.spn_kalman_r = QDoubleSpinBox()
        self.spn_kalman_r.setRange(1.0, 50.0)
        self.spn_kalman_r.setValue(self.tracker.kalman_measurement_noise)
        self.spn_kalman_r.setDecimals(0)
        self.spn_kalman_r.valueChanged.connect(lambda v: self._set_tracker("kalman_measurement_noise", v))
        dgl.addWidget(self.spn_kalman_r, 6, 3)

        dgl.addWidget(QLabel("Speed calibration:"), 7, 0)
        self.spn_speed_cal = QDoubleSpinBox()
        self.spn_speed_cal.setRange(0.1, 5.0)
        self.spn_speed_cal.setValue(self.mapper.speed_calibration_factor)
        self.spn_speed_cal.setDecimals(3)
        self.spn_speed_cal.valueChanged.connect(self._set_speed_calibration)
        dgl.addWidget(self.spn_speed_cal, 7, 1)

        self.btn_select_tip = QPushButton("Select Pen TIP (drag)")
        self.btn_select_tip.clicked.connect(self._select_tip_roi)
        dgl.addWidget(self.btn_select_tip, 8, 0, 1, 2)

        self.btn_select_grip = QPushButton("Select Grip END (drag)")
        self.btn_select_grip.clicked.connect(self._select_grip_roi)
        self.btn_select_grip.setEnabled(False)
        dgl.addWidget(self.btn_select_grip, 8, 2, 1, 2)

        self.btn_cal_wizard = QPushButton("Calibration Wizard")
        self.btn_cal_wizard.clicked.connect(self._open_calibration_wizard)
        dgl.addWidget(self.btn_cal_wizard, 9, 0, 1, 2)

        self.btn_reset_tracker = QPushButton("Reset Tracker")
        self.btn_reset_tracker.clicked.connect(self._reset_tracker)
        dgl.addWidget(self.btn_reset_tracker, 9, 2, 1, 2)

        left.addWidget(det_grp)

        # Controls
        ctrl = QGroupBox("Controls")
        cgrid = QGridLayout(ctrl)
        cgrid.setSpacing(6)

        self.btn_connect_ogs = QPushButton("Connect to OpenGolfSim")
        self.btn_connect_ogs.setCheckable(True)
        self.btn_connect_ogs.clicked.connect(self._toggle_ogs)
        cgrid.addWidget(self.btn_connect_ogs, 0, 0, 1, 2)

        self.btn_start_camera = QPushButton("Start Camera")
        self.btn_start_camera.setCheckable(True)
        self.btn_start_camera.clicked.connect(self._toggle_camera)
        cgrid.addWidget(self.btn_start_camera, 1, 0)

        self.btn_calibrate = QPushButton("Calibrate Color (fallback)")
        self.btn_calibrate.clicked.connect(self._calibrate_color)
        cgrid.addWidget(self.btn_calibrate, 1, 1)

        self.chk_send_shots = QCheckBox("Auto-send shots to OpenGolfSim")
        self.chk_send_shots.setChecked(True)
        cgrid.addWidget(self.chk_send_shots, 2, 0, 1, 2)

        cgrid.addWidget(QLabel("Tracking method:"), 3, 0)
        self.cbo_method = QComboBox()
        self.cbo_method.addItems(["Object (CSRT/KCF)", "Color (HSV)", "MediaPipe Hand"])
        self.cbo_method.currentTextChanged.connect(self._change_method)
        cgrid.addWidget(self.cbo_method, 3, 1)

        self.btn_demo = QPushButton("Demo Shot (test OGS connection)")
        self.btn_demo.clicked.connect(self._demo_shot)
        cgrid.addWidget(self.btn_demo, 4, 0, 1, 2)

        left.addWidget(ctrl)

        # Stats
        stats = QGroupBox("Swing Stats")
        sgrid = QGridLayout(stats)
        sgrid.setSpacing(6)
        self.lbl_swings = QLabel("Swings: 0")
        self.lbl_speed = QLabel("Max speed: -- px/s")
        self.lbl_face = QLabel("Face angle: -- deg")
        self.lbl_ballspeed = QLabel("Ball speed: -- mph")
        self.lbl_launch = QLabel("Launch: -- deg")
        self.lbl_spin = QLabel("Spin: -- rpm")
        for i, w in enumerate([self.lbl_swings, self.lbl_speed, self.lbl_face,
                               self.lbl_ballspeed, self.lbl_launch, self.lbl_spin]):
            sgrid.addWidget(w, i // 2, i % 2)
        left.addWidget(stats)

        left.addStretch()
        left_scroll.setWidget(left_container)
        main_layout.addWidget(left_scroll, stretch=1)

        # ---------- Right column ----------
        right = QVBoxLayout()
        right.setSpacing(10)
        right.setContentsMargins(6, 6, 6, 6)

        shot_grp = QGroupBox("Last Shot Sent to OpenGolfSim")
        sgl = QGridLayout(shot_grp)
        sgl.setSpacing(6)
        self.lbl_shot_bs = QLabel("ballSpeed: --")
        self.lbl_shot_vla = QLabel("vertLaunch: --")
        self.lbl_shot_hla = QLabel("horizLaunch: --")
        self.lbl_shot_sa = QLabel("spinAxis: --")
        self.lbl_shot_ss = QLabel("spinSpeed: --")
        for i, w in enumerate([self.lbl_shot_bs, self.lbl_shot_vla, self.lbl_shot_hla,
                               self.lbl_shot_sa, self.lbl_shot_ss]):
            sgl.addWidget(w, i // 2, i % 2)
        right.addWidget(shot_grp)

        result_grp = QGroupBox("Shot Result (from OpenGolfSim)")
        rgl = QGridLayout(result_grp)
        rgl.setSpacing(6)
        self.lbl_res_carry = QLabel("carry: -- m")
        self.lbl_res_total = QLabel("total: -- m")
        self.lbl_res_lateral = QLabel("lateral: -- m")
        self.lbl_res_height = QLabel("height: -- m")
        for i, w in enumerate([self.lbl_res_carry, self.lbl_res_total,
                               self.lbl_res_lateral, self.lbl_res_height]):
            rgl.addWidget(w, i // 2, i % 2)
        right.addWidget(result_grp)

        manual_grp = QGroupBox("Manual Shot Tester")
        mgl = QGridLayout(manual_grp)
        mgl.setSpacing(6)
        self.spin_bs = self._make_spin(mgl, "Ball speed (mph):", 135.0, 0, 200, 0, 0)
        self.spin_vla = self._make_spin(mgl, "Vert launch (deg):", 11.1, 0, 45, 1, 0)
        self.spin_hla = self._make_spin(mgl, "Horiz launch (deg):", 1.2, -45, 45, 2, 0)
        self.spin_sa = self._make_spin(mgl, "Spin axis (deg):", -2.5, -45, 45, 3, 0)
        self.spin_ss = self._make_spin(mgl, "Spin speed (rpm):", 4800, 0, 12000, 0, 1)
        btn_send_manual = QPushButton("Send Manual Shot")
        btn_send_manual.clicked.connect(self._send_manual_shot)
        mgl.addWidget(btn_send_manual, 4, 0, 1, 2)
        right.addWidget(manual_grp)

        right.addStretch()
        main_layout.addLayout(right, stretch=1)

        # Status bar
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Ready - select the pen tip as an object to begin tracking")

        # Bridge signals
        self.bridge.frame_ready.connect(self._update_video)
        self.bridge.swing_detected.connect(self._on_swing_event_ui)
        self.bridge.shot_sent.connect(self._on_shot_sent_ui)
        self.bridge.shot_result.connect(self._on_shot_result_ui)
        self.bridge.connected_changed.connect(self._on_ogs_connected_ui)
        self.bridge.error.connect(self._on_error_ui)
        self.bridge.calibrated.connect(self._on_calibrated_ui)
        self.bridge.roi_selected.connect(self._on_roi_selected_ui)

    def _make_spin(self, grid, label, default, vmin, vmax, row, col):
        grid.addWidget(QLabel(label), row, col * 2)
        sb = QDoubleSpinBox()
        sb.setRange(vmin, vmax)
        sb.setValue(default)
        sb.setDecimals(1)
        grid.addWidget(sb, row, col * 2 + 1)
        return sb

    def _connect_signals(self):
        pass

    def _set_tracker(self, attr, value):
        setattr(self.tracker, attr, value)
        self.config.setdefault("object_tracking", {})[attr] = value
        self._save_config()

    def _set_speed_calibration(self, value):
        self.mapper.speed_calibration_factor = value
        self.config.setdefault("physics", {})["speed_calibration_factor"] = value
        self._save_config()

    # ------------------------------------------------------------------ #
    # OGS connection
    # ------------------------------------------------------------------ #
    def _connect_ogs(self):
        ok = self.ogs.connect()
        if ok:
            self.btn_connect_ogs.setChecked(True)
            self.btn_connect_ogs.setText("Disconnect OpenGolfSim")
            self.status.showMessage("Connected to OpenGolfSim")
        else:
            self.btn_connect_ogs.setChecked(False)
            QMessageBox.warning(self, "Connection Failed",
                                "Could not connect to OpenGolfSim at %s:%d.\n"
                                "Make sure OpenGolfSim Desktop is running and the\n"
                                "Developer API is enabled on port 3111."
                                % (self.ogs.host, self.ogs.port))

    def _disconnect_ogs(self):
        self.ogs.disconnect()
        self.btn_connect_ogs.setChecked(False)
        self.btn_connect_ogs.setText("Connect to OpenGolfSim")
        self.status.showMessage("Disconnected from OpenGolfSim")

    def _toggle_ogs(self):
        if self.ogs.connected:
            self._disconnect_ogs()
        else:
            self._connect_ogs()

    def _on_ogs_connected(self):
        self.bridge.connected_changed.emit(True)
        self.ogs.set_device_ready()

    def _on_ogs_disconnected(self):
        self.bridge.connected_changed.emit(False)

    def _on_ogs_connected_ui(self, connected):
        self.status.showMessage("OpenGolfSim connected" if connected else "OpenGolfSim disconnected")

    def _on_ogs_error(self, msg):
        self.bridge.error.emit(msg)

    def _on_error_ui(self, msg):
        logger.error(msg)
        self.status.showMessage("Error: %s" % msg)

    def _on_player_update(self, data):
        logger.debug("Player update: %s", data)

    def _on_shot_result(self, data):
        self.bridge.shot_result.emit(data)

    def _on_shot_result_ui(self, data):
        res = data.get("result", {})
        self.lbl_res_carry.setText("carry: %.2f m" % res.get("carry", 0))
        self.lbl_res_total.setText("total: %.2f m" % res.get("total", 0))
        self.lbl_res_lateral.setText("lateral: %.2f m" % res.get("lateral", 0))
        self.lbl_res_height.setText("height: %.2f m" % res.get("height", 0))
        self.status.showMessage("Shot result received")

    # ------------------------------------------------------------------ #
    # Camera
    # ------------------------------------------------------------------ #
    def _toggle_camera(self):
        if self.tracker._running:
            self._capture_timer.stop()
            self.tracker.stop()
            self.btn_start_camera.setChecked(False)
            self.btn_start_camera.setText("Start Camera")
            self.video.set_frame(QPixmap(), 0, 0)
            self._current_frame = None
            self.video.set_crosshair(None)
            self.video.set_roi(None)
            self.status.showMessage("Camera stopped")
        else:
            if self.tracker.start():
                self._capture_timer.start(max(1, int(1000 / self.tracker.fps)))
                self.btn_start_camera.setChecked(True)
                self.btn_start_camera.setText("Stop Camera")
                self.status.showMessage("Camera started - drag on the pen tip to select it")
            else:
                QMessageBox.warning(self, "Camera Error",
                                    "Could not start webcam. Check that no other app "
                                    "is using it and try a different device_id in config.yaml.")

    def _tick(self):
        self.tracker.read_frame()

    def _on_tracker_frame(self, frame, pos):
        self._latest_position = pos
        self._current_frame = frame
        self.bridge.frame_ready.emit(frame, pos)

    def _on_tracker_position(self, pos):
        self._latest_position = pos
        if pos is not None:
            self.lbl_conf.setText("Confidence: %.0f%%" % (pos.confidence * 100))
            # Track max speed for calibration wizard
            if len(self.tracker.positions) > 1:
                prev = self.tracker.positions[-2]
                dt = pos.timestamp - prev.timestamp
                if dt > 0:
                    dist = math.hypot(pos.x - prev.x, pos.y - prev.y)
                    speed = dist / dt
                    self._swing_speed_px_per_s = max(self._swing_speed_px_per_s, speed)
        else:
            self.lbl_conf.setText("Confidence: --")
        if self.detector:
            event = self.detector.update(pos)
            if event:
                self.bridge.swing_detected.emit(event)

    def _update_video(self, frame, pos):
        if frame is None:
            return
        display = frame.copy()
        if self.chk_show_mask.isChecked() and self.tracker.latest_mask is not None:
            display = self.tracker.draw_debug_mask(display)
        else:
            display = self.tracker.draw_position(display, pos)

        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qt_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qt_img)
        self.video.set_frame(pix, w, h)

        # Update ROI widget rect if tracker has one
        if self.tracker._tracker_roi is not None:
            x, y, wd, ht = self.tracker._tracker_roi
            fw, fh = self._current_frame.shape[1], self._current_frame.shape[0]
            pw = self.video.width()
            ph = self.video.height()
            if not self.video._pixmap.isNull():
                ppw, pph = self.video._pixmap.width(), self.video._pixmap.height()
                scale = min(pw / ppw, ph / pph)
                sw = int(ppw * scale)
                sh = int(pph * scale)
                ox = (pw - sw) // 2
                oy = (ph - sh) // 2
                wx = int(ox + x * scale)
                wy = int(oy + y * scale)
                ww = int(wd * scale)
                wh = int(ht * scale)
                self.video.set_roi((wx, wy, ww, wh))

    def _toggle_mask(self):
        pass

    def _toggle_two_point(self, state):
        self._two_point_mode = state == Qt.CheckState.Checked
        self.tracker.two_point_tracking = self._two_point_mode
        self.config.setdefault("object_tracking", {})["two_point_tracking"] = self._two_point_mode
        self._save_config()
        if self._two_point_mode:
            self.status.showMessage("Two-point mode: select TIP, then GRIP END")
            self.btn_select_tip.setEnabled(True)
            self.btn_select_grip.setEnabled(False)
        else:
            self.btn_select_grip.setEnabled(False)

    # ------------------------------------------------------------------ #
    # Click-to-calibrate (HSV fallback calibration)
    # ------------------------------------------------------------------ #
    def _on_video_clicked(self, fx: int, fy: int):
        if self._current_frame is None:
            self.status.showMessage("No camera frame available")
            return

        fw, fh = self._current_frame.shape[1], self._current_frame.shape[0]
        half = 5
        x0 = max(0, fx - half)
        y0 = max(0, fy - half)
        x1 = min(fw, fx + half + 1)
        y1 = min(fh, fy + half + 1)
        neighborhood = self._current_frame[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
        mean_bgr = neighborhood.mean(axis=0)

        h, s, v = self.tracker.add_hsv_sample(self._current_frame, fx, fy)

        # Save samples and ranges to config
        self.config.setdefault("object_tracking", {})["hsv_samples"] = self.tracker._hsv_samples
        self.config["object_tracking"]["hsv_lower"] = list(self.tracker.hsv_lower)
        self.config["object_tracking"]["hsv_upper"] = list(self.tracker.hsv_upper)
        self._save_config()

        # Update UI
        self.lbl_hsv_h.setText("H: %d" % h)
        self.lbl_hsv_s.setText("S: %d" % s)
        self.lbl_hsv_v.setText("V: %d" % v)
        self.lbl_hsv_range.setText(
            "Lower: (%d, %d, %d)  Upper: (%d, %d, %d)"
            % (self.tracker.hsv_lower[0], self.tracker.hsv_lower[1], self.tracker.hsv_lower[2],
               self.tracker.hsv_upper[0], self.tracker.hsv_upper[1], self.tracker.hsv_upper[2])
        )
        self.lbl_samples.setText("Samples: %d" % len(self.tracker._hsv_samples))

        pw = self.video.width()
        ph = self.video.height()
        if not self.video._pixmap.isNull():
            ppw, pph = self.video._pixmap.width(), self.video._pixmap.height()
            scale = min(pw / ppw, ph / pph)
            sw = int(ppw * scale)
            sh = int(pph * scale)
            ox = (pw - sw) // 2
            oy = (ph - sh) // 2
            wx = int(ox + fx * scale)
            wy = int(oy + fy * scale)
            self.video.set_crosshair((wx, wy))
        swatch = QColor(int(mean_bgr[2]), int(mean_bgr[1]), int(mean_bgr[0]))
        self.video.set_calibrated_color(swatch)

        self.status.showMessage(
            "Calibrated sample %d at frame(%d,%d): HSV=(%d,%d,%d)"
            % (len(self.tracker._hsv_samples), fx, fy, h, s, v)
        )
        logger.info("HSV sample %d: (%d,%d,%d) at frame(%d,%d)",
                    len(self.tracker._hsv_samples), h, s, v, fx, fy)
        self.bridge.calibrated.emit(tuple(self.tracker.hsv_lower), tuple(self.tracker.hsv_upper))

    def _on_calibrated_ui(self, lower, upper):
        pass

    def _calibrate_color(self):
        QMessageBox.information(
            self, "Calibrate HSV Fallback",
            "1. Start the camera\n"
            "2. Hold your colored pen tip in the camera view\n"
            "3. Click on the pen tip 3-5 times to build a color profile\n"
            "Each click adds an HSV sample for tighter color matching\n"
            "This sets the HSV fallback color used to re-acquire the pen\n"
            "if the object tracker loses it.\n"
            "Tip: Use a bright green or orange pen cap for best results.\n"
            "Click 'Clear Samples' to start over."
        )

    def _clear_hsv_samples(self):
        self.tracker._hsv_samples = []
        self.tracker.hsv_lower = np.array([40, 100, 100], dtype=np.uint8)
        self.tracker.hsv_upper = np.array([80, 255, 255], dtype=np.uint8)
        self.tracker._update_hsv_from_samples()
        self.config.setdefault("object_tracking", {})["hsv_samples"] = []
        self.config["object_tracking"]["hsv_lower"] = [40, 100, 100]
        self.config["object_tracking"]["hsv_upper"] = [80, 255, 255]
        self._save_config()
        self.lbl_hsv_h.setText("H: --")
        self.lbl_hsv_s.setText("S: --")
        self.lbl_hsv_v.setText("V: --")
        self.lbl_hsv_range.setText("Range: default")
        self.lbl_samples.setText("Samples: 0")
        self.video.set_calibrated_color(None)
        self.video.set_crosshair(None)
        self.status.showMessage("HSV samples cleared")

    # ------------------------------------------------------------------ #
    # ROI selection (object tracking)
    # ------------------------------------------------------------------ #
    def _select_tip_roi(self):
        if not self.tracker._running:
            QMessageBox.warning(self, "Camera Not Running", "Start the camera first.")
            return
        self.tracker.start_roi_selection()
        self.video._roi_selecting = True
        self.video.set_roi(None)
        self._awaiting_grip_roi = False
        self.status.showMessage("Click and drag on the pen TIP to select it")

    def _select_grip_roi(self):
        if not self.tracker._running:
            QMessageBox.warning(self, "Camera Not Running", "Start the camera first.")
            return
        self.tracker.start_roi_selection()
        self.video._roi_selecting = True
        self.video.set_roi(None)
        self._awaiting_grip_roi = True
        self.status.showMessage("Click and drag on the pen GRIP END to select it")

    def _on_roi_started(self, wx, wy):
        pass

    def _on_roi_updated(self, wx, wy):
        pass

    def _on_roi_finished(self, wx, wy):
        if self.video._roi_rect is None:
            return
        rx, ry, rw, rh = self.video._roi_rect
        if rw < 0:
            rx += rw
            rw = -rw
        if rh < 0:
            ry += rh
            rh = -rh
        if rw > 10 and rh > 10:
            pw = self.video.width()
            ph = self.video.height()
            if not self.video._pixmap.isNull():
                ppw, pph = self.video._pixmap.width(), self.video._pixmap.height()
                scale = min(pw / ppw, ph / pph)
                sw = int(ppw * scale)
                sh = int(pph * scale)
                ox = (pw - sw) // 2
                oy = (ph - sh) // 2
                fx = max(0, int((rx - ox) / scale))
                fy = max(0, int((ry - oy) / scale))
                fw = max(10, int(rw / scale))
                fh = max(10, int(rh / scale))
                frame_h, frame_w = self._current_frame.shape[:2]
                fx = min(fx, frame_w - fw)
                fy = min(fy, frame_h - fh)

                if self._awaiting_grip_roi:
                    self.tracker.set_grip_roi_from_rect(fx, fy, fw, fh)
                    self.status.showMessage(
                        "Grip ROI selected at frame(%d,%d,%d,%d)" % (fx, fy, fw, fh)
                    )
                    self._awaiting_grip_roi = False
                    self.btn_select_grip.setEnabled(False)
                else:
                    self.tracker.set_roi_from_rect(fx, fy, fw, fh)
                    self.status.showMessage(
                        "Tip ROI selected at frame(%d,%d,%d,%d) - tracker active" % (fx, fy, fw, fh)
                    )
                    if self._two_point_mode:
                        self.btn_select_grip.setEnabled(True)

    def _on_roi_selected(self, roi):
        self.bridge.roi_selected.emit(roi)

    def _on_roi_selected_ui(self, roi):
        pass

    def _change_algorithm(self, text):
        if text.startswith("CSRT"):
            algo = "csrt"
        elif text.startswith("KCF"):
            algo = "kcf"
        else:
            algo = "mosse"
        self.tracker.algorithm = algo
        self.config.setdefault("object_tracking", {})["algorithm"] = algo
        self._save_config()
        self.status.showMessage("Tracker algorithm: %s" % algo.upper())

    def _change_backend(self, text):
        if text.startswith("CPU"):
            backend = "cpu"
        elif text.startswith("GPU"):
            backend = "gpu"
        else:
            backend = "npu"
        self.tracker.backend = backend
        self.config.setdefault("object_tracking", {})["backend"] = backend
        self._save_config()
        self.lbl_backend.setText("Backend: %s" % self.tracker.backend_info)
        self.status.showMessage("Backend: %s" % self.tracker.backend_info)
        if backend == "npu" and not openvino_available():
            QMessageBox.warning(
                self, "OpenVINO Not Installed",
                "NPU backend requires OpenVINO. Install with:\n"
                "  pip install openvino\n\n"
                "You also need an OpenVINO IR model (.xml + .bin) for object detection.\n"
                "Falling back to CPU tracking."
            )

    def _change_ov_model(self, text):
        self.tracker._ov_model_xml = text if text else None
        self.config.setdefault("object_tracking", {})["openvino_model_xml"] = text if text else None
        self._save_config()
        if self.tracker.backend == "npu" and self.tracker._running:
            self.tracker._ov_detector = None
            self.tracker._init_openvino()
            self.status.showMessage("OpenVINO model reloaded: %s" % self.tracker.backend_info)

    def _change_method(self, text):
        use_mp = text.startswith("MediaPipe")
        self.tracker.use_mediapipe = use_mp
        self.status.showMessage("Tracking method: %s" % text)

    def _reset_tracker(self):
        self.tracker._kalman = KalmanFilter2D(
            dt=1.0 / self.tracker.fps,
            process_noise=self.tracker.kalman_process_noise,
            measurement_noise=self.tracker.kalman_measurement_noise,
        )
        self.tracker._kalman_grip = KalmanFilter2D(
            dt=1.0 / self.tracker.fps,
            process_noise=self.tracker.kalman_process_noise,
            measurement_noise=self.tracker.kalman_measurement_noise,
        )
        self.tracker._median.reset()
        self.tracker._flow_tracker.reset()
        self.tracker._flow_tracker_grip.reset()
        self.tracker._ema_x = None
        self.tracker._ema_y = None
        self.tracker._stable_count = 0
        self.tracker._last_good_pos = None
        self.tracker._locked = False
        self.tracker._init_failed = False
        self.tracker._tracker_active = False
        self.tracker._tracker = None
        self.tracker._flow_active = False
        self.tracker._flow_active_grip = False
        self.video.set_roi(None)
        self._swing_speed_px_per_s = 0.0
        self.status.showMessage("Tracker reset - select the pen again")

    # ------------------------------------------------------------------ #
    # Calibration wizard
    # ------------------------------------------------------------------ #
    def _open_calibration_wizard(self):
        dlg = CalibrationWizard(self)
        dlg.set_measured_speed(self._swing_speed_px_per_s)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            factor = dlg._compute_factor()
            self.mapper.speed_calibration_factor = factor
            self.config.setdefault("physics", {})["speed_calibration_factor"] = factor
            self.spn_speed_cal.setValue(factor)
            self._save_config()
            self.status.showMessage("Calibration saved: factor = %.3f" % factor)

    # ------------------------------------------------------------------ #
    # Swing handling
    # ------------------------------------------------------------------ #
    def _on_swing_detected(self, event):
        self._swing_count += 1
        self.lbl_swings.setText("Swings: %d" % self._swing_count)
        self.lbl_speed.setText("Max speed: %.1f px/s" % event.max_speed_px_per_frame)
        self.lbl_face.setText("Face angle: %.1f deg" % event.face_angle_deg)

        shot = self.mapper.map_swing(event)
        self.lbl_ballspeed.setText("Ball speed: %.1f mph" % shot["ballSpeed"])
        self.lbl_launch.setText("Launch: %.1f deg" % shot["verticalLaunchAngle"])
        self.lbl_spin.setText("Spin: %.0f rpm" % shot["spinSpeed"])

        if self.chk_send_shots.isChecked() and self.ogs.connected:
            self.ogs.send_shot(
                ball_speed_mph=shot["ballSpeed"],
                vertical_launch_angle_deg=shot["verticalLaunchAngle"],
                horizontal_launch_angle_deg=shot["horizontalLaunchAngle"],
                spin_axis_deg=shot["spinAxis"],
                spin_speed_rpm=shot["spinSpeed"],
            )
            self.bridge.shot_sent.emit(shot)
            self.status.showMessage("Swing detected - shot sent to OpenGolfSim")
        else:
            self.status.showMessage("Swing detected (not sent - OGS not connected or auto-send off)")

    def _on_swing_event_ui(self, event):
        pass

    def _on_shot_sent_ui(self, shot):
        self.lbl_shot_bs.setText("ballSpeed: %.2f" % shot["ballSpeed"])
        self.lbl_shot_vla.setText("vertLaunch: %.2f" % shot["verticalLaunchAngle"])
        self.lbl_shot_hla.setText("horizLaunch: %.2f" % shot["horizontalLaunchAngle"])
        self.lbl_shot_sa.setText("spinAxis: %.2f" % shot["spinAxis"])
        self.lbl_shot_ss.setText("spinSpeed: %.0f" % shot["spinSpeed"])

    # ------------------------------------------------------------------ #
    # Manual / demo shots
    # ------------------------------------------------------------------ #
    def _send_manual_shot(self):
        if not self.ogs.connected:
            QMessageBox.warning(self, "Not Connected", "Connect to OpenGolfSim first.")
            return
        self.ogs.send_shot(
            ball_speed_mph=self.spin_bs.value(),
            vertical_launch_angle_deg=self.spin_vla.value(),
            horizontal_launch_angle_deg=self.spin_hla.value(),
            spin_axis_deg=self.spin_sa.value(),
            spin_speed_rpm=self.spin_ss.value(),
        )
        self.status.showMessage("Manual shot sent to OpenGolfSim")

    def _demo_shot(self):
        if not self.ogs.connected:
            QMessageBox.warning(self, "Not Connected", "Connect to OpenGolfSim first.")
            return
        self.ogs.send_shot(
            ball_speed_mph=60.0,
            vertical_launch_angle_deg=15.0,
            horizontal_launch_angle_deg=0.0,
            spin_axis_deg=0.0,
            spin_speed_rpm=3000,
        )
        self.status.showMessage("Demo shot sent to OpenGolfSim")

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def closeEvent(self, event):
        self._capture_timer.stop()
        self.tracker.stop()
        self.ogs.disconnect()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("OpenGolfSim Pen Swing Tracker")
    window = SwingTrackerApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
