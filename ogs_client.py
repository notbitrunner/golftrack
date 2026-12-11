"""
OpenGolfSim TCP Client
======================
Connects to OpenGolfSim Desktop on port 3111 via TCP and sends:
- Device status (ready/busy)
- Shot data (ball speed, launch angles, spin)

Receives:
- Player update events
- Shot result events

Messages are JSON, newline-delimited.
"""

import json
import socket
import threading
import logging
from typing import Callable, Optional, Dict, Any

logger = logging.getLogger(__name__)


class OpenGolfSimClient:
    """TCP client for OpenGolfSim Developer API (port 3111)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 3111):
        self.host = host
        self.port = port
        self._sock: Optional[socket.socket] = None
        self._connected = False
        self._running = False
        self._recv_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._buffer = ""
        self.on_player_update: Optional[Callable[[Dict], None]] = None
        self.on_shot_result: Optional[Callable[[Dict], None]] = None
        self.on_connected: Optional[Callable[[], None]] = None
        self.on_disconnected: Optional[Callable[[], None]] = None
        self.on_error: Optional[Callable[[str], None]] = None

    @property
    def connected(self) -> bool:
        return self._connected

    def connect(self) -> bool:
        """Establish TCP connection to OpenGolfSim."""
        try:
            self._sock = socket.create_connection((self.host, self.port), timeout=5)
            self._sock.settimeout(None)
            self._connected = True
            self._running = True
            self._buffer = ""
            self._recv_thread = threading.Thread(target=self._recv_loop, daemon=True)
            self._recv_thread.start()
            logger.info(f"Connected to OpenGolfSim at {self.host}:{self.port}")
            if self.on_connected:
                self.on_connected()
            return True
        except Exception as e:
            logger.error(f"Failed to connect to OpenGolfSim: {e}")
            self._connected = False
            if self.on_error:
                self.on_error(str(e))
            return False

    def disconnect(self):
        """Close TCP connection."""
        self._running = False
        self._connected = False
        # Avoid joining the current thread (called from _recv_loop on error)
        import threading
        if self._recv_thread and self._recv_thread.is_alive() and threading.current_thread() is not self._recv_thread:
            self._recv_thread.join(timeout=2)
        if self._sock:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        if self.on_disconnected:
            self.on_disconnected()
        logger.info("Disconnected from OpenGolfSim")

    def _send(self, payload: Dict[str, Any]) -> bool:
        """Send a JSON payload (newline-delimited) over TCP."""
        if not self._connected or not self._sock:
            return False
        try:
            msg = json.dumps(payload) + "\n"
            with self._lock:
                self._sock.sendall(msg.encode("utf-8"))
            logger.debug(f"Sent: {msg.strip()}")
            return True
        except Exception as e:
            logger.error(f"Send error: {e}")
            self.disconnect()
            if self.on_error:
                self.on_error(str(e))
            return False

    def set_device_ready(self) -> bool:
        """Tell OpenGolfSim the device is ready to receive shots."""
        return self._send({"type": "device", "status": "ready"})

    def set_device_busy(self) -> bool:
        """Tell OpenGolfSim the device is busy."""
        return self._send({"type": "device", "status": "busy"})

    def send_shot(
        self,
        ball_speed_mph: float,
        vertical_launch_angle_deg: float,
        horizontal_launch_angle_deg: float,
        spin_axis_deg: float,
        spin_speed_rpm: float,
        unit: str = "imperial",
    ) -> bool:
        """Send shot data to OpenGolfSim for simulation."""
        payload = {
            "type": "shot",
            "unit": unit,
            "shot": {
                "ballSpeed": round(ball_speed_mph, 2),
                "verticalLaunchAngle": round(vertical_launch_angle_deg, 2),
                "horizontalLaunchAngle": round(horizontal_launch_angle_deg, 2),
                "spinAxis": round(spin_axis_deg, 2),
                "spinSpeed": round(spin_speed_rpm, 0),
            },
        }
        return self._send(payload)

    def _recv_loop(self):
        """Background thread: read TCP data and dispatch events."""
        while self._running and self._sock:
            try:
                data = self._sock.recv(4096)
                if not data:
                    break
                self._buffer += data.decode("utf-8", errors="replace")
                while "\n" in self._buffer:
                    line, self._buffer = self._buffer.split("\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                        self._dispatch(msg)
                    except json.JSONDecodeError:
                        logger.warning(f"Non-JSON received: {line[:80]}")
            except (OSError, ConnectionResetError):
                break
            except Exception as e:
                logger.error(f"Recv error: {e}")
                break
        self.disconnect()

    def _dispatch(self, msg: Dict[str, Any]):
        """Route incoming messages to callbacks."""
        mtype = msg.get("type")
        if mtype == "player" and self.on_player_update:
            self.on_player_update(msg.get("data", {}))
        elif mtype == "result" and self.on_shot_result:
            self.on_shot_result(msg.get("data", {}))
        else:
            logger.debug(f"Unhandled message type: {mtype}")
