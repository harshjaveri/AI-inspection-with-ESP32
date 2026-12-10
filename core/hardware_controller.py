"""
Hardware Controller Interface for ESP32 Automated Quality Inspection & Sorting Platform.
----------------------------------------------------------------------------------------
Connects the Python AI vision engine to the ESP32 microcontroller via USB Serial:
  - Auto-detects ESP32 COM port (CP210x, CH340, FTDI, USB-to-UART).
  - Background asynchronous listener for IR part detection triggers ([ESP32:TRIGGER:ITEM_DETECTED]).
  - Transmits real-time AI classification verdicts (PASS / FAIL / REVIEW) to actuate sorting gate.
  - Diagnostics and manual overrides (servo jog, LED tests, yield metric queries).
  - Built-in Simulation Mode fallback if hardware is not plugged in.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional, Dict, Any, List

try:
    import serial
    import serial.tools.list_ports
    HAS_PYSERIAL = True
except ImportError:
    HAS_PYSERIAL = False

logger = logging.getLogger("inspection_platform.core.hardware_controller")


def list_available_ports() -> List[str]:
    """Return sorted list of detected serial port device names."""
    if not HAS_PYSERIAL:
        return []
    return sorted(p.device for p in serial.tools.list_ports.comports())


def find_esp32_port() -> Optional[str]:
    """Scans system COM ports for common ESP32 USB-to-UART bridge controllers."""
    if not HAS_PYSERIAL:
        return None

    ports = list(serial.tools.list_ports.comports())
    if not ports:
        return None

    keywords = [
        "cp210", "ch340", "ftdi", "silicon labs",
        "usb serial", "uart", "esp32", "ch341", "prolific"
    ]
    for p in ports:
        desc = f"{p.description or ''} {p.manufacturer or ''} {p.hwid or ''}".lower()
        if any(k in desc for k in keywords):
            return p.device

    # Return first available COM port as default fallback
    return ports[0].device


class HardwareController:
    """Manages two-way serial communication between PC AI platform and ESP32."""

    def __init__(
        self,
        port: Optional[str] = None,
        baudrate: int = 115200,
        simulate: bool = False,
        on_trigger_callback: Optional[Callable[[], None]] = None
    ):
        self.requested_port = port
        self.baudrate = baudrate
        self.simulate = simulate
        self.on_trigger_callback = on_trigger_callback

        self.ser: Optional[serial.Serial] = None
        self.active_port: Optional[str] = None
        self.is_connected = False
        self.last_error: Optional[str] = None
        self._running = False
        self._rx_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.serial_log: List[str] = []

        # Telemetry metrics & state parsed from ESP32
        self.metrics: Dict[str, Any] = {
            "total": 0,
            "pass": 0,
            "reject": 0,
            "timeouts": 0,
            "yield_pct": 100.0,
            "last_verdict": "NONE",
            "last_trigger_time": None,
            "conveyor_state": "SLEEP"  # SLEEP, FEEDING, INSPECTING, SORTING
        }
        self.on_state_change_callback: Optional[Callable[[str], None]] = None

    def _append_log(self, entry: str) -> None:
        """Append a timestamped entry to the bounded serial activity log."""
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self.serial_log.append(f"[{ts}] {entry}")
            if len(self.serial_log) > 20:
                self.serial_log = self.serial_log[-20:]

    def get_serial_log(self) -> List[str]:
        """Return a thread-safe snapshot of recent serial activity."""
        with self._lock:
            return list(self.serial_log)

    def connect(self) -> bool:
        """Establishes connection to ESP32 or engages simulation mode."""
        self.last_error = None
        if self.simulate or not HAS_PYSERIAL:
            self.is_connected = True
            self._append_log("Connected in Simulation Mode")
            logger.info("[SIMULATION] HardwareController operating in virtual simulation mode.")
            return True

        target_port = self.requested_port or find_esp32_port()
        if not target_port:
            self.last_error = "No ESP32 serial port detected."
            logger.warning("No ESP32 serial port detected. Switching to simulation mode.")
            self.simulate = True
            self.is_connected = True
            self._append_log("No COM port found; switched to Simulation Mode")
            return False

        attempts = 3
        last_exc: Optional[Exception] = None
        for attempt in range(1, attempts + 1):
            try:
                logger.info(f"Connecting to ESP32 on {target_port} @ {self.baudrate} baud...")
                self.ser = serial.Serial(
                    port=target_port,
                    baudrate=self.baudrate,
                    timeout=0.2,
                    write_timeout=1.0
                )
                # ESP32 auto-resets when DTR/RTS toggles; wait 1.5s for boot
                time.sleep(1.5)
                self.ser.reset_input_buffer()
                self.ser.reset_output_buffer()

                self.active_port = target_port
                self.is_connected = True
                self._running = True

                # Start background reader thread
                self._rx_thread = threading.Thread(target=self._reader_loop, daemon=True)
                self._rx_thread.start()

                # Ping test
                self.send_command("PING")
                self._append_log(f"Connected to {target_port} @ {self.baudrate}")
                logger.info(f"ESP32 successfully connected on {target_port}")
                return True

            except Exception as e:
                last_exc = e
                if self.ser and self.ser.is_open:
                    try:
                        self.ser.close()
                    except Exception:
                        pass
                self.ser = None
                if attempt < attempts and "Access is denied" in str(e):
                    time.sleep(0.25)
                    continue
                break

        self.last_error = str(last_exc)
        logger.warning(f"Could not open serial port {target_port}: {last_exc}. Engaging simulation mode.")
        self.simulate = True
        self.is_connected = True
        self._append_log(f"Serial error on {target_port}: {last_exc}")
        return False

    def disconnect(self):
        """Clean shutdown of serial listener and port."""
        self._running = False
        if self._rx_thread and self._rx_thread.is_alive():
            self._rx_thread.join(timeout=1.0)

        if self.ser and self.ser.is_open:
            try:
                self.ser.close()
            except Exception:
                pass
        self.ser = None
        self.is_connected = False
        logger.info("HardwareController disconnected.")

    def send_command(self, cmd: str) -> bool:
        """Sends an ASCII command line to the ESP32."""
        if not self.is_connected:
            return False

        if self.simulate:
            logger.info(f"[SIMULATED_SERIAL_TX] {cmd}")
            self._append_log(f"TX (SIM): {cmd}")
            return True

        with self._lock:
            try:
                msg = f"{cmd.strip()}\n".encode("utf-8")
                self.ser.write(msg)
                self.ser.flush()
                ok = True
            except Exception as e:
                logger.error(f"Failed to transmit serial command '{cmd}': {e}")
                self.last_error = str(e)
                ok = False
        if ok:
            logger.info(f"[ESP32_TX] {cmd.strip()}")
            self._append_log(f"TX: {cmd.strip()}")
        return ok

    def send_verdict(self, verdict: str, confidence: float = 0.0) -> bool:
        """
        Sends AI classification result to trigger the physical sorting gate.
        Accepts: 'PASS', 'FAIL', 'REJECT', 'REVIEW'
        """
        v_upper = verdict.strip().upper()
        if "FAIL" in v_upper or "UNCAPPED" in v_upper or "REJECT" in v_upper:
            cmd = f"VERDICT:FAIL (Defect: {confidence:.1%})"
            self.metrics["reject"] += 1
            self.metrics["last_verdict"] = "REJECT"
        elif "PASS" in v_upper or "CAPPED" in v_upper:
            cmd = f"VERDICT:PASS (Conf: {confidence:.1%})"
            self.metrics["pass"] += 1
            self.metrics["last_verdict"] = "PASS"
        else:
            cmd = "VERDICT:REVIEW"
            self.metrics["last_verdict"] = "REVIEW"

        self.metrics["total"] += 1
        total = self.metrics["total"]
        if total > 0:
            self.metrics["yield_pct"] = (self.metrics["pass"] / total) * 100.0

        if self.simulate:
            # Simulate sorting and timed chute clear
            def _sim_sort():
                self.metrics["conveyor_state"] = "SORTING"
                if self.on_state_change_callback:
                    self.on_state_change_callback("SORTING")
                time.sleep(3.0)
                self.metrics["conveyor_state"] = "SLEEP"
                if self.on_state_change_callback:
                    self.on_state_change_callback("SLEEP")

            threading.Thread(target=_sim_sort, daemon=True).start()

        return self.send_command(cmd)

    def trigger_manual_inspection(self):
        """Simulates or requests an inspection trigger."""
        if self.simulate:
            self.metrics["last_trigger_time"] = time.time()
            self.metrics["conveyor_state"] = "INSPECTING"
            if self.on_trigger_callback:
                self.on_trigger_callback()
        else:
            self.send_command("TRIGGER")

    def simulate_conveyor_arrival(self):
        """Simulates an item being detected at the entrance and arriving at the camera."""
        if not self.simulate:
            self.send_command("SIMULATE:ARRIVAL")
            return
        
        # Simulate conveyor sequence in a non-blocking thread
        def _sim():
            self.metrics["conveyor_state"] = "FEEDING"
            if self.on_state_change_callback:
                self.on_state_change_callback("FEEDING")
            time.sleep(1.0)
            self.metrics["conveyor_state"] = "INSPECTING"
            self.metrics["last_trigger_time"] = time.time()
            if self.on_trigger_callback:
                self.on_trigger_callback()
            if self.on_state_change_callback:
                self.on_state_change_callback("INSPECTING")

        threading.Thread(target=_sim, daemon=True).start()

    def set_conveyor_speed(self, speed_pwm: int):
        """Sets L298N dual-motor conveyor PWM speed (0 - 255) for both Motor A & Motor B."""
        spd = max(0, min(255, speed_pwm))
        self.send_command(f"SPEED:{spd}")

    def jog_motor(self, run: bool):
        """Manually runs or stops both dual conveyor motors."""
        cmd = "MOTOR:START" if run else "MOTOR:STOP"
        self.send_command(cmd)

    def test_servo(self):
        """Executes full diagnostic sweep on the sorting diverter servo."""
        self.send_command("TEST:SERVO")

    def test_indicators(self):
        """Executes diagnostic pattern on LEDs and Buzzer."""
        self.send_command("TEST:LEDS")

    def reset_metrics(self):
        """Resets both software and ESP32 hardware counters."""
        self.metrics = {
            "total": 0, "pass": 0, "reject": 0, "timeouts": 0,
            "yield_pct": 100.0, "last_verdict": "NONE",
            "last_trigger_time": None,
            "conveyor_state": "SLEEP"
        }
        self.send_command("RESET")

    def _reader_loop(self):
        """Background thread monitoring incoming serial data from ESP32."""
        buffer = ""
        while self._running and self.ser and self.ser.is_open:
            try:
                waiting = self.ser.in_waiting
                if waiting > 0:
                    raw = self.ser.read(waiting).decode("utf-8", errors="replace")
                    buffer += raw

                    while "\n" in buffer:
                        line, buffer = buffer.split("\n", 1)
                        line = line.strip()
                        if line:
                            self._handle_incoming_message(line)
                else:
                    time.sleep(0.015)
            except Exception as e:
                logger.error(f"Error in serial reader thread: {e}")
                time.sleep(0.1)

    def _handle_incoming_message(self, line: str):
        """Parses ESP32 serial telemetry and hardware events."""
        if "[METRICS]" not in line:
            logger.info(f"[ESP32_RX] {line}")
            self._append_log(f"RX: {line}")
        else:
            logger.debug(f"[ESP32_RX] {line}")

        if "[ESP32:TRIGGER:ITEM_DETECTED]" in line or "MANUAL_TRIGGER" in line:
            self.metrics["last_trigger_time"] = time.time()
            self.metrics["conveyor_state"] = "INSPECTING"
            logger.info(">>> HARDWARE TRIGGER RECEIVED: Item positioned in inspection zone! <<<")
            if self.on_trigger_callback:
                try:
                    self.on_trigger_callback()
                except Exception as e:
                    logger.error(f"Error in trigger callback: {e}")

        elif "[ESP32:STATUS:SLEEP]" in line or "[ESP32:STATUS:READY]" in line:
            self.metrics["conveyor_state"] = "SLEEP"
            if self.on_state_change_callback:
                self.on_state_change_callback("SLEEP")

        elif "[ESP32:STATUS:WAKE_FEEDING]" in line:
            self.metrics["conveyor_state"] = "FEEDING"
            if self.on_state_change_callback:
                self.on_state_change_callback("FEEDING")

        elif (
            "[ESP32:STATUS:SORTING]" in line
            or "[ESP32:STATUS:SORTED]" in line
            or "[ESP32:VERDICT:ACCEPTED]" in line
            or "[ESP32:VERDICT:REJECTED]" in line
            or "[ESP32:STATUS:EJECTED]" in line
        ):
            self.metrics["conveyor_state"] = "SORTING"
            if self.on_state_change_callback:
                self.on_state_change_callback("SORTING")

        elif "[METRICS]" in line:
            # Parse metrics like: Total:10 | Pass:8 | Reject:2
            try:
                parts = line.split("|")
                for part in parts:
                    if ":" in part:
                        k, v = part.split(":", 1)
                        k = k.replace("[METRICS]", "").strip().lower()
                        v = v.replace("%", "").strip()
                        if k in self.metrics:
                            self.metrics[k] = float(v) if "." in v else int(v)
            except Exception:
                pass
