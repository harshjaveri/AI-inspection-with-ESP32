# ESP32 Quality Inspection & Sorting Controller Firmware

Arduino C++ firmware and hardware bench sketches for the ESP32 automated conveyor inspection unit using a Dual-Motor L298N drive and Dual-IR sensor pipeline.

---

## Sensor & Inspection Pipeline

1. **Entrance IR Sensor (GPIO 4)**: Wakes the conveyor from sleep when an object is loaded.
2. **Camera Zone IR Sensor (GPIO 14)**: Pauses the conveyor directly under the camera and triggers inference over serial.
3. **Overhead PC USB Camera**: Performs AI quality inspection and returns `PASS` / `FAIL`.

---

## Hardware Pinout (ESP32 DevKit V1)

| Connected Component | Component Pin | ESP32 GPIO | Electrical Logic / Notes |
| :--- | :--- | :--- | :--- |
| **Entrance IR Sensor** | `OUT / DO` | **GPIO 4** | Active LOW. Wakes conveyor on pen placed. |
| **Camera Zone IR Sensor** | `OUT / DO` | **GPIO 14** | Active LOW. Pauses conveyor directly under PC camera. |
| **L298N Motor A (Drive 1)** | `ENA` (PWM) | **GPIO 19** | **Remove jumper cap**; PWM speed channel A (0-255). |
| | `IN1` | **GPIO 18** | Motor A direction forward. |
| | `IN2` | **GPIO 5** | Motor A direction reverse / brake. |
| **L298N Motor B (Drive 2)** | `ENB` (PWM) | **GPIO 23** | **Remove jumper cap**; PWM speed channel B (0-255). |
| | `IN3` | **GPIO 33** | Motor B direction forward. |
| | `IN4` | **GPIO 22** | Motor B direction reverse / brake. |
| **Sorting Micro Servo (SG90)** | `PWM / Signal (Orange)` | **GPIO 13** | Hardware PWM (50Hz). 170°=Accept/Standby, 120°=Reject. |
| **PASS Status LED** | Anode (+) | **GPIO 25** | Green LED through 220Ω resistor. |
| **REJECT / Defect LED** | Anode (+) | **GPIO 26** | Red LED through 220Ω resistor. |
| **System Ready LED** | Built-in LED | **GPIO 2** | Built-in Blue LED. Flashes during active feeding. |
| **Auditory Alert Buzzer** | Positive (+) | **GPIO 32** | 1 beep = PASS, 3 beeps = REJECT. |
| **Manual Trigger Button** | Push Button | **GPIO 0** | Built-in `BOOT` button on ESP32. |

---

## Modular Component Test Suite (`firmware/tests/`)

Flash these individual calibration sketches before uploading the main controller sketch:

1. **`test_01_l298n_motor_speed`** — Calibrates Motor A and Motor B PWM speeds (0–255) and synchronized dual drive.
2. **`test_02_ir_sensors_calibration`** — Reads Entrance IR (GPIO 4) and Camera IR (GPIO 14) in real time to adjust potentiometer sensitivity.
3. **`test_03_servo_diverter_angles`** — Sweeps presets (90°/35°/145°) and accepts manual angles (0°–180°) via Serial Monitor to calibrate chute alignment (main controller is calibrated to 170° Accept/Standby, 120° Reject).
4. **`test_04_leds_buzzer`** — Tests Green LED, Red LED, Blue status LED, and buzzer patterns.
5. **`test_06_standalone_conveyor_cycle`** — Runs a standalone mock conveyor cycle (Wake -> Feed -> Pause -> Sort Dwell -> Sleep) without a host PC connected.

---

## Flashing Production Firmware

1. Open `firmware/esp32_inspection_controller/esp32_inspection_controller.ino` in Arduino IDE.
2. Select Board: `DOIT ESP32 DEVKIT V1` (or generic `ESP32 Dev Module`).
3. Connect ESP32 via USB and select its COM port.
4. Click **Upload**.
5. Launch the dashboard:
   ```bash
   streamlit run app.py
   ```
