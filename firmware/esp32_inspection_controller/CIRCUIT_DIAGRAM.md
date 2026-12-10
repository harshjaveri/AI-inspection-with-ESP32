# Physical Assembly & Circuit Wiring Specification

Wiring specification and pinout reference for the dual-IR, dual-motor conveyor station:
1. **Entrance IR Sensor** (`GPIO 4`) — Wakes conveyor from sleep & feeds item.
2. **Camera Zone IR Sensor** (`GPIO 14`) — Pauses conveyor directly under camera.
3. **Overhead PC USB Camera** — High-speed visual AI defect inspection.
4. **Dual-Motor L298N Conveyor Drive** + **SG90 Servo Diverter Gate**.

---

## Pinout & Interconnection Table

| Component | Component Pin | Connects To | ESP32 GPIO / Rail | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Entrance IR Sensor** *(Sensor 1)* | `VCC` | External 5V rail | L298N 5V OUT | Powered by regulated 5V |
| | `GND` | Common GND | ESP32 GND | Common Ground |
| | `OUT / DO` | ESP32 GPIO | **GPIO 4** | Active LOW (Wakes conveyor on pen placed) |
| **Inspection IR Sensor** *(Sensor 2)* | `VCC` | External 5V rail | L298N 5V OUT | Powered by regulated 5V |
| | `GND` | Common GND | ESP32 GND | Common Ground |
| | `OUT / DO` | ESP32 GPIO | **GPIO 14** | Active LOW (Pauses belt under PC camera) |
| **PC HD Camera** *(Sensor 3 - Visual)* | USB Cable | PC USB Port 1 | Direct PC Video | Real-time AI quality inspection |
| **L298N Motor Driver**<br>*(Motor A - Conveyor Drive 1)* | `ENA` | ESP32 GPIO | **GPIO 19** | **Remove black jumper cap**; PWM speed channel A |
| | `IN1` | ESP32 GPIO | **GPIO 18** | Motor A Direction 1 (HIGH = Forward) |
| | `IN2` | ESP32 GPIO | **GPIO 5** | Motor A Direction 2 (LOW = Forward) |
| | `OUT1` & `OUT2` | DC Motor A | Motor A terminals | Swap wires if Motor A spins in reverse |
| **L298N Motor Driver**<br>*(Motor B - Conveyor Drive 2)* | `ENB` | ESP32 GPIO | **GPIO 23** | **Remove black jumper cap**; PWM speed channel B |
| | `IN3` | ESP32 GPIO | **GPIO 33** | Motor B Direction 1 (HIGH = Forward) |
| | `IN4` | ESP32 GPIO | **GPIO 22** | Motor B Direction 2 (LOW = Forward) |
| | `OUT3` & `OUT4` | DC Motor B | Motor B terminals | Swap wires if Motor B spins opposite to Motor A |
| **L298N Power Terminals** | `12V / VIN` | 9V Battery (+) | Red wire from 9V clip | Powers both DC motors through H-bridge |
| | `GND` | 9V Battery (-) & ESP32 | Black wire & ESP32 GND | **MANDATORY COMMON GND** |
| | `5V OUT` | Servo & Sensor VCC | Servo Red wire & IR Sensor VCC | 78M05 Regulated 5V output |
| **SG90 Micro Servo** | `PWM / Signal (Orange)` | ESP32 GPIO | **GPIO 13** | Hardware PWM (50 Hz diverter gate) |
| | `VCC (Red)` | External 5V rail | L298N 5V OUT | **Do not power from ESP32 3.3V!** |
| | `GND (Brown)` | Common GND | L298N GND / ESP32 GND | Common Ground |
| **PASS Status LED** | Anode (+) | 220Ω Resistor | **GPIO 25** | Green LED |
| | Cathode (-) | Common GND | ESP32 GND | Through 220Ω current limiter |
| **REJECT Status LED** | Anode (+) | 220Ω Resistor | **GPIO 26** | Red LED |
| | Cathode (-) | Common GND | ESP32 GND | Through 220Ω current limiter |
| **Auditory Buzzer** | Positive (+) | ESP32 GPIO | **GPIO 32** | 1 beep = PASS, 3 beeps = REJECT |
| | Negative (-) | Common GND | ESP32 GND | Common Ground |
| **ESP32 DevKit** | Micro-USB / Type-C | Computer USB Port 2| USB Port 2 | Powers ESP32 logic & 115200 baud Serial |

---

## Power Supply & Common Ground Rules

1. **Common Ground**: Connect the 9V supply negative terminal, L298N `GND`, and ESP32 `GND` together.
2. **ENA & ENB Jumpers**: Remove both jumper caps so ESP32 `GPIO 19` (`ENA`) and `GPIO 23` (`ENB`) control PWM speed.
3. **5V Regulator Jumper**: Keep the 5V regulator jumper installed on the L298N board to supply regulated 5V output.
4. **Servo Power Isolation**: Power the SG90 servo from L298N `5V OUT`, never from ESP32 `3V3` or `VIN`.

---

## Circuit Schematic

```text
               +------------------------------------------------+
               |                ESP32 DevKit V1                 |
               |                                                |
               | [GPIO 4 ] <------- Entrance IR Sensor (DO)     |
               | [GPIO 14] <------- Camera Inspection IR (DO)   |
               |                                                |
               | [GPIO 19] -------> L298N ENA (PWM Motor A)     |
               | [GPIO 18] -------> L298N IN1 (Dir Motor A)     |
               | [GPIO 5 ] -------> L298N IN2 (Dir Motor A)     |
               |                                                |
               | [GPIO 23] -------> L298N ENB (PWM Motor B)     |
               | [GPIO 33] -------> L298N IN3 (Dir Motor B)     |
               | [GPIO 22] -------> L298N IN4 (Dir Motor B)     |
               |                                                |
               | [GPIO 13] -------> SG90 Servo Signal (Orange)  |
               |                                                |
               | [GPIO 25] -------> [220Ω] ---> Green LED (+)   |
               | [GPIO 26] -------> [220Ω] ---> Red LED (+)     |
               | [GPIO 32] -------> Buzzer (+)                  |
               |                                                |
               | [GND    ] ---------------------+               |
               +--------------------------------┼---------------+
                                                │
                                          COMMON GROUND BUS
                                                │
       +----------------------------------------+-----------------------+
       │                                        │                       │
+------┴------+                          +------┴------+         +------┴------+
| L298N GND   |                          | Servo GND   |         | Sensor GNDs |
+-------------+                          +-------------+         +-------------+

+-------------------------------------------------------------------------------+
|                       L298N DUAL MOTOR DRIVER MODULE                          |
|                                                                               |
|  [ 12V Screw Terminal ] <==== (+) Red Wire from 9V Battery                    |
|  [ GND Screw Terminal ] <==== (-) Black Wire from 9V Battery + ESP32 GND      |
|  [ 5V  Screw Terminal ] =====> Outputs 5V DC ----> Powers Servo VCC & IR VCC  |
|                                                                               |
|  --- Motor A Control (Channel A) ---                                          |
|  [ ENA  ] <=== ESP32 GPIO 19  (Remove jumper!)                                |
|  [ IN1  ] <=== ESP32 GPIO 18                                                  |
|  [ IN2  ] <=== ESP32 GPIO 5                                                   |
|  [ OUT1 ] ====================> DC Conveyor Motor A (Terminal 1)              |
|  [ OUT2 ] ====================> DC Conveyor Motor A (Terminal 2)              |
|                                                                               |
|  --- Motor B Control (Channel B) ---                                          |
|  [ ENB  ] <=== ESP32 GPIO 23  (Remove jumper!)                                |
|  [ IN3  ] <=== ESP32 GPIO 33                                                  |
|  [ IN4  ] <=== ESP32 GPIO 22                                                  |
|  [ OUT3 ] ====================> DC Conveyor Motor B (Terminal 1)              |
|  [ OUT4 ] ====================> DC Conveyor Motor B (Terminal 2)              |
+-------------------------------------------------------------------------------+
```

---

## Physical Layout Along Conveyor

```text
  [ LOADING END ]                                                    [ SORTING CHUTES ]
        │                                                                  │
        ▼                                                                  ▼
┌──────────────────┐               ┌──────────────────┐             ┌──────────────────┐
│  IR SENSOR 1     │               │  IR SENSOR 2     │             │  SG90 SERVO      │
│  (Entrance)      │==== Conveyor =│  (Inspection)    │=== Conveyor │  DIVERTER GATE   │
│  GPIO 4          │==== Belt ====>│  GPIO 14         │== Belt ====>│  GPIO 13         │
└──────────────────┘               └──────────────────┘             └──────────────────┘
  Wakes belt from                      Directly under                   170° = Accept/Standby
  sleep when item                      PC Camera lens;                  120° = Reject
  is placed.                           pauses belt for                  Belt runs & servo holds
                                       AI inference.                    for 3.0s to clear item.

                                      ┌───────────────┐
                                      │  PC WEBCAM    │
                                      │  (Overhead)   │
                                      │  Plugged into │
                                      │  Computer USB │
                                      └───────────────┘
