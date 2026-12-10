#!/usr/bin/env python3
"""
ESP32 Hardware Diagnostic & Interactive Test Console
----------------------------------------------------
Usage:
  python -m scripts.test_esp32_hardware
  python -m scripts.test_esp32_hardware --port COM3
"""

import sys
import time
import argparse
from core.hardware_controller import HardwareController, find_esp32_port


def on_hardware_trigger():
    print("\n[EVENT] Optical IR Sensor Triggered (Item detected in inspection zone)")


def print_banner():
    print("\n" + "=" * 65)
    print("  ESP32 QUALITY INSPECTION & DUAL-MOTOR SORTING CONSOLE")
    print("=" * 65)
    print("  [1] Send PASS Verdict        -> Green LED + 1 Beep + Accept Gate")
    print("  [2] Send FAIL Verdict        -> Red LED + 3 Beeps + Reject Gate")
    print("  [3] Send REVIEW Verdict      -> Amber/Dual LED + 2 Beeps")
    print("  [4] Test Servo Gate Sweep    -> Accept (170°) -> Reject (120°) -> Standby (170°)")
    print("  [5] Test Indicators          -> Flash Green, Red, Blue & Buzzer")
    print("  [6] Live IR Sensor Monitor   -> Wait and listen for physical item passes")
    print("  [7] Query Statistics         -> View Pass/Fail/Yield metrics")
    print("  [8] Reset Counters           -> Clear all counters to zero")
    print("  [M] Toggle Dual Motors       -> Run / Stop Both Conveyor Motors")
    print("  [S] Set Dual Motors Speed    -> Change PWM Speed (0-255)")
    print("  [Q] Quit")
    print("=" * 65)


def main():
    parser = argparse.ArgumentParser(description="Test ESP32 inspection & sorting hardware.")
    parser.add_argument("--port", type=str, default=None, help="COM port (e.g. COM3 or /dev/ttyUSB0)")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate (default: 115200)")
    parser.add_argument("--simulate", action="store_true", help="Run in simulation mode without hardware")
    args = parser.parse_args()

    port = args.port or find_esp32_port()
    if not port and not args.simulate:
        print("[!] No ESP32 serial port detected.")
        choice = input("Would you like to run in Simulation Mode? [Y/n]: ").strip().lower()
        if choice in ("", "y", "yes"):
            args.simulate = True
        else:
            sys.exit(1)

    controller = HardwareController(
        port=port,
        baudrate=args.baud,
        simulate=args.simulate,
        on_trigger_callback=on_hardware_trigger
    )

    success = controller.connect()
    if not success and not args.simulate:
        print(f"[!] Failed to connect to ESP32 on port '{port}'")
        sys.exit(1)

    mode_label = "SIMULATION (Virtual)" if controller.simulate else f"CONNECTED ({controller.active_port})"
    print(f"\n[OK] Hardware Controller Status: {mode_label}")

    try:
        while True:
            print_banner()
            cmd = input("\nEnter Option [1-8, Q]: ").strip().upper()

            if cmd == "Q":
                break
            elif cmd == "1":
                print(">>> Sending PASS verdict...")
                controller.send_verdict("PASS", confidence=0.98)
            elif cmd == "2":
                print(">>> Sending FAIL / REJECT verdict...")
                controller.send_verdict("FAIL", confidence=0.95)
            elif cmd == "3":
                print(">>> Sending REVIEW verdict...")
                controller.send_verdict("REVIEW")
            elif cmd == "4":
                print(">>> Running Servo Gate Diagnostic Sweep...")
                controller.test_servo()
            elif cmd == "5":
                print(">>> Running LED & Buzzer Sequence...")
                controller.test_indicators()
            elif cmd == "6":
                print("\n>>> LIVE IR SENSOR MONITOR ACTIVE (Pass items in front of the sensor). Press Ctrl+C to stop...")
                try:
                    while True:
                        time.sleep(0.5)
                except KeyboardInterrupt:
                    print("\nExited Live Monitor.")
            elif cmd == "7":
                m = controller.metrics
                print(f"\n--- Yield & Performance Metrics ---")
                print(f"  Total Inspected : {m['total']}")
                print(f"  Passed (Good)   : {m['pass']}")
                print(f"  Rejected (Bad)  : {m['reject']}")
                print(f"  Yield Rate      : {m['yield_pct']:.1f}%")
                print(f"  Last Verdict    : {m['last_verdict']}")
                controller.send_command("STATUS")
            elif cmd == "8":
                print(">>> Resetting counters...")
                controller.reset_metrics()
            elif cmd == "M":
                is_running = getattr(controller, "_motor_running", False)
                is_running = not is_running
                setattr(controller, "_motor_running", is_running)
                print(f">>> Toggling Dual Motors: {'STARTING' if is_running else 'STOPPING'}...")
                controller.jog_motor(is_running)
            elif cmd == "S":
                speed_str = input("Enter PWM Speed for Dual Motors (0 - 255): ").strip()
                if speed_str.isdigit():
                    spd = int(speed_str)
                    print(f">>> Setting Dual Motor PWM Speed to {spd}...")
                    controller.set_conveyor_speed(spd)
                else:
                    print("Invalid speed number.")
            else:
                print("Invalid option. Please enter 1-8, M, S or Q.")

            time.sleep(0.3)

    except KeyboardInterrupt:
        pass
    finally:
        controller.disconnect()
        print("\nHardware Controller closed.")


if __name__ == "__main__":
    main()
