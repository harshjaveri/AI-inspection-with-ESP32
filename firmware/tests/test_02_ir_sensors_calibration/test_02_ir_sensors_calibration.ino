/*
 ==============================================================================
  TEST 2: DUAL IR SENSOR REAL-TIME CALIBRATION & MONITOR
  ------------------------------------------------------------------------------
  Purpose:
    - Real-time diagnostic monitor for the 2 active IR proximity sensors:
        * Sensor 1: Entrance IR (GPIO 4) - Wakes conveyor
        * Sensor 2: Camera Inspection IR (GPIO 14) - Pauses belt under camera
    - Fine-tune the blue sensitivity potentiometer on each module.
    - Clearly shows DETECTED vs CLEAR on both sensors simultaneously.
 ==============================================================================
*/

#include <Arduino.h>

#define PIN_IR_1_ENTRANCE  4   // IR 1: Entrance wake-up sensor
#define PIN_IR_2_INSPECT   14  // IR 2: Inspection sensor under camera

// Digital IR modules output LOW (0V) when object is detected
bool readSensor(int pin) {
  return digitalRead(pin) == LOW;
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  pinMode(PIN_IR_1_ENTRANCE, INPUT_PULLUP);
  pinMode(PIN_IR_2_INSPECT,  INPUT_PULLUP);

  Serial.println("\n=======================================================");
  Serial.println("  TEST 2: DUAL IR SENSOR CALIBRATION MONITOR (TOP 3 SYSTEM)");
  Serial.println("=======================================================");
  Serial.println("  Active Sensors:");
  Serial.println("    - Sensor 1 (Entrance): GPIO 4");
  Serial.println("    - Sensor 2 (Camera Inspection): GPIO 14");
  Serial.println("  Calibration Guide:");
  Serial.println("  1. Place a pen at the desired distance (approx. 2 to 4 cm).");
  Serial.println("  2. Turn the small blue potentiometer on the IR module until");
  Serial.println("     the status changes to [DETECTED].");
  Serial.println("  3. Remove the pen and verify it switches back to [CLEAR].");
  Serial.println("=======================================================\n");
}

unsigned long lastPrint = 0;

void loop() {
  if (millis() - lastPrint >= 250) { // Update 4 times a second
    lastPrint = millis();

    bool s1 = readSensor(PIN_IR_1_ENTRANCE);
    bool s2 = readSensor(PIN_IR_2_INSPECT);

    Serial.printf("[Sensor 1 Entrance (Pin 4)]: %-14s | [Sensor 2 Camera (Pin 14)]: %-14s\n",
      s1 ? ">>> DETECTED <<<" : "  clear  ",
      s2 ? ">>> DETECTED <<<" : "  clear  "
    );
  }
}
