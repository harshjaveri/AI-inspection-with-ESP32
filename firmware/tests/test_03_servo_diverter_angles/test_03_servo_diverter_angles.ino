/*
 ==============================================================================
  TEST 3: SORTING SERVO DIVERTER GATE ANGLE CALIBRATION
  ------------------------------------------------------------------------------
  Purpose:
    - Calibrate the physical gate angles for the SG90 / MG90S micro servo.
    - Test Neutral (90°), Accept (35°), and Reject (145°) positions.
    - Manually test any custom angle (0° to 180°) to align chute diverters.
 ==============================================================================
*/

#include <Arduino.h>
#include <ESP32Servo.h>

#define PIN_SERVO 13

Servo diverterServo;

int currentAngle = 90;

void moveToAngle(int angle) {
  currentAngle = constrain(angle, 0, 180);
  diverterServo.write(currentAngle);
  Serial.printf(">>> Servo moved to: %d°\n", currentAngle);
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  ESP32PWM::allocateTimer(0);
  diverterServo.setPeriodHertz(50);
  diverterServo.attach(PIN_SERVO, 500, 2400);

  moveToAngle(90);

  Serial.println("\n=======================================================");
  Serial.println("  TEST 3: SERVO DIVERTER GATE ANGLE CALIBRATION");
  Serial.println("=======================================================");
  Serial.println("Commands (Type in Serial Monitor at 115200 baud):");
  Serial.println("  [N]   Move to NEUTRAL position (90°)");
  Serial.println("  [A]   Move to ACCEPT chute position (35°)");
  Serial.println("  [R]   Move to REJECT chute position (145°)");
  Serial.println("  [S]   Run continuous SWEEP diagnostic test");
  Serial.println("  [0-180] Directly enter any target angle (e.g. 45, 120)");
  Serial.println("=======================================================\n");
}

void loop() {
  if (Serial.available() > 0) {
    String input = Serial.readStringUntil('\n');
    input.trim();
    input.toUpperCase();

    if (input == "N") {
      moveToAngle(90);
    } else if (input == "A") {
      moveToAngle(35);
    } else if (input == "R") {
      moveToAngle(145);
    } else if (input == "S") {
      Serial.println("\n--- RUNNING SERVO SWEEP TEST ---");
      for (int i = 0; i < 3; i++) {
        moveToAngle(35);  // Accept
        delay(1000);
        moveToAngle(145); // Reject
        delay(1000);
        moveToAngle(90);  // Neutral
        delay(1000);
      }
      Serial.println("--- SWEEP COMPLETE ---\n");
    } else {
      int customAngle = input.toInt();
      if (customAngle >= 0 && customAngle <= 180) {
        moveToAngle(customAngle);
      }
    }
  }
}
