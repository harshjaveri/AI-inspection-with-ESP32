/*
 ==============================================================================
  TEST 4: VISUAL LEDS & AUDITORY BUZZER DIAGNOSTIC
  ------------------------------------------------------------------------------
  Purpose:
    - Verify Green LED (Pass), Red LED (Reject), Built-in Blue LED (Status).
    - Test alert buzzer audio tones:
        * 1 short confirmation beep (Pass)
        * 3 urgent beeps (Reject)
        * Continuous pulsing alarm (Conveyor Jam / Error)
 ==============================================================================
*/

#include <Arduino.h>

#define PIN_LED_GREEN  25
#define PIN_LED_RED    26
#define PIN_LED_STATUS 2
#define PIN_BUZZER     32

void beep(int times, int onMs = 80, int offMs = 70) {
  for (int i = 0; i < times; i++) {
    digitalWrite(PIN_BUZZER, HIGH);
    delay(onMs);
    digitalWrite(PIN_BUZZER, LOW);
    if (i < times - 1) delay(offMs);
  }
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  pinMode(PIN_LED_GREEN,  OUTPUT);
  pinMode(PIN_LED_RED,    OUTPUT);
  pinMode(PIN_LED_STATUS, OUTPUT);
  pinMode(PIN_BUZZER,     OUTPUT);

  digitalWrite(PIN_LED_GREEN,  LOW);
  digitalWrite(PIN_LED_RED,    LOW);
  digitalWrite(PIN_LED_STATUS, LOW);
  digitalWrite(PIN_BUZZER,     LOW);

  Serial.println("\n=======================================================");
  Serial.println("  TEST 4: LED INDICATORS & BUZZER DIAGNOSTIC");
  Serial.println("=======================================================");
  Serial.println("Commands (Type in Serial Monitor at 115200 baud):");
  Serial.println("  [1]   Simulate PASS Event     -> Green LED + 1 Beep");
  Serial.println("  [2]   Simulate REJECT Event   -> Red LED + 3 Beeps");
  Serial.println("  [3]   Simulate JAM ALARM      -> Flashing Red LED + Pulsing Siren");
  Serial.println("  [4]   Toggle Blue Status LED  -> ON / OFF");
  Serial.println("  [A]   Run Automated Cycle of all indicator patterns");
  Serial.println("=======================================================\n");
}

void loop() {
  if (Serial.available() > 0) {
    String input = Serial.readStringUntil('\n');
    input.trim();
    input.toUpperCase();

    if (input == "1") {
      Serial.println(">>> Simulating PASS (Good) Notification...");
      digitalWrite(PIN_LED_GREEN, HIGH);
      beep(1, 100);
      delay(1000);
      digitalWrite(PIN_LED_GREEN, LOW);
    } else if (input == "2") {
      Serial.println(">>> Simulating REJECT (Defect) Notification...");
      digitalWrite(PIN_LED_RED, HIGH);
      beep(3, 90, 80);
      delay(1000);
      digitalWrite(PIN_LED_RED, LOW);
    } else if (input == "3") {
      Serial.println(">>> Simulating JAM ALARM Notification (3 pulses)...");
      for (int i = 0; i < 4; i++) {
        digitalWrite(PIN_LED_RED, HIGH);
        digitalWrite(PIN_BUZZER, HIGH);
        delay(150);
        digitalWrite(PIN_LED_RED, LOW);
        digitalWrite(PIN_BUZZER, LOW);
        delay(150);
      }
    } else if (input == "4") {
      static bool blueState = false;
      blueState = !blueState;
      digitalWrite(PIN_LED_STATUS, blueState ? HIGH : LOW);
      Serial.printf(">>> Blue Status LED: %s\n", blueState ? "ON" : "OFF");
    } else if (input == "A") {
      Serial.println(">>> Running Full Indicator Diagnostic Pattern...");
      // Test Green
      digitalWrite(PIN_LED_GREEN, HIGH);
      beep(1, 120);
      delay(800);
      digitalWrite(PIN_LED_GREEN, LOW);

      // Test Red
      digitalWrite(PIN_LED_RED, HIGH);
      beep(3, 80, 80);
      delay(800);
      digitalWrite(PIN_LED_RED, LOW);

      // Test Blue
      for (int b = 0; b < 3; b++) {
        digitalWrite(PIN_LED_STATUS, HIGH);
        delay(150);
        digitalWrite(PIN_LED_STATUS, LOW);
        delay(150);
      }
      Serial.println(">>> Indicator Test Complete.");
    }
  }
}
