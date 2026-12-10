/*
 ==============================================================================
  TEST 1: DUAL-MOTOR L298N SPEED & DIRECTION CALIBRATION
  ------------------------------------------------------------------------------
  Purpose:
    - Test Motor A (ENA, IN1, IN2) and Motor B (ENB, IN3, IN4) on L298N driver.
    - Test each motor individually (to verify wiring and rotation direction).
    - Test synchronized dual-motor conveyor drive.
    - Dial in ideal PWM speed (170-240) with your 9V battery.
    - Universal Compatibility: Works seamlessly on both ESP32 Core 3.x and 2.x!
  
  Wiring:
    - Motor A: ENA -> GPIO 19, IN1 -> GPIO 18, IN2 -> GPIO 5
    - Motor B: ENB -> GPIO 23, IN3 -> GPIO 33, IN4 -> GPIO 22
    - Power: 9V Battery (+) -> L298N 12V terminal
             9V Battery (-) -> L298N GND terminal & ESP32 GND (Common GND)
    - Jumpers: REMOVE both ENA & ENB black jumpers on L298N!
               KEEP the 5V regulator jumper ON.
 ==============================================================================
*/

#include <Arduino.h>
#include <esp_arduino_version.h>

// Universal ESP32 PWM compatibility helper (Works on Core 2.x and Core 3.x+)
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  inline void pwmAttach(uint8_t pin, uint8_t channel, uint32_t freq, uint8_t res) {
    ledcAttach(pin, freq, res);
  }
  inline void pwmWrite(uint8_t pin, uint8_t channel, uint32_t duty) {
    ledcWrite(pin, duty);
  }
#else
  inline void pwmAttach(uint8_t pin, uint8_t channel, uint32_t freq, uint8_t res) {
    ledcSetup(channel, freq, res);
    ledcAttachPin(pin, channel);
  }
  inline void pwmWrite(uint8_t pin, uint8_t channel, uint32_t duty) {
    ledcWrite(channel, duty);
  }
#endif

// Motor A (Drive 1)
#define PIN_L298N_ENA  19   // PWM Speed control pin for Motor A (remove jumper!)
#define PIN_L298N_IN1  18   // Direction pin 1 for Motor A
#define PIN_L298N_IN2  5    // Direction pin 2 for Motor A

// Motor B (Drive 2)
#define PIN_L298N_ENB  23   // PWM Speed control pin for Motor B (remove jumper!)
#define PIN_L298N_IN3  33   // Direction pin 1 for Motor B
#define PIN_L298N_IN4  22   // Direction pin 2 for Motor B

const int PWM_FREQ        = 1000;
const int PWM_CHANNEL_A   = 0;
const int PWM_CHANNEL_B   = 1;
const int PWM_RESOLUTION  = 8; // 8-bit resolution: 0 - 255

int currentSpeed = 200; // Default PWM test speed
enum MotorTarget { TARGET_BOTH, TARGET_A_ONLY, TARGET_B_ONLY };
MotorTarget activeTarget = TARGET_BOTH;

void setMotorA(bool run, bool fwd, int spd) {
  if (!run || spd <= 0) {
    digitalWrite(PIN_L298N_IN1, LOW);
    digitalWrite(PIN_L298N_IN2, LOW);
    pwmWrite(PIN_L298N_ENA, PWM_CHANNEL_A, 0);
  } else {
    digitalWrite(PIN_L298N_IN1, fwd ? HIGH : LOW);
    digitalWrite(PIN_L298N_IN2, fwd ? LOW : HIGH);
    pwmWrite(PIN_L298N_ENA, PWM_CHANNEL_A, constrain(spd, 0, 255));
  }
}

void setMotorB(bool run, bool fwd, int spd) {
  if (!run || spd <= 0) {
    digitalWrite(PIN_L298N_IN3, LOW);
    digitalWrite(PIN_L298N_IN4, LOW);
    pwmWrite(PIN_L298N_ENB, PWM_CHANNEL_B, 0);
  } else {
    digitalWrite(PIN_L298N_IN3, fwd ? HIGH : LOW);
    digitalWrite(PIN_L298N_IN4, fwd ? LOW : HIGH);
    pwmWrite(PIN_L298N_ENB, PWM_CHANNEL_B, constrain(spd, 0, 255));
  }
}

void applyMotorCommand(bool run, bool fwd, int spd) {
  if (!run) {
    setMotorA(false, true, 0);
    setMotorB(false, true, 0);
    Serial.println(">>> All Motors STOPPED.");
    return;
  }

  const char* dirStr = fwd ? "FORWARD" : "REVERSE";

  switch (activeTarget) {
    case TARGET_A_ONLY:
      setMotorA(true, fwd, spd);
      setMotorB(false, true, 0);
      Serial.printf(">>> Motor A ONLY: %s at PWM %d/255\n", dirStr, spd);
      break;
    case TARGET_B_ONLY:
      setMotorA(false, true, 0);
      setMotorB(true, fwd, spd);
      Serial.printf(">>> Motor B ONLY: %s at PWM %d/255\n", dirStr, spd);
      break;
    case TARGET_BOTH:
    default:
      setMotorA(true, fwd, spd);
      setMotorB(true, fwd, spd);
      Serial.printf(">>> DUAL MOTORS (A + B): %s at PWM %d/255\n", dirStr, spd);
      break;
  }
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  pinMode(PIN_L298N_IN1, OUTPUT);
  pinMode(PIN_L298N_IN2, OUTPUT);
  pinMode(PIN_L298N_IN3, OUTPUT);
  pinMode(PIN_L298N_IN4, OUTPUT);

  // Initialize PWM on both channels with universal API (Core 2.x & 3.x compatible)
  pwmAttach(PIN_L298N_ENA, PWM_CHANNEL_A, PWM_FREQ, PWM_RESOLUTION);
  pwmAttach(PIN_L298N_ENB, PWM_CHANNEL_B, PWM_FREQ, PWM_RESOLUTION);

  applyMotorCommand(false, true, 0);

  Serial.println("\n=======================================================");
  Serial.println("  TEST 1: DUAL-MOTOR L298N SPEED & DIRECTION CALIBRATOR");
  Serial.println("=======================================================");
  Serial.println("Select Active Motor Target:");
  Serial.println("  [A]   Target Motor A ONLY (OUT1 / OUT2)");
  Serial.println("  [B]   Target Motor B ONLY (OUT3 / OUT4)");
  Serial.println("  [D]   Target DUAL MOTORS (Both A & B together)");
  Serial.println("Drive Controls:");
  Serial.println("  [F]   Run FORWARD at current speed");
  Serial.println("  [R]   Run REVERSE at current speed");
  Serial.println("  [S]   STOP all motors");
  Serial.println("  [+]   Increase speed by 15");
  Serial.println("  [-]   Decrease speed by 15");
  Serial.println("  [0-255] Directly enter PWM speed (e.g. 190, 220)");
  Serial.println("  [AUTO] Run automatic speed ramp sweep (140 to 250)");
  Serial.println("=======================================================\n");
}

void loop() {
  if (Serial.available() > 0) {
    String input = Serial.readStringUntil('\n');
    input.trim();
    input.toUpperCase();

    if (input == "A") {
      activeTarget = TARGET_A_ONLY;
      Serial.println(">>> Target set to: Motor A ONLY (Pins 19, 18, 5)");
    } else if (input == "B") {
      activeTarget = TARGET_B_ONLY;
      Serial.println(">>> Target set to: Motor B ONLY (Pins 23, 33, 22)");
    } else if (input == "D") {
      activeTarget = TARGET_BOTH;
      Serial.println(">>> Target set to: DUAL MOTORS (Synchronized A + B)");
    } else if (input == "F") {
      applyMotorCommand(true, true, currentSpeed);
    } else if (input == "R") {
      applyMotorCommand(true, false, currentSpeed);
    } else if (input == "S") {
      applyMotorCommand(false, true, 0);
    } else if (input == "+") {
      currentSpeed = min(255, currentSpeed + 15);
      applyMotorCommand(true, true, currentSpeed);
    } else if (input == "-") {
      currentSpeed = max(80, currentSpeed - 15);
      applyMotorCommand(true, true, currentSpeed);
    } else if (input == "AUTO") {
      Serial.println("\n--- RUNNING DUAL-MOTOR AUTO SPEED SWEEP (140 -> 250) ---");
      for (int s = 140; s <= 250; s += 25) {
        applyMotorCommand(true, true, s);
        delay(2000);
      }
      applyMotorCommand(false, true, 0);
      Serial.println("--- SPEED SWEEP COMPLETE ---\n");
    } else {
      int val = input.toInt();
      if (val > 0) {
        currentSpeed = constrain(val, 0, 255);
        applyMotorCommand(true, true, currentSpeed);
      }
    }
  }
}
