/*
 ==============================================================================
  TEST 6: STANDALONE BENCH DRY-RUN CONVEYOR CYCLE (TOP 3 SYSTEM, NO PC NEEDED)
  ------------------------------------------------------------------------------
  Purpose:
    - Test the complete physical conveyor state machine on your workbench
      with Dual-Motor L298N drive without needing Python or the computer connected!
    - Active Sensor Pipeline (Top 3 System):
        1. SLEEP: Dual motors halted. Place a pen on the entrance.
        2. WAKE & FEED: Entrance IR (Pin 4) detects pen -> Dual motors start.
        3. INSPECT: Dual motors pause when Inspection IR (Pin 14) triggers.
        4. MOCK AI VERDICT: Alternates PASS (Green + 35°) vs FAIL (Red + 145°).
        5. TIMED CLEAR: Motors run and servo holds for 3.0s to push pen down selected chute.
        6. RETURN TO SLEEP: Dual motors stop, servo resets, system returns to standby.
 ==============================================================================
*/

#include <Arduino.h>
#include <ESP32Servo.h>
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

// Sensor Pins
#define PIN_IR_ENTRANCE  4   // Sensor 1: Entrance IR (Wakes conveyor)
#define PIN_IR_INSPECT   14  // Sensor 2: Inspection IR (Under camera)

// L298N Dual Motor Pins
#define PIN_L298N_ENA    19  // Motor A PWM
#define PIN_L298N_IN1    18  // Motor A Dir 1
#define PIN_L298N_IN2    5   // Motor A Dir 2

#define PIN_L298N_ENB    23  // Motor B PWM
#define PIN_L298N_IN3    33  // Motor B Dir 1
#define PIN_L298N_IN4    22  // Motor B Dir 2

// Actuator & Indicator Pins
#define PIN_SERVO        13
#define PIN_LED_GREEN    25
#define PIN_LED_RED      26
#define PIN_LED_STATUS   2
#define PIN_BUZZER       32

Servo diverterServo;
int conveyorSpeed = 200; // Calibrated PWM Speed for dual motors on 9V
const unsigned long SORT_DWELL_MS = 3000; // Time motors run and servo holds to push pen into chute

enum CycleState {
  STANDBY_SLEEP,
  BELT_FEEDING,
  MOCK_INSPECTING,
  DIVERT_AND_CLEAR
};

CycleState state = STANDBY_SLEEP;
unsigned long stateTimer = 0;
bool mockDecisionIsPass = true; // Flips between PASS and FAIL each cycle
int cycleCount = 0;

void setDualMotors(bool run, int spd = 200) {
  if (!run) {
    digitalWrite(PIN_L298N_IN1, LOW);
    digitalWrite(PIN_L298N_IN2, LOW);
    digitalWrite(PIN_L298N_IN3, LOW);
    digitalWrite(PIN_L298N_IN4, LOW);
    pwmWrite(PIN_L298N_ENA, 0, 0);
    pwmWrite(PIN_L298N_ENB, 1, 0);
  } else {
    // Both motors forward
    digitalWrite(PIN_L298N_IN1, HIGH);
    digitalWrite(PIN_L298N_IN2, LOW);
    digitalWrite(PIN_L298N_IN3, HIGH);
    digitalWrite(PIN_L298N_IN4, LOW);
    pwmWrite(PIN_L298N_ENA, 0, constrain(spd, 0, 255));
    pwmWrite(PIN_L298N_ENB, 1, constrain(spd, 0, 255));
  }
}

void beep(int count) {
  for (int i = 0; i < count; i++) {
    digitalWrite(PIN_BUZZER, HIGH);
    delay(80);
    digitalWrite(PIN_BUZZER, LOW);
    delay(60);
  }
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  // Setup Sensors
  pinMode(PIN_IR_ENTRANCE, INPUT_PULLUP);
  pinMode(PIN_IR_INSPECT,  INPUT_PULLUP);

  // Setup Indicators
  pinMode(PIN_LED_GREEN,  OUTPUT);
  pinMode(PIN_LED_RED,    OUTPUT);
  pinMode(PIN_LED_STATUS, OUTPUT);
  pinMode(PIN_BUZZER,     OUTPUT);

  // Setup Servo FIRST on Timer 2 (50Hz) so it never shares a timer with 1kHz motor PWM
  ESP32PWM::allocateTimer(2);
  diverterServo.setPeriodHertz(50);
  diverterServo.attach(PIN_SERVO, 500, 2400);
  diverterServo.write(170);

  // Setup Motor A (1kHz PWM)
  pinMode(PIN_L298N_IN1, OUTPUT);
  pinMode(PIN_L298N_IN2, OUTPUT);
  pwmAttach(PIN_L298N_ENA, 0, 1000, 8);

  // Setup Motor B (1kHz PWM)
  pinMode(PIN_L298N_IN3, OUTPUT);
  pinMode(PIN_L298N_IN4, OUTPUT);
  pwmAttach(PIN_L298N_ENB, 1, 1000, 8);

  setDualMotors(false);

  Serial.println("\n=======================================================");
  Serial.println("  TEST 6: STANDALONE BENCH CONVEYOR DRY-RUN (TOP 3)");
  Serial.println("  Active Sensors: Entrance IR (Pin 4) & Camera IR (Pin 14)");
  Serial.println("=======================================================");
  Serial.println("  SYSTEM IS SLEEPING. Place a pen at Entrance Sensor (Pin 4)!");
  Serial.println("=======================================================\n");
  beep(1);
}

void loop() {
  unsigned long now = millis();

  switch (state) {
    // 1. SLEEP: Waiting for pen to be placed on entrance
    case STANDBY_SLEEP:
      digitalWrite(PIN_LED_STATUS, LOW);
      digitalWrite(PIN_LED_GREEN,  LOW);
      digitalWrite(PIN_LED_RED,    LOW);

      if (digitalRead(PIN_IR_ENTRANCE) == LOW) {
        delay(50);
        if (digitalRead(PIN_IR_ENTRANCE) == LOW) {
          cycleCount++;
          Serial.printf("\n[CYCLE #%d] Pen detected at Entrance! Waking dual-motor conveyor...\n", cycleCount);
          digitalWrite(PIN_LED_STATUS, HIGH);
          diverterServo.write(170);
          setDualMotors(true, conveyorSpeed);
          state = BELT_FEEDING;
          stateTimer = now;
        }
      }
      break;

    // 2. FEEDING: Dual motors advancing pen to camera position
    case BELT_FEEDING:
      if (digitalRead(PIN_IR_INSPECT) == LOW) {
        delay(40);
        if (digitalRead(PIN_IR_INSPECT) == LOW) {
          Serial.println(">>> Pen reached Camera Inspection Zone! Pausing dual motors...");
          setDualMotors(false);
          state = MOCK_INSPECTING;
          stateTimer = now;
        }
      } else if (now - stateTimer > 6000) {
        Serial.println(">>> Feed Timeout (Pen missed or removed). Returning to sleep.");
        setDualMotors(false);
        state = STANDBY_SLEEP;
      }
      break;

    // 3. MOCK INSPECTION: Paused under camera for 1.2s
    case MOCK_INSPECTING:
      if (now - stateTimer >= 1200) { // 1.2s pause
        if (mockDecisionIsPass) {
          Serial.println(">>> Mock Verdict: PASS (Good) -> Diverting Servo to 170° (Accept Chute)");
          digitalWrite(PIN_LED_GREEN, HIGH);
          diverterServo.write(170);
          beep(1);
        } else {
          Serial.println(">>> Mock Verdict: REJECT (Defect) -> Diverting Servo to 120° (Reject Chute)");
          digitalWrite(PIN_LED_RED, HIGH);
          diverterServo.write(120);
          beep(3);
        }
        mockDecisionIsPass = !mockDecisionIsPass; // Alternate for next cycle

        // Resume dual motors to move pen into chute
        delay(300);
        setDualMotors(true, conveyorSpeed);
        state = DIVERT_AND_CLEAR;
        stateTimer = millis();
      }
      break;

    // 4. TIMED CHUTE CLEAR: Motors run and servo holds for 3.0s to push pen off belt
    case DIVERT_AND_CLEAR:
      if (now - stateTimer >= SORT_DWELL_MS) {
        Serial.println(">>> SUCCESS: Item cleared into chute!");
        setDualMotors(false);
        diverterServo.write(170);
        digitalWrite(PIN_LED_GREEN, LOW);
        digitalWrite(PIN_LED_RED, LOW);
        Serial.println(">>> Conveyor cycle complete. Returning to SLEEP mode.\n");
        state = STANDBY_SLEEP;
      }
      break;
  }
}
