
/*
 ==============================================================================
  AI VISUAL QUALITY INSPECTION & SORTING PLATFORM — ESP32 PRODUCTION FIRMWARE
  Project: Automated Conveyor Belt Quality Inspection with Dual-Motor L298N Drive
  ------------------------------------------------------------------------------
  Target Board: DOIT ESP32 DevKit V1 (30-pin / 38-pin)
  Active Sensor Pipeline (Top 3 System):
    1. Entrance IR Sensor (GPIO 4)  -> Wakes up dual-motor belt & feeds pen.
    2. Camera Zone IR Sensor (GPIO 14) -> Pauses belt & triggers PC AI camera.
    3. Overhead PC USB Camera       -> Real-time machine vision & classification.
  Actuators:
    - Dual-Motor L298N Drive: Motor A (GPIO 19, 18, 5) & Motor B (GPIO 23, 33, 22)
    - SG90 Micro Servo (GPIO 13): Diverts to Accept/Standby (170°) or Reject (120°)
    - Status LEDs: Green (Pass), Red (Reject), Built-in Blue (Heartbeat)
    - Alert Buzzer (GPIO 32): 1 beep=Pass, 3 beeps=Reject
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

// ============================================================================
// 1. PIN ALLOCATION MAP (ESP32 DevKit V1)
// ============================================================================

// --- Digital IR Proximity Sensors (Active LOW) ---
#define PIN_IR_ENTRANCE       4    // Sensor 1: Entrance IR (Wakes conveyor on pen placed)
#define PIN_IR_INSPECT        14   // Sensor 2: Inspection IR (Direct alignment under PC camera)
#define PIN_BOOT_BUTTON       0    // Built-in BOOT button for manual bench triggers

// --- L298N Dual Motor Driver Connections ---
// Motor A (Drive 1)
#define PIN_L298N_ENA         19   // PWM Speed control pin for Motor A
#define PIN_L298N_IN1         18   // Direction pin 1 for Motor A (Forward = HIGH)
#define PIN_L298N_IN2         5    // Direction pin 2 for Motor A (Forward = LOW)

// Motor B (Drive 2)
#define PIN_L298N_ENB         23   // PWM Speed control pin for Motor B
#define PIN_L298N_IN3         33   // Direction pin 1 for Motor B (Forward = HIGH)
#define PIN_L298N_IN4         22   // Direction pin 2 for Motor B (Forward = LOW)

// --- Sorting Actuators ---
#define PIN_SERVO             13   // Micro Servo Signal (SG90/MG90S PWM)

// --- Visual & Audible Indicators ---
#define PIN_LED_GREEN         25   // PASS / Capped pen indicator
#define PIN_LED_RED           26   // REJECT / Uncapped pen indicator
#define PIN_LED_STATUS        2    // Built-in Blue LED (Heartbeat & Awake indicator)
#define PIN_BUZZER            32   // Active/Passive Alert Buzzer

// ============================================================================
// 2. CALIBRATION & CONFIGURATION PARAMETERS
// ============================================================================

// Conveyor Speed (PWM 0-255)
int conveyorDefaultSpeed      = 200;  // Default PWM speed (tuned for dual motors on 9V)
const int PWM_FREQ            = 1000; // 1 kHz PWM frequency
const int PWM_CHANNEL_A       = 0;    // LEDC Channel 0 for Motor A
const int PWM_CHANNEL_B       = 1;    // LEDC Channel 1 for Motor B
const int PWM_RESOLUTION      = 8;    // 8-bit resolution (0-255)

// Servo Diverter Angles (0-180 degrees)
const int SERVO_NEUTRAL_ANGLE = 170;  // Standby / Pass-through position
const int SERVO_ACCEPT_ANGLE  = 170;  // Route flawless item into Accept Bin
const int SERVO_REJECT_ANGLE  = 120;  // Divert defective item into Reject Bin

// Safety & Timing Parameters (in milliseconds)
const unsigned long SORT_DWELL_MS         = 3000; // Time motors run and servo holds to push item into chute
const unsigned long TIMEOUT_PC_INSPECT_MS = 4000; // Max time to wait for PC AI verdict
const unsigned long FEED_MAX_TRAVEL_MS    = 6000; // Max travel time from entrance to camera
const unsigned long DEBOUNCE_MS           = 50;   // Sensor debounce threshold

// ============================================================================
// 3. SYSTEM STATE MACHINE
// ============================================================================

enum SystemState {
  STATE_SLEEP,              // Conveyor off, waiting for pen placed at entrance
  STATE_FEEDING,            // Dual motors running, carrying pen toward PC camera
  STATE_INSPECTING,         // Belt paused at camera, waiting for PC AI verdict
  STATE_SORTING_RUN         // Servo diverted, belt running to push pen into chute
};

SystemState currentState = STATE_SLEEP;

// Hardware Metrics
unsigned long countTotal    = 0;
unsigned long countPass     = 0;
unsigned long countReject   = 0;

// State Timers
unsigned long stateStartTime = 0;
unsigned long lastHeartbeat  = 0;

// Buzzer Pulse Generator
int buzzerPulsesRemaining    = 0;
bool buzzerState             = false;
unsigned long nextBuzzerStep = 0;

// Actuator & Sensor Objects
Servo sortingServo;
String rxBuffer = "";

// ============================================================================
// 4. LOW-LEVEL DUAL MOTOR & ACTUATOR CONTROL
// ============================================================================

void initMotorDriver() {
  pinMode(PIN_L298N_IN1, OUTPUT);
  pinMode(PIN_L298N_IN2, OUTPUT);
  pinMode(PIN_L298N_IN3, OUTPUT);
  pinMode(PIN_L298N_IN4, OUTPUT);

  // Configure ESP32 PWM for Motor A (ENA) and Motor B (ENB)
  pwmAttach(PIN_L298N_ENA, PWM_CHANNEL_A, PWM_FREQ, PWM_RESOLUTION);
  pwmAttach(PIN_L298N_ENB, PWM_CHANNEL_B, PWM_FREQ, PWM_RESOLUTION);
  
  // Initially stop both motors
  digitalWrite(PIN_L298N_IN1, LOW);
  digitalWrite(PIN_L298N_IN2, LOW);
  digitalWrite(PIN_L298N_IN3, LOW);
  digitalWrite(PIN_L298N_IN4, LOW);
  pwmWrite(PIN_L298N_ENA, PWM_CHANNEL_A, 0);
  pwmWrite(PIN_L298N_ENB, PWM_CHANNEL_B, 0);
}

void setConveyorMotor(bool running, bool forward = true, int speed = -1) {
  if (!running) {
    digitalWrite(PIN_L298N_IN1, LOW);
    digitalWrite(PIN_L298N_IN2, LOW);
    pwmWrite(PIN_L298N_ENA, PWM_CHANNEL_A, 0);

    digitalWrite(PIN_L298N_IN3, LOW);
    digitalWrite(PIN_L298N_IN4, LOW);
    pwmWrite(PIN_L298N_ENB, PWM_CHANNEL_B, 0);
    return;
  }

  int activeSpeed = (speed >= 0) ? speed : conveyorDefaultSpeed;
  activeSpeed = constrain(activeSpeed, 0, 255);

  if (forward) {
    digitalWrite(PIN_L298N_IN1, HIGH);
    digitalWrite(PIN_L298N_IN2, LOW);
    digitalWrite(PIN_L298N_IN3, HIGH);
    digitalWrite(PIN_L298N_IN4, LOW);
  } else {
    digitalWrite(PIN_L298N_IN1, LOW);
    digitalWrite(PIN_L298N_IN2, HIGH);
    digitalWrite(PIN_L298N_IN3, LOW);
    digitalWrite(PIN_L298N_IN4, HIGH);
  }
  
  pwmWrite(PIN_L298N_ENA, PWM_CHANNEL_A, activeSpeed);
  pwmWrite(PIN_L298N_ENB, PWM_CHANNEL_B, activeSpeed);
}

void setLeds(bool green, bool red, bool status) {
  digitalWrite(PIN_LED_GREEN, green ? HIGH : LOW);
  digitalWrite(PIN_LED_RED, red ? HIGH : LOW);
  digitalWrite(PIN_LED_STATUS, status ? HIGH : LOW);
}

void triggerBuzzer(int pulses, int onMs = 80, int offMs = 60) {
  buzzerPulsesRemaining = pulses;
  buzzerState = false;
  nextBuzzerStep = millis();
}

void updateBuzzerAsync() {
  if (buzzerPulsesRemaining <= 0 && !buzzerState) {
    digitalWrite(PIN_BUZZER, LOW);
    return;
  }

  unsigned long now = millis();
  if (now >= nextBuzzerStep) {
    buzzerState = !buzzerState;
    digitalWrite(PIN_BUZZER, buzzerState ? HIGH : LOW);
    if (buzzerState) {
      nextBuzzerStep = now + 90;
    } else {
      buzzerPulsesRemaining--;
      nextBuzzerStep = now + 70;
    }
  }
}

void setServoAngle(int angle) {
  sortingServo.write(constrain(angle, 0, 180));
}

// Sensor reads (Active LOW: LOW means obstacle detected)
bool isEntranceDetected() {
  return digitalRead(PIN_IR_ENTRANCE) == LOW;
}

bool isInspectDetected() {
  return digitalRead(PIN_IR_INSPECT) == LOW;
}

// ============================================================================
// 5. SERIAL COMMUNICATION PROTOCOL
// ============================================================================

void sendTelemetry() {
  float yieldPct = (countTotal > 0) ? ((float)countPass / (float)countTotal * 100.0f) : 100.0f;
  Serial.print("[METRICS] Total:");
  Serial.print(countTotal);
  Serial.print(" | Pass:");
  Serial.print(countPass);
  Serial.print(" | Reject:");
  Serial.print(countReject);
  Serial.print(" | Yield:");
  Serial.print(yieldPct, 1);
  Serial.println("%");
}

void handleSerialCommand(String cmd) {
  cmd.trim();
  cmd.toUpperCase();

  if (cmd == "PING") {
    Serial.println("[ESP32:PONG:OK]");
  }
  else if (cmd.startsWith("PASS") || cmd.startsWith("VERDICT:PASS")) {
    if (currentState == STATE_INSPECTING) {
      countTotal++;
      countPass++;
      Serial.println("[ESP32:VERDICT:ACCEPTED] -> Diverting to PASS chute");
      setLeds(true, false, true);
      triggerBuzzer(1); // 1 pleasant beep for PASS
      setServoAngle(SERVO_ACCEPT_ANGLE);
      delay(300);

      // Resume dual conveyor motors to push pen into accept chute
      setConveyorMotor(true, true);
      currentState = STATE_SORTING_RUN;
      stateStartTime = millis();
    }
  }
  else if (cmd.startsWith("FAIL") || cmd.startsWith("VERDICT:FAIL") || cmd.startsWith("REJECT")) {
    if (currentState == STATE_INSPECTING) {
      countTotal++;
      countReject++;
      Serial.println("[ESP32:VERDICT:REJECTED] -> Diverting to REJECT chute");
      setLeds(false, true, true);
      triggerBuzzer(3); // 3 urgent beeps for REJECT
      setServoAngle(SERVO_REJECT_ANGLE);
      delay(300);

      // Resume dual conveyor motors to push pen into reject chute
      setConveyorMotor(true, true);
      currentState = STATE_SORTING_RUN;
      stateStartTime = millis();
    }
  }
  else if (cmd.startsWith("SPEED:")) {
    int spd = cmd.substring(6).toInt();
    conveyorDefaultSpeed = constrain(spd, 0, 255);
    Serial.print("[ESP32:DUAL_SPEED_SET:");
    Serial.print(conveyorDefaultSpeed);
    Serial.println("]");
  }
  else if (cmd == "MOTOR:START") {
    setConveyorMotor(true, true);
    Serial.println("[ESP32:DUAL_MOTORS:STARTED]");
  }
  else if (cmd == "MOTOR:STOP") {
    setConveyorMotor(false);
    Serial.println("[ESP32:DUAL_MOTORS:STOPPED]");
  }
  else if (cmd == "TRIGGER" || cmd == "SIMULATE:ARRIVAL") {
    // Manual trigger from PC UI
    if (currentState == STATE_SLEEP || currentState == STATE_FEEDING) {
      setConveyorMotor(false);
      currentState = STATE_INSPECTING;
      stateStartTime = millis();
      setLeds(false, false, true);
      Serial.println("[ESP32:TRIGGER:ITEM_DETECTED]");
    }
  }
  else if (cmd == "TEST:SERVO") {
    Serial.println("[ESP32:DIAGNOSTIC] Running servo diagnostic sweep...");
    setServoAngle(SERVO_ACCEPT_ANGLE);
    delay(700);
    setServoAngle(SERVO_REJECT_ANGLE);
    delay(700);
    setServoAngle(SERVO_NEUTRAL_ANGLE);
    Serial.println("[ESP32:DIAGNOSTIC] Servo test complete.");
  }
  else if (cmd == "TEST:LEDS") {
    setLeds(true, false, false);
    triggerBuzzer(1);
    delay(400);
    setLeds(false, true, false);
    triggerBuzzer(1);
    delay(400);
    setLeds(false, false, true);
    triggerBuzzer(1);
    delay(400);
    setLeds(false, false, false);
  }
  else if (cmd == "RESET") {
    countTotal = 0;
    countPass = 0;
    countReject = 0;
    setServoAngle(SERVO_NEUTRAL_ANGLE);
    setConveyorMotor(false);
    setLeds(false, false, false);
    currentState = STATE_SLEEP;
    Serial.println("[ESP32:COUNTERS_RESET:OK]");
  }
}

// ============================================================================
// 6. SETUP & INITIALIZATION
// ============================================================================

void setup() {
  Serial.begin(115200);
  delay(500);

  // Setup Sensors (Entrance & Camera Inspection IR)
  pinMode(PIN_IR_ENTRANCE, INPUT_PULLUP);
  pinMode(PIN_IR_INSPECT,  INPUT_PULLUP);
  pinMode(PIN_BOOT_BUTTON, INPUT_PULLUP);

  // Setup Indicators
  pinMode(PIN_LED_GREEN,  OUTPUT);
  pinMode(PIN_LED_RED,    OUTPUT);
  pinMode(PIN_LED_STATUS, OUTPUT);
  pinMode(PIN_BUZZER,     OUTPUT);
  setLeds(false, false, false);

  // Setup Servo FIRST on Timer 2 (50Hz) so it never conflicts with 1kHz motor PWM
  ESP32PWM::allocateTimer(2);
  ESP32PWM::allocateTimer(3);
  sortingServo.setPeriodHertz(50);
  sortingServo.attach(PIN_SERVO, 500, 2400);
  setServoAngle(SERVO_NEUTRAL_ANGLE);

  // Setup Dual-Motor L298N Driver (1kHz PWM)
  initMotorDriver();

  // Startup chirp
  triggerBuzzer(2);
  setLeds(true, true, true);
  delay(300);
  setLeds(false, false, false);

  Serial.println("\n=======================================================");
  Serial.println("  ESP32 DUAL-MOTOR CONVEYOR AI SORTING SYSTEM ONLINE");
  Serial.println("  Active Sensors: Entrance IR (Pin 4) & Camera IR (Pin 14)");
  Serial.println("  Status: WAITING IN STANDBY (SLEEP) FOR ENTRANCE TRIGGER");
  Serial.println("=======================================================");
  Serial.println("[ESP32:STATUS:READY]");
  Serial.println("[ESP32:STATUS:SLEEP]");
}

// ============================================================================
// 7. MAIN CONTROLLER LOOP (NON-BLOCKING)
// ============================================================================

void loop() {
  unsigned long now = millis();

  // Update non-blocking buzzer pulses
  updateBuzzerAsync();

  // Process incoming serial commands from Python PC
  while (Serial.available() > 0) {
    char inChar = (char)Serial.read();
    if (inChar == '\n' || inChar == '\r') {
      if (rxBuffer.length() > 0) {
        handleSerialCommand(rxBuffer);
        rxBuffer = "";
      }
    } else {
      rxBuffer += inChar;
    }
  }

  // Check manual BOOT button (Active LOW)
  if (digitalRead(PIN_BOOT_BUTTON) == LOW) {
    delay(50); // Simple debounce
    if (digitalRead(PIN_BOOT_BUTTON) == LOW) {
      if (currentState == STATE_SLEEP) {
        handleSerialCommand("TRIGGER");
      }
      while (digitalRead(PIN_BOOT_BUTTON) == LOW) delay(10);
    }
  }

  // Refresh `now` after serial command handling / debounced button reads (which call delay()
  // and may set `stateStartTime = millis()`), preventing unsigned subtraction underflow below.
  now = millis();

  // --- AUTOMATED CONVEYOR STATE MACHINE ---
  switch (currentState) {

    // 1. SLEEP MODE: Dual motors halted, awaiting pen at entrance
    case STATE_SLEEP:
      digitalWrite(PIN_LED_STATUS, LOW); // Status LED off in sleep
      if (isEntranceDetected()) {
        delay(DEBOUNCE_MS);
        if (isEntranceDetected()) {
          Serial.println("[ESP32:STATUS:WAKE_FEEDING] -> Pen detected at entrance! Starting dual motors.");
          digitalWrite(PIN_LED_STATUS, HIGH);
          setServoAngle(SERVO_NEUTRAL_ANGLE);
          setConveyorMotor(true, true);
          currentState = STATE_FEEDING;
          stateStartTime = millis();
        }
      }
      break;

    // 2. FEEDING MODE: Dual motors advancing pen toward camera
    case STATE_FEEDING:
      digitalWrite(PIN_LED_STATUS, (now / 200) % 2 == 0); // Fast blink while feeding
      
      // Check if pen has reached the inspection camera station
      if (isInspectDetected()) {
        delay(DEBOUNCE_MS);
        if (isInspectDetected()) {
          // Pause dual motors directly under camera lens
          setConveyorMotor(false);
          currentState = STATE_INSPECTING;
          stateStartTime = millis();
          setLeds(false, false, true);
          Serial.println("[ESP32:TRIGGER:ITEM_DETECTED]");
        }
      } 
      // Safety timeout: If pen never reaches camera, return to sleep
      else if (now >= stateStartTime && (now - stateStartTime > FEED_MAX_TRAVEL_MS)) {
        Serial.println("[ESP32:WARNING:FEED_TIMEOUT] Pen did not reach camera. Returning to sleep.");
        setConveyorMotor(false);
        currentState = STATE_SLEEP;
        Serial.println("[ESP32:STATUS:SLEEP]");
      }
      break;

    // 3. INSPECTING MODE: Paused under camera, waiting for PC AI verdict
    case STATE_INSPECTING:
      digitalWrite(PIN_LED_STATUS, HIGH);
      // Timeout fallback: if PC does not respond, route to reject chute as precaution
      if (now >= stateStartTime && (now - stateStartTime > TIMEOUT_PC_INSPECT_MS)) {
        Serial.println("[ESP32:WARNING:INSPECTION_TIMEOUT] No response from PC. Auto-diverting to REJECT.");
        handleSerialCommand("FAIL");
      }
      break;

    // 4. SORTING RUN MODE: Dual motors run for timed dwell to push pen through diverter
    case STATE_SORTING_RUN:
      if (now >= stateStartTime && (now - stateStartTime >= SORT_DWELL_MS)) {
        Serial.println("[ESP32:STATUS:SORTED] -> Item cleared into chute.");
        setConveyorMotor(false);
        setServoAngle(SERVO_NEUTRAL_ANGLE);
        setLeds(false, false, false);
        currentState = STATE_SLEEP;
        Serial.println("[ESP32:STATUS:SLEEP]");
      }
      break;
  }

  // Periodic heartbeat telemetry every 5 seconds
  now = millis();
  if (now >= lastHeartbeat && (now - lastHeartbeat >= 5000)) {
    lastHeartbeat = now;
    sendTelemetry();
  }
}
