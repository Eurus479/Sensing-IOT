#include <Adafruit_TinyUSB.h>
#include <Wire.h>
#include <LSM6DS3.h>

const int fingerPins[] = {A0, A1, A2, A4};
const uint32_t periodUs = 10000;
LSM6DS3 imu(I2C_MODE, 0x6A);
uint32_t nextUs;

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  pinMode(PIN_LSM6DS3TR_C_POWER, OUTPUT);
  digitalWrite(PIN_LSM6DS3TR_C_POWER, HIGH);
  delay(100);
  // The Sense IMU library starts Wire1 internally. A4 stays available for ADC.
  if (imu.begin() != 0) {
    while (true) {
      Serial.println("# IMU_INIT_FAILED: check Sense board selection, then reset");
      delay(1000);
    }
  }
  nextUs = micros();
}

void loop() {
  uint32_t now = micros();
  if ((int32_t)(now - nextUs) < 0) return;
  nextUs += ((now - nextUs) / periodUs + 1) * periodUs;
  int pressure[4];
  for (int i = 0; i < 4; ++i) {
    pressure[i] = analogRead(fingerPins[i]);
  }
  float motion[] = {
    imu.readFloatAccelX(), imu.readFloatAccelY(), imu.readFloatAccelZ(),
    imu.readFloatGyroX(), imu.readFloatGyroY(), imu.readFloatGyroZ()
  };
  if (!Serial) return;
  Serial.print(now);
  for (int value : pressure) {
    Serial.print(',');
    Serial.print(value);
  }
  for (float value : motion) {
    Serial.print(',');
    Serial.print(value, 4);
  }
  Serial.println();
}
