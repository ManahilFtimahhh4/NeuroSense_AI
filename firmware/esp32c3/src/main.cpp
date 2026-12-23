#include <Arduino.h>

void setup() {
    Serial.begin(115200);
    delay(1200);
    Serial.println();
    Serial.println("NeuroSense ESP32-C3 firmware is running");
}

void loop() {
    Serial.println("ESP32-C3 alive");
    delay(2000);
}
