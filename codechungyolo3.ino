#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <ESP32Servo.h>

// Thông tin kết nối Wi-Fi
const char* ssid = "HAI";
const char* password = "12346578";

// Địa chỉ máy chủ
String serverName = "http://192.168.212.253:5000/last_result";

// Servo setup
Servo myServo;  // Servo cho thùng rác hữu cơ
Servo myServo1; // Servo cho thùng rác vô cơ
const int servoPin = 48;   // Pin cho servo hữu cơ
const int servoPin1 = 38;  // Pin cho servo vô cơ

// LED indicators
const int organicLED = 2;    // LED anh cho rác hữu cơ
const int inorganicLED = 4;  // LED đỏ cho rác vô cơ

// Biến theo dõi trạng thái
String lastWasteType = "";
unsigned long lastActionTime = 0;
const unsigned long ACTION_INTERVAL = 7000;
const float CONFIDENCE_THRESHOLD = 0.4; // Ngưỡng độ tin cậy

void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.println("\nKhởi động Yolo UNO...");

  // Thiết lập LED
  pinMode(organicLED, OUTPUT);
  pinMode(inorganicLED, OUTPUT);
  digitalWrite(organicLED, LOW);
  digitalWrite(inorganicLED, LOW);

  // Kết nối WiFi
  WiFi.begin(ssid, password);
  Serial.println("Đang kết nối WiFi...");
  
  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 20) {
    delay(500);
    Serial.print(".");
    attempts++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\nKết nối WiFi thành công");
    Serial.print("Địa chỉ IP: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("\nKết nối WiFi thất bại");
  }

  // Khởi tạo servo
  myServo.attach(servoPin);
  myServo1.attach(servoPin1);
  
  // Đặt servo về vị trí đóng
  myServo.write(0);
  myServo1.write(0);
}

void loop() {
  if (WiFi.status() == WL_CONNECTED) {
    HTTPClient http;
    http.begin(serverName);
    int httpResponseCode = http.GET();
    
    if (httpResponseCode > 0) {
      String payload = http.getString();
      DynamicJsonDocument doc(1024);
      DeserializationError error = deserializeJson(doc, payload);
      
      if (!error) {
        const char* wasteType = doc["waste_type"];
        float confidence = doc["confidence"] | 0.0;
        const char* detectedObject = doc["detected_object"];

        Serial.println("\n--- Kết quả phân loại ---");
        if (detectedObject) {
          Serial.println("Đối tượng phát hiện: " + String(detectedObject));
        }
        if (wasteType) {
          Serial.println("Loại rác: " + String(wasteType));
          Serial.println("Độ tin cậy: " + String(confidence));

          if (confidence >= CONFIDENCE_THRESHOLD && 
              (String(wasteType) != lastWasteType || 
               millis() - lastActionTime >= ACTION_INTERVAL)) {
            
            lastWasteType = String(wasteType);
            lastActionTime = millis();

            // Tắt tất cả LED
            digitalWrite(organicLED, LOW);
            digitalWrite(inorganicLED, LOW);

            if (String(wasteType) == "organic") {
              Serial.println("Mở thùng rác hữu cơ");
              digitalWrite(organicLED, HIGH);
              openTrashLid(myServo);
            } else if (String(wasteType) == "inorganic") {
              Serial.println("Mở thùng rác vô cơ");
              digitalWrite(inorganicLED, HIGH);
              openTrashLid(myServo1);
            }
          }
        }
      }
    }
    http.end();
  } else {
    Serial.println("WiFi mất kết nối. Đang kết nối lại...");
    WiFi.reconnect();
  }

  delay(1000);
}

void openTrashLid(Servo &servo) {

  myServo.write(90);
  delay(2000);
  myServo.write(0);
  delay(3000);
  myServo1.write(100);
  delay(2000);
  myServo1.write(0);
  delay(2000);  
}