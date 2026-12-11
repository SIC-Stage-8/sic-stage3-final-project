#include <Wire.h>
#include <WiFi.h>
#include <MQTT.h>
#include <ArduinoJson.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

// ================= KONFIGURASI OLED 0.96" (128x64 I2C) =================
#define SCREEN_WIDTH  128
#define SCREEN_HEIGHT 64
#define OLED_RESET    -1
#define OLED_ADDR     0x3C
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, OLED_RESET);

// ================= KONFIGURASI PIN PERIPHERAL =================
#define MPU_ADDR      0x68
#define PIN_BTN_CAL   4
#define PIN_LED_R     25
#define PIN_LED_G     26
#define PIN_LED_B     27
#define PIN_BUZZER    14

// Ubah ke true jika LED RGB 4-pin yang dipakai tipe Common Anode (+)
const bool RGB_COMMON_ANODE = false;

// ================= KONFIGURASI WI-FI & MQTT =================
const char* WIFI_SSID    = "YOUR_WIFI_SSID";
const char* WIFI_PASS    = "YOUR_WIFI_PASSWORD";

const char* MQTT_BROKER  = "broker.hivemq.com";
const int   MQTT_PORT    = 1883;

const char* TEAM_NAME    = "AkuPolinema";
const char* DEVICE_ID    = "ergoguard-01";
const char* TOPIC_SENSOR = "ergoguard/ergoguard-01/sensor";
const char* TOPIC_STATUS = "ergoguard/ergoguard-01/status";

// ================= KONFIGURASI MPU6500 / MPU6050 =================
const float ACCEL_SCALE = 8192.0;
const float GYRO_SCALE  = 65.5;

WiFiClient net;
MQTTClient mqtt(512);

// =====================================================================
// MODEL ML ON-DEVICE: DECISION TREE (hasil training, tools/export_tree_cpp.py)
// Dataset 288 baris bersih | akurasi per-sesi 91.0% | Leave-One-Person-Out 95.1%
// Aturan hasil training:
//   pitch <= -8.665  & pitch <= -24.915 -> Membungkuk_Ekstrem
//   pitch <= -8.665  & pitch >  -24.915 -> Membungkuk_Ringan
//   pitch >  -8.665                     -> Ideal
// =====================================================================
#define IDEAL              0
#define MEMBUNGKUK_RINGAN  1
#define MEMBUNGKUK_EKSTREM 2
#define SEDENTARY          3
const char* const LABEL_NAMES[4] = {"Ideal", "Membungkuk_Ringan", "Membungkuk_Ekstrem", "Sedentary"};
const char* const LABEL_SHORT[4] = {"IDEAL", "RINGAN", "EKSTREM", "SEDENTARY"};

const int16_t TREE_LEFT[7]      = {1, 2, -1, -1, 5, -1, -1};   // -1 = daun
const int16_t TREE_RIGHT[7]     = {4, 3, -1, -1, 6, -1, -1};
const int8_t  TREE_FEATURE[7]   = {0, 0, -1, -1, 3, -1, -1};   // 0=pitch 1=roll 2=accel_mag 3=gyro_var
const float   TREE_THRESHOLD[7] = {-8.665000f, -24.915001f, -2.000000f, -2.000000f, 14.786800f, -2.000000f, -2.000000f};
const uint8_t TREE_CLASS[7]     = {0, 2, 2, 1, 0, 0, 0};
const float   TREE_CONF[7]      = {0.4444f, 0.5063f, 0.9091f, 1.0000f, 0.9846f, 1.0000f, 0.5000f};

uint8_t predictPosture(float pitch, float roll, float accel_mag, float gyro_var, float* confidence) {
  const float x[4] = {pitch, roll, accel_mag, gyro_var};
  int16_t node = 0;
  while (TREE_LEFT[node] != -1) {
    node = (x[TREE_FEATURE[node]] <= TREE_THRESHOLD[node]) ? TREE_LEFT[node] : TREE_RIGHT[node];
  }
  *confidence = TREE_CONF[node];
  return TREE_CLASS[node];
}

// ================= SEDENTARY (berbasis durasi diam) =================
// Sedentary = postur Ideal + median gyro_var 10 detik terakhir < GYRO_STILL
//             terus-menerus selama >= SEDENTARY_MS
const uint32_t SEDENTARY_MS = 60000;   // 60 detik (turunkan untuk latihan, mis. 20000)
const float    GYRO_STILL   = 0.5f;
const uint8_t  MED_WIN      = 10;

float gyroHist[MED_WIN];
uint8_t gyroCount = 0, gyroHead = 0;
bool isStill = false;
uint32_t stillSince = 0;
uint8_t lastLabel = IDEAL;

float medianGyro() {
  float tmp[MED_WIN];
  for (uint8_t i = 0; i < gyroCount; i++) tmp[i] = gyroHist[i];
  for (uint8_t i = 1; i < gyroCount; i++) {        // insertion sort
    float v = tmp[i]; int8_t j = i - 1;
    while (j >= 0 && tmp[j] > v) { tmp[j + 1] = tmp[j]; j--; }
    tmp[j + 1] = v;
  }
  if (gyroCount == 0) return 0;
  return (gyroCount % 2) ? tmp[gyroCount / 2] : 0.5f * (tmp[gyroCount / 2 - 1] + tmp[gyroCount / 2]);
}

uint8_t updateSedentary(uint8_t posture, float gyroVar, uint32_t nowMs) {
  gyroHist[gyroHead] = gyroVar;
  gyroHead = (gyroHead + 1) % MED_WIN;
  if (gyroCount < MED_WIN) gyroCount++;
  bool still = medianGyro() < GYRO_STILL;

  if (posture == IDEAL && still) {
    if (!isStill) { isStill = true; stillSince = nowMs; }
    if (nowMs - stillSince >= SEDENTARY_MS) return SEDENTARY;
  } else {
    isStill = false;
  }
  return posture;
}

float stillSeconds(uint32_t nowMs) { return isStill ? (nowMs - stillSince) / 1000.0f : 0.0f; }

void resetSedentary() { gyroCount = 0; gyroHead = 0; isStill = false; }

// ================= PARAMETER WINDOWING (50 Hz, 2 Detik) =================
const int SAMPLE_RATE_MS = 20;   // 50 Hz
const int WIN_SIZE       = 100;  // 2 detik (100 sampel)
const int STEP_SIZE      = 50;   // 50% overlap (publish tiap 1 detik)

float bufPitch[WIN_SIZE];
float bufRoll[WIN_SIZE];
float bufAccMag[WIN_SIZE];
float bufGyroMag[WIN_SIZE];

int bufIdx      = 0;
int stepCounter = 0;
bool bufferFull = false;

float pitchOffset = 0.0;
float rollOffset  = 0.0;

unsigned long lastSampleMs    = 0;
unsigned long lastMqttAttempt = 0;
unsigned long seqNum          = 0;
bool oledReady                = false;

// ================= FUNGSI LED RGB & BUZZER =================
void setRGB(bool r, bool g, bool b) {
  if (RGB_COMMON_ANODE) {
    digitalWrite(PIN_LED_R, r ? LOW : HIGH);
    digitalWrite(PIN_LED_G, g ? LOW : HIGH);
    digitalWrite(PIN_LED_B, b ? LOW : HIGH);
  } else {
    digitalWrite(PIN_LED_R, r ? HIGH : LOW);
    digitalWrite(PIN_LED_G, g ? HIGH : LOW);
    digitalWrite(PIN_LED_B, b ? HIGH : LOW);
  }
}

void beepBuzzer(int times, int durationMs = 70, int pauseMs = 70) {
  for (int i = 0; i < times; i++) {
    digitalWrite(PIN_BUZZER, HIGH);
    delay(durationMs);
    digitalWrite(PIN_BUZZER, LOW);
    if (i < times - 1) delay(pauseMs);
  }
}

// Aktuator mengikuti LABEL HASIL PREDIKSI MODEL (bukan if-else nilai sensor)
void applyActuators(uint8_t label) {
  if (label == IDEAL)                   setRGB(0, 1, 0);  // hijau
  else if (label == MEMBUNGKUK_RINGAN)  setRGB(1, 1, 0);  // kuning
  else if (label == MEMBUNGKUK_EKSTREM) setRGB(1, 0, 0);  // merah
  else                                  setRGB(1, 0, 1);  // ungu = Sedentary

  if (label != lastLabel) {             // bunyi hanya saat label berubah
    if (label == MEMBUNGKUK_EKSTREM) beepBuzzer(2, 120, 80);
    else if (label == SEDENTARY)     beepBuzzer(3, 250, 150);
  }
  lastLabel = label;
}

// ================= FUNGSI TAMPILAN OLED (TANPA GARIS) =================
void showOledMessage(const String& line1, const String& line2, const String& line3 = "") {
  if (!oledReady) return;
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);

  display.setTextSize(1);
  display.setCursor(0, 2);
  display.println(F("ErgoGuard | AkuPolinema"));

  display.setCursor(0, 18);
  display.println(line1);
  display.setCursor(0, 32);
  display.println(line2);
  if (line3.length() > 0) {
    display.setCursor(0, 46);
    display.println(line3);
  }
  display.display();
}

void updateOledTelemetry(uint8_t label, float conf, float pitch, float roll, float gyroVar, bool mqttOk) {
  if (!oledReady) return;
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);

  // Header & status koneksi
  display.setTextSize(1);
  display.setCursor(0, 0);
  display.print(F("AkuPolinema"));
  display.setCursor(86, 0);
  display.print(mqttOk ? F("[MQTT]") : F("[WAIT]"));

  // Hasil prediksi model (besar)
  display.setTextSize(2);
  display.setCursor(0, 12);
  display.print(LABEL_SHORT[label]);

  // Detail
  display.setTextSize(1);
  display.setCursor(0, 32);
  display.printf("P:%6.1f  R:%6.1f", pitch, roll);
  display.setCursor(0, 43);
  display.printf("GVar:%5.2f Conf:%3.0f%%", gyroVar, conf * 100.0);
  display.setCursor(0, 54);
  display.printf("Diam:%3.0f/%lus  #%lu", stillSeconds(millis()), SEDENTARY_MS / 1000, seqNum);

  display.display();
}

// ================= FUNGSI REGISTER I2C MPU6500/6050 =================
void writeMPURegister(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

bool initMPU6500() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x75);
  if (Wire.endTransmission(false) != 0) return false;

  Wire.requestFrom(MPU_ADDR, (uint8_t)1);
  if (!Wire.available()) return false;
  uint8_t whoami = Wire.read();
  Serial.printf("Chip terdeteksi! WHO_AM_I = 0x%02X\n", whoami);

  writeMPURegister(0x6B, 0x00); // Bangunkan sensor
  delay(100);
  writeMPURegister(0x1A, 0x04); // DLPF ~20Hz
  writeMPURegister(0x1B, 0x08); // Gyro +-500 deg/s
  writeMPURegister(0x1C, 0x08); // Accel +-4g

  return true;
}

void readRawMPU(float &ax, float &ay, float &az, float &gx, float &gy, float &gz) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, (uint8_t)14);

  int16_t rawAx = (Wire.read() << 8) | Wire.read();
  int16_t rawAy = (Wire.read() << 8) | Wire.read();
  int16_t rawAz = (Wire.read() << 8) | Wire.read();
  int16_t rawT  = (Wire.read() << 8) | Wire.read();
  int16_t rawGx = (Wire.read() << 8) | Wire.read();
  int16_t rawGy = (Wire.read() << 8) | Wire.read();
  int16_t rawGz = (Wire.read() << 8) | Wire.read();
  (void)rawT;

  ax = rawAx / ACCEL_SCALE;
  ay = rawAy / ACCEL_SCALE;
  az = rawAz / ACCEL_SCALE;

  gx = rawGx / GYRO_SCALE;
  gy = rawGy / GYRO_SCALE;
  gz = rawGz / GYRO_SCALE;
}

// ================= FUNGSI KALIBRASI TITIK NOL =================
void calibrateZeroPosture() {
  setRGB(0, 0, 1); // Biru: sedang kalibrasi
  beepBuzzer(1, 100);
  Serial.println("\n[KALIBRASI] Tahan posisi duduk tegak selama 1 detik...");
  showOledMessage("KALIBRASI SENSOR...", "Duduk tegak stabil", "Tahan selama 1 detik");

  float sumP = 0.0, sumR = 0.0;
  for (int i = 0; i < 25; i++) {
    float ax, ay, az, gx, gy, gz;
    readRawMPU(ax, ay, az, gx, gy, gz);

    sumP += atan2(ax, sqrt(ay * ay + az * az)) * 180.0 / PI;
    sumR += atan2(ay, az) * 180.0 / PI;
    delay(20);
  }

  pitchOffset = sumP / 25.0;
  rollOffset  = sumR / 25.0;

  bufIdx = 0;
  stepCounter = 0;
  bufferFull = false;
  resetSedentary();   // hitungan diam mulai dari nol setelah kalibrasi

  Serial.printf("[KALIBRASI SELESAI] pitchOffset=%.2f | rollOffset=%.2f\n\n", pitchOffset, rollOffset);
  showOledMessage("KALIBRASI SELESAI!",
                  "Offset P: " + String(pitchOffset, 1) + " deg",
                  "Offset R: " + String(rollOffset, 1) + " deg");
  beepBuzzer(2, 60, 60);
  setRGB(0, 1, 0); // Kembali hijau jika siap
  lastLabel = IDEAL;
  delay(400);
}

// ================= KONEKSI MQTT STABIL (NON-BLOCKING) =================
void reconnectMQTT() {
  if (mqtt.connected()) return;
  if (millis() - lastMqttAttempt < 3000) return;
  lastMqttAttempt = millis();

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("[Wi-Fi] Terputus, menyambungkan ulang...");
    WiFi.disconnect();
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    return;
  }

  String dynamicClientId = "ergoguard-01-AkuPolinema-" + String(random(1000, 9999));
  Serial.printf("Menghubungkan ke %s:1883 (%s)...", MQTT_BROKER, dynamicClientId.c_str());
  mqtt.setWill(TOPIC_STATUS, "offline", true, 1);

  if (mqtt.connect(dynamicClientId.c_str())) {
    Serial.println("TERHUBUNG!");
    mqtt.publish(TOPIC_STATUS, "online", true, 1);
    beepBuzzer(1, 50);
  } else {
    Serial.printf("Gagal, error=%d\n", mqtt.lastError());
  }
}

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22);
  Wire.setClock(100000); // Standar 100kHz agar sinyal OLED di breadboard bersih tanpa noise
  randomSeed(micros());

  pinMode(PIN_BTN_CAL, INPUT_PULLUP);
  pinMode(PIN_LED_R, OUTPUT);
  pinMode(PIN_LED_G, OUTPUT);
  pinMode(PIN_LED_B, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  digitalWrite(PIN_BUZZER, LOW);

  setRGB(0, 0, 1); // Biru saat booting

  // Inisialisasi OLED 0.96" (0x3C)
  if (display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR)) {
    oledReady = true;
    display.ssd1306_command(SSD1306_SETCONTRAST);
    display.ssd1306_command(0xCF);
    showOledMessage("Booting Sistem...", "Inisialisasi MPU6500", "Tim: AkuPolinema");
  } else {
    Serial.println("PERINGATAN: OLED 0x3C tidak terdeteksi.");
  }

  // Inisialisasi MPU6500 (0x68)
  if (!initMPU6500()) {
    Serial.println("ERROR: Gagal komunikasi dengan MPU di 0x68!");
    setRGB(1, 0, 0); // Merah solid jika sensor error
    beepBuzzer(3, 150, 100);
    showOledMessage("ERROR SENSOR!", "MPU6500 (0x68)", "Periksa kabel SDA/SCL");
    while (1) delay(100);
  }

  // Koneksi Wi-Fi
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("Menghubungkan Wi-Fi");
  showOledMessage("Menghubungkan Wi-Fi...", WIFI_SSID, "Mohon tunggu...");
  while (WiFi.status() != WL_CONNECTED) {
    delay(300);
    Serial.print(".");
  }
  Serial.println("\nWi-Fi Terhubung!");
  showOledMessage("Wi-Fi Terhubung!", WiFi.localIP().toString(), "Siap konek MQTT...");
  delay(400);

  mqtt.begin(MQTT_BROKER, MQTT_PORT, net);
  mqtt.setKeepAlive(30);

  // Kalibrasi awal otomatis
  calibrateZeroPosture();
}

void loop() {
  mqtt.loop();

  if (!mqtt.connected()) {
    reconnectMQTT();
  }

  // Trigger kalibrasi via Push Button (GPIO 4)
  if (digitalRead(PIN_BTN_CAL) == LOW) {
    delay(200);
    calibrateZeroPosture();
  }

  // Trigger kalibrasi via Serial Monitor (ketik CAL lalu Enter)
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    if (cmd.equalsIgnoreCase("CAL")) {
      calibrateZeroPosture();
    }
  }

  // Akuisisi sensor 50 Hz (setiap 20 ms)
  if (millis() - lastSampleMs >= SAMPLE_RATE_MS) {
    lastSampleMs = millis();

    float ax, ay, az, gx, gy, gz;
    readRawMPU(ax, ay, az, gx, gy, gz);

    bufPitch[bufIdx]   = (atan2(ax, sqrt(ay * ay + az * az)) * 180.0 / PI) - pitchOffset;
    bufRoll[bufIdx]    = (atan2(ay, az) * 180.0 / PI) - rollOffset;
    bufAccMag[bufIdx]  = sqrt(ax * ax + ay * ay + az * az);
    bufGyroMag[bufIdx] = sqrt(gx * gx + gy * gy + gz * gz);

    bufIdx = (bufIdx + 1) % WIN_SIZE;
    if (bufIdx == 0) bufferFull = true;
    stepCounter++;

    // Prediksi, update OLED & publish MQTT setiap 50 sampel (1 detik)
    if (bufferFull && stepCounter >= STEP_SIZE) {
      stepCounter = 0;
      seqNum++;

      float sumP = 0, sumR = 0, sumA = 0, sumG = 0;
      for (int i = 0; i < WIN_SIZE; i++) {
        sumP += bufPitch[i];
        sumR += bufRoll[i];
        sumA += bufAccMag[i];
        sumG += bufGyroMag[i];
      }

      float meanP = sumP / WIN_SIZE;
      float meanR = sumR / WIN_SIZE;
      float meanA = sumA / WIN_SIZE;
      float meanG = sumG / WIN_SIZE;

      float varG = 0;
      for (int i = 0; i < WIN_SIZE; i++) {
        float diff = bufGyroMag[i] - meanG;
        varG += diff * diff;
      }
      varG /= WIN_SIZE;

      float cleanPitch  = round(meanP * 100.0) / 100.0;
      float cleanRoll   = round(meanR * 100.0) / 100.0;
      float cleanAccMag = round(meanA * 1000.0) / 1000.0;
      float cleanGVar   = round(varG * 10000.0) / 10000.0;

      // ---- INFERENSI ML ON-DEVICE ----
      float conf = 0;
      uint8_t posture = predictPosture(cleanPitch, cleanRoll, cleanAccMag, cleanGVar, &conf);
      uint8_t label   = updateSedentary(posture, cleanGVar, millis());
      applyActuators(label);

      // Update tampilan OLED
      updateOledTelemetry(label, conf, cleanPitch, cleanRoll, cleanGVar, mqtt.connected());

      StaticJsonDocument<384> doc;
      doc["team"]            = TEAM_NAME;
      doc["device_id"]       = DEVICE_ID;
      doc["seq"]             = seqNum;
      doc["pitch"]           = cleanPitch;
      doc["roll"]            = cleanRoll;
      doc["accel_mag"]       = cleanAccMag;
      doc["gyro_var"]        = cleanGVar;
      doc["edge_label"]      = LABEL_NAMES[label];
      doc["edge_confidence"] = round(conf * 10000.0) / 10000.0;
      doc["edge_still_s"]    = round(stillSeconds(millis()) * 10.0) / 10.0;

      char jsonOut[384];
      serializeJson(doc, jsonOut);

      Serial.printf("[ML] %s (conf %.0f%%) diam=%.0fs\n", LABEL_NAMES[label], conf * 100.0, stillSeconds(millis()));

      if (mqtt.connected()) {
        if (mqtt.publish(TOPIC_SENSOR, jsonOut, false, 0)) {
          Serial.print("[TX] ");
          Serial.println(jsonOut);
        } else {
          Serial.println("Gagal publish MQTT!");
        }
      }
    }
  }
}
