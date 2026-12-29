/*
  ESP32-S3 + OV2640 camera & LED flash node (no SD card, no local recording).
  - Joins PI0-AP (static IP 192.168.2.5, Pi Zero AP at 192.168.2.20)
  - GET /        live camera page
  - GET /jpg     JPEG snapshot for Raspberry Pi Zero
  - GET /stream  MJPEG stream
  - GET /flash   trigger non-blocking LED flash sequence from Pi Zero
                 query params: ?times=3&every=1.0&on=120 (also accepts ?count= / ?interval=)
*/

#include <WiFi.h>
#include <WebServer.h>
#include "esp_camera.h"
/*
static const char* WIFI_SSID = "hotspot";
static const char* WIFI_PASS = "";  // match PI0-AP psk

static const IPAddress LOCAL_IP(172, 20, 10, 5);
static const IPAddress GATEWAY_IP(172, 20, 10, 1);
static const IPAddress SUBNET_MASK(255, 255, 255, 0);
static const IPAddress DNS_IP(172, 20, 10, 1);
*/

static const char* WIFI_SSID = "homewifi";
static const char* WIFI_PASS = "";  // match PI0-AP psk

static const IPAddress LOCAL_IP(192, 168, 0, 205);
static const IPAddress GATEWAY_IP(192, 168, 0, 1);
static const IPAddress SUBNET_MASK(255, 255, 255, 0);
static const IPAddress DNS_IP(192, 168, 0, 1);


#define USE_SVGA 1
#if USE_SVGA
  #define CAM_FRAMESIZE FRAMESIZE_SVGA
#else
  #define CAM_FRAMESIZE FRAMESIZE_VGA
#endif

#define JPEG_QUALITY 10
#define XCLK_HZ      20000000

#define FLASH_LED_PIN 48
#define LED_IS_RGB    1        // 1 = WS2812/RGB LED, 0 = plain GPIO LED

// Freenove ESP32-S3-WROOM CAM pins (adjust if your board differs)
#define PWDN_GPIO_NUM  -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM  15
#define SIOD_GPIO_NUM   4
#define SIOC_GPIO_NUM   5
#define Y9_GPIO_NUM    16
#define Y8_GPIO_NUM    17
#define Y7_GPIO_NUM    18
#define Y6_GPIO_NUM    12
#define Y5_GPIO_NUM    10
#define Y4_GPIO_NUM     8
#define Y3_GPIO_NUM     9
#define Y2_GPIO_NUM    11
#define VSYNC_GPIO_NUM  6
#define HREF_GPIO_NUM   7
#define PCLK_GPIO_NUM  13

WebServer server(80);
bool camOk = false;

// Non-blocking LED flash state
int flashRemaining = 0;
bool flashIsOn = false;
unsigned long flashPeriodMs = 1000UL;
unsigned long flashPulseMs = 120UL;
unsigned long lastTickMs = 0UL;

void ledWrite(bool on) {
#if LED_IS_RGB
  if (on) neopixelWrite(FLASH_LED_PIN, 255, 255, 255);
  else    neopixelWrite(FLASH_LED_PIN, 0, 0, 0);
#else
  digitalWrite(FLASH_LED_PIN, on ? HIGH : LOW);
#endif
}

void scheduleFlash(int times, float everySec, int pulseMs) {
  if (times <= 0) {
    flashRemaining = 0;
    flashIsOn = false;
    ledWrite(false);
    return;
  }
  if (everySec < 0.05f) everySec = 0.05f;
  flashPeriodMs = (unsigned long)(everySec * 1000.0f);
  flashPulseMs = (pulseMs < 20) ? 20UL : (unsigned long)pulseMs;
  if (flashPulseMs >= flashPeriodMs) {
    flashPulseMs = (flashPeriodMs / 2UL >= 15UL) ? (flashPeriodMs / 2UL) : 15UL;
  }
  flashRemaining = times;
  flashIsOn = false;
  lastTickMs = millis() - flashPeriodMs; // trigger first flash on next tick
}

void flashTick() {
  unsigned long now = millis();
  if (flashRemaining > 0 && (now - lastTickMs) >= flashPeriodMs) {
    lastTickMs = now;
    flashRemaining--;
    flashIsOn = true;
    ledWrite(true);
  }
  if (flashIsOn && (now - lastTickMs) >= flashPulseMs) {
    flashIsOn = false;
    ledWrite(false);
  }
}

bool initCamera() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer   = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM; c.pin_d1 = Y3_GPIO_NUM; c.pin_d2 = Y4_GPIO_NUM;
  c.pin_d3 = Y5_GPIO_NUM; c.pin_d4 = Y6_GPIO_NUM; c.pin_d5 = Y7_GPIO_NUM;
  c.pin_d6 = Y8_GPIO_NUM; c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk = XCLK_GPIO_NUM; c.pin_pclk = PCLK_GPIO_NUM;
  c.pin_vsync = VSYNC_GPIO_NUM; c.pin_href = HREF_GPIO_NUM;
  c.pin_sccb_sda = SIOD_GPIO_NUM; c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_pwdn = PWDN_GPIO_NUM; c.pin_reset = RESET_GPIO_NUM;
  c.xclk_freq_hz = XCLK_HZ;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size   = CAM_FRAMESIZE;
  c.jpeg_quality = JPEG_QUALITY;
  c.fb_count     = 2;
  c.fb_location  = CAMERA_FB_IN_PSRAM;
  c.grab_mode    = CAMERA_GRAB_LATEST;

  esp_err_t err = esp_camera_init(&c);
  if (err != ESP_OK) {
    Serial.printf("Camera init failed 0x%x\n", err);
    return false;
  }
  sensor_t *s = esp_camera_sensor_get();
  if (s) s->set_framesize(s, CAM_FRAMESIZE);
  return true;
}

const char INDEX_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ESP32-S3 Cam</title>
<style>
body{margin:0;padding:12px;background:#111;color:#eee;font-family:sans-serif}
img{max-width:100%;height:auto;border-radius:6px;display:block}
</style></head><body>
<h3>ESP32-S3 Camera</h3>
<img id="view" src="/stream" alt="ESP32-S3 live video">
</body></html>
)rawliteral";

void handleRoot() {
  server.send_P(200, "text/html", INDEX_HTML);
}

void handleJpg() {
  if (!camOk) { server.send(503, "text/plain", "camera not ready"); return; }
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) { server.send(500, "text/plain", "capture failed"); return; }
  server.sendHeader("Cache-Control", "no-store, no-cache, must-revalidate");
  server.send_P(200, "image/jpeg", (const char*)fb->buf, fb->len);
  esp_camera_fb_return(fb);
}

void handleStream() {
  if (!camOk) { server.send(503, "text/plain", "camera not ready"); return; }
  WiFiClient client = server.client();
  static const char* BOUNDARY = "frameboundary";
  client.print(
    "HTTP/1.1 200 OK\r\n"
    "Content-Type: multipart/x-mixed-replace; boundary=" + String(BOUNDARY) + "\r\n"
    "Cache-Control: no-store\r\n\r\n"
  );
  while (client.connected()) {
    flashTick();
    server.handleClient();
    camera_fb_t *fb = esp_camera_fb_get();
    if (fb) {
      client.print(
        "--" + String(BOUNDARY) + "\r\n"
        "Content-Type: image/jpeg\r\n"
        "Content-Length: " + String(fb->len) + "\r\n\r\n"
      );
      client.write(fb->buf, fb->len);
      client.print("\r\n");
      esp_camera_fb_return(fb);
    }
    delay(20);
  }
}

void handleFlash() {
  int times = 3;
  float everySec = 1.0f;
  int pulseMs = 120;

  if (server.hasArg("times")) times = server.arg("times").toInt();
  else if (server.hasArg("count")) times = server.arg("count").toInt();

  if (server.hasArg("every")) everySec = server.arg("every").toFloat();
  else if (server.hasArg("interval")) everySec = server.arg("interval").toFloat();

  if (server.hasArg("on")) pulseMs = server.arg("on").toInt();

  scheduleFlash(times, everySec, pulseMs);
  server.send(200, "application/json",
              "{\"ok\":true,\"times\":" + String(times) +
              ",\"every\":" + String(everySec, 2) +
              ",\"on_ms\":" + String(pulseMs) + "}");
}

void connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.disconnect(true);
  delay(100);
  WiFi.config(LOCAL_IP, GATEWAY_IP, SUBNET_MASK, DNS_IP);
  WiFi.begin(WIFI_SSID, WIFI_PASS);

  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - start) < 10000UL) {
    delay(200);
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("Connected to %s (%s)\n", WIFI_SSID, WiFi.localIP().toString().c_str());
  } else {
    Serial.printf("Failed to connect to %s (status=%d)\n", WIFI_SSID, WiFi.status());
  }
}

void setup() {
  Serial.begin(115200);
#if !LED_IS_RGB
  pinMode(FLASH_LED_PIN, OUTPUT);
#endif
  ledWrite(false);
  camOk = initCamera();
  connectWifi();

  server.on("/", handleRoot);
  server.on("/jpg", handleJpg);
  server.on("/stream", handleStream);
  server.on("/flash", handleFlash);
  server.begin();
}

void loop() {
  server.handleClient();
  flashTick();

  if (WiFi.status() != WL_CONNECTED) {
    static unsigned long lastRetry = 0UL;
    unsigned long now = millis();
    if ((now - lastRetry) >= 10000UL) {
      lastRetry = now;
      connectWifi();
    }
  }
  delay(2);
}
