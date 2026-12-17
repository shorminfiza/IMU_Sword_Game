/*
 * ESP32-S3 + BNO080 IMU-only streamer for BioWave IMU.
 *
 * No analog inputs are configured or read. Transport, provisioning and
 * authentication are the same as the BioWave streamer this is derived from, so
 * the saved Wi-Fi credentials and secrets.h key carry over.
 *
 * BWIO v1, little endian. 28 byte header (magic "BWIO", version 1, frameCount,
 * frameSize 48, packetSequence, queueDrops, acqOverruns, sendFailures,
 * wifiReconnects, flags), then frameCount frames:
 *   uint32 sampleId, uint64 timestampUs,
 *   float roll, pitch, yaw      (degrees, rotation vector)
 *   float ax, ay, az            (m/s^2, gravity included)
 *   float gx, gy, gz            (deg/s)
 * USB (USBSTART): COBS(packet + CRC-16/CCITT-FALSE) + 0x00 at 921600 baud.
 */

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <SPI.h>
#include <Preferences.h>
#include <esp_system.h>
#include <esp_timer.h>
#include <mbedtls/md.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>
#include <freertos/semphr.h>
#include "SparkFun_BNO08x_Arduino_Library.h"

#if __has_include("secrets.h")
#include "secrets.h"
#else
#error "secrets.h is missing: copy secrets.example.h to secrets.h and set a long random DEVICE_ACCESS_KEY_VALUE."
#endif

// ---------- NETWORK / CONTROL ----------
static const uint16_t STREAM_PORT = 5000;
static const uint16_t CONTROL_PORT = 5001;
static const unsigned long WIFI_CONNECT_TIMEOUT_MS = 15000;
static const unsigned long WIFI_RETRY_INTERVAL_MS = 10000;
static const unsigned long STREAM_KEEPALIVE_TIMEOUT_MS = 15000;
static const unsigned long CHALLENGE_TTL_MS = 30000;
static const uint8_t CHALLENGE_SLOTS = 4;
// USB serial baud. Must match the GUI (DEFAULT_BAUD_RATE / USB_SERIAL_BAUD).
// 500 Hz x 11 channels of CSV text is ~30 KB/s, far beyond 115200 baud.
static const uint32_t USB_SERIAL_BAUD = 921600;
// A wired session ends if the GUI stops sending USBSTART/USBPING keepalives.
static const unsigned long USB_STREAM_TIMEOUT_MS = 5000;
static const uint8_t BWIO_VERSION = 1;
static const char *FW_VERSION = "imu-only-1.0.0";
static const uint32_t IMU_RATE_HZ = 100;

// The access key lives in the gitignored secrets.h (see secrets.example.h).
static const char *DEVICE_ACCESS_KEY = DEVICE_ACCESS_KEY_VALUE;


// ---------- PACKETS ----------
static const uint8_t FRAMES_PER_PACKET = 2;      // 20 ms of data per packet

// ---------- IMU ----------
static const uint16_t IMU_REPORT_INTERVAL_MS = 10; // 100 Hz for all three reports

// ---------- QUEUE / TASKING ----------
static const uint16_t FRAME_QUEUE_LENGTH = 64;
// On ESP32-S3/Arduino, Wi-Fi and system tasks live primarily on Core 0.
// Keep the time-critical acquisition loop on Core 1 so it is disturbed less.
static const BaseType_t NETWORK_CORE = 0;
static const BaseType_t IMU_CORE = 1;
static const UBaseType_t NETWORK_PRIORITY = 2;
static const UBaseType_t IMU_PRIORITY = 3;
static const uint8_t MAX_UDP_PACKETS_PER_PASS = 8;
static const char *CREDENTIAL_PREFIX = "enc1";

// ---------- IMU PINS ----------
#define BNO_RST  11
#define BNO_INT  12
#define BNO_CS   13
#define BNO_MOSI 14
#define BNO_MISO 15
#define BNO_SCK  16

// ---------- FORWARD DECLARATIONS ----------
void handleSerialCommands();
void monitorWiFiState();
void handleControlPacket();
void printDiagnosticsIfDue();
void flushFrameQueue();
String randomHex(uint32_t value);
String hmacSha256Hex(const String &message, const String &key);
String getToken(const String &message, int index);

WiFiUDP udp;
Preferences preferences;
BNO08x myIMU;
QueueHandle_t frameQueue = nullptr;
TaskHandle_t networkTaskHandle = nullptr;
TaskHandle_t imuTaskHandle = nullptr;

volatile bool targetLocked = false;
volatile bool usbStreaming = false;           // wired streaming over USB serial
volatile unsigned long lastUsbCommandMs = 0;
volatile unsigned long lastAuthorizedCommandMs = 0;
volatile unsigned long lastWiFiRetryMs = 0;
IPAddress streamTargetIP;
uint16_t streamTargetPort = STREAM_PORT;

String deviceId;
String deviceName;
// One outstanding challenge per remote (ip, port) so that a second client asking for a
// challenge cannot invalidate the first client's.
struct ChallengeSlot {
  bool used;
  uint32_t ip;
  uint16_t port;
  unsigned long issuedAt;
  char challenge[17];
};
ChallengeSlot challengeSlots[CHALLENGE_SLOTS] = {};
bool imuReady = false;

struct __attribute__((packed)) ImuFrame {
  uint32_t sampleId;
  uint64_t timestampUs;
  float roll, pitch, yaw;
  float ax, ay, az;
  float gx, gy, gz;
};

struct __attribute__((packed)) PacketHeader {
  char magic[4];
  uint8_t version;
  uint8_t frameCount;
  uint16_t frameSize;
  uint32_t packetSequence;
  uint32_t queueDrops;
  uint32_t acqOverruns;
  uint32_t sendFailures;
  uint16_t wifiReconnects;
  uint16_t headerFlags;
};

struct __attribute__((packed)) ImuPacket {
  PacketHeader header;
  ImuFrame frames[FRAMES_PER_PACKET];
};

// Compile-time key checks. They sit after the type definitions on purpose: the Arduino
// prototype generator inserts prototypes before the first function it sees.
constexpr bool sameText(const char *a, const char *b) {
  return (*a == *b) && (*a == '\0' || sameText(a + 1, b + 1));
}
constexpr size_t textLength(const char *a) {
  return *a == '\0' ? 0 : 1 + textLength(a + 1);
}
static_assert(!sameText(DEVICE_ACCESS_KEY_VALUE, "CHANGE_THIS_TO_A_LONG_RANDOM_KEY"),
              "DEVICE_ACCESS_KEY_VALUE in secrets.h is still the placeholder: set a long random key before flashing.");
static_assert(textLength(DEVICE_ACCESS_KEY_VALUE) >= 16,
              "DEVICE_ACCESS_KEY_VALUE must be at least 16 characters.");

uint32_t packetSequenceCounter = 0;

volatile uint32_t imuEventsThisWindow = 0;
volatile uint32_t udpPacketsSentThisWindow = 0;
volatile uint32_t queueDropsThisWindow = 0;
// Cumulative health counters, reported in every packet header.
volatile uint32_t queueDropsTotal = 0;
volatile uint32_t acquisitionOverrunsTotal = 0;
volatile uint32_t udpSendFailuresTotal = 0;
volatile uint16_t wifiReconnectsTotal = 0;
unsigned long diagnosticsWindowStartMs = 0;

uint8_t hexNibble(char c) {
  if (c >= '0' && c <= '9') {
    return static_cast<uint8_t>(c - '0');
  }
  if (c >= 'a' && c <= 'f') {
    return static_cast<uint8_t>(10 + (c - 'a'));
  }
  if (c >= 'A' && c <= 'F') {
    return static_cast<uint8_t>(10 + (c - 'A'));
  }
  return 0;
}

String protectStoredValue(const String &label, const String &plainText) {
  if (plainText.length() == 0) {
    return "";
  }

  String nonce = randomHex(esp_random()) + randomHex(esp_random());
  String cipherHex;
  cipherHex.reserve(plainText.length() * 2);

  for (size_t offset = 0; offset < plainText.length(); offset += 32) {
    String maskHex = hmacSha256Hex(label + "|" + deviceId + "|" + nonce + "|" + String(offset / 32), DEVICE_ACCESS_KEY);
    size_t blockLength = min(static_cast<size_t>(32), plainText.length() - offset);
    for (size_t i = 0; i < blockLength; ++i) {
      uint8_t maskByte = static_cast<uint8_t>((hexNibble(maskHex[i * 2]) << 4) | hexNibble(maskHex[i * 2 + 1]));
      uint8_t cipherByte = static_cast<uint8_t>(plainText[offset + i]) ^ maskByte;
      char pair[3];
      snprintf(pair, sizeof(pair), "%02x", cipherByte);
      cipherHex += pair;
    }
  }

  return String(CREDENTIAL_PREFIX) + "|" + nonce + "|" + cipherHex;
}

String unprotectStoredValue(const String &label, const String &storedValue) {
  if (!storedValue.startsWith(String(CREDENTIAL_PREFIX) + "|")) {
    return storedValue;
  }

  String nonce = getToken(storedValue, 1);
  String cipherHex = getToken(storedValue, 2);
  if (nonce.length() == 0 || cipherHex.length() == 0 || (cipherHex.length() % 2) != 0) {
    return "";
  }

  String plainText;
  plainText.reserve(cipherHex.length() / 2);
  size_t cipherBytes = cipherHex.length() / 2;

  for (size_t offset = 0; offset < cipherBytes; offset += 32) {
    String maskHex = hmacSha256Hex(label + "|" + deviceId + "|" + nonce + "|" + String(offset / 32), DEVICE_ACCESS_KEY);
    size_t blockLength = min(static_cast<size_t>(32), cipherBytes - offset);
    for (size_t i = 0; i < blockLength; ++i) {
      size_t hexIndex = (offset + i) * 2;
      uint8_t cipherByte = static_cast<uint8_t>((hexNibble(cipherHex[hexIndex]) << 4) | hexNibble(cipherHex[hexIndex + 1]));
      uint8_t maskByte = static_cast<uint8_t>((hexNibble(maskHex[i * 2]) << 4) | hexNibble(maskHex[i * 2 + 1]));
      plainText += static_cast<char>(cipherByte ^ maskByte);
    }
  }

  return plainText;
}

String buildDeviceId() {
  uint64_t chipId = ESP.getEfuseMac();
  char buffer[13];
  snprintf(buffer, sizeof(buffer), "%04X%08X", (uint16_t)(chipId >> 32), (uint32_t)chipId);
  return String(buffer);
}

void restartControlSocket() {
  udp.stop();
  udp.begin(CONTROL_PORT);
}

void clearStreamTarget() {
  targetLocked = false;
  streamTargetIP = IPAddress();
  streamTargetPort = STREAM_PORT;
  flushFrameQueue();
}

void saveWiFiCredentials(const String &ssid, const String &password) {
  preferences.begin("wifi", false);
  preferences.putString("ssid", protectStoredValue("ssid", ssid));
  preferences.putString("pass", protectStoredValue("pass", password));
  preferences.end();
}

void loadWiFiCredentials(String &ssid, String &password) {
  preferences.begin("wifi", true);
  ssid = unprotectStoredValue("ssid", preferences.getString("ssid", ""));
  password = unprotectStoredValue("pass", preferences.getString("pass", ""));
  preferences.end();
}

bool hasSavedWiFiCredentials() {
  String ssid;
  String password;
  loadWiFiCredentials(ssid, password);
  return ssid.length() > 0;
}

String currentWiFiModeString() {
  return "STA";
}

String currentReachableIpString() {
  return WiFi.status() == WL_CONNECTED ? WiFi.localIP().toString() : String("0.0.0.0");
}

void sendReply(const IPAddress &remoteIp, uint16_t remotePort, const String &message) {
  udp.beginPacket(remoteIp, remotePort);
  udp.print(message);
  udp.endPacket();
}

String randomHex(uint32_t value) {
  char buffer[9];
  snprintf(buffer, sizeof(buffer), "%08lx", static_cast<unsigned long>(value));
  return String(buffer);
}

String generateChallenge() {
  return randomHex(esp_random()) + randomHex(esp_random());
}

String hmacSha256Hex(const String &message, const String &key) {
  const mbedtls_md_info_t *mdInfo = mbedtls_md_info_from_type(MBEDTLS_MD_SHA256);
  unsigned char hmacOutput[32];
  char hexOutput[65];

  mbedtls_md_hmac(
    mdInfo,
    reinterpret_cast<const unsigned char *>(key.c_str()),
    key.length(),
    reinterpret_cast<const unsigned char *>(message.c_str()),
    message.length(),
    hmacOutput
  );

  for (int i = 0; i < 32; ++i) {
    snprintf(&hexOutput[i * 2], 3, "%02x", hmacOutput[i]);
  }
  hexOutput[64] = '\0';
  return String(hexOutput);
}

bool secureEquals(const String &a, const String &b) {
  if (a.length() != b.length()) {
    return false;
  }

  uint8_t diff = 0;
  for (size_t i = 0; i < a.length(); ++i) {
    diff |= static_cast<uint8_t>(a[i] ^ b[i]);
  }
  return diff == 0;
}

String urlDecode(const String &input) {
  String output;
  output.reserve(input.length());

  for (size_t i = 0; i < input.length(); ++i) {
    char c = input[i];
    if (c == '%' && (i + 2) < input.length()) {
      char hi = input[i + 1];
      char lo = input[i + 2];
      char hex[3] = {hi, lo, '\0'};
      output += static_cast<char>(strtol(hex, nullptr, 16));
      i += 2;
    } else if (c == '+') {
      output += ' ';
    } else {
      output += c;
    }
  }
  return output;
}

String getToken(const String &message, int index) {
  int start = 0;
  int current = 0;

  while (current < index) {
    start = message.indexOf('|', start);
    if (start == -1) {
      return "";
    }
    start += 1;
    current++;
  }

  int end = message.indexOf('|', start);
  if (end == -1) {
    end = message.length();
  }
  return message.substring(start, end);
}

int countTokens(const String &message) {
  if (message.length() == 0) {
    return 0;
  }

  int count = 1;
  for (size_t i = 0; i < message.length(); ++i) {
    if (message[i] == '|') {
      count++;
    }
  }
  return count;
}

String helloPacket() {
  return "HELLO|" + deviceId + "|" + deviceName + "|" + currentWiFiModeString() + "|" +
         currentReachableIpString() + "|" + String(imuReady ? 1 : 0) + "|" +
         String(targetLocked ? 1 : 0) + "|" + FW_VERSION + "|" + String(IMU_RATE_HZ);
}

bool enableImuReports() {
  return myIMU.enableRotationVector(IMU_REPORT_INTERVAL_MS) &&
         myIMU.enableAccelerometer(IMU_REPORT_INTERVAL_MS) &&
         myIMU.enableGyro(IMU_REPORT_INTERVAL_MS);
}

// Wi-Fi connection state machine. wifiTick() is called on every network-task pass and never
// blocks: it only starts an attempt, checks WiFi.status(), or waits out the retry interval.
enum WifiState : uint8_t { WIFI_STATE_IDLE, WIFI_STATE_CONNECTING, WIFI_STATE_BACKOFF };
static WifiState wifiState = WIFI_STATE_IDLE;
static unsigned long wifiAttemptStartedMs = 0;
static bool wifiEverConnected = false;
static bool savedCredentialsPresent = false;   // cached: reading Preferences + HMAC every pass is slow

void beginWiFiAttempt() {
  String savedSsid;
  String savedPass;
  loadWiFiCredentials(savedSsid, savedPass);
  savedCredentialsPresent = savedSsid.length() > 0;
  if (!savedCredentialsPresent) {
    wifiState = WIFI_STATE_BACKOFF;   // re-check storage every retry interval, not every pass
    lastWiFiRetryMs = millis();
    return;
  }

  Serial.print("Connecting to saved Wi-Fi: ");
  Serial.println(savedSsid);

  WiFi.disconnect(false, false);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(savedSsid.c_str(), savedPass.c_str());
  wifiAttemptStartedMs = millis();
  wifiState = WIFI_STATE_CONNECTING;
}

void initImu() {
  SPI.begin(BNO_SCK, BNO_MISO, BNO_MOSI, BNO_CS);

  Serial.println("Performing BNO08x hard reset...");
  pinMode(BNO_RST, OUTPUT);
  digitalWrite(BNO_RST, LOW);
  delay(10);
  digitalWrite(BNO_RST, HIGH);
  delay(100);

  Serial.println("Starting BNO08x over SPI...");
  if (!myIMU.beginSPI(BNO_CS, BNO_INT, BNO_RST, 1000000, SPI)) {
    Serial.println("ERROR: BNO08x not detected.");
    imuReady = false;
    return;
  }

  delay(500);

  for (int attempt = 0; attempt < 5; ++attempt) {
    if (enableImuReports()) {
      imuReady = true;
      diagnosticsWindowStartMs = millis();
      Serial.println("Rotation vector, accelerometer and gyroscope enabled at 100 Hz.");
      return;
    }
    Serial.println("Retrying report enable...");
    delay(300);
  }

  Serial.println("ERROR: Failed to enable IMU reports.");
  imuReady = false;
}

ChallengeSlot *findChallengeSlot(const IPAddress &remoteIp, uint16_t remotePort) {
  uint32_t ip = static_cast<uint32_t>(remoteIp);
  for (uint8_t i = 0; i < CHALLENGE_SLOTS; ++i) {
    if (challengeSlots[i].used && challengeSlots[i].ip == ip && challengeSlots[i].port == remotePort) {
      return &challengeSlots[i];
    }
  }
  return nullptr;
}

// Reuse the caller's slot, else a free/expired slot, else evict the oldest one.
String issueChallenge(const IPAddress &remoteIp, uint16_t remotePort) {
  ChallengeSlot *slot = findChallengeSlot(remoteIp, remotePort);
  unsigned long now = millis();
  if (slot == nullptr) {
    ChallengeSlot *oldest = &challengeSlots[0];
    for (uint8_t i = 0; i < CHALLENGE_SLOTS; ++i) {
      ChallengeSlot &candidate = challengeSlots[i];
      if (!candidate.used || (now - candidate.issuedAt) > CHALLENGE_TTL_MS) {
        slot = &candidate;
        break;
      }
      if ((now - candidate.issuedAt) > (now - oldest->issuedAt)) {
        oldest = &candidate;
      }
    }
    if (slot == nullptr) {
      slot = oldest;
    }
  }
  String challenge = generateChallenge();
  slot->used = true;
  slot->ip = static_cast<uint32_t>(remoteIp);
  slot->port = remotePort;
  slot->issuedAt = now;
  strncpy(slot->challenge, challenge.c_str(), sizeof(slot->challenge) - 1);
  slot->challenge[sizeof(slot->challenge) - 1] = '\0';
  return challenge;
}

bool verifyAuthorizedCommand(const String &command, const String &challenge, const String &payload,
                             const String &authHex, const IPAddress &remoteIp, uint16_t remotePort) {
  ChallengeSlot *slot = findChallengeSlot(remoteIp, remotePort);
  if (slot == nullptr) {
    return false;
  }
  if ((millis() - slot->issuedAt) > CHALLENGE_TTL_MS) {
    slot->used = false;
    return false;
  }
  if (!secureEquals(String(slot->challenge), challenge)) {
    return false;
  }

  String message = command + "|" + challenge;
  if (payload.length() > 0) {
    message += "|" + payload;
  }

  String expectedAuth = hmacSha256Hex(message, DEVICE_ACCESS_KEY);
  bool ok = secureEquals(expectedAuth, authHex);
  slot->used = false;   // each challenge is single use

  if (ok) {
    lastAuthorizedCommandMs = millis();
  }
  return ok;
}

void handleStart(const String &message, const IPAddress &remoteIp, uint16_t remotePort) {
  if (countTokens(message) != 5) {
    sendReply(remoteIp, remotePort, "ERR|BAD_FORMAT");
    return;
  }

  String challenge = getToken(message, 1);
  String clientIpText = getToken(message, 2);
  String clientPortText = getToken(message, 3);
  String authHex = getToken(message, 4);

  if (!verifyAuthorizedCommand("START", challenge, clientIpText + "|" + clientPortText, authHex, remoteIp, remotePort)) {
    sendReply(remoteIp, remotePort, "ERR|AUTH_FAILED");
    return;
  }

  IPAddress requestedTargetIp;
  if (!requestedTargetIp.fromString(clientIpText)) {
    sendReply(remoteIp, remotePort, "ERR|BAD_IP");
    return;
  }

  int requestedPort = clientPortText.toInt();
  if (requestedPort <= 0 || requestedPort > 65535) {
    sendReply(remoteIp, remotePort, "ERR|BAD_PORT");
    return;
  }

  streamTargetIP = requestedTargetIp;
  streamTargetPort = static_cast<uint16_t>(requestedPort);
  targetLocked = true;

  Serial.println("====================================");
  Serial.println("Streaming target locked");
  Serial.print("Client IP: ");
  Serial.println(streamTargetIP);
  Serial.print("Client Port: ");
  Serial.println(streamTargetPort);
  Serial.println("====================================");

  flushFrameQueue();
  sendReply(remoteIp, remotePort, "ACK|STARTED");
}

void handleStop(const String &message, const IPAddress &remoteIp, uint16_t remotePort) {
  if (countTokens(message) != 3) {
    sendReply(remoteIp, remotePort, "ERR|BAD_FORMAT");
    return;
  }

  String challenge = getToken(message, 1);
  String authHex = getToken(message, 2);

  if (!verifyAuthorizedCommand("STOP", challenge, "", authHex, remoteIp, remotePort)) {
    sendReply(remoteIp, remotePort, "ERR|AUTH_FAILED");
    return;
  }

  clearStreamTarget();
  sendReply(remoteIp, remotePort, "ACK|STOPPED");
}

void handlePing(const String &message, const IPAddress &remoteIp, uint16_t remotePort) {
  if (countTokens(message) != 3) {
    sendReply(remoteIp, remotePort, "ERR|BAD_FORMAT");
    return;
  }

  String challenge = getToken(message, 1);
  String authHex = getToken(message, 2);

  if (!verifyAuthorizedCommand("PING", challenge, "", authHex, remoteIp, remotePort)) {
    sendReply(remoteIp, remotePort, "ERR|AUTH_FAILED");
    return;
  }

  sendReply(remoteIp, remotePort, "ACK|PONG");
}

void handleControlPacket() {
  if (WiFi.status() != WL_CONNECTED) {
    return;
  }

  int packetSize = udp.parsePacket();
  if (!packetSize) {
    return;
  }

  char incomingBuffer[384];
  int len = udp.read(incomingBuffer, sizeof(incomingBuffer) - 1);
  if (len <= 0) {
    return;
  }
  incomingBuffer[len] = '\0';

  String message = String(incomingBuffer);
  IPAddress remoteIp = udp.remoteIP();
  uint16_t remotePort = udp.remotePort();

  if (message == "DISCOVER") {
    sendReply(remoteIp, remotePort, helloPacket());
    return;
  }

  if (message == "CHALLENGE") {
    sendReply(remoteIp, remotePort, "CHALLENGE|" + issueChallenge(remoteIp, remotePort));
    return;
  }

  String command = getToken(message, 0);
  if (command == "START") {
    handleStart(message, remoteIp, remotePort);
  } else if (command == "STOP") {
    handleStop(message, remoteIp, remotePort);
  } else if (command == "PING") {
    handlePing(message, remoteIp, remotePort);
  } else {
    sendReply(remoteIp, remotePort, "ERR|UNKNOWN_COMMAND");
  }
}

// While a binary USB stream is running, a text reply must not glue itself to the next frame:
// a 0x00 first terminates whatever frame was in flight, so the text parses as its own chunk.
void writeSerialFrameBreak() {
  if (usbStreaming) {
    Serial.write(static_cast<uint8_t>(0));
  }
}

void processSerialCommand(const String &line) {
  if (line.length() == 0) {
    return;
  }

  if (line == "INFO") {
    writeSerialFrameBreak();
    Serial.println(
      "INFO|" + deviceId + "|" + deviceName + "|" + String(imuReady ? 1 : 0) + "|" +
      String(hasSavedWiFiCredentials() ? 1 : 0) + "|" + FW_VERSION + "|" + String(IMU_RATE_HZ)
    );
    return;
  }

  if (line == "USBSTART" || line == "USBPING") {
    // Wired mode. USBSTART streams COBS+CRC16 framed binary BWIM v2 packets; USBSTARTCSV streams the
    // legacy CSV text. Either is repeated by the GUI as a keepalive (USBPING refreshes only), so the
    // mode and queue are only reset when a new session starts.
    if (!usbStreaming && line != "USBPING") {
      flushFrameQueue();
      usbStreaming = true;
    }
    lastUsbCommandMs = millis();
    return;
  }

  if (line == "USBSTOP") {
    usbStreaming = false;
    flushFrameQueue();
    return;
  }

  if (line.startsWith("PROVISION|")) {
    if (countTokens(line) != 3) {
      Serial.println("ERR|BAD_FORMAT");
      return;
    }

    String encodedSsid = getToken(line, 1);
    String encodedPassword = getToken(line, 2);
    String ssid = urlDecode(encodedSsid);
    String password = urlDecode(encodedPassword);

    if (ssid.length() == 0) {
      Serial.println("ERR|MISSING_SSID");
      return;
    }

    saveWiFiCredentials(ssid, password);
    Serial.println("ACK|PROVISIONED");
    delay(1500);
    ESP.restart();
    return;
  }

  writeSerialFrameBreak();
  Serial.println("ERR|UNKNOWN_COMMAND");
}

void handleSerialCommands() {
  static String inputBuffer;

  while (Serial.available() > 0) {
    char incoming = static_cast<char>(Serial.read());
    if (incoming == '\n' || incoming == '\r') {
      if (inputBuffer.length() > 0) {
        processSerialCommand(inputBuffer);
        inputBuffer = "";
      }
    } else {
      inputBuffer += incoming;
      if (inputBuffer.length() > 255) {
        inputBuffer = "";
      }
    }
  }
}

void flushFrameQueue() {
  if (frameQueue == nullptr) {
    return;
  }

  ImuPacket throwaway;
  while (xQueueReceive(frameQueue, &throwaway, 0) == pdTRUE) {
    // Drain stale frames.
  }
}

void queueFrame(const ImuPacket &packet) {
  if (frameQueue == nullptr) {
    return;
  }

  if (xQueueSendToBack(frameQueue, &packet, 0) == pdTRUE) {
    return;
  }

  ImuPacket throwaway;
  (void)xQueueReceive(frameQueue, &throwaway, 0);
  if (xQueueSendToBack(frameQueue, &packet, 0) != pdTRUE) {
    // If this still fails, the consumer is badly stalled; keep going.
  }
  queueDropsThisWindow++;
  queueDropsTotal++;
}

uint16_t crc16Ccitt(const uint8_t *data, size_t length) {
  uint16_t crc = 0xFFFF;
  for (size_t i = 0; i < length; ++i) {
    crc ^= static_cast<uint16_t>(data[i]) << 8;
    for (uint8_t bit = 0; bit < 8; ++bit) {
      crc = (crc & 0x8000) ? static_cast<uint16_t>((crc << 1) ^ 0x1021) : static_cast<uint16_t>(crc << 1);
    }
  }
  return crc;
}

// Consistent Overhead Byte Stuffing: the output contains no 0x00, so 0x00 can delimit frames.
size_t cobsEncode(const uint8_t *input, size_t length, uint8_t *output) {
  size_t readIndex = 0;
  size_t writeIndex = 1;
  size_t codeIndex = 0;
  uint8_t code = 1;
  while (readIndex < length) {
    if (input[readIndex] == 0) {
      output[codeIndex] = code;
      code = 1;
      codeIndex = writeIndex++;
      readIndex++;
    } else {
      output[writeIndex++] = input[readIndex++];
      code++;
      if (code == 0xFF) {
        output[codeIndex] = code;
        code = 1;
        codeIndex = writeIndex++;
      }
    }
  }
  output[codeIndex] = code;
  return writeIndex;
}

void sendPacketUsbBinary(ImuPacket &packet) {
  stampHeaderCounters(packet);
  uint8_t raw[sizeof(ImuPacket) + 2];
  memcpy(raw, &packet, sizeof(packet));
  const uint16_t crc = crc16Ccitt(raw, sizeof(packet));
  raw[sizeof(packet)] = static_cast<uint8_t>(crc & 0xFF);
  raw[sizeof(packet) + 1] = static_cast<uint8_t>(crc >> 8);
  uint8_t encoded[sizeof(raw) + (sizeof(raw) / 254) + 3];
  size_t n = cobsEncode(raw, sizeof(raw), encoded);
  encoded[n++] = 0;
  if (Serial.write(encoded, n) != n) {
    udpSendFailuresTotal++;   // short write: the transport could not take the whole frame
    return;
  }
  udpPacketsSentThisWindow++;
}

void stampHeaderCounters(ImuPacket &packet) {
  packet.header.queueDrops = queueDropsTotal;
  packet.header.acqOverruns = acquisitionOverrunsTotal;
  packet.header.sendFailures = udpSendFailuresTotal;
  packet.header.wifiReconnects = wifiReconnectsTotal;
  packet.header.headerFlags = 0;
}

void sendFrameUdp(ImuPacket &packet) {
  stampHeaderCounters(packet);
  bool ok = udp.beginPacket(streamTargetIP, streamTargetPort) != 0;
  if (ok) {
    udp.write(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet));
    ok = udp.endPacket() != 0;
  }
  if (!ok) {
    udpSendFailuresTotal++;
    return;
  }
  udpPacketsSentThisWindow++;
}

void printDiagnosticsIfDue() {
  if (usbStreaming) {
    return;   // keep the serial stream pure CSV
  }
  unsigned long nowMs = millis();
  if (diagnosticsWindowStartMs == 0) {
    diagnosticsWindowStartMs = nowMs;
    return;
  }

  if ((nowMs - diagnosticsWindowStartMs) < 1000) {
    return;
  }

  float seconds = (nowMs - diagnosticsWindowStartMs) / 1000.0f;
  Serial.print("IMU Rate: ");
  Serial.print(imuEventsThisWindow / seconds, 1);
  Serial.print(" Hz | Packet Rate: ");
  Serial.print(udpPacketsSentThisWindow / seconds, 1);
  Serial.print(" Hz | Queue Drops: ");
  Serial.println(queueDropsThisWindow);

  imuEventsThisWindow = 0;
  udpPacketsSentThisWindow = 0;
  queueDropsThisWindow = 0;
  diagnosticsWindowStartMs = nowMs;
}

void monitorWiFiState() {
  const bool connected = WiFi.status() == WL_CONNECTED;

  if (connected) {
    if (wifiState == WIFI_STATE_CONNECTING) {
      restartControlSocket();
      if (wifiEverConnected) {
        wifiReconnectsTotal++;
      }
      wifiEverConnected = true;
      Serial.print("Connected. IP address: ");
      Serial.println(WiFi.localIP());
    }
    wifiState = WIFI_STATE_IDLE;
    return;
  }

  const unsigned long now = millis();
  switch (wifiState) {
    case WIFI_STATE_CONNECTING:
      if ((now - wifiAttemptStartedMs) > WIFI_CONNECT_TIMEOUT_MS) {
        Serial.println("Wi-Fi connection attempt timed out.");
        wifiState = WIFI_STATE_BACKOFF;
        lastWiFiRetryMs = now;
      }
      break;
    case WIFI_STATE_BACKOFF:
      if ((now - lastWiFiRetryMs) >= WIFI_RETRY_INTERVAL_MS) {
        beginWiFiAttempt();
      }
      break;
    case WIFI_STATE_IDLE:
    default:
      // First attempt after boot, or the link dropped while connected.
      if (savedCredentialsPresent || !wifiEverConnected) {
        beginWiFiAttempt();
      }
      break;
  }
}

void imuTask(void *parameter) {
  ImuPacket packet;
  memset(&packet, 0, sizeof(packet));
  memcpy(packet.header.magic, "BWIO", 4);
  packet.header.version = BWIO_VERSION;
  packet.header.frameCount = FRAMES_PER_PACKET;
  packet.header.frameSize = sizeof(ImuFrame);

  ImuFrame frame = {};
  bool haveAccel = false, haveGyro = false;
  uint8_t index = 0;
  uint32_t sampleId = 0;

  for (;;) {
    if (!imuReady || !myIMU.getSensorEvent()) {
      vTaskDelay(1);
      continue;
    }
    const uint8_t id = myIMU.getSensorEventID();
    if (id == SENSOR_REPORTID_ACCELEROMETER) {
      frame.ax = myIMU.getAccelX();
      frame.ay = myIMU.getAccelY();
      frame.az = myIMU.getAccelZ();
      haveAccel = true;
    } else if (id == SENSOR_REPORTID_GYROSCOPE_CALIBRATED) {
      frame.gx = myIMU.getGyroX() * (180.0f / PI);
      frame.gy = myIMU.getGyroY() * (180.0f / PI);
      frame.gz = myIMU.getGyroZ() * (180.0f / PI);
      haveGyro = true;
    } else if (id == SENSOR_REPORTID_ROTATION_VECTOR && haveAccel && haveGyro) {
      frame.roll = myIMU.getRoll() * (180.0f / PI);
      frame.pitch = myIMU.getPitch() * (180.0f / PI);
      frame.yaw = myIMU.getYaw() * (180.0f / PI);
      frame.timestampUs = static_cast<uint64_t>(esp_timer_get_time());
      frame.sampleId = ++sampleId;
      imuEventsThisWindow++;

      if (usbStreaming || (targetLocked && WiFi.status() == WL_CONNECTED)) {
        packet.frames[index++] = frame;
        if (index >= FRAMES_PER_PACKET) {
          packet.header.packetSequence = packetSequenceCounter++;
          queueFrame(packet);
          index = 0;
        }
      } else {
        index = 0;
      }
    }
  }
}

void networkTask(void *parameter) {
  ImuPacket packet;

  for (;;) {
    handleSerialCommands();
    handleControlPacket();
    monitorWiFiState();
    bool wifiStreamActive = targetLocked && WiFi.status() == WL_CONNECTED;
    bool streamActive = wifiStreamActive;

    if (usbStreaming) {
      if ((millis() - lastUsbCommandMs) > USB_STREAM_TIMEOUT_MS) {
        usbStreaming = false;   // GUI went away; fall back to normal logging
      } else {
        // Drain everything queued so USB output never lags behind acquisition.
        while (xQueueReceive(frameQueue, &packet, 0) == pdTRUE) {
          sendPacketUsbBinary(packet);
        }
      }
    } else if (streamActive) {
      uint8_t packetsSentThisPass = 0;
      while (packetsSentThisPass < MAX_UDP_PACKETS_PER_PASS && xQueueReceive(frameQueue, &packet, 0) == pdTRUE) {
        sendFrameUdp(packet);
        packetsSentThisPass++;
      }
    } else {
      flushFrameQueue();
    }

    if (wifiStreamActive && (millis() - lastAuthorizedCommandMs) > STREAM_KEEPALIVE_TIMEOUT_MS) {
      Serial.println("Keepalive timed out. Stopping stream.");
      clearStreamTarget();
    }

    printDiagnosticsIfDue();
    vTaskDelay(1);
  }
}

void setup() {
  Serial.begin(USB_SERIAL_BAUD);
  delay(1500);

  deviceId = buildDeviceId();
  deviceName = "BioWave-IMU-2026";

  Serial.println();
  Serial.println("====================================");
  Serial.println("BioWave IMU-only BNO080 Streamer");
  Serial.print("Device ID: ");
  Serial.println(deviceId);
  Serial.print("Device Name: ");
  Serial.println(deviceName);
  Serial.println("====================================");

  initImu();

  savedCredentialsPresent = hasSavedWiFiCredentials();   // the network task starts the connection
  if (!savedCredentialsPresent) {
    Serial.println("No saved Wi-Fi credentials. Waiting for USB provisioning command.");
  }

  if (!imuReady) {
    Serial.println("IMU failed to start. Nothing will be streamed.");
  }

  frameQueue = xQueueCreate(FRAME_QUEUE_LENGTH, sizeof(ImuPacket));
  if (frameQueue == nullptr) {
    Serial.println("FATAL: Failed to create frame queue.");
    while (true) {
      delay(1000);
    }
  }

  diagnosticsWindowStartMs = millis();

  xTaskCreatePinnedToCore(networkTask, "NetworkTask", 12288, nullptr, NETWORK_PRIORITY,
                          &networkTaskHandle, NETWORK_CORE);
  xTaskCreatePinnedToCore(imuTask, "ImuTask", 8192, nullptr, IMU_PRIORITY, &imuTaskHandle, IMU_CORE);
}

void loop() {
  // All work runs in the FreeRTOS tasks.
  vTaskDelay(portMAX_DELAY);
}
