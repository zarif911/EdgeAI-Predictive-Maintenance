#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <driver/i2s.h>

// ==========================================
// --- HARDWARE PIN ALLOCATIONS ---
// ==========================================
// MPU6050 (I2C Bus)
#define I2C_SDA      8
#define I2C_SCL      9

// INMP441 (I2S Bus)
#define I2S_SCK      5  // Bit Clock (BCLK)
#define I2S_WS       6  // Word Select (LRCLK)
#define I2S_SD       7  // Serial Data (DOUT)
#define I2S_PORT     I2S_NUM_0

// --- SAMPLING CONFIGURATION ---
#define AUDIO_BUFFER_LEN 1024  // Audio buffer sample size
#define SERIAL_BAUD      115200

// ==========================================
// --- GLOBAL OBJECTS ---
// ==========================================
Adafruit_MPU6050 mpu;
int32_t audioBuffer[AUDIO_BUFFER_LEN];

// Initialize I2S for the INMP441 microphone
void initI2S() {
  i2s_config_t i2s_config = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = 16000,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT, // L/R grounded selects Left
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 4,
    .dma_buf_len = AUDIO_BUFFER_LEN,
    .use_apll = false
  };

  i2s_pin_config_t pin_config = {
    .bck_io_num = I2S_SCK,
    .ws_io_num = I2S_WS,
    .data_out_num = I2S_PIN_NO_CHANGE,
    .data_in_num = I2S_SD
  };

  i2s_driver_install(I2S_PORT, &i2s_config, 0, NULL);
  i2s_set_pin(I2S_PORT, &pin_config);
  i2s_start(I2S_PORT);
}

void setup() {
  Serial.begin(SERIAL_BAUD);
  while (!Serial && millis() < 3000); // Wait for Serial Monitor

  // 1. Initialize MPU6050
  Wire.begin(I2C_SDA, I2C_SCL, 400000); // 400 kHz fast I2C
  
  if (!mpu.begin(0x68, &Wire)) {
    Serial.println("[-] MPU6050 initialization failed! Check wiring.");
    while (1) delay(10);
  }

  mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
  mpu.setFilterBandwidth(MPU6050_BAND_94_HZ);

  // 2. Initialize INMP441 Microphone
  initI2S();

  delay(1000); // Allow hardware to stabilize
}

void loop() {
  // --- 1. Sample Motion (MPU6050) ---
  sensors_event_t a, g, temp;
  mpu.getEvent(&a, &g, &temp);

  // --- 2. Sample Audio RMS (INMP441) ---
  size_t bytes_read = 0;
  i2s_read(I2S_PORT, &audioBuffer, sizeof(audioBuffer), &bytes_read, portMAX_DELAY);
  
  int samples_count = bytes_read / sizeof(int32_t);
  double sum_squares = 0;

  for (int i = 0; i < samples_count; i++) {
    int32_t sample = audioBuffer[i] >> 14; // Shift 24-bit INMP441 frame
    sum_squares += (double)sample * sample;
  }
  
  float audio_rms = (samples_count > 0) ? sqrt(sum_squares / samples_count) : 0;

  // --- 3. Output CSV Line ---
  // Format: ax,ay,az,audio_rms
  Serial.print(a.acceleration.x, 3); Serial.print(",");
  Serial.print(a.acceleration.y, 3); Serial.print(",");
  Serial.print(a.acceleration.z, 3); Serial.print(",");
  Serial.println(audio_rms, 2);

  delay(20);
  } // ~50 Hz sampling rate