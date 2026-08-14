#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <driver/i2s.h>
#include <math.h>

#include "model.h"
#include "scaler_config.h"


// ============================================================
// HARDWARE CONFIGURATION
// ============================================================

#define I2C_SDA 8
#define I2C_SCL 9

#define I2S_SCK 5
#define I2S_WS  6
#define I2S_SD  7

#define I2S_PORT I2S_NUM_0


// ============================================================
// MODEL CONFIGURATION
// ============================================================

#define WINDOW_SIZE 50
#define NUM_FEATURES 7

// Python trainer uses 50% overlap.
// 50 samples -> infer every 25 new samples.
#define INFERENCE_STEP 25


// ============================================================
// AUDIO CONFIGURATION
// ============================================================

#define AUDIO_BUFFER_LEN 512

int32_t audioBuffer[AUDIO_BUFFER_LEN];


// ============================================================
// MPU6050
// ============================================================

Adafruit_MPU6050 mpu;


// ============================================================
// RAW DATA BUFFERS
// ============================================================

float ax_buf[WINDOW_SIZE];
float ay_buf[WINDOW_SIZE];
float az_buf[WINDOW_SIZE];
float aud_buf[WINDOW_SIZE];

uint16_t buf_ptr = 0;

bool buffer_full = false;

uint16_t samples_since_inference = 0;


// ============================================================
// SVM CLASSIFIER
// ============================================================

Eloquent::ML::Port::SVM classifier;


// ============================================================
// I2S INITIALIZATION
// ============================================================

void initI2S()
{
    i2s_config_t i2s_config = {

        .mode =
            (i2s_mode_t)(
                I2S_MODE_MASTER |
                I2S_MODE_RX
            ),

        .sample_rate = 16000,

        .bits_per_sample =
            I2S_BITS_PER_SAMPLE_32BIT,

        .channel_format =
            I2S_CHANNEL_FMT_ONLY_LEFT,

        .communication_format =
            I2S_COMM_FORMAT_STAND_I2S,

        .intr_alloc_flags =
            ESP_INTR_FLAG_LEVEL1,

        .dma_buf_count = 4,

        .dma_buf_len =
            AUDIO_BUFFER_LEN,

        .use_apll = false

    };


    i2s_pin_config_t pin_config = {

        .bck_io_num = I2S_SCK,

        .ws_io_num = I2S_WS,

        .data_out_num =
            I2S_PIN_NO_CHANGE,

        .data_in_num = I2S_SD

    };


    esp_err_t result;


    result = i2s_driver_install(
        I2S_PORT,
        &i2s_config,
        0,
        NULL
    );


    if (result != ESP_OK)
    {
        Serial.println(
            "[-] I2S driver installation failed!"
        );

        while (1);
    }


    result = i2s_set_pin(
        I2S_PORT,
        &pin_config
    );


    if (result != ESP_OK)
    {
        Serial.println(
            "[-] I2S pin configuration failed!"
        );

        while (1);
    }


    i2s_zero_dma_buffer(
        I2S_PORT
    );


    i2s_start(
        I2S_PORT
    );


    Serial.println(
        "[+] INMP441 I2S initialized"
    );
}


// ============================================================
// READ AUDIO RMS
// ============================================================

float readAudioRMS()
{
    size_t bytes_read = 0;


    esp_err_t result = i2s_read(
        I2S_PORT,
        (void *)audioBuffer,
        sizeof(audioBuffer),
        &bytes_read,
        portMAX_DELAY
    );


    if (result != ESP_OK)
    {
        return 0.0f;
    }


    int samples_count =
        bytes_read / sizeof(int32_t);


    if (samples_count <= 0)
    {
        return 0.0f;
    }


    double sum_squares = 0.0;


    for (int i = 0;
         i < samples_count;
         i++)
    {

        // INMP441 provides 24-bit audio
        // inside a 32-bit I2S frame.

        int32_t sample =
            audioBuffer[i] >> 14;


        sum_squares +=
            (double)sample *
            (double)sample;
    }


    double rms =
        sqrt(
            sum_squares /
            (double)samples_count
        );


    return (float)rms;
}


// ============================================================
// FEATURE EXTRACTION
// ============================================================

void calculateFeatures(
    float *features
)
{

    // --------------------------------------------------------
    // Feature accumulators
    // --------------------------------------------------------

    float magnitude_sum = 0.0f;

    float magnitude_max = 0.0f;

    float audio_sum = 0.0f;


    // --------------------------------------------------------
    // Calculate acceleration magnitude
    // and audio mean
    // --------------------------------------------------------

    for (int i = 0;
         i < WINDOW_SIZE;
         i++)
    {

        float ax =
            ax_buf[i];

        float ay =
            ay_buf[i];

        float az =
            az_buf[i];


        float magnitude =
            sqrt(
                ax * ax +
                ay * ay +
                az * az
            );


        magnitude_sum +=
            magnitude;


        if (magnitude >
            magnitude_max)
        {
            magnitude_max =
                magnitude;
        }


        audio_sum +=
            aud_buf[i];
    }


    // --------------------------------------------------------
    // Means
    // --------------------------------------------------------

    float mean_mag =
        magnitude_sum /
        WINDOW_SIZE;


    float mean_audio =
        audio_sum /
        WINDOW_SIZE;


    // --------------------------------------------------------
    // Calculate acceleration means
    // --------------------------------------------------------

    float ax_sum = 0.0f;
    float ay_sum = 0.0f;
    float az_sum = 0.0f;


    for (int i = 0;
         i < WINDOW_SIZE;
         i++)
    {

        ax_sum +=
            ax_buf[i];

        ay_sum +=
            ay_buf[i];

        az_sum +=
            az_buf[i];
    }


    float mean_ax =
        ax_sum /
        WINDOW_SIZE;


    float mean_ay =
        ay_sum /
        WINDOW_SIZE;


    float mean_az =
        az_sum /
        WINDOW_SIZE;


    // --------------------------------------------------------
    // Calculate variances
    // --------------------------------------------------------

    float variance_ax = 0.0f;
    float variance_ay = 0.0f;
    float variance_az = 0.0f;
    float variance_audio = 0.0f;


    for (int i = 0;
         i < WINDOW_SIZE;
         i++)
    {

        float dx =
            ax_buf[i] -
            mean_ax;

        float dy =
            ay_buf[i] -
            mean_ay;

        float dz =
            az_buf[i] -
            mean_az;

        float da =
            aud_buf[i] -
            mean_audio;


        variance_ax +=
            dx * dx;

        variance_ay +=
            dy * dy;

        variance_az +=
            dz * dz;

        variance_audio +=
            da * da;
    }


    // --------------------------------------------------------
    // Standard deviations
    // --------------------------------------------------------

    float std_x =
        sqrt(
            variance_ax /
            WINDOW_SIZE
        );


    float std_y =
        sqrt(
            variance_ay /
            WINDOW_SIZE
        );


    float std_z =
        sqrt(
            variance_az /
            WINDOW_SIZE
        );


    float std_audio =
        sqrt(
            variance_audio /
            WINDOW_SIZE
        );


    // --------------------------------------------------------
    // IMPORTANT:
    //
    // MUST MATCH PYTHON EXACTLY
    //
    // 0 = acc_mag
    // 1 = acc_peak
    // 2 = std_x
    // 3 = std_y
    // 4 = std_z
    // 5 = aud_mean
    // 6 = aud_std
    // --------------------------------------------------------

    features[0] =
        mean_mag;

    features[1] =
        magnitude_max;

    features[2] =
        std_x;

    features[3] =
        std_y;

    features[4] =
        std_z;

    features[5] =
        mean_audio;

    features[6] =
        std_audio;
}


// ============================================================
// SCALE FEATURES
// ============================================================

void scaleFeatures(
    float *features
)
{

    for (int i = 0;
         i < NUM_FEATURES;
         i++)
    {

        features[i] =
            (
                features[i] -
                SCALER_MEAN[i]
            )
            /
            SCALER_SCALE[i];
    }
}


// ============================================================
// PRINT FEATURES
// ============================================================

void printFeatures(
    float *features
)
{

    Serial.println(
        "----------------------------"
    );

    Serial.print(
        "acc_mag   : "
    );

    Serial.println(
        features[0]
    );


    Serial.print(
        "acc_peak  : "
    );

    Serial.println(
        features[1]
    );


    Serial.print(
        "std_x     : "
    );

    Serial.println(
        features[2]
    );


    Serial.print(
        "std_y     : "
    );

    Serial.println(
        features[3]
    );


    Serial.print(
        "std_z     : "
    );

    Serial.println(
        features[4]
    );


    Serial.print(
        "aud_mean  : "
    );

    Serial.println(
        features[5]
    );


    Serial.print(
        "aud_std   : "
    );

    Serial.println(
        features[6]
    );


    Serial.println(
        "----------------------------"
    );
}


// ============================================================
// SETUP
// ============================================================

void setup()
{

    Serial.begin(
        115200
    );


    delay(1500);


    Serial.println();
    Serial.println(
        "======================================"
    );

    Serial.println(
        " MULTIMODAL MOTOR HEALTH MONITOR"
    );

    Serial.println(
        " ESP32-S3 + MPU6050 + INMP441 + SVM"
    );

    Serial.println(
        "======================================"
    );


    // --------------------------------------------------------
    // I2C
    // --------------------------------------------------------

    Wire.begin(
        I2C_SDA,
        I2C_SCL,
        400000
    );


    // --------------------------------------------------------
    // MPU6050
    // --------------------------------------------------------

    if (!mpu.begin(
            0x68,
            &Wire
        ))
    {

        Serial.println(
            "[-] MPU6050 NOT FOUND!"
        );

        while (1)
        {
            delay(1000);
        }
    }


    Serial.println(
        "[+] MPU6050 detected"
    );


    mpu.setAccelerometerRange(
        MPU6050_RANGE_8_G
    );


    mpu.setFilterBandwidth(
        MPU6050_BAND_94_HZ
    );


    // --------------------------------------------------------
    // I2S
    // --------------------------------------------------------

    initI2S();


    // --------------------------------------------------------
    // Initialize buffers
    // --------------------------------------------------------

    for (int i = 0;
         i < WINDOW_SIZE;
         i++)
    {

        ax_buf[i] = 0.0f;

        ay_buf[i] = 0.0f;

        az_buf[i] = 0.0f;

        aud_buf[i] = 0.0f;
    }


    Serial.println();

    Serial.println(
        "[+] System initialized"
    );

    Serial.println(
        "[+] Collecting 50 samples..."
    );

    Serial.println();
}


// ============================================================
// LOOP
// ============================================================

void loop()
{

    // ========================================================
    // 1. READ MPU6050
    // ========================================================

    sensors_event_t a;
    sensors_event_t g;
    sensors_event_t temp;


    mpu.getEvent(
        &a,
        &g,
        &temp
    );


    // ========================================================
    // 2. READ INMP441
    // ========================================================

    float audio_rms =
        readAudioRMS();


    // ========================================================
    // 3. STORE SAMPLE
    // ========================================================

    ax_buf[buf_ptr] =
        a.acceleration.x;


    ay_buf[buf_ptr] =
        a.acceleration.y;


    az_buf[buf_ptr] =
        a.acceleration.z;


    aud_buf[buf_ptr] =
        audio_rms;


    // ========================================================
    // 4. MOVE BUFFER POINTER
    // ========================================================

    buf_ptr++;


    if (buf_ptr >= WINDOW_SIZE)
    {

        buf_ptr = 0;

        buffer_full = true;
    }


    samples_since_inference++;


    // ========================================================
    // WAIT UNTIL FIRST 50 SAMPLES
    // ========================================================

    if (!buffer_full)
    {

        Serial.print(
            "Collecting: "
        );

        Serial.print(
            buf_ptr
        );

        Serial.println(
            "/50"
        );

        return;
    }


    // ========================================================
    // ONLY INFER EVERY 25 SAMPLES
    //
    // This gives 50% overlap,
    // matching Python training.
    // ========================================================

    if (
        samples_since_inference <
        INFERENCE_STEP
    )
    {
        return;
    }


    samples_since_inference =
        0;


    // ========================================================
    // 5. FEATURE EXTRACTION
    // ========================================================

    float features[
        NUM_FEATURES
    ];


    uint32_t dsp_start =
        micros();


    calculateFeatures(
        features
    );


    uint32_t dsp_time =
        micros() -
        dsp_start;


    // ========================================================
    // KEEP RAW FEATURES FOR DEBUGGING
    // ========================================================

    float raw_features[
        NUM_FEATURES
    ];


    for (int i = 0;
         i < NUM_FEATURES;
         i++)
    {

        raw_features[i] =
            features[i];
    }


    // ========================================================
    // 6. STANDARD SCALING
    // ========================================================

    uint32_t scale_start =
        micros();


    scaleFeatures(
        features
    );


    uint32_t scale_time =
        micros() -
        scale_start;


    // ========================================================
    // 7. SVM INFERENCE
    // ========================================================

    uint32_t svm_start =
        micros();


    // IMPORTANT:
    //
    // micromlgen SVM uses predict()
    // NOT predictClass()

    int prediction =
        classifier.predict(
            features
        );


    uint32_t svm_time =
        micros() -
        svm_start;


    // ========================================================
    // 8. CONVERT CLASS NUMBER TO TEXT
    // ========================================================

    const char* state;


    if (prediction == 0)
    {

        state =
            "NORMAL";

    }
    else if (prediction == 1)
    {

        state =
            "UNBALANCED";

    }
    else if (prediction == 2)
    {

        state =
            "STALLED";

    }
    else
    {

        state =
            "UNKNOWN";
    }


    // ========================================================
    // 9. OUTPUT
    // ========================================================

    Serial.println();

    Serial.println(
        "======================================"
    );


    Serial.print(
        "MOTOR STATE: "
    );

    Serial.println(
        state
    );


    Serial.print(
        "Class ID: "
    );

    Serial.println(
        prediction
    );


    Serial.print(
        "DSP time: "
    );

    Serial.print(
        dsp_time
    );

    Serial.println(
        " us"
    );


    Serial.print(
        "Scaling time: "
    );

    Serial.print(
        scale_time
    );

    Serial.println(
        " us"
    );


    Serial.print(
        "SVM time: "
    );

    Serial.print(
        svm_time
    );

    Serial.println(
        " us"
    );


    // --------------------------------------------------------
    // RAW FEATURES
    // --------------------------------------------------------

    Serial.println(
        "Raw Features:"
    );


    Serial.print(
        "acc_mag="
    );

    Serial.print(
        raw_features[0]
    );


    Serial.print(
        " | peak="
    );

    Serial.print(
        raw_features[1]
    );


    Serial.print(
        " | stdX="
    );

    Serial.print(
        raw_features[2]
    );


    Serial.print(
        " | stdY="
    );

    Serial.print(
        raw_features[3]
    );


    Serial.print(
        " | stdZ="
    );

    Serial.print(
        raw_features[4]
    );


    Serial.print(
        " | audio="
    );

    Serial.print(
        raw_features[5]
    );


    Serial.print(
        " | audio_std="
    );

    Serial.println(
        raw_features[6]
    );


    Serial.println(
        "======================================"
    );


    // Small delay to prevent excessive Serial output
    delay(10);
}