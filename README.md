# EdgeAI Predictive Maintenance for Stepper Motors

An end-to-end Edge AI framework for real-time motor health monitoring, fault detection, and predictive maintenance.

---

## 1. What Problem Does This Solve?
Unplanned machine downtime caused by mechanical failures (such as motor stalling, bearing wear, or load unbalance) leads to expensive operational disruptions in industrial and robotics applications. Traditional maintenance relies on periodic manual inspections or reactive repairs after a breakdown occurs.

This project delivers **Edge AI Predictive Maintenance** by performing anomaly detection directly on an embedded microcontroller (ESP32). Executing inference at the edge eliminates latency, reduces cloud bandwidth costs, operates reliably without an internet connection, and generates instant alerts before hardware damage occurs.

---

## 2. How Does the System Work?
1. **Data Acquisition:** An MPU6050 accelerometer captures real-time 3-axis vibration and movement data from an operating stepper motor.
2. **Feature Engineering & Training:** Sensor data is ingested via Python to train Support Vector Machine (SVM) models across normal, stalled, and unbalanced states.
3. **C++ Code Export:** Trained SVM weights, support vectors, and scaling boundaries are exported into lightweight C++ header files (`model.h`, `scaler_config.h`).
4. **On-Chip Inference:** The ESP32 MCU reads sensor values, scales inputs locally, and executes model inference directly on the chip.
5. **Visualization:** Live predictions and sensor telemetry are broadcast over Serial/JSON to a web dashboard for continuous monitoring.

---

## 3. Hardware Requirements
* **Microcontroller:** ESP32 Development Board (or Arduino-compatible MCU).
* **Motor:** Stepper Motor (e.g., NEMA 17).
* **Motor Driver:** A4988, DRV8825, or equivalent.
* **Vibration Sensor:** MPU6050 (3-axis Accelerometer & Gyroscope module).
* **Power Supply:** External DC power supply (e.g., 12V) matching motor driver requirements.
* **Jumper Wires & Breadboard.**

### Pin Connections
| MPU6050 Pin | ESP32 Pin | Function |
| :--- | :--- | :--- |
| **VCC** | 3.3V / 5V | Power |
| **GND** | GND | Common Ground |
| **SDA** | GPIO 21 | I2C Data |
| **SCL** | GPIO 22 | I2C Clock |

---

## 4. Software Stack
* **Firmware / Embedded C++:** Arduino IDE / ESP32 Core.
* **Programming Language:** Python 3.8+.
* **Machine Learning:** `scikit-learn`, `pandas`, `numpy`.
* **Serial Ingestion:** `pyserial`, custom JSON patch (`esp32_json_output_patch.ino`).
* **Dashboard & Server:** Python (`server.py`), Streamlit (`motorsense_dashboard.py`), and Frontend UI (`index.html`).

---

## 5. ML Pipeline
1. **Data Ingestion:** `collect_data.py` streams raw accelerometer samples via USB Serial into structured CSV files.
2. **Data Preprocessing:** Standardisation using mean and variance scaling computed during training.
3. **Model Selection & Training:** `train_svm.py` and `train_svm_advanced.py` fit multi-class Support Vector Machine classifiers[cite: 1].
4. **Embedded C++ Translation:** Model decision boundaries, intercepts, support vectors, and scaling rules are automatically converted into C header files (`model.h`, `scaler_config.h`)[cite: 1].

---

## 6. Repository Structure
```text
EdgeAI-Predictive-Maintenance/
├── data/                                 # Datasets for training and evaluation
│   ├── normal_data.csv                   # Normal motor operation data[cite: 1]
│   ├── stalled_data.csv                  # Stalled motor condition data[cite: 1]
│   └── unbalanced_data.csv               # Unbalanced load condition data[cite: 1]
│
├── ml_training/                          # Machine learning scripts
│   ├── collect_data.py                   # Serial data logger[cite: 1]
│   ├── train_svm.py                      # Basic SVM model training[cite: 1]
│   └── train_svm_advanced.py             # Advanced SVM training & header generator[cite: 1]
│
├── dashboard/                            # Monitoring interface
│   ├── server.py                         # Backend telemetry server[cite: 1]
│   ├── motorsense_dashboard.py           # Streamlit application[cite: 1]
│   └── index.html                        # Web dashboard frontend[cite: 1]
│
├── firmware/                             # Microcontroller source code
│   ├── StepperPredictiveInference/
│   │   └── StepperPredictiveInference.ino# Basic inference sketch[cite: 1]
│   ├── StepperPredictiveInferenceAdvanced/
│   │   ├── StepperPredictiveInferenceAdvanced.ino # Main ESP32 inference firmware[cite: 1]
│   │   ├── model.h                       # Exported C++ ML model constants[cite: 1]
│   │   └── scaler_config.h               # Exported C++ feature scaling bounds[cite: 1]
│   └── patches/
│       └── esp32_json_output_patch.ino   # Serial JSON logging patch[cite: 1]
│
├── .gitignore
├── LICENSE
└── README.md