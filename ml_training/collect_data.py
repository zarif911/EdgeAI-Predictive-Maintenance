import serial
import csv
import time

SERIAL_PORT = 'COM7' # Update to match your ESP32-S3 COM port
BAUD_RATE = 115200
SAMPLES_PER_CLASS = 500

def collect_data(class_label, filename):
    print(f"\n[!] Preparing to collect data for class: '{class_label}'")
    input("Press ENTER when the motor is running in this state...")
    
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    time.sleep(1)
    
    count = 0
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['ax', 'ay',
         'az', 'audio_rms']) # 4 Features
        
        while count < SAMPLES_PER_CLASS:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            parts = line.split(',')
            if len(parts) == 4: # Must contain 3 motion + 1 audio value
                try:
                    ax, ay, az, audio_rms = [float(x) for x in parts]
                    writer.writerow([ax, ay, az, audio_rms])
                    count += 1
                    if count % 50 == 0:
                        print(f"Captured {count}/{SAMPLES_PER_CLASS} samples...")
                except ValueError:
                    continue
                    
    ser.close()
    print(f"[+] Saved {filename}")

if __name__ == '__main__':
    collect_data('NORMAL', 'normal_data.csv')
    collect_data('UNBALANCED', 'unbalanced_data.csv')
    collect_data('STALLED', 'stalled_data.csv')