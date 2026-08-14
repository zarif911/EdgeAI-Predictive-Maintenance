import asyncio
import re
import serial
import serial.tools.list_ports
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

# Configure Serial Port (Update 'COM3' or '/dev/ttyUSB0' to match your system)
SERIAL_PORT = "COM7"  # <--- CHANGE THIS to your ESP32 Port
BAUD_RATE = 115200

app = FastAPI()

# Active WebSocket connections
connected_clients = set()


async def serial_reader():
    """Reads serial line by line and broadcasts parsed telemetry."""
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        print(f"[+] Connected to ESP32 on {SERIAL_PORT}")
    except Exception as e:
        print(f"[-] Failed to open serial port {SERIAL_PORT}: {e}")
        return

    # Regular expressions for parsing ESP32 output
    re_state = re.compile(r"MOTOR STATE:\s*(\w+)")
    re_class = re.compile(r"Class ID:\s*(\d+)")
    re_dsp = re.compile(r"DSP time:\s*(\d+)\s*us")
    re_svm = re.compile(r"SVM time:\s*(\d+)\s*us")
    re_raw = re.compile(
        r"acc_mag=([\d\.]+)\s*\|\s*peak=([\d\.]+)\s*\|\s*stdX=([\d\.]+)\s*\|\s*stdY=([\d\.]+)\s*\|\s*stdZ=([\d\.]+)\s*\|\s*audio=([\d\.]+)\s*\|\s*audio_std=([\d\.]+)"
    )

    current_data = {}

    while True:
        if ser.in_waiting > 0:
            try:
                line = ser.readline().decode("utf-8", errors="ignore").strip()

                m_state = re_state.search(line)
                m_class = re_class.search(line)
                m_dsp = re_dsp.search(line)
                m_svm = re_svm.search(line)
                m_raw = re_raw.search(line)

                if m_state:
                    current_data["state"] = m_state.group(1)
                elif m_class:
                    current_data["class_id"] = int(m_class.group(1))
                elif m_dsp:
                    current_data["dsp_time"] = int(m_dsp.group(1))
                elif m_svm:
                    current_data["svm_time"] = int(m_svm.group(1))
                elif m_raw:
                    current_data["acc_mag"] = float(m_raw.group(1))
                    current_data["acc_peak"] = float(m_raw.group(2))
                    current_data["std_x"] = float(m_raw.group(3))
                    current_data["std_y"] = float(m_raw.group(4))
                    current_data["std_z"] = float(m_raw.group(5))
                    current_data["aud_mean"] = float(m_raw.group(6))
                    current_data["aud_std"] = float(m_raw.group(7))

                    # Packet complete - broadcast JSON to clients
                    if "state" in current_data and connected_clients:
                        message = current_data.copy()
                        for client in list(connected_clients):
                            await client.send_json(message)

            except Exception as err:
                print(f"[-] Serial read error: {err}")

        await asyncio.sleep(0.005)


@app.on_event("startup")
async def startup_event():
    asyncio.create_task(serial_reader())


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    connected_clients.add(websocket)
    try:
        while True:
            await websocket.receive_text()  # Keep connection alive
    except WebSocketDisconnect:
        connected_clients.remove(websocket)


@app.get("/")
async def get_dashboard():
    with open("index.html", "r") as f:
        return HTMLResponse(content=f.read())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)