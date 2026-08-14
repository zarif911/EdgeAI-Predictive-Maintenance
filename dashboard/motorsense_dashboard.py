#!/usr/bin/env python3
"""
MotorSense live monitor — localhost dashboard.

Reads the ESP32-S3 serial stream and serves a live panel at http://127.0.0.1:5000

Understands three stream formats, auto-detected per line:
  1. JSON      {"state":"NORMAL","id":0,"f":[...],"t":{"dsp":..,"scale":..,"svm":..}}
  2. RAW CSV   ax,ay,az,audio_rms                 (StepperPredictiveInference.ino)
  3. PRETTY    the "MOTOR STATE: ..." block       (StepperPredictiveInferenceAdvanced.ino)

Usage
  pip install flask pyserial
  python motorsense_dashboard.py --port COM7
  python motorsense_dashboard.py --demo          # no hardware needed
"""

import argparse
import json
import math
import queue
import random
import re
import threading
import time
from collections import deque

from flask import Flask, Response, jsonify, render_template_string

# ------------------------------------------------------------------
# Shared state
# ------------------------------------------------------------------

FEATURE_NAMES = ["acc_mag", "acc_peak", "std_x", "std_y", "std_z", "aud_mean", "aud_std"]
CLASS_NAMES = ["NORMAL", "UNBALANCED", "STALLED"]

state = {
    "connected": False,
    "port": None,
    "state": "WAITING",
    "class_id": -1,
    "features": [0.0] * 7,
    "timing": {"dsp": 0, "scale": 0, "svm": 0},
    "inferences": 0,
    "uptime_s": 0,
    "counts": {"NORMAL": 0, "UNBALANCED": 0, "STALLED": 0, "UNKNOWN": 0},
    "last_raw": {"ax": 0.0, "ay": 0.0, "az": 0.0, "audio_rms": 0.0},
}

wave = deque(maxlen=300)      # recent acceleration magnitude, for the scope strip
audio_wave = deque(maxlen=300)
events = deque(maxlen=60)     # state transitions
subscribers = []              # SSE client queues
lock = threading.Lock()
start_time = time.time()


def publish():
    """Push a snapshot to every connected browser."""
    with lock:
        snap = {
            **state,
            "uptime_s": int(time.time() - start_time),
            "wave": list(wave),
            "audio_wave": list(audio_wave),
            "events": list(events),
        }
    payload = f"data: {json.dumps(snap)}\n\n"
    for q in list(subscribers):
        try:
            q.put_nowait(payload)
        except queue.Full:
            pass


def set_motor_state(new_state):
    if new_state != state["state"]:
        events.appendleft({"t": time.strftime("%H:%M:%S"), "state": new_state})
    state["state"] = new_state
    state["counts"][new_state] = state["counts"].get(new_state, 0) + 1
    state["class_id"] = CLASS_NAMES.index(new_state) if new_state in CLASS_NAMES else -1
    state["inferences"] += 1


# ------------------------------------------------------------------
# Serial line parsing
# ------------------------------------------------------------------

RAW_CSV = re.compile(r"^-?\d+\.?\d*(,-?\d+\.?\d*){3}$")
PRETTY_FEATURES = re.compile(
    r"acc_mag=(-?[\d.]+).*?peak=(-?[\d.]+).*?stdX=(-?[\d.]+).*?stdY=(-?[\d.]+)"
    r".*?stdZ=(-?[\d.]+).*?audio=(-?[\d.]+).*?audio_std=(-?[\d.]+)"
)


def handle_line(line):
    line = line.strip()
    if not line:
        return False

    # --- format 1: JSON -------------------------------------------
    if line.startswith("{"):
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            return False
        if "f" in msg:
            state["features"] = [float(x) for x in msg["f"]]
            wave.append(round(state["features"][0], 3))
            audio_wave.append(round(state["features"][5], 2))
        if "t" in msg:
            state["timing"] = {k: int(v) for k, v in msg["t"].items()}
        if "state" in msg:
            set_motor_state(msg["state"])
        return True

    # --- format 2: raw CSV ----------------------------------------
    if RAW_CSV.match(line):
        ax, ay, az, aud = (float(x) for x in line.split(","))
        state["last_raw"] = {"ax": ax, "ay": ay, "az": az, "audio_rms": aud}
        wave.append(round(math.sqrt(ax * ax + ay * ay + az * az), 3))
        audio_wave.append(round(aud, 2))
        return True

    # --- format 3: pretty inference block -------------------------
    if line.startswith("MOTOR STATE:"):
        set_motor_state(line.split(":", 1)[1].strip())
        return True

    m = re.match(r"(DSP|Scaling|SVM) time:\s*(\d+)", line)
    if m:
        key = {"DSP": "dsp", "Scaling": "scale", "SVM": "svm"}[m.group(1)]
        state["timing"][key] = int(m.group(2))
        return True

    m = PRETTY_FEATURES.search(line)
    if m:
        state["features"] = [float(g) for g in m.groups()]
        wave.append(round(state["features"][0], 3))
        audio_wave.append(round(state["features"][5], 2))
        return True

    return False


# ------------------------------------------------------------------
# Readers
# ------------------------------------------------------------------

def serial_reader(port, baud):
    import serial  # imported here so --demo works without pyserial

    while True:
        try:
            ser = serial.Serial(port, baud, timeout=1)
            state["connected"] = True
            state["port"] = port
            publish()
            last_push = 0.0
            while True:
                line = ser.readline().decode("utf-8", errors="ignore")
                if not line:
                    continue
                if handle_line(line) and time.time() - last_push > 0.1:
                    last_push = time.time()
                    publish()
        except Exception as exc:  # port unplugged, busy, or wrong name
            state["connected"] = False
            state["state"] = "NO LINK"
            publish()
            print(f"[serial] {exc} — retrying in 3 s")
            time.sleep(3)


def demo_reader():
    """Synthesises a plausible stream so the dashboard can be built offline."""
    state["connected"] = True
    state["port"] = "demo"
    phase, t = "NORMAL", 0
    while True:
        t += 1
        if t % 180 == 0:
            phase = random.choice(CLASS_NAMES)
        base = {"NORMAL": 9.81, "UNBALANCED": 10.4, "STALLED": 9.9}[phase]
        noise = {"NORMAL": 0.06, "UNBALANCED": 0.55, "STALLED": 0.15}[phase]
        aud = {"NORMAL": 900, "UNBALANCED": 1800, "STALLED": 3400}[phase]
        ax = random.gauss(0, noise)
        ay = random.gauss(0, noise)
        az = random.gauss(base, noise)
        handle_line(f"{ax:.3f},{ay:.3f},{az:.3f},{random.gauss(aud, aud*0.05):.2f}")
        if t % 25 == 0:
            state["features"] = [
                base, base + noise * 3, noise, noise, noise,
                aud, aud * 0.05,
            ]
            state["timing"] = {
                "dsp": random.randint(180, 260),
                "scale": random.randint(3, 9),
                "svm": random.randint(400, 900),
            }
            set_motor_state(phase)
        if t % 5 == 0:
            publish()
        time.sleep(0.02)


# ------------------------------------------------------------------
# Web app
# ------------------------------------------------------------------

app = Flask(__name__)

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MotorSense — live</title>
<style>
  :root{
    --ink:#0d1117; --panel:#141a22; --line:#22303d;
    --dim:#67808f; --text:#c9d8e2;
    --ok:#3ddc97; --warn:#f2b736; --bad:#ff5c5c; --idle:#4d6472;
    --accent:var(--ok);
  }
  *{box-sizing:border-box}
  body{
    margin:0; background:var(--ink); color:var(--text);
    font-family:"IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,monospace;
    font-size:13px; line-height:1.5;
  }
  header{
    display:flex; align-items:baseline; gap:16px; flex-wrap:wrap;
    padding:18px 24px; border-bottom:1px solid var(--line);
  }
  h1{font-size:15px; letter-spacing:.24em; text-transform:uppercase; margin:0; font-weight:600}
  .link{margin-left:auto; color:var(--dim); font-size:11px; letter-spacing:.14em}
  .dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--bad);margin-right:6px}
  .dot.on{background:var(--ok); box-shadow:0 0 8px var(--ok)}
  main{display:grid; grid-template-columns:minmax(0,1fr) 320px; gap:1px; background:var(--line)}
  section{background:var(--ink); padding:24px}
  @media(max-width:860px){main{grid-template-columns:1fr}}

  .verdict{
    border:1px solid var(--line); border-left:3px solid var(--accent);
    background:var(--panel); padding:22px 24px; margin-bottom:20px;
  }
  .verdict .label{color:var(--dim); font-size:10px; letter-spacing:.28em; text-transform:uppercase}
  .verdict .value{
    font-size:clamp(30px,7vw,54px); font-weight:600; letter-spacing:-.01em;
    color:var(--accent); margin:6px 0 2px; font-variant-numeric:tabular-nums;
  }
  .verdict .sub{color:var(--dim); font-size:11px}

  canvas{width:100%; height:130px; display:block; background:var(--panel); border:1px solid var(--line)}
  .scope-label{
    display:flex; justify-content:space-between; color:var(--dim);
    font-size:10px; letter-spacing:.2em; text-transform:uppercase; margin:18px 0 6px;
  }

  table{width:100%; border-collapse:collapse; margin-top:8px}
  th{
    text-align:left; color:var(--dim); font-weight:400; font-size:10px;
    letter-spacing:.2em; text-transform:uppercase; padding:6px 0; border-bottom:1px solid var(--line);
  }
  td{padding:7px 0; border-bottom:1px solid rgba(34,48,61,.5); font-variant-numeric:tabular-nums}
  td:last-child{text-align:right}

  .bars{display:flex; height:6px; margin-top:10px; background:var(--panel)}
  .bars i{display:block; transition:flex-grow .4s ease}
  .legend{display:flex; gap:14px; margin-top:8px; color:var(--dim); font-size:10px; letter-spacing:.1em}
  .legend b{font-weight:400}

  ul{list-style:none; margin:8px 0 0; padding:0; max-height:230px; overflow:auto}
  li{display:flex; gap:12px; padding:6px 0; border-bottom:1px solid rgba(34,48,61,.5)}
  li time{color:var(--dim)}
  h2{font-size:10px; letter-spacing:.24em; text-transform:uppercase; color:var(--dim); font-weight:400; margin:0 0 4px}
  .stack > * + *{margin-top:26px}
</style>
</head>
<body>
<header>
  <h1>MotorSense</h1>
  <span id="link" class="link"><span class="dot" id="dot"></span><span id="linktext">connecting</span></span>
</header>

<main>
  <section>
    <div class="verdict">
      <div class="label">Motor state</div>
      <div class="value" id="state">—</div>
      <div class="sub" id="sub">waiting for first inference window</div>
    </div>

    <div class="scope-label"><span>Acceleration magnitude — m/s²</span><span id="accnow">—</span></div>
    <canvas id="acc" height="130"></canvas>

    <div class="scope-label"><span>Acoustic RMS</span><span id="audnow">—</span></div>
    <canvas id="aud" height="130"></canvas>

    <div class="scope-label"><span>Window features</span><span>7 · window 50 · step 25</span></div>
    <table>
      <thead><tr><th>Feature</th><th style="text-align:right">Value</th></tr></thead>
      <tbody id="feats"></tbody>
    </table>
  </section>

  <section class="stack">
    <div>
      <h2>Inference budget</h2>
      <table>
        <tbody id="timing"></tbody>
      </table>
    </div>

    <div>
      <h2>State distribution</h2>
      <div class="bars" id="bars">
        <i style="background:var(--ok);flex-grow:1"></i>
        <i style="background:var(--warn);flex-grow:0"></i>
        <i style="background:var(--bad);flex-grow:0"></i>
      </div>
      <div class="legend">
        <span><b style="color:var(--ok)">■</b> normal <span id="cN">0</span></span>
        <span><b style="color:var(--warn)">■</b> unbal <span id="cU">0</span></span>
        <span><b style="color:var(--bad)">■</b> stall <span id="cS">0</span></span>
      </div>
    </div>

    <div>
      <h2>Session</h2>
      <table><tbody id="session"></tbody></table>
    </div>

    <div>
      <h2>Transitions</h2>
      <ul id="events"></ul>
    </div>
  </section>
</main>

<script>
const COLOR = {NORMAL:'--ok', UNBALANCED:'--warn', STALLED:'--bad'};
const SUB = {
  NORMAL:'vibration and acoustics inside the learned envelope',
  UNBALANCED:'off-axis vibration energy above the normal envelope',
  STALLED:'rotor not turning under drive — cut power before it cooks',
};

function scope(canvas, data, colorVar){
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w*dpr; canvas.height = h*dpr;
  const g = canvas.getContext('2d');
  g.scale(dpr,dpr); g.clearRect(0,0,w,h);
  if(!data.length) return;

  const css = getComputedStyle(document.documentElement);
  const line = css.getPropertyValue('--line').trim();
  const col = css.getPropertyValue(colorVar).trim();

  g.strokeStyle = line; g.lineWidth = 1;
  for(let i=1;i<4;i++){
    const y = Math.round(h*i/4)+.5;
    g.beginPath(); g.moveTo(0,y); g.lineTo(w,y); g.stroke();
  }

  let lo = Math.min(...data), hi = Math.max(...data);
  if(hi-lo < 1e-6){ hi = lo + 1; }
  const pad = (hi-lo)*0.15; lo -= pad; hi += pad;
  const x = i => i*(w/(data.length-1||1));
  const y = v => h - ((v-lo)/(hi-lo))*h;

  g.beginPath(); g.moveTo(0,h);
  data.forEach((v,i)=>g.lineTo(x(i),y(v)));
  g.lineTo(w,h); g.closePath();
  g.fillStyle = col + '18'; g.fill();

  g.beginPath();
  data.forEach((v,i)=> i? g.lineTo(x(i),y(v)) : g.moveTo(x(i),y(v)));
  g.strokeStyle = col; g.lineWidth = 1.5; g.stroke();
}

let last = null;
function render(d){
  last = d;
  const accent = COLOR[d.state] || '--idle';
  document.documentElement.style.setProperty('--accent', `var(${accent})`);

  document.getElementById('state').textContent = d.state;
  document.getElementById('sub').textContent =
    SUB[d.state] || (d.connected ? 'waiting for first inference window' : 'no serial link — check the port and cable');

  document.getElementById('dot').className = 'dot' + (d.connected?' on':'');
  document.getElementById('linktext').textContent =
    d.connected ? `${d.port} · live` : 'no link';

  const names = ['acc_mag','acc_peak','std_x','std_y','std_z','aud_mean','aud_std'];
  document.getElementById('feats').innerHTML = names.map((n,i)=>
    `<tr><td style="color:var(--dim)">${n}</td><td>${(d.features[i]??0).toFixed(3)}</td></tr>`).join('');

  const t = d.timing || {};
  const total = (t.dsp||0)+(t.scale||0)+(t.svm||0);
  document.getElementById('timing').innerHTML =
    [['feature extraction',t.dsp],['scaling',t.scale],['svm classify',t.svm],['total',total]]
    .map(([k,v],i)=>`<tr><td style="color:${i===3?'var(--text)':'var(--dim)'}">${k}</td><td>${v||0} µs</td></tr>`).join('');

  const c = d.counts;
  const tot = Math.max(1, c.NORMAL+c.UNBALANCED+c.STALLED);
  const bars = document.getElementById('bars').children;
  bars[0].style.flexGrow = c.NORMAL/tot;
  bars[1].style.flexGrow = c.UNBALANCED/tot;
  bars[2].style.flexGrow = c.STALLED/tot;
  cN.textContent=c.NORMAL; cU.textContent=c.UNBALANCED; cS.textContent=c.STALLED;

  const mm = String(Math.floor(d.uptime_s/60)).padStart(2,'0');
  const ss = String(d.uptime_s%60).padStart(2,'0');
  document.getElementById('session').innerHTML =
    [['uptime',`${mm}:${ss}`],['inferences',d.inferences],
     ['rate', d.uptime_s? (d.inferences/d.uptime_s).toFixed(2)+' /s':'—']]
    .map(([k,v])=>`<tr><td style="color:var(--dim)">${k}</td><td>${v}</td></tr>`).join('');

  document.getElementById('events').innerHTML = d.events.length
    ? d.events.map(e=>`<li><time>${e.t}</time><span style="color:var(${COLOR[e.state]||'--dim'})">${e.state}</span></li>`).join('')
    : '<li style="color:var(--dim);border:0">nothing yet — transitions appear here</li>';

  if(d.wave.length) document.getElementById('accnow').textContent = d.wave.at(-1).toFixed(2);
  if(d.audio_wave.length) document.getElementById('audnow').textContent = d.audio_wave.at(-1).toFixed(0);
  scope(document.getElementById('acc'), d.wave, accent);
  scope(document.getElementById('aud'), d.audio_wave, accent);
}

const es = new EventSource('/stream');
es.onmessage = e => render(JSON.parse(e.data));
addEventListener('resize', ()=> last && render(last));
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(PAGE)


@app.route("/stream")
def stream():
    q = queue.Queue(maxsize=10)
    subscribers.append(q)

    def gen():
        try:
            publish()
            while True:
                try:
                    yield q.get(timeout=15)
                except queue.Empty:
                    yield ": ping\n\n"
        finally:
            subscribers.remove(q)

    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/api/state")
def api_state():
    """Plain JSON snapshot — handy for the AI narrator layer or any other client."""
    return jsonify({**state, "uptime_s": int(time.time() - start_time)})


# ------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", default="COM7", help="serial port, e.g. COM7 or /dev/ttyUSB0")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--http-port", type=int, default=5000)
    p.add_argument("--demo", action="store_true", help="synthetic stream, no hardware")
    args = p.parse_args()

    target = demo_reader if args.demo else lambda: serial_reader(args.port, args.baud)
    threading.Thread(target=target, daemon=True).start()

    print(f"\n  MotorSense monitor → http://{args.host}:{args.http_port}")
    print(f"  source: {'demo stream' if args.demo else args.port}\n")
    app.run(host=args.host, port=args.http_port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
