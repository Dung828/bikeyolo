#!/usr/bin/env python3
"""
YOLO person / car detector for a USB camera (/dev/video0) or ESP32-S3 HTTP cam
on the Raspberry Pi.

Supports ONNX Runtime (or OpenCV DNN fallback), resolution presets (qvga/vga/svga or WxH),
yes/no non-duplicate detection saving, parameterized browser voice + multi-note tone
sequences (--person-phrase, --car-phrase, --voice-lang, --person-tones, --car-tones),
stacked two-line cumulative person/car totals on the web page under the Sound button,
flashing bold red border around the image on detection, bold yellow on-image text
(with area_px and area_pct directly under the label line), optional high-contrast mode
(default off), and iOS/iPadOS & desktop web viewing.
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request

import cv2
import numpy as np

import onnxruntime as ort          # 64-bit OS
USE_ORT = True

RESOLUTION_PRESETS = {
    "qvga": (320, 240),
    "vga": (640, 480),
    "svga": (800, 600),
}

DEFAULT_PERSON_PHRASE = "Alert person coming"
DEFAULT_CAR_PHRASE = "Alert car coming"
DEFAULT_VOICE_LANG = "en-US"
#DEFAULT_PERSON_TONES = "980,1175"
DEFAULT_PERSON_TONES = "523.25:350,392.00:350,523.25:350,392.00:350,523.25:350,392.00:350,523.25:350,392.00:350,523.25:350,392.00:350,523.25:350,392.00:350,523.25:350,392.00:350,523.25:350,392.00:350"
DEFAULT_CAR_TONES = "783.99:140,659.25:140,587.33:220"
YELLOW = (0, 255, 255)             # BGR yellow on image
RED = (0, 0, 255)                  # BGR red border on detection flash
BLACK = (0, 0, 0)


def parse_yes_no(value):
    if isinstance(value, bool):
        return value
    val = str(value).strip().lower()
    if val in ("yes", "y", "true", "1", "on"):
        return True
    if val in ("no", "n", "false", "0", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected 'yes' or 'no', got '{value}'")


def parse_tone_sequence(spec, default_ms=150):
    """
    Parse a sequence like '880,1174,1318' or '880:120,0:40,1318:220'
    into [{'freq': float, 'ms': int}, ...].
    """
    if not spec or not str(spec).strip():
        return []
    notes = []
    for raw_item in str(spec).split(","):
        item = raw_item.strip().lower()
        if not item:
            continue
        if ":" in item:
            f_part, d_part = item.split(":", 1)
            ms = max(20, int(float(d_part.strip())))
        else:
            f_part = item
            ms = default_ms
        if f_part in ("0", "rest", "pause", "off"):
            freq = 0.0
        else:
            freq = float(f_part.strip())
            if freq < 0:
                raise argparse.ArgumentTypeError(f"Tone frequency must be >= 0, got '{f_part}'")
        notes.append({"freq": freq, "ms": ms})
    return notes


def resolve_dimensions(size_str, width, height):
    if size_str:
        key = size_str.strip().lower()
        if key in RESOLUTION_PRESETS:
            return RESOLUTION_PRESETS[key]
        if "x" in key:
            parts = key.split("x", 1)
            try:
                w, h = int(parts[0].strip()), int(parts[1].strip())
                if w > 0 and h > 0:
                    return w, h
            except ValueError:
                pass
        raise ValueError(f"Invalid --size '{size_str}'. Use 'qvga', 'vga', 'svga', or 'WxH'.")
    return width, height


# ---------------------------------------------------------------- options
ap = argparse.ArgumentParser(description="YOLO person/car detector for a USB camera or ESP32-S3")
ap.add_argument("--source", default="0",
                help="camera index (0 = /dev/video0), a device path, or a video file for testing")
ap.add_argument("--esp32-url", default=None,
                help="optional ESP32-S3 snapshot URL (e.g. http://192.168.2.5/jpg); overrides --source when set")
ap.add_argument("--esp32-timeout", type=float, default=2.5,
                help="HTTP timeout in seconds when fetching from --esp32-url (default: 2.5)")
ap.add_argument("--size", default="svga",
                help="resolution preset ('qvga'=320x240, 'vga'=640x480, 'svga'=800x600) or 'WxH' (default: svga)")
ap.add_argument("--width", type=int, default=800)
ap.add_argument("--height", type=int, default=600)
ap.add_argument("--fps", type=float, default=3.0, help="detections per second (upper limit)")
ap.add_argument("--conf", type=float, default=0.5, help="minimum confidence 0.1-0.99")
ap.add_argument("--classes", default="person,car", help="comma list: person,car")
ap.add_argument("--cooldown", type=float, default=3.0, help="seconds between saved events")
ap.add_argument("--store-detected", type=parse_yes_no, default=True,
                help="store detected JPG images: yes or no (default: yes)")
ap.add_argument("--dup-threshold", type=float, default=4.0,
                help="mean pixel diff (0-255) below which detection frame is treated as duplicate (default: 4.0)")
ap.add_argument("--person-phrase", default=DEFAULT_PERSON_PHRASE,
                help="browser spoken phrase when person is detected (empty string for tones only)")
ap.add_argument("--car-phrase", default=DEFAULT_CAR_PHRASE,
                help="browser spoken phrase when car is detected (empty string for tones only)")
ap.add_argument("--voice-lang", default=DEFAULT_VOICE_LANG,
                help="BCP-47 voice language for browser speech synthesis (default: en-US)")
ap.add_argument("--person-tones", default=DEFAULT_PERSON_TONES,
                help="comma-separated Hz notes or Hz:ms pairs for person (e.g. '880,1174,1318' or '880:120,1318:200')")
ap.add_argument("--car-tones", default=DEFAULT_CAR_TONES,
                help="comma-separated Hz notes or Hz:ms pairs for car (e.g. '740,587' or '740:140,0:40,587:220')")
ap.add_argument("--person-alert", default="",
                help="server spoken alert words when person detected (default empty for browser sound)")
ap.add_argument("--car-alert", default="",
                help="server spoken alert words when car detected (default empty for browser sound)")
ap.add_argument("--alert-cooldown", type=float, default=4.0,
                help="minimum seconds between spoken alerts per class (default: 4.0)")
ap.add_argument("--alert-cmd", default=None,
                help="optional custom alert command (supports '{text}' placeholder)")
ap.add_argument("--high-contrast", type=parse_yes_no, default=False,
                help="optional high-contrast text backing: yes or no (default: no)")
ap.add_argument("--model", default=None, help="ONNX model file (default yolo11n.onnx / yolov8n.onnx)")
ap.add_argument("--imgsz", type=int, default=320, help="must match the model export")
ap.add_argument("--port", type=int, default=8080, help="web page port, 0 = no web page")
ap.add_argument("--record", action="store_true", help="also record the camera to .avi files")
ap.add_argument("--record-fps", type=float, default=5.0)
ap.add_argument("--segment-min", type=float, default=5.0, help="new video file every N minutes")
ap.add_argument("--led-gpio", type=int, default=None, help="flash an LED on this GPIO (BCM number)")
ap.add_argument("--flashes", type=int, default=3)
args = ap.parse_args()

CAM_WIDTH, CAM_HEIGHT = resolve_dimensions(args.size, args.width, args.height)
MODEL = args.model or ("yolo11n.onnx" if USE_ORT else "yolov8n.onnx")
IMGSZ = args.imgsz
NMS_IOU = 0.45
SAVE_DIR = "detections_usb"
VIDEO_DIR = "videos_usb"

person_notes = parse_tone_sequence(args.person_tones, default_ms=150)
car_notes = parse_tone_sequence(args.car_tones, default_ms=160)

KEEP = np.array([0, 2, 5, 7])           # COCO: person, car, bus, truck
PERSON_IDS = {0}
CAR_IDS = {2, 5, 7}
classes = {c.strip().lower() for c in args.classes.split(",")}
WANT_PERSON = "person" in classes
WANT_CAR = "car" in classes
GREEN = (0, 255, 0)                      # BGR

# ---------------------------------------------------------------- model
if USE_ORT:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "2"))
    session = ort.InferenceSession(MODEL, opts, providers=["CPUExecutionProvider"])
    inp_name = session.get_inputs()[0].name
else:
    net = cv2.dnn.readNetFromONNX(MODEL)


def letterbox(img, size):
    """Scale to fit size x size, pad with grey (same as YOLO training)."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas[py:py + nh, px:px + nw] = resized
    return canvas, r, px, py


def detect(img, conf_thr):
    """Returns a list of (coco_class_id, score, x, y, w, h) in image pixels."""
    canvas, r, px, py = letterbox(img, IMGSZ)
    blob = canvas[:, :, ::-1].astype(np.float32) / 255.0
    blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None])
    if USE_ORT:
        out = session.run(None, {inp_name: blob})[0][0]
    else:
        net.setInput(blob)
        out = net.forward()
        out = out[0] if out.ndim == 3 else out
    pred = out.T if out.shape[0] < out.shape[1] else out

    scores = pred[:, 4:][:, KEEP]
    k = scores.argmax(1)
    conf = scores[np.arange(len(k)), k]
    m = conf >= conf_thr
    if not m.any():
        return []
    pred, k, conf = pred[m], k[m], conf[m]

    cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    x = (cx - w / 2 - px) / r
    y = (cy - h / 2 - py) / r
    bw, bh = w / r, h / r
    boxes = np.stack([x, y, bw, bh], 1).astype(np.int32).tolist()
    idx = cv2.dnn.NMSBoxes(boxes, conf.astype(float).tolist(), conf_thr, NMS_IOU)

    H, W = img.shape[:2]
    results = []
    for i in np.array(idx).flatten():
        x1, y1 = max(0, int(x[i])), max(0, int(y[i]))
        x2, y2 = min(W - 1, int(x[i] + bw[i])), min(H - 1, int(y[i] + bh[i]))
        results.append((int(KEEP[k[i]]), float(conf[i]), x1, y1, x2 - x1, y2 - y1))
    return results


def compute_signature(frame):
    small = cv2.resize(frame, (32, 24), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)


def is_duplicate(curr_sig, prev_sig, threshold):
    if prev_sig is None:
        return False
    return float(np.mean(np.abs(curr_sig - prev_sig))) < threshold


def speak_alert_async(phrase, custom_cmd=None):
    if not phrase:
        return

    def _run():
        try:
            if custom_cmd:
                if "{text}" in custom_cmd:
                    subprocess.run(custom_cmd.replace("{text}", phrase), shell=True, check=False, timeout=10)
                else:
                    subprocess.run([custom_cmd, phrase], check=False, timeout=10)
                return
            if shutil.which("espeak-ng"):
                subprocess.run(["espeak-ng", phrase], check=False, timeout=10)
            elif shutil.which("espeak"):
                subprocess.run(["espeak", phrase], check=False, timeout=10)
            elif shutil.which("spd-say"):
                subprocess.run(["spd-say", phrase], check=False, timeout=10)
            elif shutil.which("pico2wave") and shutil.which("aplay"):
                wav_path = "/tmp/yolo_alert.wav"
                subprocess.run(["pico2wave", "-w", wav_path, phrase], check=False, timeout=10)
                subprocess.run(["aplay", "-q", wav_path], check=False, timeout=10)
            else:
                print(f"[ALERT] {phrase}", flush=True)
        except Exception as exc:
            print(f"[ALERT ERROR] {phrase}: {exc}", flush=True)

    threading.Thread(target=_run, daemon=True).start()


# ---------------------------------------------------------------- camera
SRC = int(args.source) if args.source.isdigit() else args.source
IS_DEVICE = isinstance(SRC, int) or str(SRC).startswith("/dev/")
USE_ESP32 = bool(args.esp32_url and args.esp32_url.strip())


def fetch_esp32_frame(url, timeout=2.5):
    req = urllib.request.Request(url, headers={"Cache-Control": "no-cache"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def open_camera(fourcc_mode="YUYV"):
    cap = cv2.VideoCapture(SRC, cv2.CAP_V4L2) if IS_DEVICE else cv2.VideoCapture(SRC)
    if IS_DEVICE:
        if fourcc_mode:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc_mode))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, 15)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class Grabber(threading.Thread):
    """Reads the local camera or ESP32-S3 HTTP snapshot as fast as it delivers."""

    def __init__(self):
        super().__init__(daemon=True)
        self.fourcc_mode = "YUYV" if (CAM_WIDTH <= 640 and CAM_HEIGHT <= 480) else "MJPG"
        self.cap = None if USE_ESP32 else open_camera(self.fourcc_mode)
        self.frame = None
        self.lock = threading.Lock()

    def run(self):
        fails = 0
        poll_sleep = max(0.05, 1.0 / max(1.0, args.fps * 2.0))
        while True:
            if USE_ESP32:
                try:
                    f = fetch_esp32_frame(args.esp32_url.strip(), timeout=args.esp32_timeout)
                    ok = f is not None and f.size > 0
                except Exception as e:
                    if fails == 0 or fails % 10 == 0:
                        print(f"esp32 fetch error ({args.esp32_url}): {e}", flush=True)
                    ok, f = False, None

                if not ok:
                    fails += 1
                    time.sleep(min(2.0, 0.25 * min(fails, 8)))
                    continue

                fails = 0
                with self.lock:
                    self.frame = f
                time.sleep(poll_sleep)
                continue

            try:
                ok, f = self.cap.read()
            except cv2.error as e:
                print(f"camera decode error ({self.fourcc_mode}): {e}", flush=True)
                ok, f = False, None

            if not ok or f is None or f.size == 0:
                if not IS_DEVICE:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    time.sleep(0.05)
                    continue
                fails += 1
                if fails >= 10:
                    print("camera: no frames, reopening", flush=True)
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    time.sleep(2)
                    if fails >= 20:
                        self.fourcc_mode = "MJPG" if self.fourcc_mode == "YUYV" else "YUYV"
                        print(f"camera: switching format to {self.fourcc_mode}", flush=True)
                    self.cap = open_camera(self.fourcc_mode)
                    fails = 0
                else:
                    time.sleep(0.25)
                continue

            fails = 0
            with self.lock:
                self.frame = f
            if not IS_DEVICE:
                time.sleep(1 / 30)

    def latest(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()


# ---------------------------------------------------------------- shared state
lock = threading.Lock()
state = {
    "person": 0,
    "car": 0,
    "total_person": 0,
    "total_car": 0,
    "events": 0,
    "fps": 0.0,
    "last_event": "none",
    "recording": False,
    "size": "",
    "objects": [],
    "area_px": 0,
    "area_pct": 0.0,
    "person_phrase": args.person_phrase,
    "car_phrase": args.car_phrase,
    "voice_lang": args.voice_lang,
    "person_tones": person_notes,
    "car_tones": car_notes,
}
annotated = {"frame": None}


def put_bold_yellow_text(img, text, org, scale=0.48, thickness=2, shadow=False, high_contrast=False):
    x, y = int(org[0]), int(org[1])
    font = cv2.FONT_HERSHEY_SIMPLEX
    if high_contrast:
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
        pad = 2
        x1 = max(0, x - pad)
        y1 = max(0, y - th - pad)
        x2 = min(img.shape[1] - 1, x + tw + pad)
        y2 = min(img.shape[0] - 1, y + baseline + pad)
        cv2.rectangle(img, (x1, y1), (x2, y2), BLACK, -1)
    elif shadow:
        cv2.putText(img, text, (x + 1, y + 1), font, scale, BLACK, thickness, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, YELLOW, thickness, cv2.LINE_AA)


def stamp(img, text, y, shadow=False, high_contrast=False):
    put_bold_yellow_text(img, text, (8, y), scale=0.48, thickness=2, shadow=shadow, high_contrast=high_contrast)


def draw_flashing_border(img, active, flash_phase, thickness=8):
    if not active or not flash_phase:
        return
    h, w = img.shape[:2]
    if h < 4 or w < 4:
        return
    t = max(1, min(thickness, min(h, w) // 4))
    cv2.rectangle(img, (t // 2, t // 2), (w - 1 - t // 2, h - 1 - t // 2), RED, t)


# ---------------------------------------------------------------- LED (optional)
led = None
if args.led_gpio is not None:
    try:
        from gpiozero import LED
        led = LED(args.led_gpio)
    except Exception as e:
        print("LED disabled:", e, flush=True)


def flash_led():
    if led:
        led.blink(on_time=0.12, off_time=0.12, n=args.flashes, background=True)


# ---------------------------------------------------------------- video recording (optional)
def recorder(grab):
    os.makedirs(VIDEO_DIR, exist_ok=True)
    writer = None
    seg_start = 0.0
    interval = 1.0 / args.record_fps
    while True:
        t0 = time.time()
        f = grab.latest()
        if f is not None:
            h, w = f.shape[:2]
            new_file = writer is None or (args.segment_min > 0 and t0 - seg_start >= args.segment_min * 60)
            if new_file:
                if writer:
                    writer.release()
                name = os.path.join(VIDEO_DIR, time.strftime("%Y%m%d_%H%M%S") + ".avi")
                writer = cv2.VideoWriter(name, cv2.VideoWriter_fourcc(*"MJPG"), args.record_fps, (w, h))
                if not writer.isOpened():
                    print("recording: cannot open", name, flush=True)
                    writer = None
                    time.sleep(5)
                    continue
                seg_start = t0
                with lock:
                    state["recording"] = True
                print("Recording", name, flush=True)
            stamp(f, time.strftime("%Y-%m-%d %H:%M:%S"), h - 16, shadow=False, high_contrast=args.high_contrast)
            writer.write(f)
        time.sleep(max(0.0, interval - (time.time() - t0)))


# ---------------------------------------------------------------- web page (iPadOS / Safari / Chrome)
PAGE = """<!DOCTYPE html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cam</title>
<style>
html,body{margin:0;padding:0;width:100%;height:100%;background:#000000;overflow:hidden;font-family:Helvetica,Arial,sans-serif}
#cam{position:fixed;top:0;left:0;width:100%;height:100%;object-fit:contain;z-index:1}
#hud{position:fixed;top:8px;right:10px;z-index:999;text-align:right}
#sndBtn{
  -webkit-appearance:none;
  appearance:none;
  display:inline-block;
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  background:#222831;
  color:#ffea00;
  border:2px solid #ffea00;
  border-radius:6px;
  padding:8px 14px;
  font-size:15px;
  font-weight:bold;
  line-height:1.2;
  cursor:pointer;
}
#sndBtn.sound-on{
  background:#1b8a3e;
  color:#ffffff;
  border:2px solid #7dff9e;
}
#totals{
  display:block;
  margin-top:6px;
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  background:rgba(0,0,0,0.75);
  color:#00e5ff;          
  border:1px solid #ffea00;
  border-radius:4px;
  padding:4px 8px;
  font-size:15px;
  line-height:1.35;
  font-weight:bold;
}
</style>
</head><body>
<img id="cam" src="/jpg" alt="Live camera">
<div id="hud">
<button id="sndBtn" type="button" onclick="toggleSound()">Sound: OFF</button>
<div id="totals">Person: 0<br>Car: 0</div>
</div>
<script>
var soundEnabled=false;
var audioCtx=null;
var lastEvents=null;
var lastBeepTime=0;
var personPhrase=__PERSON_PHRASE__;
var carPhrase=__CAR_PHRASE__;
var voiceLang=__VOICE_LANG__;
var personTones=__PERSON_TONES__;
var carTones=__CAR_TONES__;
var isWebKit=/AppleWebKit/i.test(navigator.userAgent);

function ensureAudio(){
  var Ctx=window.AudioContext || window.webkitAudioContext;
  if(!Ctx)return null;
  if(!audioCtx){audioCtx=new Ctx();}
  if(audioCtx.state==='suspended' || audioCtx.state==='interrupted'){
    if(audioCtx.resume){
      try{audioCtx.resume();}catch(e){}
    }
  }
  return audioCtx;
}

function unlockAudioGesture(){
  var ctx=ensureAudio();
  if(!ctx)return;
  try{
    if(ctx.createBuffer){
      var buf=ctx.createBuffer(1, 1, 22050);
      var src=ctx.createBufferSource();
      src.buffer=buf;
      src.connect(ctx.destination);
      if(src.start){src.start(0);}
    }
  }catch(e){}
}

function playSingleTone(ctx, freq, durationMs, done){
  var ms=durationMs || 150;
  var gapMs=30;
  if(!freq || freq <= 0){
    setTimeout(done, ms + gapMs);
    return;
  }
  try{
    var osc=ctx.createOscillator();
    var gain=ctx.createGain();
    osc.type='sine';
    osc.frequency.value=freq;
    if(gain.gain && typeof gain.gain.setValueAtTime==='function'){
      gain.gain.setValueAtTime(0.18, ctx.currentTime || 0);
    }else{
      gain.gain.value=0.18;
    }
    osc.connect(gain);
    gain.connect(ctx.destination);
    if(osc.start){osc.start(0);}
    setTimeout(function(){
      try{if(osc.stop){osc.stop(0);}}catch(e){}
      try{osc.disconnect();}catch(e){}
      setTimeout(done, gapMs);
    }, ms);
  }catch(e){
    setTimeout(done, ms + gapMs);
  }
}

function playToneSequence(notes, fallbackFreq, fallbackMs){
  try{
    var ctx=ensureAudio();
    if(!ctx)return;
    var list=(notes && notes.length) ? notes : [{freq: fallbackFreq || 880, ms: fallbackMs || 200}];
    var idx=0;
    function step(){
      if(idx >= list.length)return;
      var n=list[idx++];
      playSingleTone(ctx, n.freq, n.ms, step);
    }
    if((ctx.state==='suspended' || ctx.state==='interrupted') && ctx.resume){
      ctx.resume().then(step, step);
    }else{
      step();
    }
  }catch(e){}
}

function pickVoice(lang){
  try{
    if(typeof window.speechSynthesis==='undefined' || !window.speechSynthesis.getVoices)return null;
    var voices=window.speechSynthesis.getVoices() || [];
    if(!voices.length || !lang)return null;
    var lowLang=String(lang).toLowerCase();
    var prefix=lowLang.split('-')[0];
    for(var i=0;i<voices.length;i++){
      if(voices[i].lang && voices[i].lang.toLowerCase()===lowLang)return voices[i];
    }
    for(var j=0;j<voices.length;j++){
      if(voices[j].lang && voices[j].lang.toLowerCase().indexOf(prefix)===0)return voices[j];
    }
  }catch(e){}
  return null;
}

function speakText(phrase, notes, fallbackFreq, fallbackMs){
  if(!soundEnabled)return;
  var hasTts=phrase && typeof window.speechSynthesis !== 'undefined' && typeof window.SpeechSynthesisUtterance !== 'undefined';
  if(hasTts){
    try{
      var utter=new SpeechSynthesisUtterance(phrase);
      if(voiceLang){utter.lang=voiceLang;}
      var v=pickVoice(voiceLang);
      if(v){utter.voice=v;}
      utter.rate=1.0;
      utter.pitch=1.0;
      utter.volume=1.0;
      if(!isWebKit && window.speechSynthesis.cancel){
        window.speechSynthesis.cancel();
      }
      window.speechSynthesis.speak(utter);
    }catch(e){}
  }
  playToneSequence(notes, fallbackFreq, fallbackMs);
}

function triggerAlert(phrase, notes, freq, durationMs){
  if(!soundEnabled)return;
  var nowMs=new Date().getTime();
  if(nowMs - lastBeepTime < 2500)return;
  lastBeepTime=nowMs;
  speakText(phrase, notes, freq, durationMs);
}

function toggleSound(){
  soundEnabled=!soundEnabled;
  var btn=document.getElementById('sndBtn');
  if(soundEnabled){
    unlockAudioGesture();
    if(typeof window.speechSynthesis !== 'undefined' && window.speechSynthesis.getVoices){
      try{window.speechSynthesis.getVoices();}catch(e){}
    }
    if(btn){btn.innerText='Sound: ON';}
    playToneSequence([{freq:660, ms:110}], 660, 110);
  }else{
    if(btn){btn.innerText='Sound: OFF';}
    try{
      if(window.speechSynthesis && window.speechSynthesis.cancel){
        window.speechSynthesis.cancel();
      }
    }catch(e){}
  }
}

function updateTotalsDisplay(totPerson, totCar){
  var el=document.getElementById('totals');
  if(el){
    el.innerHTML='Person: '+totPerson+'<br>Car: '+totCar;
  }
}

function pollStatus(){
  try{
    var xhr=new XMLHttpRequest();
    xhr.open('GET','/status?_='+(new Date().getTime()),true);
    xhr.onreadystatechange=function(){
      if(xhr.readyState===4 && xhr.status===200){
        try{
          var j=JSON.parse(xhr.responseText);
          if(typeof j.person_phrase==='string'){personPhrase=j.person_phrase;}
          if(typeof j.car_phrase==='string'){carPhrase=j.car_phrase;}
          if(typeof j.voice_lang==='string' && j.voice_lang){voiceLang=j.voice_lang;}
          if(Array.isArray(j.person_tones)){personTones=j.person_tones;}
          if(Array.isArray(j.car_tones)){carTones=j.car_tones;}
          var totPerson=(typeof j.total_person==='number') ? j.total_person : 0;
          var totCar=(typeof j.total_car==='number') ? j.total_car : 0;
          updateTotalsDisplay(totPerson, totCar);
          if(typeof j.events==='number'){
            if(lastEvents!==null && j.events > lastEvents){
              if(j.person > 0){
                triggerAlert(personPhrase, personTones, 980, 200);
              }else if(j.car > 0){
                triggerAlert(carPhrase, carTones, 740, 200);
              }
            }
            lastEvents=j.events;
          }
        }catch(e){}
      }
    };
    xhr.send(null);
  }catch(e){}
}

setInterval(function(){
  var img=document.getElementById('cam');
  if(img){
    var pre=new Image();
    var url='/jpg?_='+(new Date().getTime());
    pre.onload=function(){img.src=url;};
    pre.src=url;
  }
},1000);
setInterval(pollStatus,1000);
pollStatus();
</script></body></html>"""

PAGE = (
    PAGE
    .replace("__PERSON_PHRASE__", json.dumps(args.person_phrase))
    .replace("__CAR_PHRASE__", json.dumps(args.car_phrase))
    .replace("__VOICE_LANG__", json.dumps(args.voice_lang))
    .replace("__PERSON_TONES__", json.dumps(person_notes))
    .replace("__CAR_TONES__", json.dumps(car_notes))
)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, ctype, body):
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))
        elif path == "/jpg":
            with lock:
                f = annotated["frame"]
            if f is None:
                self._send(503, "text/plain", b"no frame yet")
                return
            ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 80])
            self._send(200, "image/jpeg", buf.tobytes())
        elif path == "/status":
            with lock:
                body = json.dumps(state).encode("utf-8")
            self._send(200, "application/json", body)
        else:
            self._send(404, "text/plain", b"not found")


def start_web():
    try:
        srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    except OSError as e:
        print("web page disabled:", e, flush=True)
        return
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"Web page: http://<this Pi>:{args.port}/", flush=True)


# ---------------------------------------------------------------- main loop
def main():
    if args.store_detected:
        os.makedirs(SAVE_DIR, exist_ok=True)
    src_desc = args.esp32_url.strip() if USE_ESP32 else args.source
    print(f"Cam detector started: source {src_desc}, size {CAM_WIDTH}x{CAM_HEIGHT}, "
          f"model {MODEL}, backend {'onnxruntime' if USE_ORT else 'opencv-dnn'}, "
          f"classes {sorted(classes)}, store_detected={args.store_detected}", flush=True)
    grab = Grabber()
    grab.start()
    if args.record:
        threading.Thread(target=recorder, args=(grab,), daemon=True).start()
    if args.port:
        start_web()

    last_saved = 0.0
    last_saved_sig = None
    last_alert = {"person": 0.0, "car": 0.0}
    flash_until = 0.0
    frames = 0
    fps_t = time.time()
    while True:
        t0 = time.time()
        frame = grab.latest()
        if frame is None:
            time.sleep(0.2)
            continue

        h, w = frame.shape[:2]
        frame_area = max(1, w * h)

        n_person = n_car = 0
        shown = []      # (color, label, score, x, y, w, h, cx, cy, area_px, area_pct)
        obj_coords = []
        for cid, score, x, y, bw, bh in detect(frame, args.conf):
            cx = x + bw // 2
            cy = y + bh // 2
            area_px = bw * bh
            area_pct = round(100.0 * area_px / frame_area, 2)
            if cid in PERSON_IDS and WANT_PERSON:
                n_person += 1
                shown.append((GREEN, "person", score, x, y, bw, bh, cx, cy, area_px, area_pct))
                obj_coords.append({
                    "label": "person",
                    "x": cx,
                    "y": cy,
                    "area_px": area_px,
                    "area_pct": area_pct,
                    "conf": round(score, 2),
                })
            elif cid in CAR_IDS and WANT_CAR:
                n_car += 1
                shown.append((YELLOW, "car", score, x, y, bw, bh, cx, cy, area_px, area_pct))
                obj_coords.append({
                    "label": "car",
                    "x": cx,
                    "y": cy,
                    "area_px": area_px,
                    "area_pct": area_pct,
                    "conf": round(score, 2),
                })

        now = time.time()
        if (n_person + n_car) > 0:
            flash_until = now + 1.5

        img = frame
        for color, label, score, x, y, bw, bh, cx, cy, area_px, area_pct in shown:
            cv2.rectangle(img, (x, y), (x + bw, y + bh), color, 2)
            line1_y = max(14, y + 14)
            put_bold_yellow_text(
                img,
                f"{label} ({cx},{cy}) {score:.2f}",
                (x + 4, line1_y),
                scale=0.48,
                thickness=2,
                shadow=True,
                high_contrast=args.high_contrast,
            )
            put_bold_yellow_text(
                img,
                f"{area_px}px ({area_pct:.1f}%)",
                (x + 4, line1_y + 15),
                scale=0.44,
                thickness=2,
                shadow=True,
                high_contrast=args.high_contrast,
            )

        # Single uniform bold yellow line above the bottom border
        dt_str = time.strftime("%Y-%m-%d %H:%M:%S")
        summary_line = f"person {n_person}  car {n_car}  {dt_str}"
        put_bold_yellow_text(
            img,
            summary_line,
            (8, h - 16),
            scale=0.48,
            thickness=2,
            shadow=True,
            high_contrast=args.high_contrast,
        )

        # Flashing bold red border around the image when detected
        flash_active = now < flash_until
        flash_phase = (int(now * 6) % 2) == 0
        draw_flashing_border(img, flash_active, flash_phase, thickness=8)

        total_area_px = sum(o["area_px"] for o in obj_coords)
        total_area_pct = round(sum(o["area_pct"] for o in obj_coords), 2)

        with lock:
            annotated["frame"] = img
            state["person"], state["car"] = n_person, n_car
            state["size"] = f"{w}x{h}"
            state["objects"] = obj_coords
            state["area_px"] = total_area_px
            state["area_pct"] = total_area_pct

        if n_person > 0 and args.person_alert and (now - last_alert["person"] >= args.alert_cooldown):
            last_alert["person"] = now
            speak_alert_async(args.person_alert, args.alert_cmd)
        if n_car > 0 and args.car_alert and (now - last_alert["car"] >= args.alert_cooldown):
            last_alert["car"] = now
            speak_alert_async(args.car_alert, args.alert_cmd)

        if (n_person + n_car) > 0 and (now - last_saved > args.cooldown):
            curr_sig = compute_signature(frame)
            if not is_duplicate(curr_sig, last_saved_sig, args.dup_threshold):
                last_saved = now
                last_saved_sig = curr_sig
                if args.store_detected:
                    name = time.strftime("%Y%m%d_%H%M%S") + f"_p{n_person}_c{n_car}.jpg"
                    cv2.imwrite(os.path.join(SAVE_DIR, name), img)
                    with lock:
                        state["last_event"] = name
                else:
                    with lock:
                        state["last_event"] = f"p{n_person}_c{n_car}@{time.strftime('%H%M%S')}"
                with lock:
                    state["events"] += 1
                    state["total_person"] += n_person
                    state["total_car"] += n_car
                print(f"EVENT person={n_person} car={n_car} objs={obj_coords}", flush=True)
                flash_led()

        frames += 1
        if frames % 10 == 0:
            fps = 10 / max(1e-6, time.time() - fps_t)
            fps_t = time.time()
            with lock:
                state["fps"] = fps
            print(f"{fps:.2f} fps", flush=True)
        dt = time.time() - t0
        if dt < 1.0 / args.fps:
            time.sleep(1.0 / args.fps - dt)


if __name__ == "__main__":
    main()

'''

### Example Commands
* **ESP32-S3 without saving detected images:**
  
  python3 yolo_usbcamx.py --esp32-url http://192.168.2.5/jpg --store-detected no --port 8081


sudo systemctl daemon-reload
sudo systemctl enable yolo-usbcam.service
sudo systemctl start yolo-usbcam.service
sudo systemctl disable yolo-esp32s3.service
sudo systemctl stop yolo-esp32s3.service

systemctl status yolo-usbcam.service yolo-esp32s3.service --no-pager
journalctl -u yolo-usbcam.service -n 30 --no-pager
journalctl -u yolo-esp32s3.service -n 30 --no-pager

ExecStart=/usr/bin/python3 /home/pi/yolo_usbcamx.py --source 0 --size svga --fps 3.0 --port 8080 --store-detected yes

'''
