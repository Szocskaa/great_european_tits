#!/usr/bin/env python3
"""Runs on the Raspberry Pi: live browser stream with YOLO object detection.

Usage:  ~/yolo-env/bin/python ~/pi_yolo_stream.py [--model ~/models/yolo11n_320.onnx] [--conf 0.4]
Then open http://<pi-ip>:8000 in a browser. Stop with Ctrl+C.

The camera streams at full speed; YOLO runs in a background thread on the newest
frame (about 1 detection per second on a Pi 3) and its boxes are drawn onto the stream.
"""
import argparse
import io
import json
import os
import socket
import socketserver
import threading
import time
from http import server

import cv2
import numpy as np
import onnxruntime as ort
from libcamera import Transform
from picamera2 import MappedArray, Picamera2
from picamera2.encoders import MJPEGEncoder
from picamera2.outputs import FileOutput

COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
        "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
        "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
        "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
        "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
        "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
        "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]

parser = argparse.ArgumentParser()
parser.add_argument("--model", default=os.path.expanduser("~/models/yolo11n_320.onnx"))
parser.add_argument("--conf", type=float, default=0.4, help="minimum confidence")
parser.add_argument("--port", type=int, default=8000)
args = parser.parse_args()

WIDTH, HEIGHT, FPS = 640, 480, 15


class Detector:
    """YOLO (v8/11) ONNX model: letterbox -> inference -> decode -> NMS."""

    def __init__(self, path, conf, iou=0.45):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 3          # leave one core for camera + web server
        self.session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.size = self.session.get_inputs()[0].shape[2]   # e.g. 320
        self.conf, self.iou = conf, iou

    def __call__(self, rgb):
        h, w = rgb.shape[:2]
        scale = min(self.size / w, self.size / h)
        nw, nh = round(w * scale), round(h * scale)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.resize(rgb, (nw, nh))
        blob = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0

        out = self.session.run(None, {self.input_name: blob})[0][0].T   # (anchors, 4 + 80)
        scores = out[:, 4:]
        cls = scores.argmax(axis=1)
        conf = scores[np.arange(len(cls)), cls]
        keep = conf >= self.conf
        if not keep.any():
            return []
        box, cls, conf = out[keep, :4], cls[keep], conf[keep]

        # (cx, cy, w, h) in the 320x320 letterbox -> (x, y, w, h) in the camera frame
        x = (box[:, 0] - box[:, 2] / 2 - left) / scale
        y = (box[:, 1] - box[:, 3] / 2 - top) / scale
        rects = np.stack([x, y, box[:, 2] / scale, box[:, 3] / scale], axis=1)
        idx = cv2.dnn.NMSBoxes(rects.round().astype(int).tolist(), conf.tolist(), self.conf, self.iou)

        detections = []
        for i in np.array(idx).flatten():
            x0, y0, bw, bh = rects[i]
            detections.append({
                "label": COCO[cls[i]],
                "conf": round(float(conf[i]), 2),
                "box": [int(max(0, x0)), int(max(0, y0)), int(min(w, x0 + bw)), int(min(h, y0 + bh))],
            })
        return detections


# ---------- shared state between camera, detector and web server ----------
state = {"detections": [], "infer_ms": 0.0}
lock = threading.Lock()


def draw_boxes(request):
    """Camera callback: draw the latest detections onto each streamed frame."""
    with lock:
        detections, infer_ms = state["detections"], state["infer_ms"]
    with MappedArray(request, "main") as m:
        for d in detections:
            x0, y0, x1, y1 = d["box"]
            cv2.rectangle(m.array, (x0, y0), (x1, y1), (0, 255, 0, 255), 2)
            cv2.putText(m.array, f'{d["label"]} {d["conf"]:.2f}', (x0 + 2, max(14, y0 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(m.array, f"YOLO {infer_ms:.0f} ms", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0, 255), 1, cv2.LINE_AA)


def detect_loop():
    """Background thread: run YOLO on the newest frame, forever."""
    last_labels = None
    while True:
        frame = cam.capture_array("main")          # 640x480 RGBX (XBGR8888 -> R,G,B,X)
        rgb = np.ascontiguousarray(frame[:, :, :3])
        t0 = time.perf_counter()
        detections = detector(rgb)
        infer_ms = (time.perf_counter() - t0) * 1000
        with lock:
            state.update(detections=detections, infer_ms=infer_ms)
        labels = sorted(d["label"] for d in detections)
        if labels != last_labels:                  # only log when what we see changes
            seen = ", ".join(f'{d["label"]} {d["conf"]:.2f}' for d in detections) or "nothing"
            print(f"{time.strftime('%H:%M:%S')}  {seen}  ({infer_ms:.0f} ms)", flush=True)
            last_labels = labels


# ---------- web server (MJPEG stream + detections as JSON) ----------
PAGE = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Bird Box - YOLO</title>
<style>
  body {{ margin:0; background:#111; color:#eee; font-family:sans-serif; text-align:center; }}
  h2 {{ font-weight:500; margin:16px 0 8px; }}
  img {{ max-width:100%; height:auto; border:1px solid #333; }}
  #dets {{ font-family:monospace; margin:10px; min-height:1.5em; color:#8f8; }}
</style></head>
<body><h2>Bird Box &middot; live YOLO detection</h2>
<img src="stream.mjpg" width="{WIDTH}" height="{HEIGHT}" alt="live stream">
<div id="dets">waiting for detections…</div>
<script>
setInterval(async () => {{
  try {{
    const r = await (await fetch('detections')).json();
    document.getElementById('dets').textContent =
      (r.detections.map(d => d.label + ' ' + d.conf.toFixed(2)).join(' · ') || 'nothing detected') +
      '   |   ' + r.infer_ms.toFixed(0) + ' ms per detection';
  }} catch (e) {{}}
}}, 500);
</script></body></html>
""".encode()


class FrameBuffer(io.BufferedIOBase):
    def __init__(self):
        self.frame = None
        self.condition = threading.Condition()

    def write(self, buf):
        with self.condition:
            self.frame = buf
            self.condition.notify_all()


class Handler(server.BaseHTTPRequestHandler):
    def send_body(self, body, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send_body(PAGE, "text/html")
        elif self.path == "/detections":
            with lock:
                body = json.dumps(state).encode()
            self.send_body(body, "application/json")
        elif self.path == "/stream.mjpg":
            self.send_response(200)
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
            self.end_headers()
            try:
                while True:
                    with frames.condition:
                        frames.condition.wait()
                        frame = frames.frame
                    self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode())
                    self.wfile.write(frame + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_error(404)

    def log_message(self, fmt, *args):
        pass


class StreamServer(socketserver.ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def own_ip():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]


# ---------- start everything ----------
print(f"Loading model {args.model} ...", flush=True)
detector = Detector(args.model, args.conf)

cam = Picamera2()
cam.configure(cam.create_video_configuration(
    main={"size": (WIDTH, HEIGHT)},
    transform=Transform(hflip=1, vflip=1),    # camera is mounted upside down
    controls={"FrameRate": FPS},
))
cam.post_callback = draw_boxes                # boxes go into the stream, not into YOLO's input
frames = FrameBuffer()
cam.start_recording(MJPEGEncoder(), FileOutput(frames))
threading.Thread(target=detect_loop, daemon=True).start()

try:
    print(f"YOLO stream running: http://{own_ip()}:{args.port}  (Ctrl+C to stop)", flush=True)
    StreamServer(("", args.port), Handler).serve_forever()
except KeyboardInterrupt:
    pass
finally:
    cam.stop_recording()
    print("Stopped.", flush=True)
