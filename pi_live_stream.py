#!/usr/bin/env python3
"""Runs on the Raspberry Pi: live MJPEG video stream from the camera.

Usage:  python3 pi_live_stream.py   then open http://<pi-ip>:8000 in a browser.
Stop with Ctrl+C.
"""
import io
import socket
import socketserver
from http import server
from threading import Condition

from libcamera import Transform
from picamera2 import Picamera2
from picamera2.encoders import MJPEGEncoder
from picamera2.outputs import FileOutput

PORT = 8000
WIDTH, HEIGHT, FPS = 640, 480, 20

PAGE = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Bird Box - Live</title>
<style>
  body {{ margin:0; background:#111; color:#eee; font-family:sans-serif; text-align:center; }}
  h2 {{ font-weight:500; margin:16px 0; }}
  img {{ max-width:100%; height:auto; border:1px solid #333; }}
</style></head>
<body><h2>Bird Box &middot; live camera ({WIDTH}&times;{HEIGHT} @ {FPS} fps)</h2>
<img src="stream.mjpg" width="{WIDTH}" height="{HEIGHT}" alt="live stream"></body></html>
""".encode()


class FrameBuffer(io.BufferedIOBase):
    """Holds the newest JPEG frame and wakes up every waiting client."""

    def __init__(self):
        self.frame = None
        self.condition = Condition()

    def write(self, buf):
        with self.condition:
            self.frame = buf
            self.condition.notify_all()


class StreamHandler(server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(PAGE)))
            self.end_headers()
            self.wfile.write(PAGE)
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
                print(f"Viewer {self.client_address[0]} disconnected", flush=True)
        else:
            self.send_error(404)

    def log_message(self, fmt, *args):
        pass  # keep the console quiet


class StreamServer(socketserver.ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def own_ip():
    """IP address of this Pi on the local network (no packets are sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]


cam = Picamera2()
cam.configure(cam.create_video_configuration(
    main={"size": (WIDTH, HEIGHT)},
    transform=Transform(hflip=1, vflip=1),   # camera is mounted upside down
    controls={"FrameRate": FPS},
))
frames = FrameBuffer()
cam.start_recording(MJPEGEncoder(), FileOutput(frames))

try:
    print(f"Live stream running: http://{own_ip()}:{PORT}  (Ctrl+C to stop)", flush=True)
    StreamServer(("", PORT), StreamHandler).serve_forever()
except KeyboardInterrupt:
    pass
finally:
    cam.stop_recording()
    print("Stream stopped.", flush=True)
