#!/usr/bin/env python3
"""Runs on the Raspberry Pi: take one photo and send it to the PC over TCP.

Usage:  python3 pi_capture_send.py [--host 10.0.7.19] [--port 5001]
The PC must be running pc_receiver.py first.
"""
import argparse
import io
import socket
import struct
import time

from libcamera import Transform
from picamera2 import Picamera2

parser = argparse.ArgumentParser()
parser.add_argument("--host", default="10.0.7.19", help="IP address of the PC")
parser.add_argument("--port", type=int, default=5001)
parser.add_argument("--width", type=int, default=1640)
parser.add_argument("--height", type=int, default=1232)
args = parser.parse_args()

# Take the photo (rotated 180 degrees because the camera is mounted upside down)
cam = Picamera2()
config = cam.create_still_configuration(
    main={"size": (args.width, args.height)},
    transform=Transform(hflip=1, vflip=1),
)
cam.configure(config)
cam.start()
time.sleep(2)  # let auto-exposure and white balance settle
buffer = io.BytesIO()
cam.capture_file(buffer, format="jpeg")
cam.stop()
cam.close()

# Send it: [2-byte name length][name][4-byte image length][JPEG bytes]
data = buffer.getvalue()
name = time.strftime("pi_%Y%m%d_%H%M%S.jpg").encode()
with socket.create_connection((args.host, args.port), timeout=10) as sock:
    sock.sendall(struct.pack("!H", len(name)) + name + struct.pack("!I", len(data)) + data)
    reply = sock.recv(16).decode()

print(f"Sent {name.decode()} ({len(data) // 1024} KB) to {args.host}:{args.port}, PC replied: {reply}")
