"""Runs on the PC: receive photos from the Raspberry Pi and save them in ./captures.

Usage:  python pc_receiver.py      (stop with Ctrl+C)
"""
import pathlib
import socket
import struct

PORT = 5001
ALLOWED_IP = "10.0.14.81"          # only accept photos from our Pi
MAX_SIZE = 20 * 1024 * 1024        # refuse anything larger than 20 MB
OUT_DIR = pathlib.Path(__file__).parent / "captures"
OUT_DIR.mkdir(exist_ok=True)


def recv_exact(conn, n):
    """Read exactly n bytes from the connection."""
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("connection closed before all data arrived")
        buf += chunk
    return bytes(buf)


with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", PORT))
    server.listen()
    server.settimeout(1.0)  # lets Ctrl+C work on Windows
    print(f"Waiting for photos on port {PORT}, saving to {OUT_DIR} (Ctrl+C to stop)")

    try:
        while True:
            try:
                conn, (ip, _) = server.accept()
            except socket.timeout:
                continue
            with conn:
                if ip != ALLOWED_IP:
                    print(f"Ignored connection from {ip}")
                    continue
                try:
                    conn.settimeout(10)
                    (name_len,) = struct.unpack("!H", recv_exact(conn, 2))
                    name = pathlib.Path(recv_exact(conn, name_len).decode()).name  # no folders
                    (size,) = struct.unpack("!I", recv_exact(conn, 4))
                    if size > MAX_SIZE or not name.lower().endswith(".jpg"):
                        raise ValueError(f"rejected {name!r} ({size} bytes)")
                    (OUT_DIR / name).write_bytes(recv_exact(conn, size))
                    conn.sendall(b"OK")
                    print(f"Saved {name} ({size // 1024} KB) from {ip}")
                except Exception as exc:
                    print(f"Error receiving from {ip}: {exc}")
    except KeyboardInterrupt:
        print("Stopped.")
