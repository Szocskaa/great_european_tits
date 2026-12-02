# Great European Tits – AI Bird Watching Box

Raspberry Pi 3 edge-vision bird box: records visitors at a feeder, recognises species with YOLO,
and counts total visitors and number of species.
Course project for *Embedded Systems and Edge Analytics*.

## Hardware
- Raspberry Pi 3 (Raspberry Pi OS Bookworm, 64-bit), hostname `feeder-team1`
- Camera Module v2 (IMX219, likely NoIR) – mounted upside down, so all scripts rotate 180°
- Planned: IR illuminator, lens heater, PIR sensor, weatherproof housing
- Use a proper 5.1 V / 2.5 A power supply – the Pi under-volts and throttles with YOLO running

## Files
| File | Runs on | Purpose |
|---|---|---|
| `pi_capture_send.py` | Pi | Take one photo and send it to the PC over TCP |
| `pc_receiver.py` | PC | Receive photos from the Pi and save them in `captures/` |
| `pi_live_stream.py` | Pi | Live MJPEG camera stream at `http://<pi-ip>:8000` |
| `pi_yolo_stream.py` | Pi | Live stream with YOLO11n object detection boxes + `/detections` JSON |
| `models/yolo11n_320.onnx` | Pi | YOLO11n (COCO, 80 classes incl. *bird*) exported to ONNX at 320 px |
| `bird_box_opm.svg` | – | OPM system diagram (SD, one main process) |
| `bird_box_opm_detailed.svg` | – | Process breakdown draft |
| `captures/` | – | Test photos |

## Setup on the Pi
```bash
sudo apt install -y python3-opencv
python3 -m venv --system-site-packages ~/yolo-env
~/yolo-env/bin/pip install onnxruntime
mkdir -p ~/models   # copy models/yolo11n_320.onnx here
```

## Usage
```bash
# photo -> PC   (start `python pc_receiver.py` on the PC first)
python3 pi_capture_send.py --host <pc-ip>

# live stream
python3 pi_live_stream.py

# live stream with YOLO detection (~0.5–0.65 s per detection on a Pi 3)
~/yolo-env/bin/python pi_yolo_stream.py --conf 0.4
```
Only one program can use the camera at a time.

## Re-exporting the model (PC)
```bash
python -m venv .venv-yolo
.venv-yolo/Scripts/pip install ultralytics onnx onnxslim
cd models && ../.venv-yolo/Scripts/yolo export model=yolo11n.pt format=onnx imgsz=320
```

Note: Ultralytics YOLO is AGPL-3.0 licensed.
