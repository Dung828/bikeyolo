# Bike YOLO System

Bike-mounted object detection and monitoring system built around a Raspberry Pi 4 Model B, a USB camera, an ESP32-S3 module, a legacy iPad monitor, a portable USB power bank, and a personal phone hotspot.

## Hardware, OS, Network & Power Targets
- **Compute Node (Raspberry Pi 4 Model B):** Runs **Raspberry Pi OS (64-bit, Debian Trixie)** with Python 3.13 inside `venva` and executes `yolo_usbcam_esp32s3.py` using `yolo26n.onnx` via `onnxruntime`. Provides stronger CPU and memory headroom (such as 2 GB LPDDR4 RAM) and USB 3.0 ports compared to a Pi Zero 2 W, while still benefiting from good airflow/ventilation in a bike mount.
- **ESP32-S3 (`esp32s3.ino`):** Handles ESP32-S3 interface/trigger/sensor behavior alongside the USB camera pipeline.
- **Network / Hotspot (Personal iPhone 17):** Provides mobile hotspot / local IP connectivity for field testing and monitoring; keep traffic lightweight to save phone battery and limit heat.
- **Display / Field Monitor (Legacy iPad on iOS 9):** Connects over the hotspot network as a secondary viewer/status display. Keep any browser UI simple and compatible with older iOS 9 Safari (avoid heavy modern JS bundles or strict newer TLS assumptions).
- **Power Supply (INIU 10,000 mAh, 45 W Power Bank):** Supplies portable USB power (~37 Wh nominal capacity; 45 W max output). Mount securely away from direct sun/heat buildup and monitor runtime and thermals during rides.
- **Outputs:** Saves detection results and recordings into local `detections/` and `videos/` directories.

## Project Structure
- `yolo_usbcam_esp32s3.py` — Main Python entry point for USB camera and ESP32-S3 YOLO processing.
- `esp32s3.ino` — ESP32-S3 firmware sketch.
- `systemd/yolo-usbcam.service` — Template systemd unit for the USB camera service.
- `systemd/yolo-esp32s3.service` — Template systemd unit for the ESP32-S3 service.
- `.gitignore` — Excludes `venva/`, `detections/`, `videos/`, model weights (`*.onnx`, `*.pt`), and local artifacts.

## Workflow & Deployment
1. Edit code in `/home/pi/bikeyolo` using `/home/pi/venva/bin/python` and `/home/pi/bikeyolo/yolo26n.onnx`.
2. Install or update systemd units from `systemd/` into `/etc/systemd/system/`:
   ```bash
   sudo cp systemd/*.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now yolo-usbcam.service yolo-esp32s3.service
