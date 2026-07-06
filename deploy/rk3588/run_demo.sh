#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-$HOME/.Xauthority}"

python3 -u camera_app.py \
  --model fd_yolo11n_hhse_fp.rknn \
  --camera 11 \
  --width 640 \
  --height 480 \
  --conf 0.7 \
  --iou 0.3 \
  --voice-mode off \
  --voice-cooldown 4 \
  --voice-assets-dir voice_assets \
  --voice-serial-port /dev/ttyUSB0 \
  --voice-serial-baud 9600
