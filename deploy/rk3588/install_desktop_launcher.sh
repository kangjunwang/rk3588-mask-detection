#!/usr/bin/env bash
set -e

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
DESKTOP_DIR="$HOME/Desktop"
APPLICATIONS_DIR="$HOME/.local/share/applications"
LAUNCHER="$DESKTOP_DIR/fd-yolo11n-mask-detection.desktop"
APP_LAUNCHER="$APPLICATIONS_DIR/fd-yolo11n-mask-detection.desktop"
RUN_SCRIPT="$APP_DIR/run_demo.sh"
ICON_PATH="$APP_DIR/fd_yolo11n_icon.svg"

mkdir -p "$DESKTOP_DIR"
mkdir -p "$APPLICATIONS_DIR"

chmod +x "$RUN_SCRIPT"

cat > "$APP_LAUNCHER" <<EOF
[Desktop Entry]
Type=Application
Name=FD-YOLO11n Mask Detection
Comment=Realtime mask wearing detection on RK3588
Exec=bash -lc 'cd "$APP_DIR" && ./run_demo.sh >> /home/elf/fd_yolo11n_demo.log 2>&1'
Icon=$ICON_PATH
Path=$APP_DIR
Terminal=false
Categories=Utility;
StartupNotify=true
StartupWMClass=python3
EOF

cp "$APP_LAUNCHER" "$LAUNCHER"
chmod +x "$LAUNCHER"
chmod +x "$APP_LAUNCHER"

if command -v gio >/dev/null 2>&1; then
  gio set "$LAUNCHER" metadata::trusted true 2>/dev/null || true
fi
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APPLICATIONS_DIR" 2>/dev/null || true
fi

echo "Desktop launcher installed:"
echo "  $LAUNCHER"
echo "  $APP_LAUNCHER"
echo ""
echo "If Ubuntu shows an untrusted launcher warning, right-click the icon and choose Allow Launching."
