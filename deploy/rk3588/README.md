# FD-YOLO11n RK3588 Deployment

Target model:

`runs/yolo11n_ablation_c3k2v2_neck_llmamba_postconv_hhse_allhwt_hwd17_20wkk_best/weights/best.pt`

Classes:

```text
0: with_mask
1: without_mask
2: mask_weared_incorrect
```

## 1. Export ONNX on PC

Install missing PC packages in the `mask_yolo` environment first:

```powershell
conda activate mask_yolo
pip install onnx onnxruntime onnxsim
```

Then export:

```powershell
cd D:\kangkang\mask_detection
python deploy\rk3588\export_onnx.py
python deploy\rk3588\inspect_onnx.py
```

Output:

`deploy/rk3588/artifacts/fd_yolo11n_hhse.onnx`

## 2. Build RKNN on PC/WSL

Use the RKNN-Toolkit2 version matching the board runtime, preferably the same version as the board manual, such as `2.3.2`.

If WSL Ubuntu is not installed yet, run Windows PowerShell as Administrator:

```powershell
deploy\rk3588\setup_wsl_windows.ps1
```

After reboot and Ubuntu first-time setup, run inside Ubuntu:

```bash
cd /mnt/d/kangkang/mask_detection
bash deploy/rk3588/setup_rknn_toolkit2_ubuntu.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate rknn232
```

Generate calibration list:

```bash
python deploy/rk3588/make_calib_dataset.py
```

Convert:

```bash
python deploy/rk3588/convert_rknn.py
```

Output:

`deploy/rk3588/artifacts/fd_yolo11n_hhse.rknn`

Current converted model in this project:

```text
deploy/rk3588/artifacts/fd_yolo11n_hhse.rknn
```

## 3. Run on ElfBoard 2 RK3588

Copy these files to the board:

```text
fd_yolo11n_hhse.rknn
board_infer.py
camera_app.py
```

Install board-side runtime package for RK3588/aarch64, then run:

```bash
python3 board_infer.py --model fd_yolo11n_hhse.rknn --image test.jpg
```

Single image output:

```bash
python3 board_infer.py --model fd_yolo11n_hhse.rknn --image source_image.png --out result.jpg
```

First board-side smoke test with output diagnostics:

```bash
python3 board_infer.py --model fd_yolo11n_hhse.rknn --image source_image.png --out result.jpg --inspect-output
```

Realtime camera preview:

```bash
python3 camera_app.py --model fd_yolo11n_hhse_fp.rknn
```

For Chinese UI text on Ubuntu Desktop, install Pillow and a Chinese font if needed:

```bash
sudo apt install -y python3-pil fonts-noto-cjk
```

For voice alerts, install one speech backend:

```bash
sudo apt install -y speech-dispatcher
```

If `spd-say` is unavailable or silent, try:

```bash
sudo apt install -y espeak-ng
```

Equivalent explicit command:

```bash
python3 camera_app.py --model fd_yolo11n_hhse_fp.rknn --camera 11 --width 640 --height 480 --conf 0.7 --iou 0.3
```

Resizable preview window:

```bash
python3 camera_app.py --model fd_yolo11n_hhse_fp.rknn --window-width 1280 --window-height 720
```

Fullscreen preview:

```bash
python3 camera_app.py --model fd_yolo11n_hhse_fp.rknn --fullscreen
```

Voice alerts are enabled by default for `未佩戴口罩` and `口罩佩戴不规范`. Disable them with:

```bash
python3 camera_app.py --model fd_yolo11n_hhse_fp.rknn --voice-mode off
```

Change the alert interval:

```bash
python3 camera_app.py --model fd_yolo11n_hhse_fp.rknn --voice-cooldown 5
```

Positive alert for correctly worn masks is off by default. Enable it with:

```bash
python3 camera_app.py --model fd_yolo11n_hhse_fp.rknn --voice-mode all
```

One-command demo:

```bash
chmod +x run_demo.sh
./run_demo.sh
```

Install a desktop launcher for double-click startup:

```bash
chmod +x install_desktop_launcher.sh
./install_desktop_launcher.sh
```

Then double-click `FD-YOLO11n Mask Detection` on the Ubuntu desktop. If Ubuntu marks it as untrusted, right-click the icon and choose `Allow Launching`.

Useful camera checks on the board:

```bash
ls /dev/video*
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video0 --list-formats-ext
```

If the board has no desktop display, run without an OpenCV window:

```bash
python3 camera_app.py --model fd_yolo11n_hhse_fp.rknn --headless
```

Keyboard controls in preview mode:

```text
q / ESC: quit
s: save current annotated frame to captures/
v: switch voice mode
Click the voice button in the preview window to switch voice mode.
```

## Notes

- Keep preprocessing as RGB + letterbox + 640x640.
- RKNN config uses `mean_values=[[0,0,0]]` and `std_values=[[255,255,255]]`, matching YOLO normalized input.
- If RKNN conversion fails on `Slice/Scatter/Transpose/LayerNorm/Conv1D`, the likely cause is the custom Haar DWT/IDWT or LiteMamba branch. Then replace DWT/IDWT with fixed conv/pixel-shuffle style static ops before export.
