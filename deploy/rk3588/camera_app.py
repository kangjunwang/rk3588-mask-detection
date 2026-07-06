import argparse
import glob
import time
from pathlib import Path

import cv2
import numpy as np
from rknnlite.api import RKNNLite

from board_infer import NAMES, letterbox, postprocess


COLORS = {
    0: (40, 190, 80),
    1: (40, 40, 220),
    2: (30, 170, 240),
}


def open_camera(source, width, height):
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera/source: {source}")
    if width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def list_cameras(max_index=10):
    print("Video device nodes:")
    nodes = sorted(glob.glob("/dev/video*"))
    if nodes:
        for node in nodes:
            print(f"  {node}")
    else:
        print("  none")

    print("OpenCV probe:")
    found = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        
        ok = cap.isOpened()
        if ok:
            ret, frame = cap.read()
            shape = frame.shape if ret and frame is not None else None
            print(f"  camera {idx}: opened, first_frame={ret}, shape={shape}")
            found.append(idx)
        else:
            print(f"  camera {idx}: unavailable")
        cap.release()
    return found


def draw_panel(frame, fps, detections, conf):
    h, w = frame.shape[:2]
    panel_h = 64
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_h), (28, 28, 28), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    counts = [0, 0, 0]
    for _, _, cls_id in detections:
        if 0 <= cls_id < len(counts):
            counts[cls_id] += 1

    cv2.putText(frame, f"FD-YOLO11n  FPS {fps:5.1f}  CONF {conf:.2f}",
                (16, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
    stat = f"with_mask {counts[0]}   without_mask {counts[1]}   incorrect {counts[2]}"
    cv2.putText(frame, stat, (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 230, 230), 2)


def draw_detections(frame, detections):
    h, w = frame.shape[:2]
    for box, score, cls_id in detections:
        x1, y1, x2, y2 = box.astype(int)
        x1, x2 = int(np.clip(x1, 0, w - 1)), int(np.clip(x2, 0, w - 1))
        y1, y2 = int(np.clip(y1, 0, h - 1)), int(np.clip(y2, 0, h - 1))
        color = COLORS.get(cls_id, (0, 255, 0))
        label = f"{NAMES[cls_id]} {score:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        y_text = max(0, y1 - th - baseline - 4)
        cv2.rectangle(frame, (x1, y_text), (min(w - 1, x1 + tw + 8), y_text + th + baseline + 6), color, -1)
        cv2.putText(frame, label, (x1 + 4, y_text + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)


def infer_frame(rknn, bgr, conf, iou, max_det):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    inp, ratio, pad = letterbox(rgb)
    outputs = rknn.inference(inputs=[np.expand_dims(inp, 0)])
    return postprocess(
        outputs,
        ratio,
        pad,
        conf_thres=conf,
        iou_thres=iou,
        image_shape=bgr.shape,
        max_det=max_det,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="Path to .rknn model.")
    parser.add_argument("--camera", default="11", help="Camera index or video path. Default: 11.")
    parser.add_argument("--list-cameras", action="store_true", help="List usable camera indexes and exit.")
    parser.add_argument("--conf", type=float, default=0.7)
    parser.add_argument("--iou", type=float, default=0.3)
    parser.add_argument("--max-det", type=int, default=100)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--window-width", type=int, default=960)
    parser.add_argument("--window-height", type=int, default=720)
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--save-dir", default="captures")
    parser.add_argument("--headless", action="store_true", help="Run without preview window.")
    args = parser.parse_args()

    if args.list_cameras:
        list_cameras()
        return
    if not args.model:
        parser.error("--model is required unless --list-cameras is used")

    source = int(args.camera) if args.camera.isdigit() else args.camera
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    rknn = RKNNLite()
    if rknn.load_rknn(args.model) != 0:
        raise RuntimeError(f"Failed to load RKNN model: {args.model}")
    if rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2) != 0:
        raise RuntimeError("Failed to init RKNN runtime.")

    cap = None
    fps = 0.0
    last_time = time.perf_counter()
    frame_id = 0

    print("Running camera inference. Press q/ESC to quit, s to save a frame.")
    try:
        cap = open_camera(source, args.width, args.height)
        window_name = "FD-YOLO11n RK3588"
        if not args.headless:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            if args.fullscreen:
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            elif args.window_width > 0 and args.window_height > 0:
                cv2.resizeWindow(window_name, args.window_width, args.window_height)
        while True:
            ok, frame = cap.read()
            if not ok:
                print("No frame captured.")
                break

            detections = infer_frame(rknn, frame, args.conf, args.iou, args.max_det)
            now = time.perf_counter()
            inst_fps = 1.0 / max(now - last_time, 1e-6)
            fps = inst_fps if fps == 0.0 else fps * 0.9 + inst_fps * 0.1
            last_time = now

            draw_detections(frame, detections)
            draw_panel(frame, fps, detections, args.conf)

            if args.headless:
                if frame_id % 30 == 0:
                    print(f"frame={frame_id} fps={fps:.1f} detections={len(detections)}")
            else:
                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord("s"):
                    out = save_dir / f"capture_{int(time.time())}.jpg"
                    cv2.imwrite(str(out), frame)
                    print(f"saved: {out.resolve()}")
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            frame_id += 1
    finally:
        if cap is not None:
            cap.release()
        rknn.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
