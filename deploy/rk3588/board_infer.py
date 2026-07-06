import argparse
from pathlib import Path

import cv2
import numpy as np
from rknnlite.api import RKNNLite


NAMES = ["with_mask", "without_mask", "mask_weared_incorrect"]
NUM_CLASSES = len(NAMES)


def letterbox(im, new_shape=(640, 640), color=(114, 114, 114)):
    h, w = im.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (new_shape[1] - nw) / 2, (new_shape[0] - nh) / 2
    im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, r, (left, top)


def nms(boxes, scores, iou_thres=0.45):
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thres]
    return keep


def postprocess(outputs, ratio, pad, conf_thres=0.25, iou_thres=0.45, image_shape=None, max_det=100):
    pred = outputs[0]
    pred = np.squeeze(pred)
    if pred.ndim != 2:
        raise ValueError(f"Unexpected output shape after squeeze: {pred.shape}")
    if pred.shape[0] < pred.shape[1]:
        pred = pred.T
    # Expected YOLO11 export: [8400, 4 + nc], xywh + class scores.
    if pred.shape[1] < 4 + NUM_CLASSES:
        raise ValueError(f"Unexpected YOLO output shape: {pred.shape}")
    pred = pred.astype(np.float32, copy=False)
    boxes_xywh = pred[:, :4]
    cls_scores = pred[:, 4:4 + NUM_CLASSES]
    cls_ids = cls_scores.argmax(axis=1)
    scores = cls_scores.max(axis=1)
    mask = scores >= conf_thres
    boxes_xywh, scores, cls_ids = boxes_xywh[mask], scores[mask], cls_ids[mask]
    if len(boxes_xywh) == 0:
        return []

    boxes = np.zeros_like(boxes_xywh)
    boxes[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
    boxes[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
    boxes[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
    boxes[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2

    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad[0]) / ratio
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad[1]) / ratio

    if image_shape is not None:
        h, w = image_shape[:2]
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w - 1)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h - 1)

    keep = []
    for cls_id in np.unique(cls_ids):
        inds = np.where(cls_ids == cls_id)[0]
        cls_keep = nms(boxes[inds], scores[inds], iou_thres)
        keep.extend(inds[i] for i in cls_keep)
    keep = sorted(keep, key=lambda i: scores[i], reverse=True)[:max_det]
    return [(boxes[i], float(scores[i]), int(cls_ids[i])) for i in keep]


def inspect_yolo_output(outputs, topk=10):
    pred = np.squeeze(outputs[0])
    print(f"raw output shape={pred.shape} dtype={pred.dtype} min={pred.min()} max={pred.max()}")
    if pred.ndim != 2:
        return
    if pred.shape[0] < pred.shape[1]:
        pred = pred.T
    if pred.shape[1] < 4 + NUM_CLASSES:
        print(f"unexpected pred shape after transpose check: {pred.shape}")
        return

    pred = pred.astype(np.float32, copy=False)
    boxes_xywh = pred[:, :4]
    cls_scores = pred[:, 4:4 + NUM_CLASSES]
    cls_ids = cls_scores.argmax(axis=1)
    scores = cls_scores.max(axis=1)
    order = scores.argsort()[::-1][:topk]
    print("top candidates before threshold:")
    for rank, idx in enumerate(order, 1):
        cls_id = int(cls_ids[idx])
        print(
            f"  #{rank}: score={scores[idx]:.6f} class={cls_id}:{NAMES[cls_id]} "
            f"xywh={boxes_xywh[idx].tolist()}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="result.jpg")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--max-det", type=int, default=100)
    ap.add_argument("--inspect-output", action="store_true")
    args = ap.parse_args()

    bgr = cv2.imread(args.image)
    if bgr is None:
        raise FileNotFoundError(args.image)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    inp, ratio, pad = letterbox(rgb)
    inp = np.expand_dims(inp, 0)

    rknn = RKNNLite()
    try:
        if rknn.load_rknn(args.model) != 0:
            raise RuntimeError(f"Failed to load RKNN model: {args.model}")
        if rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2) != 0:
            raise RuntimeError("Failed to init RKNN runtime.")
        outputs = rknn.inference(inputs=[inp])
    finally:
        rknn.release()

    if args.inspect_output:
        inspect_yolo_output(outputs)

    detections = postprocess(
        outputs,
        ratio,
        pad,
        conf_thres=args.conf,
        iou_thres=args.iou,
        image_shape=bgr.shape,
        max_det=args.max_det,
    )
    for box, score, cls_id in detections:
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(bgr, f"{NAMES[cls_id]} {score:.2f}", (x1, max(0, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        print(NAMES[cls_id], score, box.tolist())
    cv2.imwrite(args.out, bgr)
    print(f"saved: {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
