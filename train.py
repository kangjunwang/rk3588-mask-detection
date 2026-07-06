import argparse
import logging
import os
from pathlib import Path

import ultralytics
import torch
import yaml
from ultralytics import YOLO

from lwm_block import get_layer_channels_from_yolo, register_custom_ultralytics_modules

# Common commands:

# python train.py --ablation baseline --stable --name yolo11n_baseline_stable_rerun






logging.getLogger("ultralytics").setLevel(logging.WARNING)


def on_train_epoch_end(trainer):
    epoch = trainer.epoch + 1
    epochs = trainer.epochs
    loss_items = trainer.label_loss_items(trainer.tloss)
    gpu_mem = f"{torch.cuda.memory_reserved() / 1e9:.2f}G" if torch.cuda.is_available() else "CPU"
    loss_str = "  ".join(f"{k}: {v:.4f}" for k, v in loss_items.items())
    print(f"[Epoch {epoch}/{epochs}]  GPU: {gpu_mem}  {loss_str}")


def on_val_end(validator):
    stats = validator.metrics
    print(
        f"  -> Val  mAP50: {stats.box.map50:.4f}  mAP50-95: {stats.box.map:.4f}  "
        f"P: {stats.box.mp:.4f}  R: {stats.box.mr:.4f}"
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO11n with minimal ablation switches.")
    parser.add_argument(
        "--ablation",
        type=str,
        choices=["baseline", "wavelet", "mamba", "lwm"],
        default="baseline",
        help="Ablation mode.",
    )
    parser.add_argument("--insert-idx", type=int, default=10, help="Insertion index for LWM mode.")
    parser.add_argument(
        "--weights-path",
        type=str,
        default="",
        help="Optional weights path override for baseline, e.g. rtdetr-l.pt.",
    )
    parser.add_argument("--name", type=str, default=None, help="Override run name in runs/.")
    parser.add_argument("--stable", action="store_true", help="Use a conservative/stable training recipe.")
    return parser.parse_args()


def _base_yolo11_yaml_path() -> Path:
    return Path(ultralytics.__file__).resolve().parent / "cfg" / "models" / "11" / "yolo11.yaml"


def _adjust_from_ref(ref, insert_at):
    if isinstance(ref, int):
        return ref + 1 if ref >= insert_at else ref
    if isinstance(ref, list):
        return [x + 1 if isinstance(x, int) and x >= insert_at else x for x in ref]
    return ref


def build_lwm_yaml_for_position(insert_idx: int) -> str:
    """Generate LWM YAML at a specified insertion index (single-index switch only)."""
    cfg = yaml.safe_load(_base_yolo11_yaml_path().read_text(encoding="utf-8"))
    cfg["scale"] = "n"

    base_model = YOLO("yolo11n.pt")
    channels = get_layer_channels_from_yolo(base_model, insert_idx)

    backbone = cfg["backbone"]
    head = cfg["head"]
    b_len = len(backbone)
    all_layers = backbone + head

    if insert_idx < 0 or insert_idx >= len(all_layers):
        raise IndexError(f"insert_idx={insert_idx} out of range [0, {len(all_layers)-1}]")

    insert_at = insert_idx + 1
    all_layers.insert(insert_at, [-1, 1, "LWMBlock", [channels, 0.5, 2.0]])

    for i, layer in enumerate(all_layers):
        if i == insert_at:
            continue
        layer[0] = _adjust_from_ref(layer[0], insert_at)

    if insert_idx < b_len:
        cfg["backbone"] = all_layers[: b_len + 1]
        cfg["head"] = all_layers[b_len + 1 :]
    else:
        cfg["backbone"] = all_layers[:b_len]
        cfg["head"] = all_layers[b_len:]

    out = Path(r"D:\kangkang\mask_detection\models\generated_lwm") / f"yolo11_ablation_lwm_idx{insert_idx}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return str(out)


def build_model_for_ablation(mode_name: str, insert_idx: int, weights_path: str = "") -> YOLO:
    """Build model so custom block is in the actual training graph.

    Runtime Python-layer replacement can be dropped when trainer rebuilds the model.
    YAML-based graph construction avoids that issue.
    """
    if mode_name == "baseline":
        base_weights = weights_path if weights_path else "yolo11n.pt"
        print(f"Ablation mode: baseline (plain {base_weights}).")
        return YOLO(base_weights)

    register_custom_ultralytics_modules()

    if mode_name == "lwm":
        cfg = build_lwm_yaml_for_position(insert_idx)
        model = YOLO(cfg)
        model.load("yolo11n.pt")
        print(f"Ablation mode: lwm, insert_idx={insert_idx}, model built from generated YAML.")
        return model

    yaml_map = {
        "wavelet": r"D:\kangkang\mask_detection\models\yolo11_ablation_wavelet.yaml",
        "mamba": r"D:\kangkang\mask_detection\models\yolo11_ablation_mamba.yaml",
    }
    cfg = yaml_map[mode_name]
    model = YOLO(cfg)
    model.load("yolo11n.pt")
    print(f"Ablation mode: {mode_name}, model built from YAML and loaded pretrained weights.")
    return model


def main():
    args = parse_args()

    print("=" * 60)
    print("Environment Check")
    print("=" * 60)
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU count: {torch.cuda.device_count()}")
    else:
        print("Warning: CUDA not available, using CPU.")
    print("=" * 60)

    data_yaml = r"D:\kangkang\mask_detection\mask_dataset.yaml"
    project_dir = r"D:\kangkang\mask_detection\runs"

    print("\nBuild model...")
    model = build_model_for_ablation(args.ablation, args.insert_idx, args.weights_path)
    if args.name:
        run_name = args.name
    elif args.ablation == "lwm":
        run_name = f"yolo11n_ablation_lwm_idx{args.insert_idx}"
    else:
        run_name = f"yolo11n_ablation_{args.ablation}"

    model.add_callback("on_train_epoch_end", on_train_epoch_end)
    model.add_callback("on_val_end", on_val_end)

    print("\nStart training...")
    print("=" * 60)
    print(
        f"{'Epoch':>10}  {'GPU':>7}  {'box_loss':>9}  {'cls_loss':>9}  {'dfl_loss':>9}  "
        f"{'mAP50':>7}  {'mAP50-95':>9}  {'P':>6}  {'R':>6}"
    )
    print("-" * 100)

    train_kwargs = dict(
        data=data_yaml,
        epochs=100,
        batch=8,
        imgsz=640,
        device=0 if torch.cuda.is_available() else "cpu",
        project=project_dir,
        name=run_name,
        exist_ok=True,
        verbose=False,
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        save=True,
        save_period=10,
        plots=True,
        val=True,
        workers=2,
    )

    if args.stable:
        train_kwargs.update(
            lr0=0.005,
            lrf=0.05,
            hsv_s=0.5,
            hsv_v=0.3,
            translate=0.05,
            scale=0.3,
            mosaic=0.5,
            close_mosaic=15,
            patience=25,
            seed=42,
            deterministic=True,
        )
        print("Stable recipe enabled.")

    model.train(**train_kwargs)

    print("\n" + "=" * 60)
    print("Training finished. Start evaluation...")
    print("=" * 60)

    best_model_path = os.path.join(project_dir, run_name, "weights", "best.pt")
    if os.path.exists(best_model_path):
        best_model = YOLO(best_model_path)
        metrics = best_model.val(data=data_yaml, device=0 if torch.cuda.is_available() else "cpu")
        precision = float(metrics.box.mp)
        recall = float(metrics.box.mr)
        f1 = 2.0 * precision * recall / (precision + recall + 1e-12)

        total_params = sum(p.numel() for p in best_model.model.parameters())
        params_m = total_params / 1e6

        speed = getattr(metrics, "speed", {}) or {}
        pre_ms = float(speed.get("preprocess", 0.0))
        inf_ms = float(speed.get("inference", 0.0))
        post_ms = float(speed.get("postprocess", 0.0))
        total_ms = pre_ms + inf_ms + post_ms
        fps = 1000.0 / total_ms if total_ms > 0 else 0.0

        print("\nEvaluation results:")
        print(f"  mAP50:    {metrics.box.map50:.4f}")
        print(f"  mAP50-95: {metrics.box.map:.4f}")
        print(f"  Precision:{precision:.4f}")
        print(f"  Recall:   {recall:.4f}")

        out_dir = os.path.join(project_dir, run_name)
        os.makedirs(out_dir, exist_ok=True)
        metrics_path = os.path.join(out_dir, "final_eval_metrics.txt")
        with open(metrics_path, "w", encoding="utf-8") as f:
            f.write("Evaluation results:\n")
            f.write(f"mAP50: {metrics.box.map50:.6f}\n")
            f.write(f"mAP50-95: {metrics.box.map:.6f}\n")
            f.write(f"Precision: {precision:.6f}\n")
            f.write(f"Recall: {recall:.6f}\n")
            f.write(f"F1-Score: {f1:.6f}\n")
            f.write(f"Params(M): {params_m:.6f}\n")
            f.write(f"FPS: {fps:.6f}\n")
            f.write(
                "Speed(ms/img): "
                f"preprocess={pre_ms:.6f}, inference={inf_ms:.6f}, postprocess={post_ms:.6f}\n"
            )
        print(f"Saved final metrics to: {metrics_path}")
    else:
        print(f"Best model not found: {best_model_path}")

    print(f"\nOutput dir: {os.path.join(project_dir, run_name)}")


if __name__ == "__main__":
    main()
