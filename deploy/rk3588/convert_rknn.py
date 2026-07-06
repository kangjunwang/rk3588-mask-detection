import argparse
from pathlib import Path

from rknn.api import RKNN


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "deploy" / "rk3588" / "artifacts"
ONNX_PATH = ARTIFACTS / "fd_yolo11n_hhse.onnx"
DATASET_TXT = ARTIFACTS / "dataset.txt"
RKNN_OUT = ARTIFACTS / "fd_yolo11n_hhse.rknn"


def check(ret, step):
    if ret != 0:
        raise RuntimeError(f"{step} failed: {ret}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-quant", action="store_true", help="Build a non-quantized RKNN for debugging.")
    parser.add_argument("--out", default=None, help="Optional output .rknn path.")
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else RKNN_OUT
    rknn = RKNN(verbose=False)

    # RK3588 target. Input is RGB uint8 image data normalized to 0-1 by RKNN.
    check(
        rknn.config(
            target_platform="rk3588",
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            optimization_level=3,
        ),
        "config",
    )
    check(rknn.load_onnx(model=str(ONNX_PATH)), "load_onnx")
    check(
        rknn.build(do_quantization=not args.no_quant, dataset=str(DATASET_TXT)),
        "build",
    )
    check(rknn.export_rknn(str(out_path)), "export_rknn")
    rknn.release()
    print(f"RKNN saved to: {out_path}")


if __name__ == "__main__":
    main()
