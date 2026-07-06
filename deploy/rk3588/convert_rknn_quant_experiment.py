import argparse
from pathlib import Path

from rknn.api import RKNN


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "deploy" / "rk3588" / "artifacts"
EXPERIMENT_DIR = ARTIFACTS / "quant_experiment"
ONNX_PATH = ARTIFACTS / "fd_yolo11n_hhse.onnx"
DATASET_TXT = ARTIFACTS / "dataset.txt"


def check(ret, step):
    if ret != 0:
        raise RuntimeError(f"{step} failed: {ret}")


def main():
    parser = argparse.ArgumentParser(description="Build isolated INT8 RKNN quantization experiments.")
    parser.add_argument("--onnx", default=str(ONNX_PATH))
    parser.add_argument("--dataset", default=str(DATASET_TXT))
    parser.add_argument("--out", default=None)
    parser.add_argument("--algorithm", choices=("normal", "mmse"), default="mmse")
    parser.add_argument("--method", choices=("channel", "layer"), default="channel")
    parser.add_argument("--dtype", default="w8a8")
    parser.add_argument("--optimization-level", type=int, default=3)
    parser.add_argument("--auto-hybrid", action="store_true", help="Let RKNN keep sensitive layers in higher precision.")
    parser.add_argument("--auto-hybrid-cos-thresh", type=float, default=0.98)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    onnx_path = Path(args.onnx)
    dataset_txt = Path(args.dataset)
    if args.out:
        out_path = Path(args.out)
    else:
        suffix = "_auto_hybrid" if args.auto_hybrid else ""
        out_path = EXPERIMENT_DIR / f"fd_yolo11n_hhse_int8_{args.algorithm}_{args.method}{suffix}.rknn"

    if not onnx_path.exists():
        raise FileNotFoundError(onnx_path)
    if not dataset_txt.exists():
        raise FileNotFoundError(dataset_txt)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rknn = RKNN(verbose=args.verbose)
    check(
        rknn.config(
            target_platform="rk3588",
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            quantized_dtype=args.dtype,
            quantized_algorithm=args.algorithm,
            quantized_method=args.method,
            optimization_level=args.optimization_level,
            auto_hybrid_cos_thresh=args.auto_hybrid_cos_thresh,
        ),
        "config",
    )
    check(rknn.load_onnx(model=str(onnx_path)), "load_onnx")
    check(rknn.build(do_quantization=True, dataset=str(dataset_txt), auto_hybrid=args.auto_hybrid), "build")
    check(rknn.export_rknn(str(out_path)), "export_rknn")
    rknn.release()

    print(f"ONNX: {onnx_path}")
    print(f"Dataset: {dataset_txt}")
    print(f"RKNN saved to: {out_path}")


if __name__ == "__main__":
    main()
