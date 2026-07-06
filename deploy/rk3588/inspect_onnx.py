from collections import Counter
from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[2]
ONNX_PATH = ROOT / "deploy" / "rk3588" / "artifacts" / "fd_yolo11n_hhse.onnx"


def shape_of(value):
    dims = value.type.tensor_type.shape.dim
    return [d.dim_value if d.dim_value else d.dim_param for d in dims]


def main():
    model = onnx.load(str(ONNX_PATH))
    onnx.checker.check_model(model)

    print("inputs:")
    for i in model.graph.input:
        print(" ", i.name, shape_of(i))

    print("outputs:")
    for o in model.graph.output:
        print(" ", o.name, shape_of(o))

    counts = Counter(node.op_type for node in model.graph.node)
    print("ops:")
    for op, count in sorted(counts.items()):
        print(f"  {op}: {count}")


if __name__ == "__main__":
    main()
