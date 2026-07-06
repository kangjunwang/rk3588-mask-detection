from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lwm_block import register_custom_ultralytics_modules
from ultralytics import YOLO


WEIGHTS = ROOT / "runs" / "yolo11n_ablation_c3k2v2_neck_llmamba_postconv_hhse_allhwt_hwd17_20wkk_best" / "weights" / "best.pt"
ARTIFACTS = ROOT / "deploy" / "rk3588" / "artifacts"
ONNX_OUT = ARTIFACTS / "fd_yolo11n_hhse.onnx"


def main():
    register_custom_ultralytics_modules()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(WEIGHTS))
    print("names:", model.names)
    exported = model.export(
        format="onnx",
        imgsz=640,
        opset=12,
        dynamic=False,
        simplify=True,
        nms=False,
        half=False,
        batch=1,
    )
    exported = Path(exported)
    if exported.resolve() != ONNX_OUT.resolve():
        shutil.copy2(exported, ONNX_OUT)
    print(f"ONNX saved to: {ONNX_OUT}")


if __name__ == "__main__":
    main()
