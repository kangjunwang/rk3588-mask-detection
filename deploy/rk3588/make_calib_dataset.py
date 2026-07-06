from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
VAL_IMAGES = ROOT / "dataset" / "images" / "val"
ARTIFACTS = ROOT / "deploy" / "rk3588" / "artifacts"
DATASET_TXT = ARTIFACTS / "dataset.txt"


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    images = []
    for suffix in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        images.extend(VAL_IMAGES.glob(suffix))
    images = sorted(images)[:200]
    if not images:
        raise FileNotFoundError(f"No calibration images found in {VAL_IMAGES}")
    DATASET_TXT.write_text("\n".join(str(p) for p in images) + "\n", encoding="utf-8")
    print(f"Wrote {len(images)} images to {DATASET_TXT}")


if __name__ == "__main__":
    main()
