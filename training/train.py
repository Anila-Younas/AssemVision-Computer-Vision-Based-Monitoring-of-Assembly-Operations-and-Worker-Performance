"""Trains the bolt model and exports it to models/bolt_model.onnx.

  pip install -r training/requirements.txt     (use a separate environment)
  python training/make_dataset.py
  python training/train.py                     (about 30 minutes without a GPU)

To continue from weights you already have, skipping stage 1:
  python training/train.py path/to/weights.pt
"""
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "training/build"


def train(weights, stage, epochs, **options):
    YOLO(weights).train(data=str(BUILD / stage / "data.yaml"), epochs=epochs, imgsz=640, batch=16,
                        workers=4, seed=0, project=str(BUILD / "runs"), name=stage, exist_ok=True,
                        plots=False, **options)
    return BUILD / "runs" / stage / "weights"


if __name__ == "__main__":
    weights = sys.argv[1] if len(sys.argv) > 1 else train("yolov8n.pt", "stage1", 5) / "last.pt"
    # last.pt, not best.pt: picking the best epoch on the test photos would flatter the score.
    final = YOLO(train(weights, "stage2", 8, flipud=0.5, close_mosaic=3) / "last.pt")
    scores = final.val(data=str(BUILD / "stage2/data.yaml"), classes=[0], plots=False).results_dict
    print("Score on the real test photos:", scores)
    shutil.copy(final.export(format="onnx", imgsz=640, opset=12), ROOT / "models/bolt_model.onnx")
    print("Saved models/bolt_model.onnx")
