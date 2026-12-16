"""Builds the two training sets in training/build/ (ignored by git).

  stage1: synthetic images only
  stage2: synthetic images + real photos (training/real, split "train")
  Both are scored on the real photos the model never trains on (split "test").

Run from the project root:  python training/make_dataset.py
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synthetic

SYNTHETIC = {"stage1": 300, "stage2": 150}
REPEAT_REAL = 4  # real photos are few, so show them more often


def build_stage(stage, photos):
    build = HERE / "build" / stage
    shutil.rmtree(build, ignore_errors=True)
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            (build / kind / split).mkdir(parents=True)

    rng = np.random.default_rng(1 if stage == "stage1" else 2)
    for i in range(SYNTHETIC[stage]):
        img, boxes = synthetic.training_image(rng)
        cv2.imwrite(str(build / f"images/train/synthetic_{i:03d}.jpg"), img)
        (build / f"labels/train/synthetic_{i:03d}.txt").write_text(
            synthetic.yolo_lines(boxes, synthetic.SIZE, synthetic.SIZE))

    for photo in photos:
        train = photo["split"] == "train"
        if train and stage == "stage1":
            continue
        source = HERE / "real" / photo["file"]
        h, w = cv2.imread(str(source)).shape[:2]
        text = synthetic.yolo_lines([(0, *b) for b in photo["bolts"]], w, h)
        split = "train" if train else "val"
        for k in range(REPEAT_REAL if train else 1):
            shutil.copy(source, build / f"images/{split}/{source.stem}_{k}.jpg")
            (build / f"labels/{split}/{source.stem}_{k}.txt").write_text(text)

    (build / "data.yaml").write_text(
        f"path: {build.as_posix()}\ntrain: images/train\nval: images/val\nnames: [bolt, tool]\n")
    print("Dataset written to", build)


if __name__ == "__main__":
    all_photos = json.loads((HERE / "real/photos.json").read_text(encoding="utf-8"))
    for name in SYNTHETIC:
        build_stage(name, all_photos)
