"""Makes two synthetic demo videos in sample_data/ (a spanner visiting 8 bolts).

Run from the project root:  python training/make_videos.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
import synthetic
from modules.bolt_detector import number_bolts

FPS = 15


def make(name, order, seed):
    rng = np.random.default_rng(seed)
    plate, centres, r = synthetic.make_plate(rng, num_bolts=8)
    bolts = {b: np.array(p) for b, p in number_bolts(centres).items()}
    centre = np.mean(centres, axis=0)
    out = cv2.VideoWriter(str(ROOT / "sample_data" / name), cv2.VideoWriter_fourcc(*"VP80"), FPS,
                          (synthetic.SIZE, synthetic.SIZE))
    if not out.isOpened():
        raise RuntimeError("This OpenCV build cannot write WebM video.")

    def show(tool=None, angle=0.0):
        frame = plate.copy()
        if tool is not None:
            synthetic.draw_tool(frame, *tool, r, angle, (205, 200, 190))
        out.write(frame)

    for _ in range(FPS):
        show()
    here = None
    for b in order:
        target = bolts[b]
        away = np.arctan2(*(target - centre)[::-1])  # the handle points outwards
        if here is not None:
            for t in np.linspace(0, 1, 6)[1:-1]:
                show(here + (target - here) * t, away)
        for k in range(int(FPS * 1.3)):
            show(target, away + 0.45 * np.sin(k / 3))
        here = target
    for _ in range(FPS):
        show()
    out.release()


if __name__ == "__main__":
    make("bolts_video_star_pass.webm", [1, 5, 3, 7, 2, 6, 4, 8], seed=11)
    make("bolts_video_wrong_fail.webm", [1, 5, 3, 4, 2, 6, 7, 8], seed=23)
    print("Videos written to sample_data/")
