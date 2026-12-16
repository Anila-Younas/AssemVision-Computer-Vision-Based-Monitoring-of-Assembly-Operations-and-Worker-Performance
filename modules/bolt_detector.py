"""Finds the bolt tightening order in a video.

>>> PLUG YOUR TRAINED MODEL IN HERE <<<
Fill in `detect_with_trained_model` below. Nothing else in the app has to
change, as long as it returns the same two things as `detect_dummy`:

    positions: {bolt_id: (x, y)}   where each bolt is in the picture
    order:     [bolt_id, ...]      bolts in the order they were tightened
"""
from pathlib import Path

from modules.bolt_check import circle_positions, star_order

MODEL_PATH = Path(__file__).parent.parent / "models" / "bolt_model.pt"  # your weights


def detect_with_trained_model(video_path, num_bolts):
    """TODO: replace the `raise` with your Edge Impulse / YOLO model.

    Rough outline for YOLO (pip install ultralytics):

        from ultralytics import YOLO
        model = YOLO(MODEL_PATH)
        capture = cv2.VideoCapture(str(video_path))
        # 1. First clear frame: detect the "bolt" boxes. Their centres are
        #    `positions`. Number them 1..num_bolts.
        # 2. Every few frames: detect the "wrench" (tool) box and find the bolt
        #    nearest to it. If it stays there for ~1 second, append that bolt
        #    to `order` (once).
        return positions, order

    For Edge Impulse, do the same with the `edge_impulse_linux` runner or an
    exported ONNX/TFLite model.
    """
    raise NotImplementedError(
        "No trained model is connected yet. Add it in modules/bolt_detector.py."
    )


def detect_dummy(num_bolts, with_mistake=False):
    """Placeholder: returns a made-up order. It does NOT look at the video."""
    order = star_order(num_bolts)
    if with_mistake:
        order[1], order[2] = order[2], order[1]
    return circle_positions(num_bolts), order
