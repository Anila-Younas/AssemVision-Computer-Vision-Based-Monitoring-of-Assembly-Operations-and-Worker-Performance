"""Finds the bolts and the tightening order in a video.

Uses the trained model in models/bolt_model.onnx (YOLOv8 exported to ONNX,
classes: 0 = bolt, 1 = tool). It runs on OpenCV, so the app does not need
ultralytics. To use a better model later, train it with the same two classes
(see training/) and replace the file. The camera must not move in the video.
"""
import math
from pathlib import Path

import cv2
import numpy as np

from modules.bolt_check import circle_positions, star_order

MODEL_PATH = Path(__file__).parent.parent / "models" / "bolt_model.onnx"
BOLT, TOOL = 0, 1
INPUT_SIZE = 640
SAMPLES_PER_SECOND = 5   # video frames looked at per second
MIN_SECONDS = 0.6        # the tool must stay this long on a bolt to count


def load_model():
    if not MODEL_PATH.exists():
        raise ValueError(f"Model file not found: {MODEL_PATH}")
    # Read through numpy so that folders with unusual characters also work.
    return cv2.dnn.readNetFromONNX(np.fromfile(MODEL_PATH, np.uint8))


def detect_objects(net, img, confidence=0.35):
    """List of (class, confidence, x1, y1, x2, y2) in pixels of `img`."""
    h, w = img.shape[:2]
    scale = INPUT_SIZE / max(h, w)
    small = cv2.resize(img, (round(w * scale), round(h * scale)))
    canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, np.uint8)
    top, left = (INPUT_SIZE - small.shape[0]) // 2, (INPUT_SIZE - small.shape[1]) // 2
    canvas[top:top + small.shape[0], left:left + small.shape[1]] = small
    net.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True))
    rows = net.forward()[0].T  # each row: centre x, centre y, width, height, one score per class

    classes, scores = rows[:, 4:].argmax(axis=1), rows[:, 4:].max(axis=1)
    found = []
    for cls in (BOLT, TOOL):
        use = (classes == cls) & (scores >= confidence)
        boxes = rows[use, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        for i in np.array(cv2.dnn.NMSBoxes(boxes.tolist(), scores[use].tolist(), confidence, 0.5)).flatten():
            x, y, bw, bh = boxes[i]
            x1, y1 = (x - left) / scale, (y - top) / scale
            found.append((cls, float(scores[use][i]), x1, y1, x1 + bw / scale, y1 + bh / scale))
    return found


def draw_objects(img, objects):
    """Copy of the picture with blue bolt boxes and orange tool boxes."""
    out = img.copy()
    thick = max(2, max(img.shape[:2]) // 400)
    for cls, conf, *box in objects:
        colour, name = ((214, 120, 42), "bolt") if cls == BOLT else ((0, 130, 235), "tool")
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, thick)
        cv2.putText(out, f"{name} {conf:.0%}", (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    thick / 4, colour, max(1, thick // 2), cv2.LINE_AA)
    return out


def _centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def number_bolts(centres):
    """Number the bolts clockwise, starting from the top one."""
    cx, cy = np.mean(centres, axis=0)
    # 0 at the top, growing clockwise. The rounding keeps a bolt that is a hair
    # left of the top in first place instead of last.
    angle = lambda p: round(math.atan2(p[0] - cx, cy - p[1]) % (2 * math.pi) + 0.15, 6) % (2 * math.pi)
    return {i + 1: (float(p[0]), float(p[1])) for i, p in enumerate(sorted(centres, key=angle))}


def order_from_tool_path(positions, tool_path):
    """Bolts in the order the tool stayed on them.

    tool_path: one (x, y) or None per sampled frame.
    """
    points = list(positions.values())
    spacing = min(math.dist(a, b) for i, a in enumerate(points) for b in points[i + 1:])
    needed = max(2, round(MIN_SECONDS * SAMPLES_PER_SECOND))
    order, current, count, missing = [], None, 0, 0
    for tool in tool_path:
        bolt = None
        if tool is not None:
            nearest = min(positions, key=lambda b: math.dist(positions[b], tool))
            if math.dist(positions[nearest], tool) < spacing * 0.4:
                bolt = nearest
        if bolt is None and missing < 1:
            missing += 1  # forgive a single frame where the tool was not seen
            continue
        missing = 0
        if bolt != current:
            current, count = bolt, 0
        if bolt is not None:
            count += 1
            if count == needed and (not order or order[-1] != bolt):
                order.append(bolt)
    return order


def detect_with_trained_model(video_path, num_bolts):
    """Return (positions, order, picture) for a video.

    positions: {bolt_id: (x, y)}, order: [bolt_id, ...] and an annotated frame (BGR).
    """
    net = load_model()
    capture = cv2.VideoCapture(str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    step = max(1, round((fps if 1 <= fps <= 240 else 30) / SAMPLES_PER_SECOND))
    best = {}  # number of bolts seen -> [frames, total confidence, bolts, picture] of the clearest frame
    tool_path, index = [], 0
    while capture.grab():
        if index % step == 0:
            ok, frame = capture.retrieve()
            if not ok:
                break
            objects = detect_objects(net, frame)
            bolts = [o for o in objects if o[0] == BOLT]
            tools = [o for o in objects if o[0] == TOOL]
            confidence = sum(o[1] for o in bolts)
            seen = best.setdefault(len(bolts), [0, -1.0, None, None])
            seen[0] += 1
            if confidence > seen[1]:
                seen[1:] = confidence, bolts, draw_objects(frame, objects)
            tool_path.append(_centre(max(tools, key=lambda o: o[1])[2:]) if tools else None)
        index += 1
    capture.release()
    if not best:
        raise ValueError("This video could not be read.")
    # The tool hides bolts in many frames, so trust the highest number of bolts
    # that was seen in at least 3 frames (one odd frame could be a false find).
    count = max((n for n, seen in best.items() if seen[0] >= 3), default=max(best))
    _, _, bolts, picture = best[count]
    if count != num_bolts:
        raise ValueError(f"The model found {count} bolts, but {num_bolts} were expected. "
                         "Check the number of bolts, or use a clearer video.")
    positions = number_bolts([_centre(o[2:]) for o in bolts])
    return positions, order_from_tool_path(positions, tool_path), picture


def detect_dummy(num_bolts, with_mistake=False):
    """Placeholder: returns a made-up order. It does NOT look at the video."""
    order = star_order(num_bolts)
    if with_mistake:
        order[1], order[2] = order[2], order[1]
    return circle_positions(num_bolts), order
