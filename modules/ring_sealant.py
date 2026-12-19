"""Checks that a thin blue sealant line goes all the way round a round joint.

On the rear axle housing the line is only a few pixels wide in a photo, too thin
to measure its width well. So this checks for breaks, not for thickness.
"""
import cv2
import numpy as np

from modules.nut_check import _on_ring, _ring_point


def _fit_ring(points, short_side):
    """Ellipse that most of the blue points lie on."""
    rng = np.random.default_rng(0)
    sample = points[rng.choice(len(points), min(len(points), 600), replace=False)]
    best, best_count = None, 0
    for _ in range(1500):
        pick = sample[rng.choice(len(sample), 5, replace=False)].astype(np.float32)
        ellipse = cv2.fitEllipseDirect(pick)
        short, long = ellipse[1]
        if not (np.isfinite([short, long]).all() and 0.2 * short_side < short and long < 2.5 * short):
            continue
        count = (_on_ring(ellipse, sample)[0] < 0.03).sum()
        if count > best_count:
            best, best_count = ellipse, count
    if best is None or best_count < 0.4 * len(sample):
        raise ValueError("No round sealant line found. Crop the photo to one joint, "
                         "or move the colour threshold.")
    near = points[_on_ring(best, points)[0] < 0.03]
    return cv2.fitEllipseDirect(near.astype(np.float32))


def check_ring(img, threshold=45, max_gap=12):
    """PASS when no break is longer than `max_gap` degrees (360 = the full round)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (92, threshold, 80), (125, 255, 255))
    rows, cols = np.nonzero(mask)
    if len(rows) < 50:
        raise ValueError("No blue sealant found. Lower the colour threshold or move closer.")
    points = np.column_stack([cols, rows]).astype(float)
    ellipse = _fit_ring(points, min(img.shape[:2]))

    off, angle = _on_ring(ellipse, points)
    covered = np.zeros(360, bool)
    covered[angle[off < 0.06].astype(int) % 360] = True

    gaps = []  # (first degree, length)
    if covered.any():
        first = int(np.argmax(covered))  # start on sealant, so no gap is cut in two
        length = 0
        for k in range(1, 361):
            if not covered[(first + k) % 360]:
                length += 1
            else:
                if length > max_gap:
                    gaps.append(((first + k - length) % 360, length))
                length = 0

    picture = img.copy()
    thick = max(2, max(img.shape[:2]) // 300)
    for degree in range(360):
        in_gap = any((degree - start) % 360 < length for start, length in gaps)
        colour = (0, 0, 255) if in_gap else (0, 200, 0)
        a, b = _ring_point(ellipse, degree), _ring_point(ellipse, degree + 1)
        cv2.line(picture, tuple(int(v) for v in a), tuple(int(v) for v in b), colour, thick)
    return {
        "passed": not gaps,
        "coverage": 100 * (1 - sum(length for _, length in gaps) / 360),
        "gaps": gaps,
        "problems": [f"Sealant not seen for {length}° of the ring" for _, length in gaps],
        "picture": picture,
    }
