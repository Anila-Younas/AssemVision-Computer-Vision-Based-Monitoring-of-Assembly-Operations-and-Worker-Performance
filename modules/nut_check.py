"""Counts the nuts on a crown wheel (or any round cover) in one photo.

The bolt model also finds nuts that belong to other parts in the picture. Here
we keep only the ones that lie together on one ring, and look for empty places.
"""
import math
from itertools import combinations

import cv2
import numpy as np

from modules import bolt_detector

LOW_CONFIDENCE = 0.12  # weak finds are fine, because they must also fit the ring


def _on_ring(ellipse, points):
    """(distance from the ring as a share of its size, angle in degrees) per point."""
    (cx, cy), (w, h), tilt = ellipse
    t = math.radians(tilt)
    d = points - (cx, cy)
    u = (d[:, 0] * math.cos(t) + d[:, 1] * math.sin(t)) / (w / 2)
    v = (-d[:, 0] * math.sin(t) + d[:, 1] * math.cos(t)) / (h / 2)
    return np.abs(np.hypot(u, v) - 1), np.degrees(np.arctan2(v, u)) % 360


def _ring_point(ellipse, angle):
    (cx, cy), (w, h), tilt = ellipse
    t, a = math.radians(tilt), math.radians(angle)
    u, v = w / 2 * math.cos(a), h / 2 * math.sin(a)
    return cx + u * math.cos(t) - v * math.sin(t), cy + u * math.sin(t) + v * math.cos(t)


def find_ring(centres, sizes, expected):
    """Best ring through the points: (ellipse, {place: index of the point}).

    The ring has `expected` evenly spaced places. Places with no nut are left out.
    """
    points = np.array(centres, float)
    size = float(np.median(sizes))
    tries = list(combinations(range(len(points)), 5))
    if len(tries) > 3000:
        rng = np.random.default_rng(0)
        tries = [tries[i] for i in rng.choice(len(tries), 3000, replace=False)]
    best = (0, 0, None, {})
    for pick in tries:
        ellipse = cv2.fitEllipseDirect(points[list(pick)].astype(np.float32))
        short, long = ellipse[1]
        # The camera looks roughly from above, and nuts do not overlap.
        if not (np.isfinite([short, long]).all() and 2 * size < short and long < 2.5 * short):
            continue
        off, angle = _on_ring(ellipse, points)
        near = np.flatnonzero(off < 0.1)
        if len(near) < 5:
            continue
        step = 360 / expected
        turned = np.exp(2j * np.pi * angle[near] / step).mean()  # how well the spacing fits
        start = np.angle(turned) / (2 * np.pi) * step
        places = {}
        for i in near:
            place = round((angle[i] - start) / step)
            if abs(angle[i] - start - place * step) > 0.3 * step:
                continue
            place %= expected
            if place not in places or off[i] < off[places[place]]:
                places[place] = i
        score = (len(places), abs(turned) - off[list(places.values())].mean() if places else 0)
        if score > best[:2]:
            best = (*score, (ellipse, start), places)
    if best[2] is None or len(best[3]) < max(4, expected / 2):
        raise ValueError("No ring of nuts found. Take the photo from above, "
                         "with one part filling most of the picture.")
    return best[2], best[3]


def check_nuts(img, expected=12, net=None):
    """PASS when a nut is found at every place of the ring."""
    net = net if net is not None else bolt_detector.load_model()
    nuts = [o for o in bolt_detector.detect_objects(net, img, LOW_CONFIDENCE)
            if o[0] == bolt_detector.BOLT]
    if len(nuts) < 5:
        raise ValueError("Fewer than 5 nuts found. Move closer to the part.")
    boxes = np.array([o[2:] for o in nuts])
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2
    sizes = (boxes[:, 2:] - boxes[:, :2]).max(axis=1)
    (ellipse, start), places = find_ring(centres, sizes, expected)

    picture = img.copy()
    thick = max(2, max(img.shape[:2]) // 400)
    for i in places.values():
        x1, y1, x2, y2 = boxes[i].astype(int)
        cv2.rectangle(picture, (x1, y1), (x2, y2), (0, 200, 0), thick)
    missing = [p for p in range(expected) if p not in places]
    for p in missing:
        x, y = _ring_point(ellipse, start + p * 360 / expected)
        cv2.circle(picture, (int(x), int(y)), int(np.median(sizes) * 0.7), (0, 0, 255), thick * 2)
    return {
        "passed": not missing,
        "found": len(places),
        "expected": expected,
        "problems": [f"{len(missing)} nut(s) missing or hidden"] if missing else [],
        "picture": picture,
    }
