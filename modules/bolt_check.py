"""Star (cross) pattern check for bolt tightening order.

`positions` is {bolt_id: (x, y)} and `order` is the list of bolt ids in the
order they were tightened. This checks ORDER only. Torque cannot be seen by a
camera.
"""
import math

import cv2
import numpy as np
import pandas as pd


def circle_positions(n):
    """n bolts evenly spaced on a circle, numbered clockwise from the top."""
    return {
        i + 1: (math.sin(2 * math.pi * i / n), -math.cos(2 * math.pi * i / n))
        for i in range(n)
    }


def star_order(n):
    """A correct star order for bolts 1..n (8 bolts: 1-5-3-7-2-6-4-8)."""
    half = n // 2
    if n % 2:
        return [(i * half) % n + 1 for i in range(n)]
    starts = [*range(0, half, 2), *range(1, half, 2)]
    return [bolt + 1 for s in starts for bolt in (s, s + half)]


def check_star_pattern(positions, order):
    """Return {"passed", "problems", "bad_steps"}.

    Even number of bolts: they must be tightened in opposite pairs
    (1st+2nd opposite, 3rd+4th opposite, ...).
    Odd number: every step must jump to one of the two farthest bolts.
    """
    n = len(positions)
    if n < 4:
        raise ValueError("At least 4 bolts are needed for a star pattern.")
    unknown = [b for b in order if b not in positions]
    if unknown:
        raise ValueError(f"Unknown bolt(s) in the order: {unknown}")

    problems, bad_steps = [], []
    missed = [b for b in positions if b not in order]
    if missed:
        problems.append("Not tightened: " + ", ".join(f"bolt {b}" for b in missed))
    repeated = sorted({b for b in order if order.count(b) > 1}, key=str)
    if repeated:
        problems.append("Tightened more than once: " + ", ".join(f"bolt {b}" for b in repeated))

    # Place of each bolt around the circle (0..n-1), from its angle.
    cx = sum(x for x, _ in positions.values()) / n
    cy = sum(y for _, y in positions.values()) / n
    by_angle = sorted(positions, key=lambda b: math.atan2(positions[b][1] - cy, positions[b][0] - cx))
    place = {b: i for i, b in enumerate(by_angle)}

    first_time = list(dict.fromkeys(order))  # ignore repeats here, reported above
    for i in range(0, len(first_time) - 1, 1 if n % 2 else 2):
        a, b = first_time[i], first_time[i + 1]
        gap = abs(place[a] - place[b])
        if min(gap, n - gap) != n // 2:
            bad_steps.append((a, b))
            problems.append(f"Bolt {a} was followed by bolt {b}, which is not opposite")

    return {"passed": not problems, "problems": problems, "bad_steps": bad_steps}


def read_bolt_list(file):
    """Read a CSV with columns bolt, x, y and optionally order.

    With no `order` column the rows are taken as the tightening order.
    A blank `order` means the bolt was never tightened.
    """
    df = pd.read_csv(file)
    df.columns = [str(c).strip().lower() for c in df.columns]
    if not {"bolt", "x", "y"} <= set(df.columns):
        raise ValueError("The CSV needs the columns: bolt, x, y (and optionally order).")
    if df["bolt"].isna().any() or df["bolt"].duplicated().any():
        raise ValueError("Every row needs its own bolt number.")
    for col in {"x", "y", "order"} & set(df.columns):
        df[col] = pd.to_numeric(df[col])  # raises ValueError on text
    if df[["x", "y"]].isna().any().any():
        raise ValueError("Every bolt needs an x and a y position.")

    positions = {r.bolt: (float(r.x), float(r.y)) for r in df.itertuples()}
    if "order" in df.columns:
        df = df.dropna(subset=["order"])
        if df["order"].duplicated().any():
            raise ValueError("Two bolts have the same order number.")
        df = df.sort_values("order")
    return positions, df["bolt"].tolist()


def draw_bolts(positions, order, bad_steps=(), size=420):
    """RGB picture of the bolts. Tightened bolts are filled and show '#step'."""
    img = np.full((size, size, 3), 255, np.uint8)
    pts = np.array(list(positions.values()), float)
    centre = (pts.min(axis=0) + pts.max(axis=0)) / 2
    scale = (size / 2 - 55) / max(np.ptp(pts, axis=0).max() / 2, 1e-9)
    px = {b: tuple(int(v) for v in (np.array(p) - centre) * scale + size / 2)
          for b, p in positions.items()}

    bad = {tuple(s) for s in bad_steps}
    first_time = list(dict.fromkeys(order))
    for a, b in zip(first_time, first_time[1:]):
        colour = (208, 59, 59) if (a, b) in bad else (190, 190, 190)
        cv2.line(img, px[a], px[b], colour, 3 if (a, b) in bad else 1, cv2.LINE_AA)
    for b, (x, y) in px.items():
        done = b in order
        cv2.circle(img, (x, y), 22, (42, 120, 214) if done else (235, 235, 235), -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), 22, (90, 90, 90), 1, cv2.LINE_AA)
        _centre_text(img, str(b), x, y, 0.6, (255, 255, 255) if done else (60, 60, 60))
        if done:
            _centre_text(img, f"#{order.index(b) + 1}", x, y + 36, 0.5, (60, 60, 60))
    return img


def _centre_text(img, text, x, y, scale, colour):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.putText(img, text, (x - w // 2, y + h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                scale, colour, 2, cv2.LINE_AA)
