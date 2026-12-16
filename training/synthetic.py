"""Draws fake bolted plates with a spanner, with perfect labels for free.

Classes: 0 = bolt, 1 = tool (the end of the spanner that sits on the bolt).
"""
import cv2
import numpy as np

SIZE = 640


def _colour(rng, low=30, high=230):
    base = rng.uniform(low, high)
    return np.clip(base + rng.normal(0, rng.choice([5, 45]), 3), 0, 255)


def _texture(rng, colour):
    """Uneven, noisy surface in one colour."""
    img = np.ones((SIZE, SIZE, 3)) * colour
    for cells in (4, 20, 90):
        blotch = cv2.resize(rng.normal(0, 1, (cells, cells)), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
        img += blotch[..., None] * rng.uniform(2, 14)
    img += rng.normal(0, rng.uniform(1, 8), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _hexagon(x, y, r, angle):
    a = angle + np.arange(6) * np.pi / 3
    return np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1).astype(np.int32)


def _shade(colour, factor):
    return tuple(float(v) for v in np.clip(np.asarray(colour) * factor, 0, 255))


def draw_bolt(img, x, y, r, colour, rng):
    """Hex head or nut with washer, side wall, shadow and highlights."""
    angle, light = rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi)
    dx, dy = np.cos(light) * r * 0.25, np.sin(light) * r * 0.25
    cv2.circle(img, (int(x + dx), int(y + dy)), int(r * 1.15), _shade(colour, 0.35), -1, cv2.LINE_AA)
    if rng.random() < 0.6:
        cv2.circle(img, (int(x), int(y)), int(r * 1.25), _shade(colour, rng.uniform(0.6, 1.2)), -1, cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y)), int(r * 1.25), _shade(colour, 0.4), 1, cv2.LINE_AA)
    cv2.fillPoly(img, [_hexagon(x + dx * .5, y + dy * .5, r, angle)], _shade(colour, 0.55), cv2.LINE_AA)
    top = _hexagon(x, y, r, angle)
    cv2.fillPoly(img, [top], _shade(colour, rng.uniform(0.95, 1.3)), cv2.LINE_AA)
    cv2.polylines(img, [top], True, _shade(colour, 0.5), max(1, int(r / 12)), cv2.LINE_AA)
    style = rng.integers(3)
    if style == 0:    # chamfered bolt head
        cv2.circle(img, (int(x), int(y)), int(r * 0.8), _shade(colour, 1.4), max(1, int(r / 12)), cv2.LINE_AA)
    elif style == 1:  # nut with the stud showing
        cv2.circle(img, (int(x), int(y)), int(r * 0.52), _shade(colour, 0.35), -1, cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y)), int(r * 0.42), _shade(colour, 0.9), -1, cv2.LINE_AA)


def draw_tool(img, x, y, r, angle, colour):
    """Ring spanner with its head centred on (x, y). `r` is the bolt radius."""
    end = np.array([x + np.cos(angle) * r * 13, y + np.sin(angle) * r * 13])
    a, b = (int(x), int(y)), tuple(int(v) for v in end)
    cv2.line(img, (a[0] + 4, a[1] + 6), (b[0] + 4, b[1] + 6), _shade(colour, 0.25), int(r * 1.0), cv2.LINE_AA)
    cv2.line(img, a, b, _shade(colour, 0.8), int(r * 1.0), cv2.LINE_AA)
    cv2.line(img, a, b, _shade(colour, 1.2), max(1, int(r * 0.35)), cv2.LINE_AA)
    cv2.circle(img, a, int(r * 1.75), _shade(colour, 0.6), -1, cv2.LINE_AA)
    cv2.circle(img, a, int(r * 1.65), _shade(colour, 1.1), -1, cv2.LINE_AA)
    cv2.fillPoly(img, [_hexagon(x, y, r * 0.95, angle)], _shade(colour, 0.3), cv2.LINE_AA)


def make_plate(rng, num_bolts=None):
    """Background, plate and bolts. Returns image, bolt centres and bolt radius."""
    img = _texture(rng, _colour(rng))
    cx, cy = SIZE / 2 + rng.uniform(-40, 40, 2)
    ring = rng.uniform(120, 215)
    n = num_bolts or int(rng.integers(4, 13))
    r = min(rng.uniform(13, 36), np.pi * ring / n * 0.5)
    plate = _texture(rng, _colour(rng))
    mask = np.zeros((SIZE, SIZE), np.uint8)
    outer = int(ring + r * rng.uniform(1.8, 3))
    if rng.random() < 0.75:
        cv2.circle(mask, (int(cx), int(cy)), outer, 255, -1)
    else:
        cv2.rectangle(mask, (int(cx - outer), int(cy - outer)), (int(cx + outer), int(cy + outer)), 255, -1)
    img[mask > 0] = plate[mask > 0]
    # Things that are round but are not bolts: hub, raised rings, empty holes.
    for _ in range(rng.integers(1, 4)):
        radius = int(rng.uniform(0.15, 0.7) * ring)
        cv2.circle(img, (int(cx), int(cy)), radius, _shade(_colour(rng), 1),
                   -1 if rng.random() < 0.6 else int(rng.integers(2, 8)), cv2.LINE_AA)
    start = rng.uniform(0, 2 * np.pi)
    if rng.random() < 0.4:
        for k in range(n):
            a = start + (k + 0.5) * 2 * np.pi / n
            cv2.circle(img, (int(cx + ring * np.cos(a)), int(cy + ring * np.sin(a))), int(r * 0.5), (15, 15, 15), -1, cv2.LINE_AA)
    colour = _colour(rng, 50, 200)
    centres = []
    for k in range(n):
        a = start + k * 2 * np.pi / n
        x, y = cx + ring * np.cos(a), cy + ring * np.sin(a)
        draw_bolt(img, x, y, r, colour * rng.uniform(0.85, 1.15), rng)
        centres.append((x, y))
    return img, centres, r


def training_image(rng):
    """One image and its labels [(class, x1, y1, x2, y2), ...] in pixels."""
    img, centres, r = make_plate(rng)
    boxes = [(0, x - r, y - r, x + r, y + r) for x, y in centres]
    if rng.random() < 0.6:
        if rng.random() < 0.75:
            k = int(rng.integers(len(centres)))
            x, y = centres[k]
        else:
            k, (x, y) = None, rng.uniform(100, SIZE - 100, 2)
        angle = rng.uniform(0, 2 * np.pi)
        draw_tool(img, x, y, r, angle, _colour(rng, 80, 220))
        # Bolts hidden under the head or the handle are no longer visible.
        along = np.array([np.cos(angle), np.sin(angle)])
        visible = []
        for c, b in zip(centres, boxes):
            d = np.array(c) - (x, y)
            t = np.clip(d @ along, 0, r * 13)
            if np.linalg.norm(d) > 2.2 * r and np.linalg.norm(d - t * along) > r:
                visible.append(b)
        boxes = visible + [(1, x - 1.75 * r, y - 1.75 * r, x + 1.75 * r, y + 1.75 * r)]

    # Look at the plate from an angle.
    src = np.float32([[0, 0], [SIZE, 0], [SIZE, SIZE], [0, SIZE]])
    M = cv2.getPerspectiveTransform(src, src + rng.uniform(-95, 95, (4, 2)).astype(np.float32))
    img = cv2.warpPerspective(img, M, (SIZE, SIZE), borderMode=cv2.BORDER_REPLICATE)
    out = []
    for c, x1, y1, x2, y2 in boxes:
        a = np.linspace(0, 2 * np.pi, 16)
        pts = np.stack([(x1 + x2) / 2 + (x2 - x1) / 2 * np.cos(a), (y1 + y2) / 2 + (y2 - y1) / 2 * np.sin(a)], 1)
        pts = cv2.perspectiveTransform(pts[None].astype(np.float32), M)[0]
        lo, hi = np.clip(pts.min(0), 0, SIZE), np.clip(pts.max(0), 0, SIZE)
        if (hi - lo).min() > 6:
            out.append((c, *lo, *hi))
    shade = cv2.resize(rng.uniform(0.6, 1.3, (3, 3)), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    img = np.clip(img * shade[..., None], 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 2))
    return img, out


def yolo_lines(boxes, w, h):
    return "\n".join(f"{int(c)} {(x1 + x2) / 2 / w:.5f} {(y1 + y2) / 2 / h:.5f} {(x2 - x1) / w:.5f} {(y2 - y1) / h:.5f}"
                     for c, x1, y1, x2, y2 in boxes)
