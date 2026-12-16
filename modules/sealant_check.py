"""Finds a blue or white sealant bead, measures its width and marks thin spots."""
import cv2
import numpy as np
from skimage.morphology import skeletonize

MAX_SIDE = 1200  # big phone photos are shrunk to this for speed


def load_image(data):
    """Decode uploaded bytes into a BGR image."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("This file could not be read as an image.")
    return img


def find_bead(img, colour, threshold):
    """Binary mask (0/1) of the bead.

    threshold: minimum saturation for a blue bead, minimum brightness for white.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if colour == "blue":
        mask = cv2.inRange(hsv, (90, threshold, 40), (135, 255, 255))
    else:
        mask = cv2.inRange(hsv, (0, 0, threshold), (180, 60, 255))
    mask = cv2.medianBlur(mask, 5)  # removes specks and smooths the edges

    # Drop small blobs that are not part of the bead.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    areas = stats[:, cv2.CC_STAT_AREA]
    if count < 2 or areas[1:].max() < 0.001 * mask.size:
        raise ValueError(f"No {colour} bead found. Try the other colour or move the threshold.")
    keep = [i for i in range(1, count) if areas[i] >= 0.03 * areas[1:].max()]
    mask = np.isin(labels, keep).astype(np.uint8)
    if mask.mean() > 0.5:
        raise ValueError("More than half of the photo was picked up as bead. "
                         "Raise the threshold or use a contrasting background.")
    return mask


def _centre_line(mask, half_width):
    """Skeleton of the bead with side spurs and the rounded ends trimmed off."""
    full = skeletonize(mask.astype(bool)).astype(np.uint8)
    line = full.copy()
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8)
    for _ in range(int(round(half_width * 1.5))):
        neighbours = cv2.filter2D(line, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        line[(line == 1) & (neighbours <= 1)] = 0
    return line if line.any() else full


def _walk(points):
    """Order points along the bead by always stepping to the nearest one left."""
    left = points.astype(float)
    # Start at the point farthest from the middle, which is an end of an open bead.
    i = int(np.argmax(((left - left.mean(axis=0)) ** 2).sum(axis=1)))
    ordered = []
    while len(left):
        here = left[i]
        ordered.append(here)
        left = np.delete(left, i, axis=0)
        if len(left):
            i = int(np.argmin(((left - here) ** 2).sum(axis=1)))
    return np.array(ordered, int)


def _gaps(mask):
    """Shortest line across each break between separate pieces of the bead."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pieces = [c[:, 0, :][:: max(1, len(c) // 400)].astype(float) for c in contours]
    joined, gaps = pieces.pop(0), []
    while pieces:
        best = None
        for k, piece in enumerate(pieces):
            d = ((joined[:, None] - piece[None]) ** 2).sum(axis=2)
            i, j = np.unravel_index(d.argmin(), d.shape)
            if best is None or d[i, j] < best[0]:
                best = (d[i, j], k, joined[i], piece[j])
        _, k, a, b = best
        gaps.append((tuple(int(v) for v in a), tuple(int(v) for v in b)))
        joined = np.vstack([joined, pieces.pop(k)])
    return gaps


def _is_closed_loop(mask):
    """True if the bead encloses an area, not just a pinhole."""
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = [cv2.contourArea(c) for c, h in zip(contours, hierarchy[0]) if h[3] != -1]
    return bool(holes) and max(holes) > 0.01 * mask.size


def check_sealant(img, colour="blue", threshold=80, thin_percent=60,
                  min_width_px=0, closed_loop=False):
    """Measure the bead. A spot is thin when its width is below `thin_percent`
    of the typical (median) width, or below `min_width_px` if that is larger.
    All widths are in pixels of the original photo.
    """
    shrink = min(1.0, MAX_SIDE / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA) if shrink < 1 else img

    mask = find_bead(small, colour, threshold)
    # Pad so that a bead running off the photo is still measured correctly.
    distance = cv2.distanceTransform(
        cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_REPLICATE), cv2.DIST_L2, 5)[1:-1, 1:-1]
    rough = skeletonize(mask.astype(bool))
    line = _centre_line(mask, np.median(distance[rough]))

    points = _walk(np.column_stack(np.nonzero(line)))  # (row, col)
    radius = distance[points[:, 0], points[:, 1]]
    widths = 2 * radius / shrink
    typical = float(np.median(widths))
    limit = max(typical * thin_percent / 100, min_width_px)
    thin = widths < limit

    thin_map = np.zeros_like(mask)
    thin_map[points[thin, 0], points[thin, 1]] = 1
    # Join neighbouring thin points into zones and ignore 1-2 pixel flickers.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(thin_map, np.ones((5, 5), np.uint8)))
    real = {i for i in range(1, count) if (thin_map[labels == i]).sum() >= 3}
    thin &= np.array([labels[r, c] in real for r, c in points], bool)

    gaps = _gaps(mask)
    problems = []
    if gaps:
        problems.append(f"Bead is broken in {len(gaps)} place(s)")
    elif closed_loop and not _is_closed_loop(mask):
        problems.append("Bead does not form a closed loop")
    if real:
        problems.append(f"{len(real)} thin spot(s) below {limit:.0f} px")

    overlay = small.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(overlay, contours, -1, (0, 200, 0), 2)
    for (r, c), rad in zip(points[thin], radius[thin]):
        cv2.circle(overlay, (int(c), int(r)), int(rad) + 2, (0, 0, 255), -1)
    for a, b in gaps:
        cv2.line(overlay, a, b, (0, 0, 255), 6)

    return {
        "passed": not problems,
        "problems": problems,
        "overlay": overlay,
        "widths": widths,
        "limit": float(limit),
        "typical": typical,
        "min": float(widths.min()),
        "max": float(widths.max()),
        "thin_spots": len(real),
        "gaps": len(gaps),
    }
