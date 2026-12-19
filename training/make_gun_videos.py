"""Makes the crown wheel demo videos in sample_data/.

The wheel is the real plant photo. The guns and the arm are DRAWN, because we
have no video of the real one working. So these videos test the order logic,
they do not prove that the real gun is recognised.

Run from the project root:  python training/make_gun_videos.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from modules import nut_monitor

FPS = 15
PHOTO = ROOT / "sample_data/factory/axle_housing_crown_wheel.jpg"


def draw_gun(img, heads, r, rng=None, shade=1.0, handle=0.6):
    """Draw a gun seen from above, with one or two round heads of radius r.

    Returns the boxes of the heads: [(x1, y1, x2, y2), ...].
    """
    rng = rng or np.random.default_rng(0)
    heads = [np.asarray(h, float) for h in heads]
    grey = lambda v: tuple(float(np.clip(v * shade + d, 0, 255)) for d in (4, 2, 0))
    middle = np.mean(heads, axis=0)
    p = lambda v: (int(round(v[0])), int(round(v[1])))
    if len(heads) == 2:  # the bar that joins the two motors, and the hook it hangs from
        cv2.line(img, p(heads[0] + (4, 6)), p(heads[1] + (4, 6)), grey(25), int(r * 0.6), cv2.LINE_AA)
        cv2.line(img, p(heads[0]), p(heads[1]), grey(62), int(r * 0.55), cv2.LINE_AA)
        cv2.line(img, p(heads[0]), p(heads[1]), grey(95), max(1, int(r * 0.15)), cv2.LINE_AA)
        cv2.circle(img, p(middle), int(r * 0.35), grey(40), -1, cv2.LINE_AA)
    for k, head in enumerate(heads):
        out = head - middle if len(heads) == 2 else np.array([1.0, 0.3])
        a = np.arctan2(out[1], out[0]) + handle
        d = np.array([np.cos(a), np.sin(a)])
        end = head + d * r * 2.6
        hose = np.array([end, end + d * r * 1.5 + (0, r), end + d * r * 3 + (r, -r), end + d * r * 6])
        cv2.polylines(img, [hose.astype(np.int32)], False, (95, 120, 85), max(2, int(r * 0.3)), cv2.LINE_AA)
        cv2.line(img, p(head + (4, 6)), p(end + (4, 6)), grey(30), int(r * 0.95), cv2.LINE_AA)
        cv2.line(img, p(head), p(end), grey(165), int(r * 0.9), cv2.LINE_AA)
        glove = end - d * r * 0.5
        cv2.ellipse(img, p(glove), (int(r * 0.8), int(r * 0.62)), np.degrees(a), 0, 360, (205, 214, 220), -1, cv2.LINE_AA)
        cv2.circle(img, p(head + (4, 6)), int(r * 1.05), grey(28), -1, cv2.LINE_AA)
        cv2.circle(img, p(head), int(r), grey(120), -1, cv2.LINE_AA)
        cv2.circle(img, p(head - (r * .08, r * .08)), int(r * 0.86), grey(172), -1, cv2.LINE_AA)
        cv2.circle(img, p(head), int(r * 0.5), grey(135), max(1, int(r * 0.08)), cv2.LINE_AA)
        for s in range(4):  # the screws on the motor cover
            b = a + np.pi / 4 + s * np.pi / 2
            cv2.circle(img, p(head + r * 0.68 * np.array([np.cos(b), np.sin(b)])), max(1, int(r * 0.1)), grey(60), -1, cv2.LINE_AA)
    return [(h[0] - r, h[1] - r, h[0] + r, h[1] + r) for h in heads]


def draw_arm(img, head, r, side, colour=(150, 160, 170)):
    """The worker's sleeve, from the gun's handle to outside the picture. `side` is where the worker stands."""
    d = np.array([np.cos(side), np.sin(side)])
    a, b = np.asarray(head) + d * r * 2.2, np.asarray(head) + d * 1500
    cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), tuple(map(float, colour)), int(r * 1.4), cv2.LINE_AA)


def make(name, steps, seconds=1.3):
    wheel = cv2.imread(str(PHOTO))
    if wheel is None:
        raise SystemExit(f"Plant photo not found: {PHOTO}")
    wheel = wheel[:wheel.shape[0] // 2 * 2, :wheel.shape[1] // 2 * 2]
    nuts = nut_monitor.locate_nuts(wheel)
    r = 0.42 * np.hypot(*np.subtract(nuts[1], nuts[2]))
    rng = np.random.default_rng(1)
    out = cv2.VideoWriter(str(ROOT / "sample_data" / name), cv2.VideoWriter_fourcc(*"VP80"), FPS, wheel.shape[1::-1])
    if not out.isOpened():
        raise RuntimeError("This OpenCV build cannot write WebM video.")

    def show(heads=None):
        frame = wheel.copy()
        if heads is not None:
            if len(heads) == 1:  # the worker stands below the picture, a little to the right
                draw_arm(frame, heads[0], r, 1.2)
                draw_gun(frame, heads, r, handle=1.2 - np.arctan2(0.3, 1.0))
            else:
                draw_gun(frame, heads, r)
        out.write(np.clip(frame + rng.normal(0, 1, frame.shape), 0, 255).astype(np.uint8))

    for _ in range(FPS * 2):
        show()
    def turn(nut):  # a tightened nut does not look the same as before
        x, y = nuts[nut]
        turned = cv2.warpAffine(wheel, cv2.getRotationMatrix2D((x, y), rng.uniform(15, 345), 1), wheel.shape[1::-1])
        disc = np.zeros(wheel.shape[:2], np.uint8)
        cv2.circle(disc, (int(x), int(y)), int(r * 0.57), 255, -1)
        wheel[disc > 0] = turned[disc > 0]

    here = None
    for step in steps:
        target = np.array([nuts[n] for n in step], float)
        if here is not None and len(here) == len(target):
            for t in np.linspace(0, 1, 7)[1:-1]:  # lift off and move to the next nuts
                show(here + (target - here) * t)
        for k in range(int(FPS * seconds)):
            show(target + rng.normal(0, 1, target.shape))
            if k == FPS // 2:
                for n in step:
                    turn(n)
        here = target
    for _ in range(FPS):
        show()
    out.release()


if __name__ == "__main__":
    pairs = nut_monitor.make_steps(nut_monitor.DEFAULT_ORDER, 2)
    make("crown_wheel_gun_correct.webm", pairs)
    wrong = pairs.copy()
    wrong[1] = (2, 8)   # creeps to the next pair instead of crossing over
    wrong[2] = (4, 10)
    make("crown_wheel_gun_wrong_order.webm", wrong)
    make("crown_wheel_gun_skipped.webm", pairs[:4] + pairs[5:])  # pair 3+9 forgotten
    singles = nut_monitor.make_steps(nut_monitor.DEFAULT_ORDER, 1)
    make("crown_wheel_single_correct.webm", singles, 1.0)
    singles[2:6] = [(2,), (8,), (4,), (10,)]  # goes on beside nut 1 instead of crossing over
    make("crown_wheel_single_wrong_order.webm", singles, 1.0)
    print("Videos written to sample_data/")
