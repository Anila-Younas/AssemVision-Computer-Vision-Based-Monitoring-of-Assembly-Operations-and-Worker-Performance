"""Creates the synthetic test files in this folder.

Run from the project root:  python sample_data/make_samples.py
"""
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
BLUE, WHITE = (190, 90, 20), (245, 245, 245)  # BGR
rng = np.random.default_rng(1)


def metal(h=600, w=900, base=120):
    """Grey plate with a little noise and soft lighting."""
    img = np.full((h, w), base, float) + np.linspace(-15, 15, w) + rng.normal(0, 5, (h, w))
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def bead(name, path, width, colour):
    """Draw a bead along path(t), t in 0..1, with width(t). Width 0 is a gap."""
    img = metal()
    for t in np.linspace(0, 1, 3000):
        if width(t) > 0:
            cv2.circle(img, tuple(int(v) for v in path(t)), int(width(t) / 2), colour, -1, cv2.LINE_AA)
    cv2.imwrite(str(HERE / name), cv2.GaussianBlur(img, (3, 3), 0))


def wave(t):
    return 80 + 740 * t, 300 + 90 * np.sin(2 * np.pi * t)


def loop(t):
    a = 2 * np.pi * t
    return 450 + 320 * np.cos(a), 300 + 200 * np.sin(a)


def part(name, title, number):
    img = metal(400, 700, 165)
    cv2.circle(img, (350, 200), 185, (120, 120, 120), 4, cv2.LINE_AA)
    cv2.putText(img, title, (225, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (70, 70, 70), 2, cv2.LINE_AA)
    cv2.putText(img, number, (205, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.9, (30, 30, 30), 4, cv2.LINE_AA)
    cv2.imwrite(str(HERE / name), img)


def main():
    even = lambda t: 30 + 2 * np.sin(40 * t)
    thin = lambda t: 10 if 0.45 < t < 0.55 else even(t)
    gap = lambda t: 0 if 0.6 < t < 0.66 else even(t)
    bead("sealant_blue_good.png", wave, even, BLUE)
    bead("sealant_blue_thin.png", wave, thin, BLUE)
    bead("sealant_blue_gap.png", wave, gap, BLUE)
    bead("sealant_white_good.png", wave, even, WHITE)
    bead("sealant_white_thin.png", wave, thin, WHITE)
    bead("sealant_blue_loop_good.png", loop, even, BLUE)
    bead("sealant_blue_loop_open.png", loop, gap, BLUE)

    part("crown_wheel_4821.png", "CROWN WHEEL", "MT-4821")
    part("pinion_4821.png", "PINION", "MT-4821")
    part("pinion_7350.png", "PINION", "MT-7350")

    qr = cv2.QRCodeEncoder.create().encode("GBX-2026-00117")
    qr = cv2.copyMakeBorder(qr, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    cv2.imwrite(str(HERE / "part_qr.png"), cv2.resize(qr, None, fx=10, fy=10, interpolation=cv2.INTER_NEAREST))

    a = 2 * np.pi * np.arange(8) / 8
    for name, order in {"bolts_star_pass.csv": [1, 5, 3, 7, 2, 6, 4, 8],
                        "bolts_circular_fail.csv": [1, 2, 3, 4, 5, 6, 7, 8]}.items():
        rows = [f"{i + 1},{200 + 150 * np.sin(a[i]):.0f},{200 - 150 * np.cos(a[i]):.0f},{order.index(i + 1) + 1}"
                for i in range(8)]
        (HERE / name).write_text("bolt,x,y,order\n" + "\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
    print("Sample files written to", HERE)
