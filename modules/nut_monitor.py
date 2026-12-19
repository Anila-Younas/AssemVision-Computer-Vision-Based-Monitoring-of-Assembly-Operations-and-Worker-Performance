"""Live check of the crown wheel nuts: are they tightened in the right order?

  SequenceChecker  the rule. Gets "these nuts were tightened" and answers right or wrong.
  WheelMonitor     the eyes. Gets camera frames, finds the nuts and follows the tool.

Both work while the job is going on, so a mistake is reported at once.

The plant uses a gun with TWO spindles that tightens two nuts together, and a
torque wrench (one nut at a time) afterwards. `spindles` says which one is used.
We assume that the two spindles sit on opposite nuts. To be confirmed by Millat.

How the tool is followed: by looking which nuts are covered. The look of the tool
does not matter, so no training pictures of it are needed.
  2 spindles: the two opposite nuts that are covered together.
  1 spindle:  the covered nut at the tip of the tool, farthest from where the arm
              comes into the picture, because the arm can hide other nuts too.
A bare hand that rests on one nut looks the same as a tool to this method.

The camera and the wheel must stay still. Torque cannot be seen by a camera.
"""
import math
import threading
import time

import cv2
import numpy as np

from modules import bolt_check, bolt_detector, nut_check

# Crosswise order for 12 nuts, numbered clockwise. TEMPORARY, until Millat confirms theirs.
DEFAULT_ORDER = [1, 7, 4, 10, 2, 8, 5, 11, 3, 9, 6, 12]

FORGIVE_SECONDS = 0.4     # the tool may be lost for this long without starting again
COVERED_BELOW = 0.8       # likeness to the uncovered nut. Measured: turned nuts 0.88 and up, covered 0.74 and down
WHEEL_GONE_SECONDS = 8.0  # almost no nuts visible for this long: the wheel was taken away
SAMPLES_PER_SECOND = 10
HAND_SHARE = 0.4          # skin colour on a nut. Measured: under a hand 0.65 and up, under a wrench 0.03 and down
BRUSHED_SHARE = 0.06      # skin colour on a nut that a hand only brushes. Measured: 0.09 and up
BRUSHED_ABOVE = 0.5       # likeness of a nut that a hand only brushes. Measured: 0.72 and up, under a wrench 0.36 and down
DIFFERENT = 12            # change of brightness (0 to 255) that counts as "something is there"
GREEN, RED, ORANGE, GREY, BLUE = (60, 180, 60), (40, 40, 230), (0, 150, 255), (190, 190, 190), (214, 120, 42)


# ---------- the rule ----------

def parse_order(text, nuts=12):
    """'1-7-4-10...' to a list. Every nut must be in it exactly once."""
    try:
        order = [int(p) for p in text.replace(",", "-").replace(" ", "-").split("-") if p]
    except ValueError:
        raise ValueError("Write the order as numbers with a dash between them, like 1-7-4-10.") from None
    if sorted(order) != list(range(1, nuts + 1)):
        raise ValueError(f"The order must contain every nut from 1 to {nuts} exactly once.")
    return order


def default_order(nuts):
    """The crosswise order to start from, for any number of nuts."""
    return list(DEFAULT_ORDER) if nuts == len(DEFAULT_ORDER) else bolt_check.star_order(nuts)


def make_steps(order, spindles):
    """Group the order into steps: single nuts, or the two nuts a double gun takes together."""
    if spindles == 1:
        return [(n,) for n in order]
    n = len(order)
    steps = [tuple(order[i:i + 2]) for i in range(0, n, 2)]
    if n % 2 or any((a - b) % n != n // 2 for a, b in steps):
        raise ValueError("With two spindles, the order must be made of opposite pairs, like 1-7, 4-10.")
    return steps


def names(nuts):
    return ("nut " if len(nuts) == 1 else "nuts ") + " + ".join(str(n) for n in sorted(nuts))


class SequenceChecker:
    """Follows one wheel through its tightening steps.

    The nuts have no numbers painted on them, so with `start_anywhere` the worker
    may begin at any nut and go round either way. Only the pattern must be right.
    """

    def __init__(self, order=DEFAULT_ORDER, spindles=1, rounds=1, start_anywhere=True):
        self.n, self.rounds, self.round = len(order), rounds, 1
        steps = make_steps(order, spindles)
        moves = [(1, s) for s in range(self.n)] + [(-1, s) for s in range(self.n)] if start_anywhere else [(1, 0)]
        patterns = {tuple(frozenset((way * (k - 1) + shift) % self.n + 1 for k in step) for step in steps)
                    for way, shift in moves}
        # How many mistakes the worker made so far, if this is the pattern they are following.
        self.patterns = {p: 0 for p in sorted(patterns, key=lambda p: [sorted(s) for s in p])}
        self.done = set()   # nuts tightened in this round
        self.log = []       # one entry per step: {round, nuts, seconds, status, message}

    def _likely(self):
        """The patterns that explain the work so far with the fewest mistakes."""
        return [p for p, mistakes in self.patterns.items() if mistakes == min(self.patterns.values())]

    def _next(self, pattern):
        return next((s for s in pattern if not s <= self.done), None)

    def expected(self):
        """The steps that would be right now. Empty before the first nut (any start is fine)."""
        if not self.done and self.round == 1 and len(self.patterns) > 1:
            return []
        return sorted({tuple(sorted(s)) for p in self._likely() if (s := self._next(p))})

    @property
    def finished(self):
        return self.round == self.rounds and len(self.done) == self.n

    def tighten(self, nuts, seconds=0.0):
        """Report tightened nuts. Returns the log entry, status 'ok', 'wrong' or 'again'."""
        nuts = frozenset(nuts)
        if len(self.done) == self.n and self.round < self.rounds:
            self.round, self.done = self.round + 1, set()
        if nuts <= self.done:
            status, message = "again", f"{names(nuts).capitalize()} tightened again"
        else:
            starts = {p: 0 for p in self.patterns if self._next(p) == nuts}
            right = any(p in starts for p in self._likely())
            wanted = " or ".join(names(s) for s in self.expected()) or "another nut"
            if not self.log and starts:
                self.patterns = starts  # the first nut decides where the pattern begins
            else:
                self.patterns = {p: m + (p not in starts) for p, m in self.patterns.items()}
            if right:
                status, message = "ok", f"{names(nuts).capitalize()} correct"
            else:
                status, message = "wrong", f"Wrong order: expected {wanted}, got {names(nuts)}"
            self.done |= nuts
        entry = {"round": self.round, "nuts": sorted(nuts), "seconds": round(seconds, 1),
                 "status": status, "message": message}
        self.log.append(entry)
        return entry

    def result(self):
        """Verdict for the wheel. Call it when the work has ended."""
        problems = [e["message"] for e in self.log if e["status"] == "wrong"]
        missed = sorted(set(range(1, self.n + 1)) - self.done)
        if missed:
            where = f" in round {self.round}" if self.rounds > 1 else ""
            problems.append(f"Not tightened{where}: {names(missed)}")
        if self.round < self.rounds:
            problems.append(f"Only {self.round} of {self.rounds} rounds were done")
        return {"passed": not problems, "problems": problems, "steps": self.log}


# ---------- the eyes ----------

def _find_nuts(objects, expected):
    """{number: (x, y)} clockwise from the top, or None if not every nut is visible."""
    boxes = np.array([o[2:] for o in objects if o[0] == bolt_detector.BOLT])
    if len(boxes) < 5:
        return None
    centres, sizes = (boxes[:, :2] + boxes[:, 2:]) / 2, (boxes[:, 2:] - boxes[:, :2]).max(axis=1)
    try:
        _, places = nut_check.find_ring(centres, sizes, expected)
    except ValueError:
        return None
    if len(places) < expected:
        return None
    return bolt_detector.number_bolts([tuple(centres[i]) for i in places.values()])


def locate_nuts(img, expected=12, net=None):
    """Position of every nut in one picture. Raises ValueError if some are not visible."""
    net = net if net is not None else bolt_detector.load_model()
    nuts = _find_nuts(bolt_detector.detect_objects(net, img, nut_check.LOW_CONFIDENCE), expected)
    if nuts is None:
        raise ValueError(f"Could not see all {expected} nuts.")
    return nuts


class WheelMonitor:
    """Feed it frames with step(). It looks for a wheel, then follows the tool on it."""

    def __init__(self, net, order=DEFAULT_ORDER, spindles=2, rounds=1, start_anywhere=True, min_seconds=0.6):
        self.net, self.spindles, self.min_seconds = net, spindles, min_seconds
        self.new_checker = lambda: SequenceChecker(order, spindles, rounds, start_anywhere)
        self.reset()

    def reset(self):
        """Forget this wheel and wait for the next one."""
        self.checker, self.nuts = self.new_checker(), None
        self.sightings = 0
        self.target = None            # nuts under the tool now
        self.visits = {}              # nuts: when the tool came, was last there, and the log entry
        self.last_visible = 0.0       # when the wheel itself was last seen

    def step(self, frame, now):
        """Look at one frame taken at `now` (seconds).

        Returns (entry or None, wheel_gone). entry is a new line for the log.
        """
        if self.nuts is None:
            nuts = _find_nuts(bolt_detector.detect_objects(self.net, frame, nut_check.LOW_CONFIDENCE), self.checker.n)
            self.sightings = self.sightings + 1 if nuts else 0
            if self.sightings >= 3:  # the same answer three times, not one lucky frame
                self._remember(frame, nuts, now)
            return None, False

        likeness = {n: self._likeness(frame, n) for n in self.nuts}
        if sum(v >= COVERED_BELOW for v in likeness.values()) >= 3:
            self.last_visible = now
        under = self._covered_pair(likeness) if self.spindles == 2 else self._covered_nut(likeness, frame)
        if under and self._only_a_hand(under, likeness, frame):
            under = None  # placing or feeling a nut by hand is not tightening
        patience = 1.0 if self.checker.finished else WHEEL_GONE_SECONDS
        return self._follow(under, now), now - self.last_visible > patience

    def _remember(self, frame, nuts, now):
        """Keep the place of every nut, and what the metal around it looks like uncovered."""
        self.nuts, self.last_visible = nuts, now
        points = list(nuts.values())
        self.spacing = min(math.dist(a, b) for i, a in enumerate(points) for b in points[i + 1:])
        self.radius = max(4, round(self.spacing * 0.4))
        y, x = np.mgrid[-self.radius:self.radius + 1, -self.radius:self.radius + 1]
        # Only the ring around the nut counts, because the nut itself looks different once it has turned.
        self.mask = (np.hypot(x, y) >= self.spacing * 0.25).astype(np.float32)
        self.mask[np.hypot(x, y) > self.radius] = 0
        self.looks = {n: self._patch(frame, p) for n, p in nuts.items()}
        # The whole empty picture, used to see where an arm comes from.
        self.centre = np.mean(points, axis=0)
        self.ring = float(np.mean([math.dist(p, self.centre) for p in points]))
        self.scale = min(1.0, 400 / max(frame.shape[:2]))
        self.empty = self._small(frame)
        around = np.ones((5, 5), np.uint8)  # forgives a small shake of the camera
        self.darkest, self.brightest = cv2.erode(self.empty, around), cv2.dilate(self.empty, around)
        h, w = self.empty.shape[:2]
        v, u = np.mgrid[0:h, 0:w].astype(np.float32)
        u, v = u / w - 0.5, v / h - 0.5
        self.light_terms = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=-1)

    def _patch(self, frame, point, margin=0):
        side = 2 * (self.radius + margin) + 1
        grey = cv2.cvtColor(cv2.getRectSubPix(frame, (side, side), point), cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(grey, (0, 0), 1.5).astype(np.float32)

    def _likeness(self, frame, nut):
        """1 = looks as it did uncovered, about 0 = something is on it. Allows a small camera shake."""
        area = self._patch(frame, self.nuts[nut], margin=4)
        score = cv2.matchTemplate(area, self.looks[nut], cv2.TM_CCOEFF_NORMED, mask=self.mask)
        return float(np.nan_to_num(score, nan=0, posinf=0, neginf=0).max())

    def _only_a_hand(self, under, likeness, frame):
        """True when the nuts are covered by a bare hand, or only brushed by a hand on another nut."""
        share = max(self._skin(frame, n) for n in under)
        if share > HAND_SHARE:
            return True
        return (share > BRUSHED_SHARE and max(likeness[n] for n in under) > BRUSHED_ABOVE
                and any(self._skin(frame, n) > HAND_SHARE for n in likeness if likeness[n] < COVERED_BELOW))

    def _skin(self, frame, nut):
        """How much of the nut's surroundings is skin coloured, 0 to 1. It cannot see a hand in a glove."""
        side = 2 * self.radius + 1
        hue, colour, light = cv2.split(cv2.cvtColor(cv2.getRectSubPix(frame, (side, side), self.nuts[nut]), cv2.COLOR_BGR2HSV))
        skin = (hue >= 5) & (hue <= 35) & (colour >= 20) & (colour <= 170) & (light >= 60)
        return float(skin.mean())

    def _covered_pair(self, likeness):
        """The two opposite nuts that are covered. None if there are none, or if it is not clear."""
        half = self.checker.n // 2
        pairs = sorted((max(likeness[n], likeness[n + half]), n) for n in range(1, half + 1))
        (best, nut), (second, _) = pairs[:2]
        # When somebody leans over the wheel, several pairs are covered about equally: no answer.
        if best >= COVERED_BELOW or (second < COVERED_BELOW and second - best < 0.2):
            return None
        return frozenset((nut, nut + half))

    def _covered_nut(self, likeness, frame):
        """The nut under a single tool. None if nothing is covered, or if it is not clear."""
        covered = [n for n in likeness if likeness[n] < COVERED_BELOW]
        if len(covered) < 2:
            return frozenset(covered) or None
        if len(covered) > max(4, self.checker.n // 2):
            return None  # somebody leans over the wheel
        entry = self._arm_entry(covered, frame)
        if entry is None:
            return None
        return frozenset((max(covered, key=lambda n: math.dist(self.nuts[n], entry)),))

    def _arm_entry(self, covered, frame):
        """Where the arm that hides these nuts comes from, or None if it cannot be told."""
        small, light = self._small(frame), self.light_terms
        # The light may have changed: fit a smooth change of brightness, ignoring the places that differ most.
        change = np.log((small + 8) / (self.empty + 8)).mean(axis=2)[::6, ::6].ravel()
        terms, keep = light[::6, ::6].reshape(-1, 6), np.ones(change.size, bool)
        for _ in range(6):
            fit = np.linalg.lstsq(terms[keep], change[keep], rcond=None)[0]
            error = np.abs(terms @ fit - change)
            keep = error <= np.quantile(error, 0.6)
        small = small / np.exp(light @ fit.astype(np.float32))[..., None]
        new = (np.maximum(self.darkest - small, small - self.brightest).max(axis=2) > DIFFERENT).astype(np.uint8)
        new = cv2.morphologyEx(new, cv2.MORPH_OPEN, np.ones((3, 3)))
        new = cv2.morphologyEx(new, cv2.MORPH_CLOSE, np.ones((15, 15)))
        _, labels = cv2.connectedComponents(new)
        near = []
        for n in covered:
            x, y = (int(v * self.scale) for v in self.nuts[n])
            near.append(labels[max(0, y - 4):y + 5, max(0, x - 4):x + 5].ravel())
        near = np.concatenate(near)
        near = near[near > 0]
        if not near.size:
            return None
        ys, xs = np.nonzero(labels == np.bincount(near).argmax())
        h, w = labels.shape
        edge = (xs < 3) | (ys < 3) | (xs >= w - 3) | (ys >= h - 3)
        if edge.sum() < 8:  # the arm does not reach the edge of the picture, so take its outer end
            cx, cy = self.centre[0] * self.scale, self.centre[1] * self.scale
            far, ring = np.hypot(xs - cx, ys - cy), self.ring * self.scale
            if far.max() < 1.5 * ring:
                return None
            edge = far >= far.max() - 0.25 * ring
        return float(np.median(xs[edge])) / self.scale, float(np.median(ys[edge])) / self.scale

    def _small(self, frame):
        small = cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(small, (0, 0), 1.2).astype(np.float32)

    def _follow(self, under, now):
        """Count a nut as tightened when the tool has stayed on it long enough."""
        # Short gaps are forgiven, so one bad frame does not start the clock again.
        self.visits = {nuts: v for nuts, v in self.visits.items() if now - v["last"] <= FORGIVE_SECONDS}
        self.target = under
        if under is None:
            return None
        visit = self.visits.setdefault(under, {"since": now, "last": now, "entry": None})
        visit["last"] = now
        stayed = now - visit["since"]
        if visit["entry"] is not None:
            visit["entry"]["seconds"] = round(stayed, 1)  # still on it, so keep counting
        elif stayed >= self.min_seconds - 1e-6:
            visit["entry"] = self.checker.tighten(under, stayed)
            return visit["entry"]
        return None

    def draw(self, frame):
        """The frame with every nut numbered and coloured by its state."""
        out = frame.copy()
        if self.nuts is None:
            return out
        status = {n: e["status"] for e in self.checker.log if e["round"] == self.checker.round
                  and e["status"] != "again" for n in e["nuts"]}
        expected = {n for s in self.checker.expected() for n in s}
        r = int(self.spacing * 0.36)
        for n, (x, y) in self.nuts.items():
            colour = {"ok": GREEN, "wrong": RED}.get(status.get(n), BLUE if n in expected else GREY)
            at = (int(x), int(y))
            cv2.circle(out, at, r, ORANGE if self.target and n in self.target else colour, 3, cv2.LINE_AA)
            cx, cy = np.mean(list(self.nuts.values()), axis=0)
            away = np.array([x - cx, y - cy]) * 1.33 + (cx, cy)
            tx, ty = int(away[0]), int(away[1])
            cv2.circle(out, (tx, ty), 13, colour, -1, cv2.LINE_AA)
            (w, h), _ = cv2.getTextSize(str(n), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.putText(out, str(n), (tx - w // 2, ty + h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        return out


# ---------- where the frames come from ----------

def video_frames(path, realtime=True):
    """(seconds, frame) from a video file. With `realtime` it plays at its normal speed."""
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 240 else 30
        step, index, started = max(1, round(fps / SAMPLES_PER_SECOND)), 0, time.time()
        while capture.grab():
            if index % step == 0:
                ok, frame = capture.retrieve()
                if not ok:
                    break
                if realtime:
                    time.sleep(max(0.0, index / fps - (time.time() - started)))
                yield index / fps, frame
            index += 1
        if index == 0:
            raise ValueError("This video could not be read.")
    finally:
        capture.release()


def camera_frames(source):
    """(seconds, frame) from a camera, always the newest picture.

    source: 0 for the first webcam, or the address of a network camera (rtsp://... or http://...).
    """
    capture = cv2.VideoCapture(int(source) if str(source).strip().isdigit() else str(source).strip())
    if not capture.isOpened():
        capture.release()
        raise ValueError("The camera could not be opened. Check the number or address, "
                         "and that no other program is using it.")
    newest, running = [None, time.time()], threading.Event()
    running.set()

    def read():  # empties the camera's queue, so that a slow check never works on old pictures
        while running.is_set():
            ok, frame = capture.read()
            if ok:
                newest[:] = frame, time.time()
            else:
                time.sleep(0.05)
        capture.release()

    threading.Thread(target=read, daemon=True).start()
    started = time.time()
    try:
        while True:
            (frame, taken), newest[0] = newest, None
            if frame is not None:
                yield taken - started, frame
            elif time.time() - newest[1] > 10:
                raise ValueError("The camera stopped sending pictures.")
            time.sleep(1 / SAMPLES_PER_SECOND / 2)
    finally:
        running.clear()
