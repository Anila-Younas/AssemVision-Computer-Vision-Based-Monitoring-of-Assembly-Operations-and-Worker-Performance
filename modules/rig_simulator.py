"""Fake gearbox test rig. Stands in for the real rig's PLC, or an ESP32.

The real rig's screen shows RPM, current (AMP), a timer, and buttons for
neutral and gears 1 to 4. Every gear is run at its own RPM.

To use real hardware, replace `read_sample` with code that returns the same
dictionary from real readings. The advice from the plant visit: do not touch the
rig's own control system, read the values separately and send them over Wi-Fi.
"""
import math
import random

GEARS = ["1st gear", "2nd gear", "3rd gear", "4th gear"]
# From the plant video. 300 and 600 are clear in the audio, 1200 and 1500 are not.
DEFAULT_RPM = {"1st gear": 300, "2nd gear": 600, "3rd gear": 1200, "4th gear": 1500}
# What the inspector also looks for, by eye and hand.
OBSERVATIONS = ["Oil leak", "Gear lever rubbing", "Pinhole in the casting"]
SECONDS_PER_GEAR = 10
RPM_TOLERANCE = 0.1  # a gear passes when it gets within 10% of its RPM


def gear_at(seconds):
    """Gear being tested at this time, or None when the test is over."""
    step = int(seconds // SECONDS_PER_GEAR)
    return GEARS[step] if step < len(GEARS) else None


def read_sample(seconds, target_rpm=None, faulty_gear=None):
    """One simulated reading. Speed climbs to the target RPM of the current gear."""
    targets = target_rpm or DEFAULT_RPM
    gear = gear_at(seconds) or GEARS[-1]
    step = GEARS.index(gear)
    before = targets[GEARS[step - 1]] if step else 0
    in_gear = seconds - step * SECONDS_PER_GEAR
    rpm = targets[gear] + (before - targets[gear]) * math.exp(-in_gear) + random.gauss(0, 4)
    noise = 62 + 12 * rpm / max(targets.values()) + random.gauss(0, 0.6)
    amps = 8 + 10 * rpm / max(targets.values()) + random.gauss(0, 0.2)
    if gear == faulty_gear and in_gear > 2:
        noise += 14 + 2 * math.sin(seconds)  # e.g. a damaged tooth in this gear
        amps += 2
    return {"seconds": round(seconds, 1), "gear": gear, "rpm": round(max(rpm, 0), 1),
            "noise_db": round(noise, 1), "amps": round(amps, 1)}


def evaluate(readings, noise_limit, target_rpm=None, seen=()):
    """Judge every gear by itself, so the report says WHERE the fault is.

    seen: problems the inspector noticed, for example ["Oil leak"].
    """
    if not readings:
        raise ValueError("There are no readings yet.")
    targets = target_rpm or DEFAULT_RPM
    gears, problems = [], []
    for gear in GEARS:
        rows = [r for r in readings if r["gear"] == gear]
        if not rows:
            gears.append({"gear": gear, "result": "NOT TESTED"})
            problems.append(f"{gear}: not tested")
            continue
        rpm, noise = max(r["rpm"] for r in rows), max(r["noise_db"] for r in rows)
        wrong = []
        if rpm < targets[gear] * (1 - RPM_TOLERANCE):
            wrong.append(f"reached only {rpm:.0f} of {targets[gear]} RPM")
        if noise > noise_limit:
            wrong.append(f"noise {noise} dB is above {noise_limit} dB")
        gears.append({"gear": gear, "result": "FAIL" if wrong else "PASS",
                      "target_rpm": targets[gear], "max_rpm": rpm, "peak_noise_db": noise,
                      "max_amps": max(r["amps"] for r in rows)})
        problems += [f"{gear}: {w}" for w in wrong]
    problems += list(seen)
    return {"passed": not problems, "problems": problems, "gears": gears,
            "peak_noise_db": max(r["noise_db"] for r in readings), "samples": len(readings)}
