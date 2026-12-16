"""Fake test rig. Stands in for an ESP32 sending RPM and noise readings.

To use real hardware, replace `read_sample` with code that reads one line from
the ESP32 (e.g. with pyserial) and returns the same dictionary.
"""
import math
import random

TARGET_RPM = 1500


def read_sample(seconds, faulty=False):
    """One reading: speed ramps up over ~8 s, noise rises with speed."""
    rpm = TARGET_RPM * (1 - math.exp(-seconds / 2)) + random.gauss(0, 12)
    noise = 60 + 15 * rpm / TARGET_RPM + random.gauss(0, 0.8)
    if faulty and seconds > 8:
        noise += 12 + 3 * math.sin(seconds)  # e.g. a badly meshed gear pair
    return {"seconds": round(seconds, 1), "rpm": round(max(rpm, 0), 1), "noise_db": round(noise, 1)}


def evaluate(readings, noise_limit):
    """PASS when no reading is louder than the limit."""
    if not readings:
        raise ValueError("There are no readings yet.")
    peak = max(r["noise_db"] for r in readings)
    return {
        "passed": peak <= noise_limit,
        "peak_noise_db": peak,
        "max_rpm": max(r["rpm"] for r in readings),
        "samples": len(readings),
    }
