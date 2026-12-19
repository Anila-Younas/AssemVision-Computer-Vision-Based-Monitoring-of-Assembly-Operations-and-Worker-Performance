"""Run from the project root:  python -m pytest"""
import io
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from db import database
import cv2
import numpy as np

from modules import (bolt_check, bolt_detector, nut_check, nut_monitor, part_ocr, rig_simulator, ring_sealant,
                     sealant_check)

SAMPLES = ROOT / "sample_data"


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSEMVISION_DB", str(tmp_path / "test.db"))


@pytest.mark.parametrize("n", range(4, 13))
def test_star_passes_and_circular_fails(n):
    positions = bolt_check.circle_positions(n)
    assert bolt_check.check_star_pattern(positions, bolt_check.star_order(n))["passed"]
    assert not bolt_check.check_star_pattern(positions, list(range(1, n + 1)))["passed"]


def test_missed_and_repeated_bolts_fail():
    positions = bolt_check.circle_positions(6)
    result = bolt_check.check_star_pattern(positions, [1, 4, 4, 2, 5, 3])
    assert len(result["problems"]) == 2 and not result["bad_steps"]


def test_bolt_csv():
    for name, passed in [("bolts_star_pass.csv", True), ("bolts_circular_fail.csv", False)]:
        positions, order = bolt_check.read_bolt_list(SAMPLES / name)
        assert bolt_check.check_star_pattern(positions, order)["passed"] is passed
    # a blank order means the bolt was missed
    _, order = bolt_check.read_bolt_list(io.StringIO("bolt,x,y,order\n1,0,0,2\n2,1,0,\n3,1,1,1\n4,0,1,3\n"))
    assert order == [3, 1, 4]
    with pytest.raises(ValueError):
        bolt_check.read_bolt_list(io.StringIO("a,b\n1,2\n"))


@pytest.mark.parametrize("video, expected", [
    ("bolts_video_star_pass.webm", [1, 5, 3, 7, 2, 6, 4, 8]),
    ("bolts_video_wrong_fail.webm", [1, 5, 3, 4, 2, 6, 7, 8]),
])
def test_model_reads_order_from_video(video, expected):
    positions, order, _ = bolt_detector.detect_with_trained_model(SAMPLES / video, 8)
    assert order == expected
    assert bolt_check.check_star_pattern(positions, order)["passed"] is ("pass" in video)


@pytest.mark.parametrize("wrong", [6, 7, 9])  # 7 are visible while the tool hides one
def test_model_reports_wrong_bolt_count(wrong):
    with pytest.raises(ValueError, match="found 8 bolts"):
        bolt_detector.detect_with_trained_model(SAMPLES / "bolts_video_star_pass.webm", wrong)


def test_order_from_tool_path():
    positions = {1: (0, 0), 2: (10, 0), 3: (10, 10), 4: (0, 10)}
    path = [None, (0, 0), (0, 1), None, (0, 0), (10, 0), (10, 10), (10, 10), (9, 10), None, None]
    assert bolt_detector.order_from_tool_path(positions, path) == [1, 3]  # 2 was only passed over


@pytest.mark.parametrize("name, colour, closed, thin, gaps, passed", [
    ("sealant_blue_good", "blue", False, 0, 0, True),
    ("sealant_blue_thin", "blue", False, 1, 0, False),
    ("sealant_blue_gap", "blue", False, 0, 1, False),
    ("sealant_white_good", "white", False, 0, 0, True),
    ("sealant_white_thin", "white", False, 1, 0, False),
    ("sealant_blue_loop_good", "blue", True, 0, 0, True),
    ("sealant_blue_loop_open", "blue", True, 0, 0, False),
])
def test_sealant_samples(name, colour, closed, thin, gaps, passed):
    img = sealant_check.load_image((SAMPLES / f"{name}.png").read_bytes())
    r = sealant_check.check_sealant(img, colour, 80 if colour == "blue" else 200, closed_loop=closed)
    assert (r["thin_spots"], r["gaps"], r["passed"]) == (thin, gaps, passed), r["problems"]
    assert 27 <= r["typical"] <= 34  # drawn about 30 px wide


def test_sealant_without_bead():
    img = sealant_check.load_image((SAMPLES / "pinion_4821.png").read_bytes())
    with pytest.raises(ValueError):
        sealant_check.check_sealant(img, "blue", 80)


def test_part_numbers_and_qr():
    assert part_ocr.numbers_match("mt-4821", " MT 4821")
    assert not part_ocr.numbers_match("MT-4821", "MT-7350")
    with pytest.raises(ValueError):
        part_ocr.numbers_match("", "")
    img = sealant_check.load_image((SAMPLES / "part_qr.png").read_bytes())
    assert part_ocr.read_qr(img) == "GBX-2026-00117"


def test_database():
    readings = [rig_simulator.read_sample(t) for t in range(40)]
    database.save_rig_run("FAIL", "run", {}, readings)
    database.link_part("CH1", "Engine", "E1")
    with pytest.raises(ValueError):
        database.link_part("CH2", "Engine", "E1")
    assert list(database.get_checks()["result"]) == ["LINKED", "FAIL"]
    assert len(database.get_part_links()) == 1


def test_old_database_gets_the_new_rig_columns(tmp_path, monkeypatch):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE rig_readings (check_id INTEGER, seconds REAL, rpm REAL, noise_db REAL)")
        conn.execute("INSERT INTO rig_readings VALUES (1, 0, 5, 60)")
    conn.close()
    monkeypatch.setenv("ASSEMVISION_DB", str(path))
    database.save_rig_run("PASS", "run", {}, [rig_simulator.read_sample(1)])
    with sqlite3.connect(path) as conn:
        rows = conn.execute("SELECT gear FROM rig_readings").fetchall()
    conn.close()
    assert rows == [(None,), ("1st gear",)]


def test_rig_names_the_faulty_gear():
    good = [rig_simulator.read_sample(t) for t in range(40)]
    assert rig_simulator.evaluate(good, 82)["passed"]
    bad = [rig_simulator.read_sample(t, faulty_gear="3rd gear") for t in range(40)]
    results = {g["gear"]: g["result"] for g in rig_simulator.evaluate(bad, 82)["gears"]}
    assert results == {"1st gear": "PASS", "2nd gear": "PASS", "3rd gear": "FAIL", "4th gear": "PASS"}
    assert rig_simulator.evaluate(good, 82, seen=["Oil leak"])["problems"] == ["Oil leak"]
    stopped_early = rig_simulator.evaluate(good[:15], 82)
    assert not stopped_early["passed"] and stopped_early["gears"][3]["result"] == "NOT TESTED"


def test_ring_ignores_other_bolts_and_finds_the_empty_place():
    on_ring = [(300 + 200 * np.cos(a), 250 + 140 * np.sin(a)) for a in np.radians(np.arange(10, 370, 30))]
    others = [(620, 400), (30, 30), (300, 250)]
    (_, _), places = nut_check.find_ring(on_ring + others, [30] * 15, 12)
    assert sorted(places.values()) == list(range(12))
    (_, _), places = nut_check.find_ring(on_ring[:4] + on_ring[5:] + others, [30] * 14, 12)
    assert sorted(places.values()) == list(range(11))


def ring_photo(gap):
    img = np.full((500, 600, 3), 170, np.uint8)
    cv2.ellipse(img, (300, 250), (220, 180), 0, gap, 360, (220, 150, 30), 4)
    return img


def test_ring_sealant():
    assert ring_sealant.check_ring(ring_photo(0))["passed"]
    result = ring_sealant.check_ring(ring_photo(40))
    assert not result["passed"] and len(result["gaps"]) == 1
    with pytest.raises(ValueError):
        ring_sealant.check_ring(np.full((200, 200, 3), 170, np.uint8))


FACTORY = SAMPLES / "factory"


@pytest.mark.skipif(not FACTORY.exists(), reason="plant photos are missing")
def test_real_crown_wheel():
    img = cv2.imread(str(FACTORY / "axle_housing_crown_wheel.jpg"))
    assert nut_check.check_nuts(img, 12)["found"] == 12
    gaps = ring_sealant.check_ring(img)["gaps"]
    assert len(gaps) == 1  # the faint part at the top
    # paint over one nut
    cv2.circle(img, (299, 128), 28, (60, 60, 150), -1)
    result = nut_check.check_nuts(img, 12)
    assert result["found"] == 11 and not result["passed"]


# ---------- crown wheel monitor ----------

ORDER = nut_monitor.DEFAULT_ORDER


def tighten_all(steps, **options):
    checker = nut_monitor.SequenceChecker(ORDER, **options)
    return checker, [checker.tighten(s)["status"] for s in steps]


@pytest.mark.parametrize("spindles", [1, 2])
def test_monitor_accepts_the_pattern_from_any_start(spindles):
    for way in (1, -1):
        for shift in range(12):
            turned = [(way * (n - 1) + shift) % 12 + 1 for n in ORDER]
            checker, statuses = tighten_all(nut_monitor.make_steps(turned, spindles), spindles=spindles)
            assert set(statuses) == {"ok"} and checker.result()["passed"]


def test_monitor_flags_the_first_wrong_nut():
    # Creeping round in opposite pairs passed the old check. It must not pass here.
    _, statuses = tighten_all([(1,), (7,), (2,)])
    assert statuses == ["ok", "ok", "wrong"]
    _, statuses = tighten_all([(1,), (2,)])
    assert statuses == ["ok", "wrong"]
    checker, statuses = tighten_all([(1, 7), (2, 8), (4, 10)], spindles=2)
    assert statuses == ["ok", "wrong", "ok"]
    assert checker.log[1]["message"] == "Wrong order: expected nuts 4 + 10, got nuts 2 + 8"


def test_monitor_one_mistake_does_not_set_off_alarms_for_the_rest():
    swapped = [1, 7, 2, 10, 4, 8, 5, 11, 3, 9, 6, 12]  # 4 and 2 changed places
    checker, statuses = tighten_all([(n,) for n in swapped])
    assert statuses[2] == "wrong" and statuses.count("wrong") <= 2
    for mistake in checker.result()["problems"]:  # never "expected nut 8, got nut 8"
        wanted, got = mistake.split(", got ")
        assert got not in wanted.split("expected ")[1].split(" or ")


def test_monitor_fixed_start_rounds_and_skips():
    pairs = nut_monitor.make_steps(ORDER, 2)
    _, statuses = tighten_all([(2, 8)], spindles=2, start_anywhere=False)
    assert statuses == ["wrong"]
    checker, statuses = tighten_all(pairs * 2, spindles=2, rounds=2)
    assert set(statuses) == {"ok"} and checker.finished and checker.result()["passed"]
    checker, _ = tighten_all(pairs, spindles=2, rounds=2)
    assert not checker.result()["passed"]
    checker, statuses = tighten_all(pairs[:5] + pairs[4:5], spindles=2)
    assert statuses[-1] == "again"
    assert checker.result()["problems"] == ["Not tightened: nuts 6 + 12"]


@pytest.mark.parametrize("nuts", [5, 6, 8, 10])
def test_monitor_other_wheels(nuts):
    order = nut_monitor.default_order(nuts)
    checker = nut_monitor.SequenceChecker(order)
    assert {checker.tighten((n,))["status"] for n in order} == {"ok"} and checker.result()["passed"]
    checker = nut_monitor.SequenceChecker(order)
    assert [checker.tighten((n,))["status"] for n in (1, 2)] == ["ok", "wrong"]


def test_monitor_order_text():
    assert nut_monitor.parse_order("1-7-4-10-2-8-5-11-3-9-6-12") == ORDER
    for bad in ("1-7-4", "1-1-4-10-2-8-5-11-3-9-6-12", "one-two"):
        with pytest.raises(ValueError):
            nut_monitor.parse_order(bad)
    with pytest.raises(ValueError):
        nut_monitor.make_steps(list(range(1, 13)), 2)


@pytest.mark.parametrize("video, problems", [
    ("single_correct", []),
    ("single_wrong_order", ["Wrong order: expected nut 4 or nut 10, got nut 2",
                            "Wrong order: expected nut 4 or nut 10, got nut 8"]),
    ("gun_correct", []),
    ("gun_wrong_order", ["Wrong order: expected nuts 4 + 10, got nuts 2 + 8"]),
    ("gun_skipped", ["Wrong order: expected nuts 3 + 9, got nuts 6 + 12", "Not tightened: nuts 3 + 9"]),
])
def test_monitor_on_demo_videos(video, problems):
    if not (SAMPLES / f"crown_wheel_{video}.webm").exists():
        pytest.skip("make the demo videos first: python training/make_gun_videos.py")
    monitor = nut_monitor.WheelMonitor(bolt_detector.load_model(), spindles=1 if "single" in video else 2)
    for now, frame in nut_monitor.video_frames(SAMPLES / f"crown_wheel_{video}.webm", realtime=False):
        monitor.step(frame, now)
    assert monitor.checker.result()["problems"] == problems


@pytest.mark.skipif(not FACTORY.exists(), reason="plant photos are missing")
def test_monitor_single_gun_with_an_arm_in_the_way():
    sys.path.insert(0, str(SAMPLES.parent / "training"))
    import make_gun_videos
    wheel = cv2.imread(str(FACTORY / "axle_housing_crown_wheel.jpg"))
    monitor = nut_monitor.WheelMonitor(bolt_detector.load_model(), spindles=1)
    for i in range(3):
        monitor.step(wheel, i / 10)
    right = wrong = 0
    for nut, place in monitor.nuts.items():
        for side in np.arange(0, 2 * np.pi, np.pi / 4):  # the worker stands anywhere around it
            picture = wheel.copy()
            make_gun_videos.draw_arm(picture, place, 28, side)
            make_gun_videos.draw_gun(picture, [place], 28, handle=side - np.arctan2(0.3, 1.0))
            found = monitor._covered_nut({n: monitor._likeness(picture, n) for n in monitor.nuts}, picture)
            right += found == {nut}
            wrong += found not in (None, {nut})
    assert right >= 0.93 * 96 and wrong <= 4, (right, wrong)


@pytest.mark.skipif(not FACTORY.exists(), reason="plant photos are missing")
def test_monitor_bare_hand_is_not_a_tool():
    sys.path.insert(0, str(SAMPLES.parent / "training"))
    import make_gun_videos
    wheel = cv2.imread(str(FACTORY / "axle_housing_crown_wheel.jpg"))
    counted = {}
    for tool in ("hand", "gun"):
        monitor = nut_monitor.WheelMonitor(bolt_detector.load_model(), spindles=1)
        for i in range(3):
            monitor.step(wheel, i / 10)
        picture, place = wheel.copy(), monitor.nuts[1]
        make_gun_videos.draw_arm(picture, place, 28, 1.2)
        if tool == "hand":
            cv2.line(picture, tuple(map(int, place)), (int(place[0] + 25), int(place[1] + 65)), (140, 175, 220), 60)
        else:
            make_gun_videos.draw_gun(picture, [place], 28, handle=1.2 - np.arctan2(0.3, 1.0))
        counted[tool] = [e["nuts"] for i in range(3, 15) if (e := monitor.step(picture, i / 10)[0])]
    assert counted == {"hand": [], "gun": [[1]]}


@pytest.mark.skipif(not FACTORY.exists(), reason="plant photos are missing")
def test_monitor_ignores_arms_and_notices_the_next_wheel():
    wheel = cv2.imread(str(FACTORY / "axle_housing_crown_wheel.jpg"))
    monitor = nut_monitor.WheelMonitor(bolt_detector.load_model())
    for i in range(3):
        monitor.step(wheel, i / 10)
    nuts = monitor.nuts
    centre = np.mean(list(nuts.values()), axis=0)
    now = 1.0
    for angle in np.arange(0, 2 * np.pi, np.pi / 12):      # an arm reaching in from every side
        for reach in (0.0, 0.6):                           # to the middle, and to the nuts only
            picture, d = wheel.copy(), np.array([np.cos(angle), np.sin(angle)])
            a, b = centre + d * 137 * reach, centre + d * 500
            cv2.line(picture, tuple(map(int, a)), tuple(map(int, b)), (190, 200, 205), 70)
            for _ in range(10):
                now += 0.1
                assert monitor.step(picture, now) == (None, False), (angle, reach)
    assert not monitor.checker.log
    gone = [monitor.step(np.full_like(wheel, 90), now + i / 10)[1] for i in range(1, 100)]
    assert not gone[50] and gone[-1]
