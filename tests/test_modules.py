"""Run from the project root:  python -m pytest"""
import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from db import database
from modules import bolt_check, bolt_detector, part_ocr, rig_simulator, sealant_check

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
    readings = [rig_simulator.read_sample(t, faulty=True) for t in range(20)]
    assert not rig_simulator.evaluate(readings, 82)["passed"]
    database.save_rig_run("FAIL", "run", {}, readings)
    database.link_part("CH1", "Engine", "E1")
    with pytest.raises(ValueError):
        database.link_part("CH2", "Engine", "E1")
    assert list(database.get_checks()["result"]) == ["LINKED", "FAIL"]
    assert len(database.get_part_links()) == 1
