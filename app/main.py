"""AssemVision demo. Run from the project root:  streamlit run app/main.py"""
import io
import sys
import tempfile
import time
import wave
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from db import database
from modules import (bolt_check, bolt_detector, nut_check, nut_monitor, part_ocr, rig_simulator, ring_sealant,
                     sealant_check)
from modules.plant_guide import STATIONS

PART_TYPES = ["Crown wheel and pinion set", "Rear axle housing", "Gearbox", "Engine", "Front axle",
              "Hydraulic pump", "Radiator", "Air cleaner", "Other"]
FACTORY = Path(__file__).resolve().parent.parent / "sample_data" / "factory"
BLUE, RED = "#2a78d6", "#d03b3b"


# ---------- small helpers ----------

def show_verdict(passed, problems=(), good="PASS", bad="FAIL"):
    if passed:
        st.success(f"**{good}**", icon="✅")
    else:
        st.error(f"**{bad}**" + "".join(f"\n- {p}" for p in problems), icon="❌")


def remember(key, inputs, result):
    """Keep a result on screen across reruns, tied to the inputs it came from."""
    st.session_state[key] = (inputs, result)


def recall(key, inputs):
    """The remembered result, or None if the inputs have changed since."""
    saved_inputs, result = st.session_state.get(key, (None, None))
    return result if saved_inputs == inputs else None


def photo_input(title, key, factory_photos):
    """Upload box, or one of our own plant photos. Returns (name, id, bytes) or None."""
    ready = {name: FACTORY / file for name, file in factory_photos.items() if (FACTORY / file).exists()}
    choice = st.selectbox("Photo", ["Upload my own", *ready], key=f"{key}_pick") if ready else None
    if choice in ready:
        return choice, choice, ready[choice].read_bytes()
    file = st.file_uploader(title, type=["png", "jpg", "jpeg", "bmp"], key=key)
    return (file.name, file.file_id, file.getvalue()) if file else None


def show_picture(img, caption=None, width="stretch"):
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=caption, width=width)


def line_chart(df, x, y, x_title, y_title, limit=None):
    """One line with hover, plus an optional dashed limit line."""
    base = alt.Chart(df).encode(
        x=alt.X(x, type="quantitative", title=x_title),
        y=alt.Y(y, type="quantitative", title=y_title, scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip(x, title=x_title), alt.Tooltip(y, title=y_title, format=".1f")],
    )
    chart = base.mark_line(color=BLUE, strokeWidth=2) + base.mark_point(size=80, opacity=0)
    if limit is not None:
        rule = alt.Chart(pd.DataFrame({"limit": [limit], "label": [f"limit {limit:.0f}"]}))
        chart += rule.mark_rule(color=RED, strokeDash=[6, 4]).encode(y="limit:Q")
        chart += rule.mark_text(align="left", dx=4, dy=-7, color="gray").encode(
            y="limit:Q", x=alt.value(0), text="label")
    st.altair_chart(chart.properties(height=220), width="stretch")


# ---------- assembly line ----------

def line_tab():
    st.subheader("The assembly line, step by step")
    st.caption("From our visit to the Millat tractor assembly plant. Shows what each part is and which check helps there.")
    if not FACTORY.exists():
        st.info("The plant photos are not in this copy of the project.")
    for number, (name, picture, what, risk, check) in enumerate(STATIONS, 1):
        with st.container(border=True):
            left, right = st.columns([1, 2])
            if (FACTORY / picture).exists():
                left.image(str(FACTORY / picture), width="stretch")
            right.markdown(f"#### {number}. {name}\n{what}\n\n**What can go wrong:** {risk}")
            right.markdown(f"**AssemVision:** {check}")


# ---------- crown wheel monitor ----------

SAMPLES = Path(__file__).resolve().parent.parent / "sample_data"
GUN_DEMOS = {2: {"Correct order": "crown_wheel_gun_correct.webm",
                 "Wrong order": "crown_wheel_gun_wrong_order.webm",
                 "Two nuts skipped": "crown_wheel_gun_skipped.webm"},
             1: {"Correct order": "crown_wheel_single_correct.webm",
                 "Wrong order": "crown_wheel_single_wrong_order.webm"}}
GUNS = {"Double gun (2 nuts at once)": 2, "Single gun or torque wrench (1 nut at a time)": 1}


@st.cache_data
def alarm_sound(number):
    """Three short beeps as a WAV file. Streamlit needs every alarm of a run to be a different file."""
    rate = 16000
    beep = np.sin(2 * np.pi * 880 * np.arange(int(rate * 0.18)) / rate)
    sound = np.concatenate([beep, np.zeros(int(rate * 0.1))] * 3 + [np.zeros(number)])
    file = io.BytesIO()
    with wave.open(file, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((sound * 20000).astype(np.int16).tobytes())
    return file.getvalue()


def save_wheel(run):
    """Close the current wheel of a run: verdict, history row, and a place in the results list."""
    checker = run["monitor"].checker
    if not checker.log or run["saved"]:
        return
    run["saved"] = True
    result = checker.result()
    order = ", ".join("+".join(map(str, e["nuts"])) for e in checker.log)
    database.save_check(
        "Crown wheel nuts", "PASS" if result["passed"] else "FAIL",
        f"{run['label']}: " + ("; ".join(result["problems"]) or "all nuts in the right order"),
        {"order": order, "problems": result["problems"], "steps": result["steps"],
         "source": run["label"], "pictures": run["pictures"]})
    st.session_state.setdefault("nut_results", []).insert(
        0, (datetime.now().strftime("%H:%M:%S"), run["label"], result, run.get("last")))


def save_picture(picture):
    folder = Path(database.DEFAULT_PATH).parent / "snapshots"
    folder.mkdir(exist_ok=True)
    path = folder / f"wrong_order_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
    cv2.imwrite(str(path), picture)
    return f"db/snapshots/{path.name}"


def step_table(log):
    return pd.DataFrame([{"Step": i, "Nuts": " + ".join(map(str, e["nuts"])), "Result": e["status"].upper(),
                          "Seconds": e["seconds"]} for i, e in enumerate(log, 1)])


def watch_wheels(frames, run):
    """Show the frames and raise the alarm as soon as something is wrong."""
    monitor = run["monitor"]
    left, right = st.columns([3, 2])
    screen, banner, sound, table = left.empty(), right.empty(), right.empty(), right.empty()
    banner.info("Looking for a wheel with all its nuts visible...")
    found = False
    for now, frame in frames:
        entry, gone = monitor.step(frame, now)
        checker = monitor.checker
        if monitor.nuts and not found:
            found = True
            banner.info("Wheel found. Waiting for the first nut.")
        picture = monitor.draw(frame)
        run["last"] = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
        screen.image(run["last"], width="stretch")
        if entry:
            if entry["status"] == "wrong":
                banner.error(f"**STOP. {entry['message']}**", icon="🚨")
                run["pictures"].append(save_picture(picture))
                run["alarms"] = run.get("alarms", 0) + 1
                sound.audio(alarm_sound(run["alarms"]), format="audio/wav", autoplay=True)
            elif entry["status"] == "again":
                banner.warning(entry["message"])
            else:
                following = " or ".join(nut_monitor.names(s) for s in checker.expected())
                banner.success(f"{entry['message']}." + (f" Next: {following}." if following else ""))
            table.dataframe(step_table(checker.log), hide_index=True, width="stretch")
            if checker.finished:
                save_wheel(run)
        if gone:  # the wheel was taken away, so get ready for the next one
            save_wheel(run)
            monitor.reset()
            run.update(saved=False, pictures=[])
            found = False
            banner.info("Waiting for the next wheel...")


@st.fragment
def monitor_tab():
    st.subheader("Crown wheel nuts: live order check")
    st.caption("Watches the wheel while it is being tightened and raises an alarm at the first wrong nut. "
               "It does not measure torque. The camera must look from above and must not move.")
    state = st.session_state
    if state.get("nut_run"):  # Stop was pressed, or something else on the page was clicked
        save_wheel(state.pop("nut_run"))
        if not state.get("nut_start"):
            st.rerun()  # the whole page, so that the History tab shows it too

    spindles = GUNS[st.radio("Gun", list(GUNS), horizontal=True, key="nut_tool")]
    source = st.radio("Watch", ["Demo video", "My own video", "Camera"], horizontal=True, key="nut_source")
    video = camera = None
    if source == "Demo video":
        demo = st.selectbox("Demo", list(GUN_DEMOS[spindles]), key="nut_demo")
        st.caption("Real wheel photo from the plant, but the gun is drawn on it. Shows how the check works, "
                   "not how well it sees the real gun.")
        label = f"DEMO (drawn gun), {demo}"
    elif source == "My own video":
        video = st.file_uploader("Video", type=["mp4", "mov", "avi", "webm"], key="nut_video")
        label = video.name if video else ""
    else:
        camera = st.text_input("Camera number, or the address of a network camera", "0", key="nut_camera",
                               help="0 is the first webcam. A phone with an IP camera app gives an address like "
                                    "http://192.168.1.5:8080/video")
        label = "Camera"

    with st.expander("Settings"):
        count = st.number_input("Number of nuts", 5, 20, 12, key="nut_number",
                                help="The Millat crown wheel has 12. Change it to try videos of other wheels.")
        text = st.text_input("Required order (temporary, until Millat confirms it)",
                             "-".join(map(str, nut_monitor.default_order(count))), key=f"nut_order_{count}")
        c1, c2 = st.columns(2)
        rounds = c1.number_input("Rounds", 1, 4, 1, key="nut_rounds")
        seconds = c2.slider("Seconds on a nut to count as tightened", 0.3, 3.0, 0.6, 0.1, key="nut_seconds")
        anywhere = st.checkbox("The worker may start at any nut", True, key="nut_anywhere",
                               help="Nuts have no painted numbers, so normally only the pattern matters. "
                                    "Untick it if the job must start at the top nut.")

    start, stop, _ = st.columns([1, 1, 3])
    started = start.button("Start", type="primary", key="nut_start", disabled=source == "My own video" and not video)
    stop.button("Stop", key="nut_stop")
    if started:
        path = None
        try:
            order = nut_monitor.parse_order(text, count)
            monitor = nut_monitor.WheelMonitor(bolt_detector.load_model(), order, spindles, rounds,
                                               anywhere, seconds)
            if camera is not None:
                frames = nut_monitor.camera_frames(camera)
            elif video:
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(video.name).suffix) as file:
                    file.write(video.getvalue())
                path = Path(file.name)
                frames = nut_monitor.video_frames(path)
            else:
                if not (SAMPLES / GUN_DEMOS[spindles][demo]).exists():
                    raise ValueError("The demo videos are not on this computer yet. Make them once with: "
                                     "python training/make_gun_videos.py")
                frames = nut_monitor.video_frames(SAMPLES / GUN_DEMOS[spindles][demo])
            state["nut_run"] = run = {"monitor": monitor, "label": label, "pictures": [], "saved": False}
            try:
                watch_wheels(frames, run)
            finally:
                frames.close()  # lets go of the camera or the file
            save_wheel(state.pop("nut_run"))
            if run["saved"] or monitor.nuts is not None:
                st.rerun()
            st.warning("No wheel with all its nuts visible was found. Film it from above, filling most of the picture.")
        except ValueError as e:
            state.pop("nut_run", None)
            st.error(str(e))
        finally:
            if path:
                path.unlink(missing_ok=True)

    for i, (when, name, result, picture) in enumerate(state.get("nut_results", [])[:5]):
        st.write(f"**{when}** {name}")
        show_verdict(result["passed"], result["problems"])
        if i == 0:
            left, right = st.columns([3, 2])
            left.image(picture, width="stretch", caption="Green = right order, red = wrong, others = not tightened")
            right.dataframe(step_table(result["steps"]), hide_index=True, width="stretch")


# ---------- 1. bolts ----------

def click_bolts(num_bolts, key):
    """Buttons the user presses in tightening order."""
    state = f"{key}_order_{num_bolts}"
    order = st.session_state.setdefault(state, [])
    st.write("Click the bolts in the order they were tightened:")
    for start in range(0, num_bolts, 6):
        for col, bolt in zip(st.columns(6), range(start + 1, min(start + 7, num_bolts + 1))):
            if col.button(f"Bolt {bolt}", key=f"{state}_{bolt}", width="stretch"):
                order.append(bolt)
                st.rerun()
    undo, clear, _ = st.columns([1, 1, 4])
    if undo.button("Undo", key=f"{state}_undo", disabled=not order):
        order.pop()
        st.rerun()
    if clear.button("Clear", key=f"{state}_clear", disabled=not order):
        order.clear()
        st.rerun()
    return bolt_check.circle_positions(num_bolts), list(order)


def bolt_tab():
    st.subheader("Bolt tightening check")
    st.caption("Checks that bolts were tightened in a cross (star) order. "
               "It does not measure torque, which a camera cannot see.")
    source = st.radio("Input", ["Photo: are all nuts there?", "Click bolts", "Upload bolt list (CSV)", "Upload video"],
                      horizontal=True, key="bolt_source")
    positions, order, label = {}, [], source

    if source.startswith("Photo"):
        bolt_photo()
        return
    if source == "Upload bolt list (CSV)":
        st.caption("Columns: bolt, x, y, order. See sample_data/bolts_star_pass.csv.")
        file = st.file_uploader("Bolt list", type="csv", key="bolt_csv")
        if file:
            try:
                positions, order = bolt_check.read_bolt_list(file)
            except ValueError as e:
                st.error(str(e))
            label = file.name
    else:
        num_bolts = st.slider("Number of bolts (the crown wheel has 12)", 4, 16, 12, key="bolt_count")
        if source == "Click bolts":
            positions, order = click_bolts(num_bolts, "click")
        else:
            video = st.file_uploader("Video", type=["mp4", "mov", "avi", "webm"], key="bolt_video")
            if video:
                st.video(video)
                method = st.radio(
                    "Get the bolt order from",
                    ["Trained model", "Me, clicking while I watch", "Dummy detector (demo)"],
                    key="bolt_method")
                if method.startswith("Me"):
                    positions, order = click_bolts(num_bolts, f"video_{video.file_id}")
                    label = video.name
                elif method.startswith("Dummy"):
                    st.warning("The dummy detector makes up an order. It does not look at the video.")
                    mistake = st.checkbox("Simulate a mistake", key="bolt_mistake")
                    positions, order = bolt_detector.detect_dummy(num_bolts, mistake)
                    label = f"DUMMY DETECTOR, {video.name}"
                else:
                    positions, order = run_trained_model(video, num_bolts)
                    label = f"trained model, {video.name}"

    if not positions:
        return
    inputs = (label, positions, order)
    if st.button("Check pattern", type="primary", disabled=not order, key="bolt_run"):
        try:
            result = bolt_check.check_star_pattern(positions, order)
        except ValueError as e:
            st.error(str(e))
            return
        text = "-".join(map(str, order))
        database.save_check(
            "Bolt tightening", "PASS" if result["passed"] else "FAIL",
            f"Order {text} ({label})",
            {"order": order, "problems": result["problems"], "source": label})
        remember("bolt_result", inputs, result)

    result = recall("bolt_result", inputs)
    left, right = st.columns(2)
    left.image(bolt_check.draw_bolts(positions, order, result["bad_steps"] if result else ()),
               caption="Blue = tightened, #n = step number, red line = wrong step")
    with right:
        st.write("**Order:** " + (" → ".join(map(str, order)) or "none yet"))
        if result:
            show_verdict(result["passed"], result["problems"])


def bolt_photo():
    """Are all nuts on the crown wheel (or another round cover)?"""
    st.caption("Looks for one nut at every place of the ring. A photo cannot show the tightening order, "
               "the torque, or whether Loctite was used.")
    photo = photo_input("Photo from above, one part filling the picture", "bolt_photo",
                        {"Plant photo: crown wheel in the axle housing": "axle_housing_crown_wheel.jpg",
                         "Plant photo: the same, seen from the side": "axle_housing_angled.jpg"})
    expected = st.slider("Nuts expected", 5, 16, 12, key="nut_count")
    if not photo:
        return
    name, photo_id, data = photo
    inputs = (photo_id, expected)
    if st.button("Check nuts", type="primary", key="nut_run"):
        try:
            result = nut_check.check_nuts(sealant_check.load_image(data), expected)
        except ValueError as e:
            st.error(str(e))
            return
        database.save_check("Nut count", "PASS" if result["passed"] else "FAIL",
                            f"{name}: {result['found']} of {expected} nuts found",
                            {"photo": name, "found": result["found"], "expected": expected})
        remember("nut_result", inputs, result)
    result = recall("nut_result", inputs)
    if not result:
        st.image(data, width=700)
        return
    show_verdict(result["passed"], result["problems"])
    st.write(f"**Nuts found:** {result['found']} of {expected}")
    show_picture(result["picture"], "Green = nut found, red circle = nothing found here, look again", 700)


def run_trained_model(video, num_bolts):
    """Run the trained model once per video, keep its answer and show what it saw."""
    inputs = (video.file_id, num_bolts)
    if st.button("Run model on video", key="bolt_model"):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = Path(folder) / f"video{Path(video.name).suffix}"
            path.write_bytes(video.getvalue())
            try:
                with st.spinner("Looking for bolts..."):
                    remember("model_output", inputs,
                             bolt_detector.detect_with_trained_model(path, num_bolts))
            except ValueError as e:
                st.error(str(e))
    output = recall("model_output", inputs)
    if not output:
        return {}, []
    positions, order, picture = output
    st.image(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB), width=500, caption="What the model found")
    if not order:
        st.warning("The model found the bolts, but did not see a tool staying on any of them.")
    return positions, order


# ---------- 2. sealant ----------

def sealant_tab():
    st.subheader("Sealant bead check")
    kind = st.radio("Joint", ["Round joint (rear axle housing)", "Other bead (measure width)"],
                    horizontal=True, key="seal_kind")
    if kind.startswith("Round"):
        ring_tab()
        return
    file = st.file_uploader("Photo of the sealant bead", type=["png", "jpg", "jpeg", "bmp"], key="seal_file")
    c1, c2, c3 = st.columns(3)
    colour = c1.radio("Bead colour", ["blue", "white"], horizontal=True, key="seal_colour")
    threshold = c1.slider(
        "Colour threshold", 20, 250, 80 if colour == "blue" else 200, key=f"seal_threshold_{colour}",
        help="Raise it if background is picked up, lower it if parts of the bead are missed.")
    thin_percent = c2.slider("Thin if below this % of the typical width", 20, 95, 60, key="seal_percent")
    min_width = c2.number_input("Smallest allowed width (px, 0 = off)", 0, 1000, 0, key="seal_min",
                                help="Use this to catch a bead that is too thin everywhere.")
    closed = c3.checkbox("Bead should form a closed loop", key="seal_closed")
    if not file:
        st.info("Upload a photo, or try one from the sample_data folder.")
        return

    inputs = (file.file_id, colour, threshold, thin_percent, min_width, closed)
    if st.button("Check bead", type="primary", key="seal_run"):
        try:
            result = sealant_check.check_sealant(
                sealant_check.load_image(file.getvalue()), colour, threshold,
                thin_percent, min_width, closed)
        except ValueError as e:
            st.error(str(e))
            return
        numbers = {k: round(result[k], 1) for k in ("typical", "min", "max", "limit", "thin_spots", "gaps")}
        database.save_check(
            "Sealant bead", "PASS" if result["passed"] else "FAIL",
            f"{file.name}: " + ("; ".join(result["problems"]) or "bead width is even"),
            {"file": file.name, "colour": colour, "problems": result["problems"], **numbers})
        remember("seal_result", inputs, result)

    result = recall("seal_result", inputs)
    if not result:
        st.image(file, width=600)
        return
    show_verdict(result["passed"], result["problems"])
    left, right = st.columns(2)
    left.image(cv2.cvtColor(result["overlay"], cv2.COLOR_BGR2RGB),
               caption="Green = bead outline, red = thin spot or gap")
    with right:
        for col, name in zip(st.columns(3), ("min", "typical", "max")):
            col.metric(f"{name.capitalize()} width", f"{result[name]:.0f} px")
        widths = pd.DataFrame({"position": range(len(result["widths"])), "width": result["widths"]})
        step = max(1, len(widths) // 1000)  # a thin spot is much longer than this step
        st.write("**Width along the bead**")
        line_chart(widths[::step], "position", "width", "Position along bead", "Width (px)", result["limit"])


def ring_tab():
    """Does the thin blue line go all the way round?"""
    st.caption("Looks for places where the blue line is missing or very faint. "
               "Studs, hands and glare can hide the line, so check a red part by eye.")
    photo = photo_input("Photo of one round joint", "ring_photo",
                        {"Plant photo: axle housing from above": "axle_housing_crown_wheel.jpg",
                         "Plant photo: the same, seen from the side": "axle_housing_angled.jpg"})
    c1, c2 = st.columns(2)
    threshold = c1.slider("Colour threshold", 20, 120, 45, key="ring_threshold",
                          help="Lower finds fainter sealant, but also other blue things.")
    max_gap = c2.slider("Longest break allowed (degrees of the circle)", 5, 60, 12, key="ring_gap")
    if not photo:
        return
    name, photo_id, data = photo
    inputs = (photo_id, threshold, max_gap)
    if st.button("Check sealant", type="primary", key="ring_run"):
        try:
            result = ring_sealant.check_ring(sealant_check.load_image(data), threshold, max_gap)
        except ValueError as e:
            st.error(str(e))
            return
        database.save_check("Sealant ring", "PASS" if result["passed"] else "FAIL",
                            f"{name}: " + ("; ".join(result["problems"]) or "the line goes all the way round"),
                            {"photo": name, "coverage_percent": round(result["coverage"], 1),
                             "gaps_degrees": [length for _, length in result["gaps"]]})
        remember("ring_result", inputs, result)
    result = recall("ring_result", inputs)
    if not result:
        st.image(data, width=700)
        return
    show_verdict(result["passed"], result["problems"])
    show_picture(result["picture"], "Green = sealant seen, red = missing or too faint, look again", 700)


# ---------- 3. part IDs ----------

@st.cache_resource(show_spinner="Loading EasyOCR (the first time downloads its models)...")
def ocr_reader():
    return part_ocr.load_reader()


def part_photo(title, key):
    """Upload + OCR + editable number for one part. Returns the number."""
    file = st.file_uploader(f"{title} photo", type=["png", "jpg", "jpeg", "bmp"], key=f"{key}_file")
    if file:
        st.image(file, width=350)
        if st.button("Read number", key=f"{key}_read"):
            try:
                img = sealant_check.load_image(file.getvalue())
                with st.spinner("Reading..."):
                    found = part_ocr.read_numbers(ocr_reader(), img)
            except Exception as e:  # OCR is optional: whatever fails, typing still works
                st.warning(f"OCR failed, please type the number. ({e})")
            else:
                if found:
                    st.session_state[f"{key}_number"] = found[0][0]
                    st.caption("Read: " + ", ".join(f"{t} ({c:.0%})" for t, c in found))
                else:
                    st.warning("No number found, please type it.")
    return st.text_input(f"{title} number (check it, or type it)", key=f"{key}_number")


def part_tab():
    st.subheader("Crown wheel and pinion match")
    st.caption("The two gears are made as a set and carry the same number. In the plant the numbers are "
               "handwritten, and automatic reading often gets them wrong, so always check the number below.")
    left, right = st.columns(2)
    with left:
        crown = part_photo("Crown wheel", "crown")
    with right:
        pinion = part_photo("Pinion", "pinion")

    inputs = (crown, pinion)
    ready = part_ocr.normalise(crown) and part_ocr.normalise(pinion)
    if st.button("Compare", type="primary", disabled=not ready, key="part_run"):
        match = part_ocr.numbers_match(crown, pinion)
        database.save_check("Part ID match", "PASS" if match else "FAIL",
                            f"Crown wheel {crown}, pinion {pinion}: {'match' if match else 'mismatch'}",
                            {"crown_wheel": crown, "pinion": pinion})
        remember("part_result", inputs, match)
    match = recall("part_result", inputs)
    if match is not None:
        show_verdict(match, [f"{crown} is not {pinion}"], good="MATCH", bad="MISMATCH")


# ---------- 4. traceability ----------

def read_qr_upload():
    """Runs when a QR photo is uploaded, before the form below is drawn."""
    file = st.session_state["trace_qr"]
    st.session_state["trace_qr_text"] = ""
    if file:
        try:
            text = part_ocr.read_qr(sealant_check.load_image(file.getvalue()))
        except (ValueError, cv2.error):
            text = ""
        st.session_state["trace_qr_text"] = text
        if text:
            st.session_state["trace_part"] = text


def trace_tab():
    st.subheader("Part traceability")
    qr = st.file_uploader("Photo of the part's QR code (optional)", type=["png", "jpg", "jpeg"],
                          key="trace_qr", on_change=read_qr_upload)
    if qr:
        text = st.session_state.get("trace_qr_text")
        if text:
            st.caption(f"QR code read: {text}")
        else:
            st.warning("No QR code found, please type the number.")

    with st.form("trace_form"):
        c1, c2, c3 = st.columns(3)
        chassis = c1.text_input("Tractor chassis number", key="trace_chassis").strip().upper()
        part_type = c2.selectbox("Part type", PART_TYPES, key="trace_type")
        part = c3.text_input("Part QR / serial number", key="trace_part").strip().upper()
        notes = st.text_input("Notes", key="trace_notes")
        submitted = st.form_submit_button("Link part", type="primary")
    if submitted:
        if not chassis or not part:
            st.error("Chassis number and part number are both needed.")
        else:
            try:
                database.link_part(chassis, part_type, part, notes.strip())
                st.success(f"{part_type} {part} linked to chassis {chassis}.")
            except ValueError as e:
                st.error(str(e))

    links = database.get_part_links()
    search = st.text_input("Search by chassis or part number", key="trace_search").strip()
    if search:
        links = links[links["chassis_number"].str.contains(search, case=False, regex=False)
                      | links["part_number"].str.contains(search, case=False, regex=False)]
    st.dataframe(links, hide_index=True, width="stretch")


# ---------- 5. test rig ----------

def rig_tab():
    st.subheader("Gearbox test rig logger")
    st.caption("SIMULATED data, the real rig is not connected. The rig runs every gear at its own RPM. "
               "Today those readings are not recorded; this is how a record could look.")
    state = st.session_state
    state.setdefault("rig_readings", [])
    state.setdefault("rig_running", False)
    running = state["rig_running"]

    c1, c2, c3 = st.columns(3)
    gearbox = c1.text_input("Gearbox number", key="rig_gearbox", disabled=running).strip().upper()
    limit = c2.slider("Noise limit (dB, made up)", 60, 100, 82, key="rig_limit", disabled=running)
    faulty = c3.selectbox("Simulate a fault in", ["No fault", *rig_simulator.GEARS], key="rig_faulty",
                          disabled=running)
    with st.expander("Target RPM of every gear"):
        st.caption("From the plant video. 3rd and 4th were hard to hear. Confirm all with Millat.")
        targets = {gear: col.number_input(gear, 50, 3000, rpm, 50, key=f"rig_rpm_{gear}", disabled=running)
                   for col, (gear, rpm) in zip(st.columns(4), rig_simulator.DEFAULT_RPM.items())}

    seen = st.multiselect("Seen by the inspector (choose before the test ends)", rig_simulator.OBSERVATIONS,
                          key="rig_seen")

    def stop_and_save():
        state["rig_running"] = False
        result = rig_simulator.evaluate(state["rig_readings"], limit, targets, state["rig_seen"])
        database.save_rig_run(
            "PASS" if result["passed"] else "FAIL",
            f"SIMULATED: gearbox {gearbox or 'without number'}: "
            + ("; ".join(result["problems"]) or "all gears passed"),
            {**result, "gearbox": gearbox, "noise_limit": limit, "simulated": True}, state["rig_readings"])
        state["rig_result"] = (result, limit)

    start, stop, _ = st.columns([1, 1, 3])
    if start.button("Start", type="primary", disabled=running, key="rig_start"):
        state["rig_readings"] = []
        state["rig_started"] = time.time()
        state["rig_running"] = True
        state.pop("rig_result", None)
        st.rerun()
    if stop.button("Stop and save", disabled=not running or not state["rig_readings"], key="rig_stop"):
        stop_and_save()
        st.rerun()

    # Only this fragment reruns every second, not the whole page.
    @st.fragment(run_every=1 if running else None)
    def live():
        readings = state["rig_readings"]
        if state["rig_running"]:
            seconds = time.time() - state["rig_started"]
            if rig_simulator.gear_at(seconds) is None and readings:
                stop_and_save()  # every gear has had its turn
                st.rerun()
            if not readings or seconds - readings[-1]["seconds"] >= 0.8:
                readings.append(rig_simulator.read_sample(
                    seconds, targets, None if faulty == "No fault" else faulty))
                if len(readings) == 1:
                    st.rerun()  # switches the Stop button on
        if not readings:
            st.info("Press Start. The test takes 40 seconds and saves itself.")
            return
        now = readings[-1]
        for col, (name, value) in zip(st.columns(4), {
                "Gear": now["gear"], "RPM": f"{now['rpm']:.0f}",
                "Noise": f"{now['noise_db']:.1f} dB", "Current": f"{now['amps']:.1f} A"}.items()):
            col.metric(name, value)
        a, b = st.columns(2)
        df = pd.DataFrame(readings)
        with a:
            line_chart(df, "seconds", "rpm", "Time (s)", "RPM")
        with b:
            line_chart(df, "seconds", "noise_db", "Time (s)", "Noise (dB)",
                       state["rig_result"][1] if "rig_result" in state else limit)

    live()
    if "rig_result" in state:
        result, _ = state["rig_result"]
        show_verdict(result["passed"], result["problems"])
        st.dataframe(pd.DataFrame(result["gears"]), hide_index=True, width="stretch")


# ---------- 6. history ----------

def history_tab():
    st.subheader("History")
    df = database.get_checks()
    if df.empty:
        st.info("No checks saved yet.")
        return
    c1, c2 = st.columns(2)
    types = c1.multiselect("Check type", sorted(df["check_type"].unique()), key="hist_type")
    results = c2.multiselect("Result", sorted(df["result"].unique()), key="hist_result")
    if types:
        df = df[df["check_type"].isin(types)]
    if results:
        df = df[df["result"].isin(results)]
    st.dataframe(df, hide_index=True, width="stretch")
    st.download_button("Download as CSV", df.to_csv(index=False).encode("utf-8-sig"),
                       "assemvision_history.csv", "text/csv")


st.set_page_config(page_title="AssemVision", page_icon="🚜", layout="wide")
st.title("AssemVision")
st.caption("Assembly checks for Millat Tractors. Demo prototype.")

TABS = {
    "Assembly Line": line_tab,
    "Crown Wheel Monitor": monitor_tab,
    "1. Bolt Tightening Check": bolt_tab,
    "2. Sealant Bead Check": sealant_tab,
    "3. Part ID Match": part_tab,
    "4. Part Traceability": trace_tab,
    "5. Test Rig Logger": rig_tab,
    "History": history_tab,  # last, so it already shows anything saved above
}
for tab, draw in zip(st.tabs(list(TABS)), TABS.values()):
    with tab:
        draw()
