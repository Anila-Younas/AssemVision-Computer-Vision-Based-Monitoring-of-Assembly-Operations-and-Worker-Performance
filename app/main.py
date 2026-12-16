"""AssemVision demo. Run from the project root:  streamlit run app/main.py"""
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import altair as alt
import cv2
import pandas as pd
import streamlit as st

from db import database
from modules import bolt_check, bolt_detector, part_ocr, rig_simulator, sealant_check

PART_TYPES = ["Gearbox", "Engine", "Crown wheel", "Pinion", "Rear axle", "Hydraulic pump", "Other"]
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
    source = st.radio("Input", ["Click bolts", "Upload bolt list (CSV)", "Upload video", "Photo (find bolts only)"],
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
        num_bolts = st.slider("Number of bolts", 4, 12, 8, key="bolt_count")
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
    """Show the bolts the model finds in one photo. Nothing is judged or saved."""
    st.caption("A single photo cannot show the tightening order, so there is no pass or fail here.")
    file = st.file_uploader("Photo", type=["png", "jpg", "jpeg", "bmp"], key="bolt_photo")
    if not file:
        return
    try:
        img = sealant_check.load_image(file.getvalue())
        found = bolt_detector.detect_objects(bolt_detector.load_model(), img)
    except ValueError as e:
        st.error(str(e))
        return
    st.write(f"**Bolts found:** {sum(o[0] == bolt_detector.BOLT for o in found)}")
    st.image(cv2.cvtColor(bolt_detector.draw_objects(img, found), cv2.COLOR_BGR2RGB), width=700)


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
    st.subheader("Test rig logger")
    st.caption("Simulated data. No ESP32 is connected.")
    state = st.session_state
    state.setdefault("rig_readings", [])
    state.setdefault("rig_running", False)

    c1, c2 = st.columns(2)
    limit = c1.slider("Noise limit (dB)", 60, 100, 82, key="rig_limit")
    faulty = c2.checkbox("Simulate a noisy gearbox (starts after 8 s)", key="rig_faulty")

    start, stop, _ = st.columns([1, 1, 3])
    if start.button("Start", type="primary", disabled=state["rig_running"], key="rig_start"):
        state["rig_readings"] = []
        state["rig_started"] = time.time()
        state["rig_running"] = True
        state.pop("rig_result", None)
        st.rerun()
    if stop.button("Stop and save", disabled=not state["rig_running"], key="rig_stop"):
        state["rig_running"] = False
        result = rig_simulator.evaluate(state["rig_readings"], limit)
        database.save_rig_run(
            "PASS" if result["passed"] else "FAIL",
            f"SIMULATED: peak noise {result['peak_noise_db']} dB (limit {limit}), "
            f"{result['samples']} readings",
            {**result, "noise_limit": limit, "simulated": True}, state["rig_readings"])
        state["rig_result"] = (result, limit)
        st.rerun()

    # Only this fragment reruns every second, not the whole page.
    @st.fragment(run_every=1 if state["rig_running"] else None)
    def live():
        readings = state["rig_readings"]
        if state["rig_running"]:
            seconds = time.time() - state["rig_started"]
            if not readings or seconds - readings[-1]["seconds"] >= 0.8:
                readings.append(rig_simulator.read_sample(seconds, faulty))
        if not readings:
            st.info("Press Start to begin.")
            return
        now = readings[-1]
        a, b = st.columns(2)
        a.metric("RPM", f"{now['rpm']:.0f}")
        b.metric("Noise", f"{now['noise_db']:.1f} dB")
        df = pd.DataFrame(readings)
        with a:
            line_chart(df, "seconds", "rpm", "Time (s)", "RPM")
        with b:
            line_chart(df, "seconds", "noise_db", "Time (s)", "Noise (dB)",
                       state["rig_result"][1] if "rig_result" in state else limit)

    live()
    if "rig_result" in state:
        result, used_limit = state["rig_result"]
        show_verdict(result["passed"], [f"Peak noise {result['peak_noise_db']} dB is above {used_limit} dB"])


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
