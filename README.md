# AssemVision: Computer Vision-Based Monitoring of Assembly Operations and Worker Performance

AssemVision is a final year project with Millat Tractors. The goal is a computer vision system that recognises assembly steps, checks them against the SOP, and logs missed or incorrect operations.

This repo currently holds a **demo prototype**: a Streamlit app with five simple checks and a history log. The checks follow the real stations of the Millat tractor assembly plant, taken from a video of our plant visit.

## Run it (Windows, PowerShell)

Needs Python 3.10 or newer (tested on 3.13). Run these from the project folder:

```powershell
py -3.13 -m venv $HOME\venvs\assemvision
& $HOME\venvs\assemvision\Scripts\python -m pip install -r requirements.txt
& $HOME\venvs\assemvision\Scripts\python -m streamlit run app/main.py
```

The app opens at http://localhost:8501. After the first time, only the last command is needed.

- The virtual environment is kept outside the project on purpose. PyTorch (used by EasyOCR) is large, and OneDrive would try to sync it.
- The first "Read number" click downloads the EasyOCR models, so do it once with internet before a demo.

## What to try

| Tab | Try this (files are in `sample_data/`) | Expected |
|---|---|---|
| Assembly Line | Scroll through the stations | What each part is, what can go wrong, which check helps |
| Crown Wheel Monitor | Demo "Correct order", Start | PASS |
| | The same with "Single gun" | PASS |
| | Demo "Wrong order" or "Two nuts skipped", Start | Alarm during the video, then FAIL |
| 1. Bolt Tightening Check | Photo: pick "Plant photo: crown wheel in the axle housing" | PASS, 12 of 12 nuts |
| | Click bolts, set the slider to 8, click 1, 5, 3, 7, 2, 6, 4, 8 | PASS |
| | Upload `bolts_circular_fail.csv` | FAIL |
| | Upload video `bolts_video_star_pass.webm`, 8 bolts, "Trained model", run it | PASS |
| | Upload video `bolts_video_wrong_fail.webm`, 8 bolts, "Trained model", run it | FAIL |
| 2. Sealant Bead Check | Round joint: pick "Plant photo: axle housing from above" | FAIL, the faint part at the top is red |
| | Other bead: `sealant_blue_good.png` | PASS |
| | `sealant_blue_thin.png`, `sealant_blue_gap.png` | FAIL, marked in red |
| | `sealant_white_*.png` with bead colour set to white | good: PASS, thin: FAIL |
| | `sealant_blue_loop_open.png` with "closed loop" ticked | FAIL |
| 3. Part ID Match | `crown_wheel_4821.png` + `pinion_4821.png` | MATCH |
| | `crown_wheel_4821.png` + `pinion_7350.png` | MISMATCH |
| 4. Part Traceability | Upload `part_qr.png`, type a chassis number, link | Row in the table |
| 5. Test Rig Logger | Simulate a fault in 3rd gear, Start, wait 40 s | FAIL, names the 3rd gear |
| History | All saved checks, with filters and CSV download | |

The plant photos are in `sample_data/factory/`. The full plant video (3 GB) is too large for GitHub and is kept on the team's computers.

## What is real and what is a placeholder

- **Crown Wheel Monitor:** the order check is real and live. The demo videos are the real wheel photo with a **drawn** gun and arm on it (they are not in the repository; make them once with `python training/make_gun_videos.py`), so it is untested on the real gun. It follows the gun by seeing which nuts are covered: two opposite ones for the double gun, the one at the tip of the arm for a single gun. A bare hand on a nut is told apart by its skin colour and not counted. A hand in a glove can still be mistaken for a tool. The order 1-7-4-10-2-8-5-11-3-9-6-12 is temporary, and we assume the two spindles sit on opposite nuts. Both must be confirmed by Millat.
- **Nut count on real photos:** on 9 frames of one real crown wheel seen from above, all 12 nuts were found. In 3 of those frames each nut was painted over in turn, and all 36 were reported missing. Seen from the side it misses 2 to 4 nuts that are there, so the camera must look from above. All frames show the same part, so other parts are untested.
- **Round sealant check on real photos:** it marks a part of the line on the real axle housing that is also very faint to the eye. From the side it marks other places too, where studs hide the line. The limits are not agreed with Millat.
- **Handwritten numbers:** EasyOCR read only 1 of 5 real handwritten numbers correctly. Typing or a QR code is needed for now.

- **Bolt order from video:** a trained YOLOv8n model finds the bolts and the tool, and the order comes from where the tool stays. On 6 real photos it was not trained on it reaches mAP50 0.85 (83% precision, 70% recall), which is a very small test. It misses some rusty bolts. The **tool** was only trained on drawn spanners, and the demo videos are drawn too, so a real video of a worker is still untested.
- **Dummy detector:** makes up an order and ignores the video. Kept only as a fallback.
- **Test rig:** the readings are simulated. The layout (RPM, current, gears 1 to 4) follows the real rig's screen. The RPM per gear comes from the plant video (3rd and 4th were hard to hear), and the noise limit is made up.
- **Bead width, QR codes, traceability and history** are real code, but have only been tried on synthetic images.
- The app does not measure torque and does not identify workers (both are out of scope in the proposal).

**Bolt rule used:** with an even number of bolts, they must be tightened in opposite pairs (1st and 2nd opposite, 3rd and 4th opposite, and so on). With an odd number, every step must jump to one of the two farthest bolts. Check this against Millat's SOP.

## The bolt model

Training data: 28 real photos (187 labelled bolts, openly licensed, see `training/real/CREDITS.md`) and 450 synthetic images. 22 real photos are used for training and 6 for testing.

To improve it, add your own photos to `training/real/` and their boxes to `photos.json`, then:

```
pip install -r training/requirements.txt    (in a separate environment)
python training/make_dataset.py
python training/train.py
```

A model trained elsewhere (for example Edge Impulse) also works if it is exported as a YOLOv8-style ONNX file with the classes 0 = bolt and 1 = tool, saved as `models/bolt_model.onnx`. Otherwise change `detect_objects()` in `modules/bolt_detector.py`. Ultralytics YOLO is licensed under AGPL-3.0, so check this before any commercial use.

For videos: keep the camera still and show all the bolts at some point without the tool in front.

## Folders

```
app/main.py       Streamlit user interface
modules/          checks: bolts, nuts, sealant, OCR/QR, rig simulator, station guide
db/               SQLite code; assemvision.db is created here on first run
models/           bolt_model.onnx, the trained bolt model
training/         photos, synthetic image generator and training script
sample_data/      synthetic test files and the script that makes them
docs/             research papers, screenshots and project records
tests/            python -m pytest
```

To start with an empty history, close the app and delete `db/assemvision.db`.
