# AssemVision: Computer Vision-Based Monitoring of Assembly Operations and Worker Performance

AssemVision is a final year project with Millat Tractors. The goal is a computer vision system that recognises assembly steps, checks them against the SOP, and logs missed or incorrect operations.

This repo currently holds a **demo prototype**: a Streamlit app with five simple checks and a history log.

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
| 1. Bolt Tightening Check | Click 1, 5, 3, 7, 2, 6, 4, 8 | PASS |
| | Upload `bolts_circular_fail.csv` | FAIL |
| | Upload video `bolts_video_star_pass.webm`, "Trained model", run it | PASS |
| | Upload video `bolts_video_wrong_fail.webm`, "Trained model", run it | FAIL |
| | Photo: any file in `training/real/` | Boxes around the bolts found |
| 2. Sealant Bead Check | `sealant_blue_good.png` | PASS |
| | `sealant_blue_thin.png`, `sealant_blue_gap.png` | FAIL, marked in red |
| | `sealant_white_*.png` with bead colour set to white | good: PASS, thin: FAIL |
| | `sealant_blue_loop_open.png` with "closed loop" ticked | FAIL |
| 3. Part ID Match | `crown_wheel_4821.png` + `pinion_4821.png` | MATCH |
| | `crown_wheel_4821.png` + `pinion_7350.png` | MISMATCH |
| 4. Part Traceability | Upload `part_qr.png`, type a chassis number, link | Row in the table |
| 5. Test Rig Logger | Tick "noisy gearbox", Start, wait 10 s, Stop and save | FAIL |
| History | All saved checks, with filters and CSV download | |

## What is real and what is a placeholder

- **Bolt order from video:** a trained YOLOv8n model finds the bolts and the tool, and the order comes from where the tool stays. On 6 real photos it was not trained on it reaches mAP50 0.85 (83% precision, 70% recall), which is a very small test. It misses some rusty bolts. The **tool** was only trained on drawn spanners, and the demo videos are drawn too, so a real video of a worker is still untested.
- **Dummy detector:** makes up an order and ignores the video. Kept only as a fallback.
- **Test rig:** the readings are simulated.
- **Sealant, OCR, QR codes, traceability and history** are real, but have only been tried on synthetic images. Real photos will need threshold tuning.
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
modules/          checks: bolts, sealant, OCR/QR, rig simulator
db/               SQLite code; assemvision.db is created here on first run
models/           bolt_model.onnx, the trained bolt model
training/         photos, synthetic image generator and training script
sample_data/      synthetic test files and the script that makes them
docs/             research papers (internal records are not in git)
tests/            python -m pytest
```

To start with an empty history, close the app and delete `db/assemvision.db`.
