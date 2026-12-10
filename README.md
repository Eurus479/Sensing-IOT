# Guzheng plucking-finger glove

Code, data and report source for the DESE71003 Sensing and Internet of Things coursework
*Recognising the Plucking Finger During Guzheng Practice* (Wenxing Jiang, Imperial College London, 2026).

A fingerless glove carries four FSR400 force sensors behind the guzheng picks and a Seeed XIAO nRF52840 Sense
(6-axis IMU) on the back of the hand. The board streams 100 Hz rows over USB serial. A Python pipeline detects each
pluck, extracts a 0.6 s window and scores the finger (thumb, index, middle, ring) with a closed-form linear
least-squares rule. A browser dashboard runs the same detector and weights live (Web Serial) or on a replayed CSV.

**Presentation video (4 min 16 s):** [video/Guzheng_IoT_video.mp4](video/Guzheng_IoT_video.mp4) · [YouTube](https://youtu.be/XNJHHHYITU8)

![Dashboard replaying a recorded performance](docs/images/dashboard_replay.png)

## Repository layout

| Path | Contents |
|---|---|
| `firmware/Guzheng0.1/` | Arduino sketch for the XIAO nRF52840 Sense (100 Hz, 11 comma-separated fields at 115200 baud) |
| `recorder/record.py` | USB logger that writes a labelled CSV per take (needs `pyserial`) |
| `data/` | 14 raw recordings used in the report; `data/superseded/` holds a replaced take that is not analysed. See `data/README.md` |
| `analysis/guzheng_analysis.py` | Event detection, filtering, windows, features, least-squares scores, grouped validation, dashboard export |
| `analysis/paper_figures.py` | Extra report figures and diagnostics (smoothing, event window, weights, per-take accuracy, confusion, pressure/posture diagnostics) |
| `dashboard/dashboard_template.html` | Editable dashboard source; the analysis embeds the fitted weights into `results/dashboard.html` |
| `results/` | Outputs: metrics, confusion counts, per-take results, event tables, `model.json`, built `dashboard.html` |
| `paper/` | IEEE LaTeX source (`main.tex`, `references.bib`, `figures/`) for Overleaf |
| `docs/images/` | Dashboard screenshot |
| `video/` | Coursework presentation video |
| `media/` | Build photos and source videos (720p), see `media/README.md` |

## Reproduce the results

Python 3.10 or newer.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# Main analysis: metrics, confusion, per-take results, model.json, results/dashboard.html
.venv/bin/python analysis/guzheng_analysis.py data results

# Report figures
.venv/bin/python analysis/guzheng_analysis.py data paper/figures --audit-rest data/rest_start.csv --rest-end data/rest_end.csv
.venv/bin/python analysis/paper_figures.py data results paper/figures
cp results/event_spread.pdf results/song_timeline.pdf paper/figures/
```

Expected headline numbers (`results/metrics.csv`): the combined least-squares rule gets 54/130 in leave-one-training-take-out
validation and 62/130 (47.7%) on the four test takes. A regularised logistic model is computed only as a reference.

Export a single take's candidate windows instead:

```bash
.venv/bin/python analysis/guzheng_analysis.py data/pluck_test_01.csv results/single
```

## Run the dashboard

1. From the repository root: `python3 -m http.server 8000 --bind 127.0.0.1`
2. Open `http://localhost:8000/results/dashboard.html` in desktop Chrome or Edge (Web Serial is required for live mode).
3. **Replay:** click *Replay CSV* and choose e.g. `data/song_01.csv`.
4. **Live:** flash `firmware/Guzheng0.1`, connect the XIAO by USB, close Arduino Serial Monitor/Plotter and `record.py`,
   click *Connect glove* and select the board. *Stop* releases the port.

Everything runs locally; no data are uploaded.

## Record new takes

```bash
python3 recorder/record.py /dev/tty.usbmodemXXXX pluck_test_05 data/pluck_test_05.csv
```

Stop with Ctrl-C. Add the take and its block order to `TRIALS` in `analysis/guzheng_analysis.py` to include it.

## Hardware

- Seeed Studio XIAO nRF52840 Sense (on-board LSM6DS3TR-C IMU); Arduino libraries: Seeed Arduino LSM6DS3, Adafruit TinyUSB
- 4 x Interlink FSR400, each in a divider from 3.3 V with 10 kOhm to ground: thumb A0, index A1, middle A2, ring A4
- Mini breadboard, fingerless glove, cloth tape, standard guzheng picks

## Labels

Finger labels come from the planned block order of each take (see `TRIALS` and `data/README.md`).
Block orders were reviewed by the performer after recording; individual plucks were not checked against video,
so slips inside a block keep the block's label.
