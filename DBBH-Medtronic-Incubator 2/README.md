# DBBH Medtronic Incubator: Functional Holter Monitor

Duke Business Behind Health × Medtronic. Software that takes a raw ECG recording, finds every heartbeat,
labels it, detects arrhythmias (AFib, ventricular tachycardia, bigeminy, trigeminy, brady/tachycardia,
pauses), and produces a Holter-style summary report. Built and tested on the
[MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/).

## Pipeline and owners

| Step | File | Owner | Main function |
|---|---|---|---|
| 1. Load data | `loader.py` | Lola | `load_record(name)` |
| 2. Clean signal | `cleaning.py` | Zehra | `clean(signal, fs)` |
| 3. Detect beats | `beats.py` | Abbie | `detect_beats(signal, fs)` |
| 4. Classify beats | `classify.py` | Ana | `classify(signal, peaks, fs, model)` |
| 5. Find rhythms | `rhythm.py` | Graham | `find_rhythms(beat_samples, beat_labels, fs)` |
| 6. Report | `report.py` | Sylvia | `make_report(result)` (placeholder) |

`pipeline.py` connects them; `run_pipeline.ipynb` runs everything and scores it.

**Hand-off formats (keep these the same):** signal = 1-D MLII lead in mV · `fs` = 360 ·
beats = sample numbers · labels = `'N'`, `'S'`, `'V'`, `'F'`, `'Q'` ·
episodes = `{'type', 'start_s', 'end_s'}`.

**Train/test split:** de Chazal DS1 (train) / DS2 (test) by patient; paced records 102, 104, 107, 217 excluded.

## Setup (once)

```bash
git clone https://github.com/zehraergin/DBBH-Medtronic-Incubator.git
cd DBBH-Medtronic-Incubator
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Open `run_pipeline.ipynb` in VS Code, choose the `.venv` kernel (top right), and click **Run All**.
The first run downloads the data (~100 MB) and trains the classifier; both are saved locally
and ignored by Git.

## Working together

1. **Pull** before you start (Source Control → Sync).
2. **Only edit your own file.** Notebooks merge badly; one file per person avoids conflicts.
3. **Commit** with a clear message ("Improve AFib detection for record 210").
4. **Push** (Sync), then tell the team.
5. After changing a `.py` file, **restart the notebook kernel** so it picks up the change.
