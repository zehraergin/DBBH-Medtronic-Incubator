# ECG Signal Processing and Holter Analysis

A collaborative Duke Business Behind Health (DBBH) Medtronic Incubator project exploring how raw ECG recordings can be processed into heartbeat labels, rhythm events, and a Holter-style summary. The project uses the MIT-BIH Arrhythmia Database.

## My focus: signal cleaning

My assigned role is ECG signal cleaning. The current `cleaning.py` module applies a fourth-order Butterworth band-pass filter from 0.5 to 40 Hz using SciPy's second-order-section implementation and forward-backward filtering. This reduces slow baseline drift and high-frequency noise before beat detection and classification.

## Team pipeline

1. Load ECG recordings and annotations (`loader.py`).
2. Filter the ECG signal (`cleaning.py`).
3. Detect heartbeat locations (`beats.py`).
4. Classify beats (`classify.py`).
5. Identify rhythm episodes (`rhythm.py`).
6. Generate a summary (`report.py`; currently a placeholder).

`pipeline.py` connects the stages, and `run_pipeline.ipynb` runs and evaluates the workflow. The existing project documentation describes a patient-separated DS1/DS2 training and test split.

## Getting started

The source files are in the [DBBH-Medtronic-Incubator 2](<DBBH-Medtronic-Incubator 2/>) subfolder.

```bash
git clone https://github.com/zehraergin/DBBH-Medtronic-Incubator.git
cd "DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator 2"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`. Open `run_pipeline.ipynb` in a notebook editor, select the environment, and run the cells. See the [team README](<DBBH-Medtronic-Incubator 2/README.md>) for module ownership and workflow details.

## Status

This is an ongoing student project. The repository contains a baseline cleaning method and a modular analysis pipeline; reporting and further signal-cleaning improvements are ongoing. Performance claims should be based on the notebook's evaluated outputs.
