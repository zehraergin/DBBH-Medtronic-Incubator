"""Connects everyone's code into one Holter pipeline.

    Raw ECG -> clean -> detect beats -> classify beats -> find rhythms -> report
     (Lola)   (Zehra)     (Abbie)          (Ana)           (Graham)      (Sylvia)

Usage (from a notebook or script in this folder):
    import pipeline
    pipeline.setup()                      # download data + train/load the classifier
    res = pipeline.analyze_record('203')
"""
import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

import loader, cleaning, beats, classify, rhythm, report

DATA_DIR = 'mitdb'
MODEL_PATH = 'beat_rf.joblib'
model = None


def setup(data_dir=DATA_DIR, model_path=MODEL_PATH):
    """Download MIT-BIH (first time only) and train or load Ana's beat classifier."""
    global model
    if not os.path.exists(data_dir) or not any(f.endswith('.dat') for f in os.listdir(data_dir)):
        import wfdb
        print('Downloading MIT-BIH (~100 MB, first time only)...')
        wfdb.dl_database('mitdb', dl_dir=data_dir)

    # Ana's classifier came with stand-in loading/cleaning; use Lola's and Zehra's real ones.
    def _team_load(rec, data_dir=data_dir):
        r = loader.load_record(str(rec), data_dir)
        return r.signal, r.fs, r.beat_samples, list(r.beat_symbols)
    classify.load_record = _team_load
    classify.clean = cleaning.clean

    if os.path.exists(model_path):
        model = joblib.load(model_path)
    else:
        print('Training beat classifier on DS1 (first time only)...')
        X, y, g = classify.build_dataset(loader.DS1, data_dir)
        model = classify.train(X, y, g)
        joblib.dump(model, model_path)
    print('Pipeline ready.')
    return model


def analyze_record(name):
    """Run the full chain on one record. Returns a dict the report and plots use."""
    if model is None:
        setup()
    r = loader.load_record(str(name))                                # Lola
    sig = cleaning.clean(r.signal, r.fs)                             # Zehra
    peaks = beats.detect_beats(sig, r.fs)                            # Abbie
    labels = classify.classify(sig, peaks, r.fs, model=model)        # Ana
    episodes = rhythm.find_rhythms(peaks, labels, fs=r.fs)           # Graham
    return dict(record=r, clean=sig, peaks=peaks, labels=labels, episodes=episodes)


# ---------------------------------------------------------------- plots

BEAT_COLORS = {'N': 'tab:green', 'S': 'tab:orange', 'V': 'tab:red', 'F': 'tab:purple', 'Q': 'tab:blue'}
RHYTHM_COLORS = {'AFIB': 'tab:orange', 'AFL': 'gold', 'VT': 'tab:red', 'B': 'tab:purple', 'T': 'tab:pink',
                 'BRADY': 'tab:blue', 'SBR': 'tab:blue', 'TACHY': 'tab:cyan', 'PAUSE': 'black', 'N': 'lightgrey'}


def plot_event(res, kind='AFIB', seconds=10):
    """ECG strip around the first episode of one rhythm type, each beat labeled."""
    fs, sig = res['record'].fs, res['clean']
    ep = next((e for e in res['episodes'] if e['type'] == kind), None)
    if ep is None:
        print(f'No {kind} found in record {res["record"].name}')
        return
    mid = (ep['start_s'] + min(ep['end_s'], ep['start_s'] + seconds)) / 2
    a = max(0, int((mid - seconds / 2) * fs)); b = min(len(sig), a + seconds * fs)
    t = np.arange(a, b) / fs
    plt.figure(figsize=(14, 3.2))
    plt.axvspan(max(ep['start_s'], a / fs), min(ep['end_s'], b / fs), color='gold', alpha=0.25, label=kind)
    plt.plot(t, sig[a:b], 'k', lw=0.9)
    for p, l in zip(res['peaks'], res['labels']):
        if a <= p < b:
            plt.text(p / fs, sig[p] + 0.15, l, ha='center', color=BEAT_COLORS[l], weight='bold')
    plt.title(f"Record {res['record'].name}: {kind} {ep['start_s']:.1f}-{ep['end_s']:.1f} s")
    plt.xlabel('seconds'); plt.ylabel('mV'); plt.legend(loc='upper right'); plt.show()


def plot_timeline(rec, show_rules_only=False):
    """Rhythm timeline: cardiologist vs. full pipeline (and optionally rules on perfect beats)."""
    rec = str(rec)
    rows = [('Cardiologist', rhythm.answer_key_rhythms(f'{DATA_DIR}/{rec}'))]
    if show_rules_only:
        s, l = rhythm.answer_key_beats(f'{DATA_DIR}/{rec}')
        rows.append(('Rhythm rules only', rhythm.find_rhythms(s, l)))
    rows.append(('Full pipeline', analyze_record(rec)['episodes']))
    fig, ax = plt.subplots(figsize=(13, 0.9 + 0.7 * len(rows)))
    for y, (name, eps) in enumerate(reversed(rows)):
        for e in eps:
            ax.barh(y, (e['end_s'] - e['start_s']) / 60, left=e['start_s'] / 60, height=0.6,
                    color=RHYTHM_COLORS.get(e['type'], 'grey'))
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in reversed(rows)])
    ax.set_xlabel('Minutes'); ax.set_title(f'Record {rec}: rhythm timeline vs. cardiologist')
    keys = ['N', 'AFIB', 'AFL', 'VT', 'B', 'T', 'BRADY', 'TACHY', 'PAUSE']
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=RHYTHM_COLORS[k]) for k in keys], keys, ncol=9,
              fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.35))
    plt.tight_layout(); plt.show()


# ---------------------------------------------------------------- scoring

def evaluate_test_set(records=None):
    """Score every stage on the TEST records (DS2). Returns three tables."""
    from wfdb import processing
    records = records or loader.DS2
    det, y_true, y_pred = [], [], []
    rh = {src: {k: [0, 0, 0] for k in ['AFIB', 'VT', 'B', 'T']} for src in ['rules only', 'full pipeline']}
    for name in records:
        res = analyze_record(name); r = res['record']
        c = processing.compare_annotations(r.beat_samples, res['peaks'], int(0.15 * r.fs))
        det.append({'record': name, 'found': c.tp, 'missed': c.fn, 'extra': c.fp})
        y_true += list(r.beat_labels[c.matched_ref_inds]); y_pred += list(res['labels'][c.matched_test_inds])
        truth = rhythm.answer_key_rhythms(f'{DATA_DIR}/{name}')
        s, l = rhythm.answer_key_beats(f'{DATA_DIR}/{name}')
        for src, eps in [('rules only', rhythm.find_rhythms(s, l)), ('full pipeline', res['episodes'])]:
            for k in rh[src]:
                d, g = rhythm.percent_time(eps, k), rhythm.percent_time(truth, k)
                rh[src][k][0] += (d & g).sum(); rh[src][k][1] += d.sum(); rh[src][k][2] += g.sum()
    det = pd.DataFrame(det)
    tp, fn, fp = det.found.sum(), det.missed.sum(), det.extra.sum()
    detection = pd.Series({'sensitivity': round(tp / (tp + fn), 4), 'PPV': round(tp / (tp + fp), 4),
                           'missed': int(fn), 'extra': int(fp)}, dtype=object)
    _, classification, _ = classify.evaluate(np.array(y_true), np.array(y_pred))
    rhythms = pd.DataFrame({src: {k: f'{100 * a / max(c_, 1):.0f} / {100 * a / max(b, 1):.0f}'
                                  for k, (a, b, c_) in v.items()} for src, v in rh.items()})
    rhythms.index.name = 'sensitivity / PPV (%)'
    return detection, classification.round(3), rhythms
