"""Role 6: Report (Sylvia). PLACEHOLDER so the pipeline runs end to end.
Sylvia: replace make_report() with the real Holter-style report. Keep the same input (one
result dict from analyze_record) so nothing else has to change."""
import numpy as np


def make_report(res):
    fs = res['record'].fs
    peaks, labels, eps = np.asarray(res['peaks']), np.asarray(res['labels']), res['episodes']
    dur_s = len(res['record'].signal) / fs
    rr = np.diff(peaks) / fs
    hr10 = 60 / np.convolve(rr, np.ones(10) / 10, mode='valid') if len(rr) >= 10 else 60 / rr
    n = len(labels)
    count = {c: int((labels == c).sum()) for c in 'NSVFQ'}
    def total_s(kind): return sum(e['end_s'] - e['start_s'] for e in eps if e['type'] == kind)
    def n_eps(kind): return sum(e['type'] == kind for e in eps)
    vt = [e['end_s'] - e['start_s'] for e in eps if e['type'] == 'VT']
    pauses = [e['end_s'] - e['start_s'] for e in eps if e['type'] == 'PAUSE']
    return {
        'Record': res['record'].name,
        'Duration (min)': round(dur_s / 60, 1),
        'Heart rate avg / min / max (bpm)': f'{60 / rr.mean():.0f} / {hr10.min():.0f} / {hr10.max():.0f}',
        'Total beats': n,
        'Beats by class (N/S/V/F/Q)': f"{count['N']} / {count['S']} / {count['V']} / {count['F']} / {count['Q']}",
        'PVC burden (% of beats)': round(100 * count['V'] / max(n, 1), 1),
        'AFib burden (% of time)': round(100 * total_s('AFIB') / dur_s, 1),
        'AFib episodes': n_eps('AFIB'),
        'V-tach episodes (longest, s)': f"{len(vt)} ({max(vt):.1f})" if vt else '0',
        'Bigeminy / trigeminy (% of time)': f"{100 * total_s('B') / dur_s:.1f} / {100 * total_s('T') / dur_s:.1f}",
        'Time in bradycardia / tachycardia (min)': f"{total_s('BRADY') / 60:.1f} / {total_s('TACHY') / 60:.1f}",
        'Pauses > 2 s (longest, s)': f"{len(pauses)} ({max(pauses):.1f})" if pauses else '0',
        'Unclassifiable beats (Q)': count['Q'],
    }
