"""Role 5: Rhythm detector (Graham)."""
import numpy as np
import wfdb

FS = 360
AAMI = {**{s: 'N' for s in 'NLRej'}, **{s: 'S' for s in 'AaJS'},
        **{s: 'V' for s in 'VE'}, 'F': 'F', **{s: 'Q' for s in '/fQ'}}
TRAIN = ['101','106','108','109','112','114','115','116','118','119','122','124',
         '201','203','205','207','208','209','215','220','223','230']
TEST  = ['100','103','105','111','113','117','121','123','200','202','210','212',
         '213','214','219','221','222','228','231','232','233','234']

def answer_key_beats(path):
    """Stand-in for Abbie + Ana's output: beat sample positions and N/S/V/F/Q labels."""
    ann = wfdb.rdann(path, 'atr')
    keep = [i for i, s in enumerate(ann.symbol) if s in AAMI]
    return ann.sample[keep], np.array([AAMI[ann.symbol[i]] for i in keep])

def answer_key_rhythms(path, n_samples=650000):
    """Cardiologist rhythm episodes from the aux_note labels, e.g. (AFIB, (VT."""
    ann = wfdb.rdann(path, 'atr')
    marks = [(s, a.strip('\x00').strip()) for s, y, a in zip(ann.sample, ann.symbol, ann.aux_note) if y == '+']
    eps = []
    for k, (s, name) in enumerate(marks):
        e = marks[k + 1][0] if k + 1 < len(marks) else n_samples
        eps.append({'type': name.strip('('), 'start_s': s / FS, 'end_s': e / FS})
    return eps

def _runs(mask):
    """(start, end) index pairs of consecutive True values."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None: start = i
        if not m and start is not None: out.append((start, i - 1)); start = None
    if start is not None: out.append((start, len(mask) - 1))
    return out


def find_rhythms(beat_samples, beat_labels, fs=FS, afib_threshold=0.20, afib_pnn50=0.7, afib_window=32,
                 afib_min_s=30):
    t = np.asarray(beat_samples) / fs
    lab = np.asarray(beat_labels)
    rr = np.diff(t)
    n = len(lab)
    eps = []

    # 1. V-tach: 3+ V beats in a row, average rate over 100 bpm
    for a, b in _runs(lab == 'V'):
        if b - a + 1 >= 3:
            rate = 60 / np.mean(rr[a:b]) if b > a else 0
            if rate > 100:
                eps.append({'type': 'VT', 'start_s': t[a], 'end_s': t[b]})

    # 2. Bigeminy (N,V repeating) and trigeminy (N,N,V repeating): 3+ cycles in a row
    for name, pattern in [('B', 'NV'), ('T', 'NNV')]:
        p = len(pattern); i = 0
        s = ''.join(lab)
        while i < n - p * 3:
            j = i
            while s[j:j + p] == pattern: j += p
            if (j - i) // p >= 3:
                eps.append({'type': name, 'start_s': t[i], 'end_s': t[j - 1]}); i = j
            else:
                i += 1

    # 3. AFib: sustained irregular timing between non-ectopic beats
    #    Two irregularity measures over a sliding window of RR intervals:
    #      nRMSSD = typical beat-to-beat change / average RR   (how BIG the jumps are)
    #      pNN50  = share of consecutive RRs differing > 50 ms (how OFTEN they jump)
    clean = np.array([lab[k] == 'N' and lab[k + 1] == 'N' for k in range(n - 1)])
    nrmssd = np.zeros(n - 1); pnn50 = np.zeros(n - 1)
    h = afib_window // 2
    for k in range(n - 1):
        w = rr[max(0, k - h):k + h][clean[max(0, k - h):k + h]]
        if len(w) >= afib_window // 2:
            d = np.diff(w)
            nrmssd[k] = np.sqrt(np.mean(d ** 2)) / np.mean(w)
            pnn50[k] = np.mean(np.abs(d) > 0.05)
    for a, b in _runs((nrmssd > afib_threshold) | (pnn50 > afib_pnn50)):
        if t[b + 1] - t[a] >= afib_min_s:
            eps.append({'type': 'AFIB', 'start_s': t[a], 'end_s': t[b + 1]})

    # 4. Bradycardia / tachycardia: 10-beat average rate below 60 or above 100 for 10+ s
    if n > 10:
        hr = 60 / np.convolve(rr, np.ones(10) / 10, mode='same')
        for name, m in [('BRADY', hr < 60), ('TACHY', hr > 100)]:
            for a, b in _runs(m):
                if t[b + 1] - t[a] >= 10:
                    eps.append({'type': name, 'start_s': t[a], 'end_s': t[b + 1]})

    # 5. Pauses: gap between beats over 2 seconds
    for k in np.where(rr > 2.0)[0]:
        eps.append({'type': 'PAUSE', 'start_s': t[k], 'end_s': t[k + 1]})

    return sorted(eps, key=lambda e: e['start_s'])


def percent_time(episodes, rtype, total_s=650000 / FS):
    """Boolean timeline at 0.1 s resolution: True where that rhythm is happening."""
    m = np.zeros(int(total_s * 10) + 1, bool)
    for e in episodes:
        if e['type'] == rtype: m[int(e['start_s'] * 10):int(e['end_s'] * 10)] = True
    return m

def score_record(path, **kw):
    """Compare detected vs. cardiologist episodes, second by second."""
    s, l = answer_key_beats(path)
    det, truth = find_rhythms(s, l, **kw), answer_key_rhythms(path)
    row = {}
    for r in ['AFIB', 'VT', 'B', 'T']:
        d, g = percent_time(det, r), percent_time(truth, r)
        row[r] = (100 * g.mean(), 100 * d.mean(), int((d & g).sum()), int(d.sum()), int(g.sum()))
    return row
