"""Role 3: Beat detector (Abbie)."""
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

def detect_beats(signal, fs):
    """signal: one channel (1D array). fs: sampling rate.
    Returns sample indices of R peaks."""
    b, a = butter(2, [5, 15], btype='band', fs=fs)
    filtered = filtfilt(b, a, signal)
    slope = np.diff(filtered, prepend=filtered[0])
    w = int(0.15 * fs)
    smooth = np.convolve(slope ** 2, np.ones(w) / w, mode='same')
    half = int(0.075 * fs)

    def steepness(k):   # steepest slope near a candidate
        return np.max(np.abs(slope[max(0, k - half):k + half]))

    cand, _ = find_peaks(smooth, distance=int(0.2 * fs))
    first = smooth[:2 * fs]
    spk, npk = np.max(first), np.mean(first)   # beat level, noise level
    kept, last_i = [], -1

    for i, c in enumerate(cand):
        thr = npk + 0.25 * (spk - npk)

        # search-back: too long since the last beat? look again with a lower bar
        if len(kept) >= 2:
            avg_rr = np.mean(np.diff(kept[-9:]))
            if c - kept[-1] > 1.66 * avg_rr:
                seg = np.arange(last_i + 1, i)
                seg = seg[smooth[cand[seg]] > thr / 2]
                if len(seg) > 0:
                    j = seg[np.argmax(smooth[cand[seg]])]
                    kept.append(cand[j]); last_i = j
                    spk = 0.25 * smooth[cand[j]] + 0.75 * spk

        v = smooth[c]
        if v > thr:
            # T-wave check: close to the last beat and much less steep = T wave
            if kept and c - kept[-1] < int(0.36 * fs) and steepness(c) < 0.5 * steepness(kept[-1]):
                npk = 0.125 * v + 0.875 * npk
                continue
            kept.append(c); last_i = i
            spk = 0.125 * v + 0.875 * spk
        else:
            npk = 0.125 * v + 0.875 * npk

    # snap each detection to the actual R peak
    peaks = [max(0, k - half) + np.argmax(np.abs(filtered[max(0, k - half):k + half]))
             for k in kept]
    return np.unique(peaks)
