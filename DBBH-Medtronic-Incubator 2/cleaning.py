"""Role 2: Signal cleaning (Zehra)."""
from scipy.signal import butter, sosfiltfilt

def clean(signal, fs, lowcut=0.5, highcut=40):
    """Band-pass filter: removes slow drift (below lowcut) and fast noise (above highcut)."""
    sos = butter(4, [lowcut, highcut], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal)
