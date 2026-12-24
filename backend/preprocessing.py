"""Shared window processing for training, evaluation, and live replay."""
from functools import lru_cache
import numpy as np
from scipy import signal

WINDOW_SECONDS = 2
HOP_SECONDS = 0.25


@lru_cache(maxsize=12)
def _filters(fs):
    return signal.butter(4, [0.5, 40], fs=fs, btype="bandpass", output="sos"), signal.iirnotch(50, 30, fs)


def preprocess_window(data, sfreq=160.0, *, diagnostics=False):
    x = np.asarray(data, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 40 or sfreq <= 100 or not np.isfinite(x).all():
        raise ValueError("Invalid EEG window or sampling frequency.")
    band, notch = _filters(float(sfreq))
    # Winsorize isolated extreme samples before filtering. Preserve the artifact mask.
    center = np.median(x, axis=1, keepdims=True)
    scale = 1.4826*np.median(abs(x-center), axis=1, keepdims=True)
    flat = x.std(axis=1) < 1e-10
    limit = 8*np.maximum(scale, 1e-10)
    artifacts = np.abs(x-center) > limit
    clipped = np.clip(x, center-limit, center+limit)
    y = signal.sosfiltfilt(band, signal.filtfilt(*notch, clipped, axis=1), axis=1)
    y -= y.mean(axis=1, keepdims=True)
    y /= np.maximum(y.std(axis=1, keepdims=True), 1e-10)
    if diagnostics:
        return y, artifacts.mean(axis=1), flat
    return y


def windows(trial, hop_seconds=WINDOW_SECONDS):
    n = int(WINDOW_SECONDS * trial.fs)
    for offset in range(0, trial.eeg.shape[1]-n+1, max(1, round(hop_seconds*trial.fs))):
        yield offset, trial.eeg[:, offset:offset+n]
