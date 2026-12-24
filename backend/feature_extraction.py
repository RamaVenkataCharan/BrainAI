"""27 features/channel. All frequency estimates use the native sampling rate."""
import numpy as np
from scipy.signal import welch

BANDS = {"Delta":(0.5,4), "Theta":(4,8), "Alpha":(8,13), "Beta":(13,30), "Gamma":(30,40)}
NAMES = list(BANDS) + ["Activity","Mobility","Complexity","Spectral entropy","Skew","Kurtosis","Line length"]
NAMES += [f"Haar {level} {stat}" for level in ("A4","D4","D3","D2","D1") for stat in ("mean","std","energy")]


def extract_features_from_window(data, sfreq=160.):
    x = np.asarray(data, dtype=np.float64)
    if x.ndim != 2 or x.shape[-1] < 32 or not np.isfinite(x).all():
        raise ValueError("Feature input must be a finite channel × sample matrix.")
    f, psd = welch(x, fs=sfreq, nperseg=min(x.shape[-1], int(2*sfreq)), axis=-1)
    cols = [psd[:, (f >= lo) & (f < hi)].sum(axis=1)*(f[1]-f[0]) for lo,hi in BANDS.values()]
    d = np.diff(x, axis=1)
    var = x.var(axis=1)
    dv = d.var(axis=1)
    mobility = np.sqrt(dv/np.maximum(var, 1e-12))
    complexity = np.sqrt(np.diff(d, axis=1).var(axis=1)/np.maximum(dv, 1e-12))/np.maximum(mobility, 1e-12)
    prob = psd/np.maximum(psd.sum(axis=1,keepdims=True),1e-12)
    z = (x-x.mean(axis=1,keepdims=True))/np.maximum(x.std(axis=1,keepdims=True),1e-12)
    cols += [var, mobility, complexity, -(prob*np.log2(np.maximum(prob,1e-12))).sum(axis=1),
             (z**3).mean(axis=1), (z**4).mean(axis=1)-3, abs(d).mean(axis=1)]
    details = []
    for _ in range(4):
        if x.shape[1] % 2:
            x = np.pad(x, ((0,0),(0,1)), mode="edge")
        a,b = x[:,::2], x[:,1::2]
        details.append((a-b)/np.sqrt(2))
        x = (a+b)/np.sqrt(2)
    for c in [x, *reversed(details)]:
        cols += [c.mean(axis=1), c.std(axis=1), np.mean(c*c, axis=1)]
    return np.stack(cols, axis=1).astype(np.float32).ravel()
