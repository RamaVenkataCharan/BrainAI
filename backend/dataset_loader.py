"""Local, labelled EEG recordings. No network downloads or silent substitutions."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import os
import pickle
import re
import numpy as np
from scipy.io import loadmat

CHANNELS = "Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2".split()
DEAP_ORDER = "FP1 AF3 F3 F7 FC5 FC1 C3 T7 CP5 CP1 P3 P7 PO3 O1 OZ PZ FP2 AF4 FZ F4 F8 FC6 FC2 CZ C4 T8 CP6 CP2 P4 P8 PO4 O2".split()
SEED_ORDER = ("FP1 FPZ FP2 AF3 AF4 F7 F5 F3 F1 FZ F2 F4 F6 F8 FT7 FC5 FC3 FC1 FCZ FC2 FC4 FC6 FT8 "
              "T7 C5 C3 C1 CZ C2 C4 C6 T8 TP7 CP5 CP3 CP1 CPZ CP2 CP4 CP6 TP8 P7 P5 P3 P1 PZ P2 P4 "
              "P6 P8 PO7 PO5 PO3 POZ PO4 PO6 PO8 CB1 O1 OZ O2 CB2").split()
RUNS = (1, 4, 6, 2, 3)
LABELS = {
    "PhysioNet": ["Eyes-open rest", "Fist imagery", "Fists / feet imagery", "Eyes-closed rest", "Fist movement"],
    "DEAP": ["Low V / low A", "Low V / high A", "High V / low A", "High V / high A"],
    "SEED": ["Negative", "Neutral", "Positive"],
}
RATES = {"PhysioNet": 160, "DEAP": 128, "SEED": 200}
DATA = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class Trial:
    dataset: str
    subject: int
    recording: str
    target: int
    eeg: np.ndarray

    @property
    def fs(self):
        return RATES[self.dataset]


def _indices(names):
    return [names.index(ch.upper()) for ch in CHANNELS]


def _checked(eeg, fs):
    a = np.ascontiguousarray(eeg, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != len(CHANNELS) or a.shape[1] < 2*fs or not np.isfinite(a).all():
        raise ValueError("Expected at least two seconds of finite samples for all 19 EEG channels.")
    return a


def read_physionet(path):
    """Read continuous, 16-bit EEGBCI EDF+ files in microvolts. Exclude the annotation channel."""
    with Path(path).open("rb") as stream:
        head = stream.read(256)
        if len(head) != 256 or head[:8].strip() != b"0" or b"EDF+D" in head[192:236]:
            raise ValueError("Expected a continuous PhysioNet EDF file.")
        n, count = int(head[252:256]), int(head[236:244])
        duration = float(head[244:252])
        if not (19 <= n <= 256 and 0 < count and 0 < duration and int(head[184:192]) == 256*(n+1)):
            raise ValueError("Invalid EDF header.")
        def column(width, convert=str):
            return [convert(stream.read(width).decode("latin1").strip()) for _ in range(n)]
        names = [v.rstrip(".").upper() for v in column(16)]
        idx = _indices(names)
        column(80)
        units = column(8)
        pmin, pmax, dmin, dmax = (np.array(column(8, float))[idx, None] for _ in range(4))
        column(80)
        samples = np.array(column(8, int))
        column(32)
        if any(units[i].lower() not in ("uv", "µv") for i in idx) or np.any(dmax <= dmin):
            raise ValueError("Unsupported EDF units or calibration.")
        if np.any(samples <= 0) or np.any(samples[idx] != 160*duration):
            raise ValueError("Expected a 160 Hz PhysioNet EEGBCI recording.")
        width = int(samples.sum())
        raw = np.fromfile(stream, dtype="<i2")
        if raw.size != count*width:
            raise ValueError("EDF length does not match the header.")
        offsets = samples.cumsum() - samples
        raw = raw.reshape(count, width)
        x = np.stack([raw[:, offsets[i]:offsets[i]+samples[i]].ravel() for i in idx])
        return _checked((x-dmin)*(pmax-pmin)/(dmax-dmin)+pmin, 160)


class _ArraysOnly(pickle.Unpickler):
    """Accept only the numeric NumPy array constructors in the official Python release."""
    def find_class(self, module, name):
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "_reconstruct":
            from numpy.lib import NumpyVersion
            if NumpyVersion(np.__version__) >= "2.0.0":
                from numpy._core.multiarray import _reconstruct
            else:
                from numpy.core.multiarray import _reconstruct
            return _reconstruct
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        if (module, name) == ("_codecs", "encode"):
            def encode(value, encoding):
                if encoding != "latin1":
                    raise ValueError("Unsupported DEAP encoding")
                return value.encode("latin1")
            return encode
        raise pickle.UnpicklingError("Only trusted preprocessed NumPy recordings are supported.")


def deap_trials(path, subject):
    if path.suffix.lower() == ".mat":
        bundle = loadmat(path, variable_names=["data", "labels"])
    else:
        with path.open("rb") as stream:
            bundle = _ArraysOnly(stream, encoding="latin1").load()
    data, scores = np.asarray(bundle["data"]), np.asarray(bundle["labels"])
    if (data.ndim != 3 or data.shape[1] < 32 or data.shape[2] != 8064 or
            scores.ndim != 2 or scores.shape[0] != data.shape[0] or scores.shape[1] < 2):
        raise ValueError("Expected DEAP trial × channel × 8064 data and valence/arousal scores.")
    for i, row in enumerate(scores):
        v, a = map(float, row[:2])
        if not (1 <= v <= 9 and 1 <= a <= 9):
            raise ValueError("DEAP valence/arousal outside the 1–9 scale.")
        # The first 384 samples contain the 3 s baseline, outside the stimulus.
        x = data[i, _indices(DEAP_ORDER), 384:]
        yield Trial("DEAP", subject, f"{path.stem}-{i+1}", 2*int(v > 5)+int(a > 5), _checked(x, 128))


def seed_trials(path, subject):
    mat = loadmat(path)
    labels_path = path.with_name("label.mat")
    labels = np.asarray((loadmat(labels_path) if labels_path.exists() else mat).get("label", [])).ravel()
    if len(labels) != 15 or not np.isin(labels, [-1, 0, 1]).all():
        raise ValueError("SEED requires label.mat or an embedded label vector with 15 entries in {-1,0,1}.")
    keys = {}
    for name in mat:
        match = re.search(r"eeg_?(\d+)$", name, re.I)
        if match:
            k = int(match[1])
            if k in keys:
                raise ValueError("Repeated SEED trial index.")
            keys[k] = name
    if set(keys) != set(range(1, 16)):
        raise ValueError("Expected SEED Preprocessed_EEG trials 1–15, not precomputed features.")
    for i in range(1, 16):
        x = mat[keys[i]]
        if x.ndim != 2 or x.shape[0] != 62:
            raise ValueError("Expected a 62 × samples SEED matrix.")
        yield Trial("SEED", subject, f"{path.stem}-{i}", int(labels[i-1])+1, _checked(x[_indices(SEED_ORDER)], 200))


class BCIDatasetLoader:
    def __init__(self, root=None):
        self.root = Path(root or os.getenv("EEG_DATA_DIR", DATA))

    def files(self, name):
        if name not in LABELS:
            raise ValueError("Unknown EEG dataset.")
        base = self.root / {"PhysioNet":"mne", "DEAP":"deap", "SEED":"seed"}[name]
        patterns = {"PhysioNet": r"S(\d+)R(\d+)\.edf", "DEAP":r"s(\d+)\.(?:dat|mat)", "SEED":r"(\d+)_\d+\.mat"}
        files, seen = [], set()
        for path in sorted(base.rglob("*")):
            m = re.fullmatch(patterns[name], path.name, re.I)
            if not m or not path.is_file():
                continue
            sid = int(m[1])
            if name == "PhysioNet" and int(m[2]) not in RUNS:
                continue
            key = sid if name == "DEAP" else (sid, path.stem.lower())
            if key in seen:
                raise ValueError(f"Duplicate {name} recording for {key}. Keep just one copy.")
            seen.add(key)
            files.append((sid, path))
        return files

    def trials(self, name, subject=None):
        found = False
        for sid, path in self.files(name):
            if subject is not None and subject != sid:
                continue
            found = True
            if name == "PhysioNet":
                run = int(path.stem.upper().split("R")[1])
                yield Trial(name, sid, path.stem, RUNS.index(run), read_physionet(path))
            elif name == "DEAP":
                yield from deap_trials(path, sid)
            else:
                yield from seed_trials(path, sid)
        if not found:
            raise FileNotFoundError(f"No local {name} recordings. See README.md for the expected folder and format.")

    def load_physionet(self, subject=1, run=1):
        trial = next((t for t in self.trials("PhysioNet", subject) if RUNS[t.target] == run), None)
        if trial is None:
            raise FileNotFoundError("Requested PhysioNet run is absent.")
        return trial.eeg, trial.fs

    def get_data(self, dataset_name="PhysioNet"):
        trial = next(self.trials(dataset_name))
        return trial.eeg, trial.fs

    def load_deap(self):
        return self.get_data("DEAP")

    def load_seed(self):
        return self.get_data("SEED")
