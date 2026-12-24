"""Dataset-isolated training. All evaluation folds hold out entire participants."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from uuid import uuid4
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from dataset_loader import BCIDatasetLoader, CHANNELS, LABELS, RATES
from preprocessing import preprocess_window, windows, WINDOW_SECONDS
from feature_extraction import extract_features_from_window, NAMES
from model import HybridBCINet

BASE = Path(__file__).resolve().parent
RUNS_DIR = BASE / "runs"
CONFIG = {"cnn_filters":64, "lstm_units":32, "num_heads":4, "dropout_p":0.20}
SCHEMA = "native-2s-haar-v1"
_callback = None


def set_training_callback(fn):
    global _callback
    _callback = fn


def extract_dataset(name, loader):
    x, targets, groups, recs = [], [], [], []
    seen = set()
    for trial in loader.trials(name):
        recs.append(trial.recording)
        for _, raw in windows(trial):
            clean = preprocess_window(raw, trial.fs)
            row = extract_features_from_window(clean, trial.fs)
            key = row.tobytes()
            if key in seen:
                raise ValueError(f"Duplicate feature window found in {trial.recording}. Check the input files.")
            seen.add(key)
            x.append(row.reshape(len(CHANNELS), len(NAMES)))
            targets.append(trial.target)
            groups.append(trial.subject)
    if not x:
        raise ValueError("No complete EEG windows.")
    return np.stack(x), np.array(targets), np.array(groups), recs


def subject_splits(groups):
    ids = np.unique(groups)
    if len(ids) < 2:
        raise ValueError("At least two participants are required for subject-independent training.")
    for test in ids:
        yield int(test), np.flatnonzero(groups != test), np.flatnonzero(groups == test)


def make_model(name, config):
    return HybridBCINet(len(CHANNELS)*len(NAMES), num_channels=len(CHANNELS),
                        num_classes=len(LABELS[name]), **config)


def normalize(x, mean, scale):
    return ((x-mean)/scale).clamp(-8, 8)


def fit(name, x, y, epochs, seed, update):
    torch.manual_seed(seed)
    xx = torch.as_tensor(x, dtype=torch.float32)
    yy = torch.as_tensor(y, dtype=torch.long)
    mean = xx.mean(dim=0)
    std = xx.std(dim=0, unbiased=False)
    scale = torch.where(std < 1e-6, torch.ones_like(std), std)
    xx = normalize(xx, mean, scale)
    model = make_model(name, CONFIG)
    # Only train the classification head. Legacy regression targets were fabricated.
    counts = torch.bincount(yy, minlength=len(LABELS[name]))
    if (counts == 0).any():
        raise ValueError("A training fold lacks a labelled class. Add participants with complete labels.")
    weights = len(yy)/(len(counts)*counts.float())
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.005)
    for epoch in range(epochs):
        model.train()
        total = 0.
        for idx in torch.randperm(len(xx)).split(48):
            opt.zero_grad(set_to_none=True)
            logits = model(xx[idx])["emotion_logits"]
            loss = torch.nn.functional.cross_entropy(logits, yy[idx], weight=weights)
            if not torch.isfinite(loss):
                raise ValueError("Training diverged.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total += loss.item()*len(idx)
        update(epoch+1, total/len(xx))
    return model.eval(), mean, scale


def scores(true, pred, n):
    labels = np.arange(n)
    p,r,f,_ = precision_recall_fscore_support(true, pred, labels=labels, average="macro", zero_division=0)
    return {"accuracy":100*accuracy_score(true,pred), "precision":100*p, "recall":100*r, "f1_score":100*f,
            "confusion_matrix":confusion_matrix(true,pred,labels=labels).tolist()}


def run_dir(name, root=None):
    if name not in LABELS:
        raise ValueError("Unknown dataset")
    folder = Path(root or RUNS_DIR)/name
    pointer = folder/"current.txt"
    if not pointer.exists():
        return None
    token = pointer.read_text().strip()
    if len(token)!=32 or not all(c in "0123456789abcdef" for c in token):
        raise ValueError("Invalid experiment pointer")
    return folder/token


def train_model(dataset_name="PhysioNet", epochs=8, loader=None, output=None, seed=42):
    name = dataset_name
    if name not in LABELS or epochs < 1:
        raise ValueError("Select a labelled dataset and a positive epoch count.")
    torch.set_num_threads(max(1, min(4, int(os.environ.get("EEG_THREADS", "2")))))
    start = time.monotonic()
    x,y,groups,recs = extract_dataset(name, loader or BCIDatasetLoader())
    splits = list(subject_splits(groups))
    token = uuid4().hex
    directory = Path(output or RUNS_DIR)/name/token
    directory.mkdir(parents=True)
    meta = dict(schema=SCHEMA, dataset=name, fs=RATES[name], channels=CHANNELS, features=NAMES,
                labels=LABELS[name], window_seconds=WINDOW_SECONDS, config=CONFIG, seed=seed, epochs=epochs)
    folds, predictions = [], np.full_like(y,-1)
    for j, (held, tr, test) in enumerate([*splits, (None,np.arange(len(x)),None)]):
        def update(epoch, loss):
            state = dict(epoch=epoch, total_epochs=epochs, loss=loss, held_out=held,
                         progress=int(99*(j+epoch/epochs)/(len(splits)+1)))
            if _callback:
                _callback(state)
        model,mean,scale = fit(name,x[tr],y[tr],epochs,seed+j,update)
        if held is not None:
            with torch.no_grad():
                z = normalize(torch.tensor(x[test]),mean,scale)
                predictions[test] = torch.cat([model(b)["emotion_logits"].argmax(1) for b in z.split(64)]).numpy()
            fold = dict(held_out=held, train_subjects=np.unique(groups[tr]).tolist(), n_test=len(test),
                        **scores(y[test],predictions[test],len(LABELS[name])))
            folds.append(fold)
            print(f"Subject {held}, held out: {fold['accuracy']:.2f}% on {len(test)} windows", flush=True)
        filename = f"subject-{held}.pt" if held is not None else "all.pt"
        torch.save(dict(**meta, held_out=held, state=model.state_dict(), mean=mean, scale=scale), directory/filename)
    if (predictions < 0).any():
        raise RuntimeError("Incomplete out-of-fold predictions.")
    summary = {k:round(float(np.mean([f[k] for f in folds])),4) for k in ("accuracy","precision","recall","f1_score")}
    report = dict(**meta, **summary, run_id=token, subjects=np.unique(groups).tolist(), windows=len(y),
                  fold_accuracy_std=round(float(np.std([f["accuracy"] for f in folds])),4),
                  records=recs, folds=folds, pooled=scores(y,predictions,len(LABELS[name])),
                  training_time_sec=round(time.monotonic()-start,2),
                  protocol="Leave one subject out; mean over subjects; scaler and class weights fitted within fold")
    (directory/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False), encoding="utf8")
    # Publish the complete set atomically, leaving all previous experiments untouched.
    temp = directory.parent/(token+".tmp")
    temp.write_text(token)
    temp.replace(directory.parent/"current.txt")
    print(f"{name}: {len(y)} windows, LOSO accuracy {summary['accuracy']:.2f}%, macro F1 {summary['f1_score']:.2f}%",flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=list(LABELS), default="PhysioNet")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    train_model(args.dataset, args.epochs, BCIDatasetLoader(args.data_dir))
