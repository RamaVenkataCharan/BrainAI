"""A local preflight check. Never downloads recordings or retrains a model."""
from pathlib import Path
import json
import torch
from dataset_loader import BCIDatasetLoader, LABELS
from inference import CognitiveInferenceEngine
from preprocessing import windows
from train import run_dir


def check():
    torch.set_num_threads(2)
    source=BCIDatasetLoader()
    for name in LABELS:
        print(f"{name}: {len(source.files(name))} input files")
    for name in LABELS:
        if not source.files(name) or run_dir(name) is None:
            continue
        trial=next(source.trials(name))
        engine=CognitiveInferenceEngine(name,trial.subject)
        result=engine.predict(next(windows(trial))[1])
        json.dumps(result,allow_nan=False)
        print(f"OK: {name}, {trial.recording}, {engine.fs} Hz, 19 channels, {result['xai']['source']}")
        return
    raise SystemExit("Missing input or trained model. See README.md for dataset import and training.")


if __name__=="__main__":
    check()
