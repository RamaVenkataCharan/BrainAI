"""Replay one complete window at a time. Each explanation targets that exact prediction."""
from __future__ import annotations

import json
import time
import numpy as np
import torch

from dataset_loader import CHANNELS, RATES, LABELS
from preprocessing import preprocess_window, WINDOW_SECONDS
from feature_extraction import BANDS, NAMES, extract_features_from_window
from train import make_model, normalize, run_dir, SCHEMA


def integrated_gradients(model, x, target, steps=32):
    """Midpoint path integral from the training mean to the standardized features."""
    if model.training or steps < 2 or x.shape[0] != 1:
        raise ValueError("Integrated Gradients needs a single example and an eval-mode model.")
    with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
        alpha = (torch.arange(steps, device=x.device, dtype=x.dtype)+.5)/steps
        path = (alpha[:,None,None]*x.detach()).requires_grad_()
        output = model(path)["emotion_logits"][:,target].sum()
        grad, = torch.autograd.grad(output,path)
        attr = x.detach()[0]*grad.mean(dim=0)
    with torch.no_grad():
        end, start = model(torch.cat((x,torch.zeros_like(x))))["emotion_logits"][:,target].tolist()
    delta = end-start
    return attr.detach().cpu().numpy(), delta, delta-float(attr.sum())


def explain(model, x, target, label):
    attr, delta, error = integrated_gradients(model,x,target)
    if abs(error) > max(.02,.05*abs(delta)):
        attr,delta,error = integrated_gradients(model,x,target,128)
    mass = np.abs(attr)
    total = max(1e-12,float(mass.sum()))
    weights = {k:float(mass[:,i].sum())/total for i,k in enumerate(NAMES)}
    channels = {k:float(mass[i].sum())/total for i,k in enumerate(CHANNELS)}
    top = []
    for index in np.argsort(-mass.ravel())[:6]:
        row, col = np.unravel_index(index, mass.shape)
        top.append(dict(channel=CHANNELS[row],feature=NAMES[col],signed=float(attr[row,col])))
    return dict(attribution_method="Integrated Gradients", source="Integrated Gradients", target=label,
                baseline="Training-fold mean", is_proxy=False, feature_importance=weights,
                channel_importance=channels, top=top, primary_driver=top[0]["channel"]+" / "+top[0]["feature"],
                logit_change=delta, completeness_error=error,
                converged=abs(error)<=max(.02,.05*abs(delta)))


class CognitiveInferenceEngine:
    architecture = "CNN + BiLSTM + Transformer"

    def __init__(self, dataset="PhysioNet", subject=1, root=None):
        self.stream = dataset
        self.dataset = "PhysioNet" if dataset == "SYNTHETIC" else dataset
        self.subject = subject
        directory = run_dir(self.dataset,root)
        if directory is None:
            raise FileNotFoundError(f"Train {self.dataset} before replay.")
        self.report = json.loads((directory/"report.json").read_text(encoding="utf8"))
        held = subject if subject in self.report["subjects"] and dataset != "SYNTHETIC" else None
        checkpoint = directory / (f"subject-{held}.pt" if held is not None else "all.pt")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        expected = dict(dataset=self.dataset, channels=CHANNELS, labels=LABELS[self.dataset], schema=SCHEMA,
                        features=NAMES, fs=RATES[self.dataset], held_out=held, window_seconds=WINDOW_SECONDS)
        if any(state.get(k)!=v for k,v in expected.items()):
            raise ValueError("Checkpoint incompatible with this dataset or preprocessing pipeline. Retrain.")
        self.model = make_model(self.dataset, state["config"])
        self.model.load_state_dict(state["state"])
        self.model.eval()
        self.mean,self.scale = state["mean"],state["scale"]
        self.held = held
        self.is_loaded = True
        self.fs = state["fs"]
        self.n_params = sum(v.numel() for v in self.model.parameters())

    def get_model_stats(self):
        r = self.report
        return dict(architecture=self.architecture, architecture_full=self.architecture, framework="PyTorch",
                    device="CPU", device_name="CPU", version=SCHEMA, parameters=f"{self.n_params:,}",
                    raw_parameters=self.n_params, epoch=r["epochs"], status="Active", source="Leave one subject out",
                    accuracy=r["accuracy"], cross_val_score=r["accuracy"], f1_score=r["f1_score"],
                    precision=r["precision"], recall=r["recall"], roc_auc=None, training_time_sec=r["training_time_sec"],
                    held_out=self.held, run_id=r["run_id"], dataset=self.dataset, windows=r["windows"])

    def predict(self, raw):
        start = time.perf_counter()
        if raw.shape != (len(CHANNELS), self.fs*WINDOW_SECONDS):
            raise ValueError("Provide a complete two-second window at the checkpoint sampling rate.")
        clean,outliers,flat = preprocess_window(raw, self.fs, diagnostics=True)
        features = extract_features_from_window(clean, self.fs).reshape(len(CHANNELS),len(NAMES))
        x = normalize(torch.tensor(features)[None],self.mean,self.scale)
        with torch.no_grad():
            probs = self.model(x)["emotion_logits"].softmax(1)[0].tolist()
            activations = self.model.res1.conv1(x)[0,:,:5].tolist()
        target = int(np.argmax(probs))
        label = LABELS[self.dataset][target]
        attr = explain(self.model, x, target, label)
        bands = {k.lower():float(features[:,i].mean()) for i,k in enumerate(BANDS)}
        frac = np.where(flat,1.,outliers)
        channels = [dict(name=ch, quality=100*(1-float(frac[i])), artifact=bool(frac[i]),
                         power=float(np.mean(raw[i]**2)), noise=float(frac[i]))
                    for i,ch in enumerate(CHANNELS)]
        regions = {"Frontal":[0,1,2,3,4,5,6], "Temporal":[7,11], "Central":[8,9,10],
                   "Parietal":[12,13,14,15,16], "Occipital":[17,18]}
        region = {k:float(np.sum(features[idx,1:4],axis=1).mean())*100 for k,idx in regions.items()}
        # Display-only band ratios. They are neither learned emotional targets nor inputs to the classifier.
        a,b,t,d = (bands[k] for k in ("alpha","beta","theta","delta"))
        def ratio(v,w):
            return 100*v/max(v+w,1e-10)
        scores = dict(focus=ratio(b,t), attention=ratio(b,a+t), stress=ratio(b,a), fatigue=ratio(t+d,b))
        valence = sum(probs[2:]) if self.dataset=="DEAP" else None
        arousal = (probs[1]+probs[3]) if self.dataset=="DEAP" else None
        preds = dict(task_condition=label, task_alias=label, emotion=label if self.dataset!="PhysioNet" else None,
                     condition_probs=dict(zip(LABELS[self.dataset],[100*p for p in probs])),
                     confidence=100*probs[target], raw_confidence=100*probs[target],
                     valence=valence, arousal=arousal, is_proxy=True, **scores,
                     inference_latency=round((time.perf_counter()-start)*1000,2))
        message = f"{label} has the highest model score. Largest absolute attribution: {attr['primary_driver']}. "
        if self.dataset == "PhysioNet":
            message += "Labels describe recording tasks. The four band ratios are illustrative proxies only."
        if self.stream == "SYNTHETIC":
            message = "Synthetic input for demonstration only. " + message
        return dict(bands=bands, predictions=preds, xai=attr,
                    signal_quality=dict(quality_percent=100*(1-float(frac.mean())),noise_level=float(frac.mean()),
                                        artifact_detected=bool(frac.any()),snr_db=None),
                    channel_analytics=channels, region_activity=region, ai_assistant=message,
                    signals=dict(zip(CHANNELS,raw[:,-1].tolist())),
                    research_data=dict(raw_eeg=raw.tolist(),filtered_eeg=clean.tolist(),feature_vector=features.ravel().tolist(),
                                       activations=activations, channels=CHANNELS, fs=self.fs))
