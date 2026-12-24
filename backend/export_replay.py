"""Export a self-contained browser replay using stored held-out models and actual windows."""
from pathlib import Path
import json
import base64
import re
import torch
import numpy as np
from dataset_loader import BCIDatasetLoader, CHANNELS, LABELS
from inference import CognitiveInferenceEngine
from preprocessing import windows, HOP_SECONDS
from train import BASE

DISPLAY = CHANNELS


def export(output, seconds=12):
    torch.set_num_threads(2)
    replays, recordings = {}, {}
    models = {}
    for tr in BCIDatasetLoader().trials("PhysioNet"):
        if tr.subject not in models:
            models[tr.subject]=CognitiveInferenceEngine("PhysioNet",tr.subject)
        engine=models[tr.subject]
        if engine.held != tr.subject:
            raise ValueError("Expected an excluded participant model for export")
        recordings[tr.recording] = np.round(tr.eeg[:, :seconds*tr.fs], 4).tolist()
        frames = replays[tr.recording] = []
        for start, window in windows(tr,HOP_SECONDS):
            if start+window.shape[1]>seconds*tr.fs:
                break
            data=engine.predict(window)
            traces=data["research_data"]
            # Standardized display values at 0.001 SD resolution. Inference uses full precision.
            packed = np.rint(np.asarray(traces["filtered_eeg"])*1000).astype("<i2")
            view = {"channels":DISPLAY, "filtered16":base64.b64encode(packed).decode("ascii")}
            xai=data["xai"]
            frames.append(dict(playback=dict(recording=tr.recording,dataset=tr.dataset,rate=tr.fs,
                                duration=seconds,offset_samples=start,label=LABELS[tr.dataset][tr.target]),
                               research_data=view,model_stats=dict(run_id=engine.report["run_id"],held_out=engine.held),
                               session=dict(id=tr.recording),predictions=data["predictions"],bands=data["bands"],
                               signal_quality=data["signal_quality"],
                               xai={k:xai[k] for k in ("top","completeness_error","converged")}))
        print(tr.recording,len(frames),flush=True)
    catalog=dict(current="PhysioNet",recording="S002R04" if "S002R04" in replays else next(iter(replays)),artifacts=[],artifact_options=[],
                 meta=dict(PhysioNet=dict(ready=True,recordings=list(replays))))
    payload=json.dumps(dict(catalog=catalog,report=engine.report,replays=replays,recordings=recordings),allow_nan=False,
                       separators=(",",":")).replace("<",r"\u003c")
    assemble(payload,output)


def assemble(payload,output):
    d=BASE/"dashboard"
    def read(name):
        return (d/name).read_text(encoding="utf-8-sig")
    html=read("index.html").replace('<link rel="stylesheet" href="app.css">',"<style>"+read("app.css")+"</style>")
    html=re.sub(r'<script src="([^"]+)"></script>',lambda m: "<script>"+read(m[1]).replace("</script",r"<\/script")+"</script>",html)
    notices=read("vendor/NOTICE.txt")+"\n"+read("vendor/BrainNet-LICENSE.txt")
    embedded='<script id="offline" type="application/json">'+payload+'</script>'
    html=html.replace("<!-- replay-data -->",embedded+'<script type="text/plain" id="licenses">'+notices+'</script>')
    assert 'src="app.js"' not in html and 'id="offline"' in html
    Path(output).write_text(html,encoding="utf8")


if __name__=="__main__":
    export(BASE.parent/"Neural-Link-3D.html")
