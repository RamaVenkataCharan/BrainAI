"""Recompute the confusion matrices for all saved PhysioNet folds and check the standalone export."""
from pathlib import Path
import json
import base64
import numpy as np
import torch
from dataset_loader import BCIDatasetLoader, LABELS
from train import run_dir, normalize, extract_dataset, scores, BASE
from inference import CognitiveInferenceEngine


def verify():
    torch.set_num_threads(2)
    name="PhysioNet"
    loader=BCIDatasetLoader()
    report=json.loads((run_dir(name)/"report.json").read_text())
    html=(BASE.parent/"Neural-Link-3D.html").read_text(encoding="utf8")
    data=json.loads(html.split('<script id="offline" type="application/json">')[1].split("</script>")[0])
    assert data["report"]==report, "Regenerate the offline replay after retraining."
    x,y,groups,records=extract_dataset(name,loader)
    assert set(records)==set(data["replays"]) and len(x)==report["windows"]
    models={}
    for fold in report["folds"]:
        sid=fold["held_out"]
        engine=CognitiveInferenceEngine(name,sid)
        models[sid]=engine
        mask=groups==sid
        assert sid not in fold["train_subjects"] and engine.held==sid
        np.testing.assert_allclose(engine.mean.numpy(),torch.tensor(x[~mask]).mean(dim=0).numpy(),atol=1e-6)
        with torch.no_grad():
            z=normalize(torch.tensor(x[mask]),engine.mean,engine.scale)
            pred=torch.cat([engine.model(b)["emotion_logits"].argmax(1) for b in z.split(64)])
        summary=scores(y[mask],pred.numpy(),len(LABELS[name]))
        assert summary["confusion_matrix"]==fold["confusion_matrix"]
        assert abs(summary["accuracy"]-fold["accuracy"])<1e-5
        print("Matched subject",sid,"on",int(mask.sum()),"test windows.")
    count=0
    for tr in loader.trials(name):
        frames=data["replays"][tr.recording]
        assert len(frames)>1
        for j,frame in enumerate(frames):
            meta=frame["playback"]
            assert meta["offset_samples"]==j*40 and meta["label"]==LABELS[name][tr.target]
            assert frame["model_stats"]["held_out"]==tr.subject
            packed=np.frombuffer(base64.b64decode(frame["research_data"]["filtered16"]),dtype="<i2")
            assert packed.size==320*19 and len(frame["research_data"]["channels"])==19
            probs=frame["predictions"]["condition_probs"]
            assert abs(sum(probs.values())-100)<1e-4
            assert max(probs,key=probs.get)==frame["predictions"]["task_condition"]
            count+=1
        for frame in (frames[0],frames[-1]):
            start=frame["playback"]["offset_samples"]
            trial_window=tr.eeg[:,start:start+320]
            result=models[tr.subject].predict(trial_window)
            shown=np.frombuffer(base64.b64decode(frame["research_data"]["filtered16"]),dtype="<i2").reshape(19,320)/1000
            np.testing.assert_allclose(shown,result["research_data"]["filtered_eeg"],atol=.00051)
            np.testing.assert_allclose(np.array(data["recordings"][tr.recording])[:,start:start+320],trial_window,atol=.000051)
            np.testing.assert_allclose(list(result["predictions"]["condition_probs"].values()),
                list(frame["predictions"]["condition_probs"].values()),atol=1e-4)
    print("Verified",count,"replay frames and all",len(x),"held-out classifications.")


if __name__=="__main__":
    verify()
