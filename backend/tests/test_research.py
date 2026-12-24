from pathlib import Path
import json
import sys
import pickle

import numpy as np
import pytest
from scipy.io import savemat
from fastapi.testclient import TestClient
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import main
from dataset_loader import BCIDatasetLoader, deap_trials, seed_trials, read_physionet, CHANNELS
from preprocessing import preprocess_window, windows
from feature_extraction import extract_features_from_window
from inference import CognitiveInferenceEngine, integrated_gradients
from train import run_dir, subject_splits, train_model


@pytest.mark.parametrize("ext",["mat","dat"])
def test_deap_file(tmp_path, ext):
    path = tmp_path/("s01."+ext)
    x = np.zeros((4,40,8064),dtype=np.float32)
    x[:,:,:384] = -100
    x[:,:,384:] = np.arange(40)[None,:,None]
    data = dict(data=x,labels=np.array([[5,5],[4,7],[7,4],[7,8]]))
    if ext=="mat":
        savemat(path,data)
    else:
        path.write_bytes(pickle.dumps(data,protocol=2))
    rows = list(deap_trials(path,1))
    assert [t.target for t in rows]==[0,1,2,3]
    assert rows[0].eeg.shape==(19,7680)
    assert rows[0].eeg[CHANNELS.index("C3"),0]==6
    assert len(list(windows(rows[1])))==30


def test_seed_order_and_labels(tmp_path):
    p=tmp_path/"2_20131010.mat"
    savemat(p, {f"xy_eeg{i}":np.full((62,400),i) for i in reversed(range(1,16))})
    with pytest.raises(ValueError,match="label"):
        list(seed_trials(p,2))
    savemat(tmp_path/"label.mat",{"label":[-1,0,1]*5})
    trials=list(seed_trials(p,2))
    assert [t.target for t in trials]==[0,1,2]*5
    assert trials[9].eeg[1,2]==10 and trials[9].fs==200


@pytest.mark.parametrize("name",["DEAP","SEED","PhysioNet"])
def test_no_fake_input(tmp_path,name):
    with pytest.raises(FileNotFoundError):
        BCIDatasetLoader(tmp_path).get_data(name)


def test_damaged_edf_rejected(tmp_path):
    p=tmp_path/"broken.edf"
    p.write_bytes(b"invalid")
    with pytest.raises(ValueError):
        read_physionet(p)


@pytest.mark.parametrize("rate",[128,160,200])
def test_band_power_uses_native_rate(rate):
    x=np.tile(np.sin(2*np.pi*10*np.arange(2*rate)/rate),(19,1))
    features=extract_features_from_window(preprocess_window(x,rate),rate).reshape(19,27)
    assert np.all(features[:,:5].argmax(1)==2)


def test_subject_disjointness():
    g=np.array([1,1,2,2,2,3])
    indices=[]
    for held,tr,te in subject_splits(g):
        assert set(g[tr]).isdisjoint(g[te]) and set(g[te])=={held}
        indices.extend(te)
    assert sorted(indices)==list(range(len(g)))
    with pytest.raises(ValueError):
        list(subject_splits(np.ones(7)))


def test_explanation_depends_on_target():
    class Toy(torch.nn.Module):
        def forward(self,x):
            return {"emotion_logits":torch.stack((2*x[:,0,0],-x[:,0,1]),dim=1)}
    x=torch.ones(1,19,27)
    m=Toy().eval()
    a,_,err=integrated_gradients(m,x,0)
    b,_,_=integrated_gradients(m,x,1)
    assert a[0,0]==2 and b[0,1]==-1 and not b[0,0] and abs(err)<1e-6


def test_replay_and_atomic_switch(monkeypatch,tmp_path):
    monkeypatch.setenv("EEG_DB",":memory:")
    with TestClient(main.app) as client:
        assert client.get("/health").json()["model_loaded"]
        assert client.get("/dashboard/").status_code==200
        assert client.post("/simulate",json={"dataset_name":"PhysioNet","recording":"S002R04"}).status_code==200
        before=main.active
        with monkeypatch.context() as local:
            local.setattr(main,"loader",BCIDatasetLoader(tmp_path))
            assert client.post("/simulate",json={"dataset_name":"DEAP"}).status_code==409
            assert main.active is before
        with client.websocket_connect("/ws") as ws:
            d=ws.receive_json()
            second=ws.receive_json()
            assert d["playback"]["label"]=="Fist imagery"
            assert d["model_stats"]["held_out"]==2
            assert second["playback"]["offset_samples"]==40
            assert len(d["research_data"]["raw_eeg"][0])==320
            assert d["predictions"]["emotion"] is None
            assert sum(d["predictions"]["condition_probs"].values())==pytest.approx(100)
            assert d["xai"]["target"]==d["predictions"]["task_condition"]
            assert sum(d["xai"]["feature_importance"].values())==pytest.approx(1,abs=1e-5)
            assert len(client.get("/logs").json())>=2
            assert client.post("/simulate",json={"dataset_name":"SYNTHETIC"}).status_code==200
            new=ws.receive_json()
            assert new["playback"]["dataset"]=="SYNTHETIC"
            assert new["playback"]["label"] is None
            assert new["session"]["id"]!=d["session"]["id"]


def test_saved_folds_and_window_counts():
    r=json.loads((run_dir("PhysioNet")/"report.json").read_text())
    assert r["windows"]==sum(row["n_test"] for row in r["folds"])
    assert all(f["held_out"] not in f["train_subjects"] for f in r["folds"])
    engine=CognitiveInferenceEngine("PhysioNet",1)
    assert engine.held==1
    with pytest.raises(ValueError):
        engine.predict(np.zeros((19,250)))


@pytest.mark.parametrize("name",["DEAP","SEED"])
def test_fixture_training_end_to_end(name,tmp_path):
    # Short format fixtures live only in a temporary directory and never enter the real reports.
    rng=np.random.default_rng(7)
    folder=tmp_path/name.lower()
    folder.mkdir()
    for s in (1,2):
        if name=="DEAP":
            savemat(folder/f"s0{s}.mat",{"data":rng.normal(size=(4,32,8064)),
                                        "labels":[[2,2],[2,7],[7,2],[7,7]]})
        else:
            savemat(folder/"label.mat",{"label":[-1,0,1]*5})
            savemat(folder/f"{s}_20131011.mat",{f"xy_eeg{i}":rng.normal(size=(62,400)) for i in range(1,16)})
    loader=BCIDatasetLoader(tmp_path)
    report=train_model(name,epochs=1,loader=loader,output=tmp_path/"checkpoints")
    assert len(report["subjects"])==2
    model=CognitiveInferenceEngine(name,1,root=tmp_path/"checkpoints")
    trial=next(loader.trials(name))
    result=model.predict(next(windows(trial))[1])
    assert result["predictions"]["emotion"] in report["labels"]
    assert len(result["predictions"]["condition_probs"])==(3 if name=="SEED" else 4)
