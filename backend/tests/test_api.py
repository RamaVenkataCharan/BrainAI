from fastapi.testclient import TestClient
from main import app

import pytest

@pytest.fixture(autouse=True)
def local_client(monkeypatch):
    global client
    monkeypatch.setenv("EEG_DB", ":memory:")
    with TestClient(app) as client:
        yield


def test_read_logs():
    response = client.get("/logs")
    assert response.status_code == 200
    assert isinstance(response.json(), list)

def test_update_simulation():
    response = client.post(
        "/simulate",
        json={"dataset_name": "PhysioNet", "artifacts": ["Ocular (Blink)"]}
    )
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_auth_admin_login():
    response = client.post(
        "/auth/token",
        json={"username": "admin", "password": "admin"}
    )
    assert response.status_code == 200
    assert "access_token" in response.json()
    assert response.json()["role"] == "Admin"

def test_auth_researcher_login():
    """Researcher role was previously unreachable due to None password bug — now fixed."""
    response = client.post(
        "/auth/token",
        json={"username": "researcher", "password": "research123"}
    )
    assert response.status_code == 200
    assert response.json()["role"] == "Researcher"

def test_auth_student_login():
    """Student role was previously unreachable due to None password bug — now fixed."""
    response = client.post(
        "/auth/token",
        json={"username": "student", "password": "student123"}
    )
    assert response.status_code == 200
    assert response.json()["role"] == "Student"

def test_auth_invalid_login():
    response = client.post(
        "/auth/token",
        json={"username": "wrong", "password": "wrong"}
    )
    assert response.status_code == 401

def test_train_requires_auth():
    """POST /train must reject unauthenticated requests with 401."""
    response = client.post("/train")
    assert response.status_code == 401

def test_train_accepts_valid_token(monkeypatch):
    """POST /train must accept a request with a valid JWT."""
    import main
    monkeypatch.setattr(main, "train_model", lambda **kwargs: None)
    login = client.post("/auth/token", json={"username": "admin", "password": "admin"})
    token = login.json()["access_token"]
    response = client.post(
        "/train",
        headers={"Authorization": f"Bearer {token}"}
    )
    # 200 = training started; 200 with already_training is also acceptable
    assert response.status_code == 200


def test_atlas_and_replay_controls():
    import numpy as np
    import main
    from dataset_loader import CHANNELS

    ui = client.get("/dashboard/")
    assert "Electrode atlas" in ui.text
    for filename in ["app.css","app.js","atlas.js","charts.js","core.js","surface.js","vendor/three.min.js"]:
        assert client.get("/dashboard/" + filename).status_code == 200
    response = client.post("/simulate", json={"dataset_name":"PhysioNet","recording":"S002R04"})
    assert response.status_code == 200
    overview = client.get("/overview").json()
    assert overview["recording"] == "S002R04" and overview["channels"] == CHANNELS
    assert len(overview["extrema"]) == len(CHANNELS) == 19
    bounds = np.array(overview["extrema"])
    np.testing.assert_allclose(bounds[:,:,0].min(axis=1),main.active.eeg.min(axis=1), atol=1e-5)
    np.testing.assert_allclose(bounds[:,:,1].max(axis=1),main.active.eeg.max(axis=1), atol=1e-5)
    with client.websocket_connect("/ws") as ws:
        first = ws.receive_json()
        ws.send_text("pause")
        ws.send_json({"seek":18,"speed":2,"paused":True})
        selected = ws.receive_json()
        assert selected["playback"]["offset_samples"] == 18*160
        np.testing.assert_allclose(selected["research_data"]["raw_eeg"],main.active.eeg[:,2880:3200],atol=1e-5)
        ws.send_json({"seek":"invalid"})
        ws.send_json({"seek":-140,"paused":True})
        assert ws.receive_json()["playback"]["offset_samples"] == 0
        ws.send_json({"seek":1e6,"paused":True})
        assert ws.receive_json()["playback"]["offset_samples"] == main.active.eeg.shape[1]-320
        ws.send_text("resume")
        assert ws.receive_json()["playback"]["offset_samples"] == 0
        assert first["playback"]["rate"] == 160
