"""Local EEG replay and subject-independent model evaluation."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
import os
import pickle
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
import torch
from fastapi import FastAPI, Depends, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from auth import router as auth_router, get_current_user
from database import get_sqlite_conn, init_mongodb
from dataset_loader import BCIDatasetLoader, Trial, CHANNELS, RATES, LABELS
from inference import CognitiveInferenceEngine
from preprocessing import WINDOW_SECONDS, HOP_SECONDS
from train import train_model, set_training_callback, run_dir
from utils import setup_logger

BASE = Path(__file__).resolve().parent
logger = setup_logger("Replay")
loader = BCIDatasetLoader()
ARTIFACTS = ["Ocular (Blink)", "Muscular (EMG)", "50/60Hz Line", "1/f Noise"]
SYNTH = "SYNTHETIC"
training_state = {"is_training":False, "progress":0, "epoch":0, "loss":0, "accuracy":None, "error":None}
conn = cursor = active = job = None
start_time = time.time()


class SimulationSettings(BaseModel):
    dataset_name: str
    recording: str | None = None
    artifacts: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class Stream:
    settings: SimulationSettings
    trial: Trial
    engine: CognitiveInferenceEngine
    eeg: np.ndarray
    meta: dict


def catalog():
    items = {}
    for name,fs in RATES.items():
        try:
            files = loader.files(name)
            error = None if files else f"No local {name} files"
        except ValueError as exc:
            files,error = [],str(exc)
        records = []
        for _,path in files:
            if name == "PhysioNet":
                records.append(path.stem)
            else:
                n = 40 if name == "DEAP" else 15
                records.extend(f"{path.stem}-{i+1}" for i in range(n))
        current = run_dir(name)
        trained = bool(current and (current/"all.pt").is_file() and (current/"report.json").is_file())
        items[name] = dict(name=name, subjects=len(set(sid for sid,_ in files)), local=bool(files),
                           ready=trained and bool(files), error=error or (None if trained else "Train this dataset first"),
                           channels=19, original_channels={"PhysioNet":64,"DEAP":32,"SEED":62}[name],
                           selected_channels=19, fs=fs, duration="2 s windows", source=name, labels=LABELS[name],
                           recordings=records, model_trained=trained)
    items[SYNTH] = dict(name="Synthetic demo", subjects=0,local=True,channels=19,fs=160,duration="60 s",
                        source="Synthetic signal",labels=[],recordings=["Demo"],ready=items["PhysioNet"]["model_trained"])
    return items


def demo_trial():
    rng = np.random.default_rng(5)
    t = np.arange(60*160)/160
    x = 12*np.sin(2*np.pi*10*t+rng.random((19,1))*6)+rng.normal(0,4,(19,t.size))
    return Trial(SYNTH,0,"Demo",-1,x)


def inject(x, fs, artifacts):
    y = x.copy()
    rng = np.random.default_rng(10)
    t = np.arange(x.shape[1])/fs
    scale = np.maximum(x.std(axis=1,keepdims=True),1e-8)
    if ARTIFACTS[0] in artifacts:
        y[:2] += 12*scale[:2]*np.exp(-((t%4-1)/.06)**2)
    if ARTIFACTS[1] in artifacts:
        y[[7,11]] += rng.normal(size=(2,len(t)))*scale[[7,11]]*(t%3<.5)
    if ARTIFACTS[2] in artifacts:
        y += scale*(np.sin(2*np.pi*50*t)+np.sin(2*np.pi*60*t))
    if ARTIFACTS[3] in artifacts:
        spectrum = np.fft.rfft(rng.normal(size=y.shape))
        spectrum[:,0] = 0
        spectrum[:,1:] /= np.sqrt(np.arange(1,spectrum.shape[1]))
        pink = np.fft.irfft(spectrum,n=len(t))
        y += .4*scale*pink/pink.std(axis=1,keepdims=True)
    return y


def prepare(settings):
    name = settings.dataset_name
    if set(settings.artifacts)-set(ARTIFACTS) or name not in (*LABELS,SYNTH):
        raise ValueError("Unknown dataset or artifact.")
    meta = catalog()
    if not meta[name]["ready"]:
        raise FileNotFoundError(meta[name].get("error") or "Train PhysioNet first.")
    rec = settings.recording
    if rec and rec not in meta[name]["recordings"]:
        raise ValueError("Unknown recording for this dataset.")
    if name == SYNTH:
        trial = demo_trial()
    else:
        sid = None
        if rec:
            sid = next(sid for sid,path in loader.files(name) if path.stem==rec.split("-")[0])
        trial = next((tr for tr in loader.trials(name,sid) if rec is None or tr.recording==rec),None)
        if trial is None:
            raise ValueError("Recording absent from this file.")
    engine = CognitiveInferenceEngine(name,trial.subject)
    meta[name]["unique_windows"] = engine.report["windows"] if name!=SYNTH else 0
    signal = inject(trial.eeg,engine.fs,settings.artifacts)
    short = {k:{field:v for field,v in row.items() if field!="recordings"} for k,row in meta.items()}
    return Stream(settings,trial,engine,signal,short)


@asynccontextmanager
async def lifespan(app):
    global active, conn, cursor, start_time
    torch.set_num_threads(2)
    start_time = time.time()
    conn,cursor = get_sqlite_conn(os.getenv("EEG_DB",str(BASE/"telemetry.db")))
    if os.getenv("MONGO_URL"):
        await init_mongodb()
    set_training_callback(training_state.update)
    active = None
    for name,item in catalog().items():
        if item["ready"] and name!=SYNTH:
            try:
                preferred = "S002R04" if name == "PhysioNet" and "S002R04" in item["recordings"] else None
                active = await asyncio.to_thread(prepare,SimulationSettings(dataset_name=name,recording=preferred))
                break
            except Exception as exc:
                logger.error("Could not start %s: %s",name,exc)
    yield
    if job and not job.done():
        await job
    set_training_callback(None)
    conn.close()
    active = conn = cursor = None


app = FastAPI(title="Neural-Link EEG Research",version="6.0",lifespan=lifespan)
app.include_router(auth_router,prefix="/auth")
app.add_middleware(CORSMiddleware,allow_origins=["http://localhost:5173","http://127.0.0.1:5173"],
                   allow_methods=["GET","POST"],allow_headers=["Authorization","Content-Type"])
app.mount("/dashboard",StaticFiles(directory=BASE/"dashboard",html=True),name="dashboard")


@app.get("/")
def home():
    return RedirectResponse("/dashboard/")


@app.get("/health")
async def health():
    return dict(status="ok",version="6.0",model_loaded=bool(active),db_status="ONLINE" if conn else "OFFLINE",
                current_dataset=active.trial.dataset if active else None, uptime=time.time()-start_time,
                log_count=conn.execute("SELECT COUNT(*) FROM logs").fetchone()[0] if conn else 0)


@app.get("/datasets")
async def datasets():
    meta = catalog()
    return dict(meta=meta,available=[k for k,v in meta.items() if v["ready"]],
                current=active.trial.dataset if active else None,recording=active.trial.recording if active else None,
                artifacts=active.settings.artifacts if active else [],artifact_options=ARTIFACTS)


@app.post("/simulate")
async def simulate(settings: SimulationSettings):
    global active
    try:
        new = await asyncio.to_thread(prepare,settings)
    except FileNotFoundError as exc:
        raise HTTPException(409,str(exc)) from exc
    except (ValueError,KeyError,RuntimeError,EOFError,OSError,pickle.UnpicklingError) as exc:
        raise HTTPException(422,str(exc)) from exc
    active = new
    return dict(status="ok",dataset_name=settings.dataset_name,recording=new.trial.recording,
                dataset_meta=new.meta[settings.dataset_name],artifacts=settings.artifacts)


@app.post("/train")
async def trigger_training(dataset: str | None = None, _user: dict=Depends(get_current_user)):
    global job
    name = dataset or (active.trial.dataset if active else "PhysioNet")
    if name not in LABELS or not catalog()[name]["local"]:
        raise HTTPException(409,"Select an installed, labelled dataset.")
    if training_state["is_training"]:
        return dict(status="already_training",progress=training_state["progress"])
    training_state.update(is_training=True, progress=0, epoch=0, error=None, dataset=name, accuracy=None)
    async def train_task():
        global active
        try:
            report = await asyncio.to_thread(train_model,dataset_name=name,epochs=8)
            before = active
            if not before or before.engine.dataset == name:
                updated = await asyncio.to_thread(prepare, before.settings if before else SimulationSettings(dataset_name=name))
                if active is before:
                    active = updated
            training_state.update(progress=100,accuracy=report["accuracy"] if report else None)
        except Exception as exc:
            training_state.update(error=str(exc))
            logger.error("Training failed: %s",exc)
        finally:
            training_state["is_training"] = False
    job = asyncio.create_task(train_task())
    return dict(status="training_started",dataset=name)


@app.get("/train-status")
async def status():
    return dict(**training_state,model_stats=await stats())


@app.get("/model-stats")
async def stats():
    return active.engine.get_model_stats() if active else {}


@app.get("/metrics")
async def metrics():
    return active.engine.report if active else {}


@app.get("/model-comparison")
async def comparison():
    if not active:
        return []
    return [dict(name="Held out S"+str(row["held_out"]),acc=row["accuracy"],precision=row["precision"],
                 recall=row["recall"],f1=row["f1_score"]) for row in active.engine.report["folds"]]


@app.get("/logs")
async def get_logs(
    limit: int = 100,
    offset: int = 0,
    emotion: str = None,
    min_confidence: float = None,
    max_confidence: float = None,
    search: str = None,
    since: float = None,
    until: float = None,
):
    try:
        conditions = []
        params: list = []

        if emotion and emotion.upper() != "ALL":
            conditions.append("UPPER(emotion) = ?")
            params.append(emotion.upper())

        if min_confidence is not None:
            conditions.append("confidence >= ?")
            params.append(min_confidence)

        if max_confidence is not None:
            conditions.append("confidence <= ?")
            params.append(max_confidence)

        if since is not None:
            conditions.append("timestamp >= ?")
            params.append(since)

        if until is not None:
            conditions.append("timestamp <= ?")
            params.append(until)

        if search:
            conditions.append(
                "(session_id LIKE ? OR emotion LIKE ? OR CAST(id AS TEXT) LIKE ?)"
            )
            like = f"%{search}%"
            params.extend([like, like, like])

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        query = f"SELECT * FROM logs {where} ORDER BY id DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        cursor.execute(query, params)
        rows = cursor.fetchall()
        columns = [col[0] for col in cursor.description]
        return [dict(zip(columns, row)) for row in rows]
    except Exception as exc:
        logger.error(f"Error fetching logs: {exc}")
        return []


@app.get("/logs/count")
async def get_logs_count(
    emotion: str = None,
    min_confidence: float = None,
    max_confidence: float = None,
    search: str = None,
    since: float = None,
    until: float = None,
):
    try:
        conditions = []
        params: list = []

        if emotion and emotion.upper() != "ALL":
            conditions.append("UPPER(emotion) = ?")
            params.append(emotion.upper())
        if min_confidence is not None:
            conditions.append("confidence >= ?")
            params.append(min_confidence)
        if max_confidence is not None:
            conditions.append("confidence <= ?")
            params.append(max_confidence)
        if since is not None:
            conditions.append("timestamp >= ?")
            params.append(since)
        if until is not None:
            conditions.append("timestamp <= ?")
            params.append(until)
        if search:
            conditions.append(
                "(session_id LIKE ? OR emotion LIKE ? OR CAST(id AS TEXT) LIKE ?)"
            )
            like = f"%{search}%"
            params.extend([like, like, like])

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        cursor.execute(f"SELECT COUNT(*) FROM logs {where}", params)
        return {"count": cursor.fetchone()[0]}
    except Exception as exc:
        logger.error(f"Error counting logs: {exc}")
        return {"count": 0}


def analyze(stream,offset):
    fs = stream.engine.fs
    window = stream.eeg[:,offset:offset+fs*WINDOW_SECONDS]
    output = stream.engine.predict(window)
    for key in ("raw_eeg","filtered_eeg"):
        output["research_data"][key] = np.round(output["research_data"][key],5).tolist()
    return output


def store_prediction(session,stamp,source,pred):
    conn.execute("""INSERT INTO logs
        (session_id,timestamp,dataset,focus,attention,stress,fatigue,emotion,valence,arousal,confidence,inference_latency)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""", (session,stamp,source,pred["focus"],pred["attention"],pred["stress"],
        pred["fatigue"],pred["task_condition"],pred["valence"],pred["arousal"],pred["confidence"],pred["inference_latency"]))
    conn.commit()


@app.get("/overview")
def overview():
    """Raw input extrema for the recording rail, including any injected noise."""
    stream = active
    if stream is None:
        raise HTTPException(409,"Select a recording first")
    x = stream.eeg
    indices = np.arange(0,x.shape[1],max(1,int(np.ceil(x.shape[1]/1800))))
    bounds = np.stack([np.minimum.reduceat(x,indices,axis=1), np.maximum.reduceat(x,indices,axis=1)],axis=-1)
    return dict(recording=stream.trial.recording,dataset=stream.trial.dataset,
                channels=CHANNELS,extrema=np.round(bounds,5).tolist())


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    stream = None
    paused = False
    speed = 1.0
    try:
        while True:
            if active is None:
                await ws.send_json({"error":"No trained dataset available. Check /datasets and train a local dataset."})
                await ws.close(code=1013)
                return
            if stream is not active:
                stream = active
                session = uuid4().hex[:12]
                start = time.monotonic()
                offset = count = 0
                sums = dict(focus=0.,attention=0.,stress=0.,confidence=0.)
                hits = {}
            tick = time.monotonic()
            data = await asyncio.to_thread(analyze,stream,offset)
            if stream is not active:
                continue
            tr = stream.trial
            stamp = time.time()
            pred = data["predictions"]
            pred["timestamp"] = stamp
            count += 1
            for key in sums:
                sums[key] += pred[key]
            label = pred["task_condition"]
            hits[label] = hits.get(label,0)+1
            elapsed = time.monotonic()-start
            store_prediction(session,stamp,tr.dataset,pred)
            fs = stream.engine.fs
            playback = dict(dataset=tr.dataset, recording=tr.recording, subject=tr.subject,
                            label=LABELS[tr.dataset][tr.target] if tr.target>=0 else None,
                            offset_samples=offset,rate=fs,duration=stream.eeg.shape[1]/fs,artifacts=stream.settings.artifacts)
            data.update(timestamp=stamp, playback=playback, model_stats=stream.engine.get_model_stats(),
                        dataset_meta=dict(**stream.meta,current=tr.dataset),training=training_state.copy(),
                        model_comparison=await comparison(),
                        session=dict(id=session,duration=elapsed,total_predictions=count,
                                     dominant_task_condition=max(hits,key=hits.get),
                                     **{"avg_"+k:v/count for k,v in sums.items()}),
                        system=dict(fps=round((count-1)/max(elapsed,0.001),1),uptime=stamp-start_time,
                                    db_health="ONLINE",inference_latency=pred["inference_latency"]))
            await ws.send_json(data)
            offset += round(fs*HOP_SECONDS)
            if offset+fs*WINDOW_SECONDS > stream.eeg.shape[1]:
                offset = 0
            # Wait for the next hop, or release exactly one new window on a paused seek.
            wait_start = time.monotonic()
            while stream is active:
                remaining = HOP_SECONDS/speed - (time.monotonic()-tick)
                if not paused and remaining <= 0:
                    break
                try:
                    command = await asyncio.wait_for(ws.receive_text(),.4 if paused else max(.001,remaining))
                except asyncio.TimeoutError:
                    if paused:
                        start += time.monotonic()-wait_start
                        wait_start = time.monotonic()
                        continue
                    break
                if command == "pause":
                    paused = True
                    wait_start = time.monotonic()
                    continue
                if command == "resume":
                    if paused:
                        start += time.monotonic()-wait_start
                    paused = False
                    break
                try:
                    ctrl = json.loads(command)
                    if not isinstance(ctrl,dict):
                        continue
                    if ctrl.get("speed") in (.25,.5,1,1.5,2,4):
                        speed = float(ctrl["speed"])
                    if isinstance(ctrl.get("paused"),bool):
                        paused = ctrl["paused"]
                    if "seek" in ctrl:
                        seconds = float(ctrl["seek"])
                        if not np.isfinite(seconds):
                            continue
                        last = stream.eeg.shape[1]-fs*WINDOW_SECONDS
                        offset = round(min(last/fs,max(0,seconds))*fs)
                        break
                except (TypeError,ValueError,OverflowError):
                    continue
    except (WebSocketDisconnect,ConnectionResetError):
        return
