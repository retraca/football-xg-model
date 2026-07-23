"""
FastAPI backend serving the xG model: shot data for visualization, and a
live prediction endpoint that runs a shot through both trained models.
"""

import json
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.metrics import roc_auc_score

from features import build_feature_matrix
from train_model import ShotMLP

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MODEL_DIR = Path(__file__).resolve().parent / "trained_models"

app = FastAPI(title="Football xG Model API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_state = {}


@app.on_event("startup")
def load_everything():
    _state["df"] = pd.read_csv(DATA_DIR / "shots.csv")
    _state["encoder"] = json.loads((MODEL_DIR / "encoder.json").read_text())
    _state["feature_columns"] = json.loads((MODEL_DIR / "feature_columns.json").read_text())
    # joblib.load uses pickle under the hood, which is unsafe for untrusted
    # files -- these two are safe: they're produced by train_model.py in
    # this same repo and never come from an external/untrusted source.
    _state["scaler"] = joblib.load(MODEL_DIR / "scaler.joblib")
    _state["logreg"] = joblib.load(MODEL_DIR / "logreg.joblib")

    mlp = ShotMLP(len(_state["feature_columns"]))
    # weights_only=True: this file only contains a state_dict of tensors
    # (saved by train_model.py in this same repo), never untrusted input.
    mlp.load_state_dict(torch.load(MODEL_DIR / "mlp.pt", weights_only=True))
    mlp.eval()
    _state["mlp"] = mlp

    # score every non-penalty shot for the /shots endpoint
    df = _state["df"]
    scoreable = df[df["shot_type"] != "Penalty"].copy()
    X, _, _ = build_feature_matrix(scoreable, encoder=_state["encoder"], fit=False)
    X = X.reindex(columns=_state["feature_columns"], fill_value=0)
    X_s = _state["scaler"].transform(X.values)
    scoreable["our_xg_logreg"] = _state["logreg"].predict_proba(X_s)[:, 1]
    with torch.no_grad():
        scoreable["our_xg_mlp"] = torch.sigmoid(mlp(torch.tensor(X_s, dtype=torch.float32))).numpy()
    _state["scored_shots"] = scoreable


class ShotInput(BaseModel):
    x: float
    y: float
    body_part: str = "Right Foot"
    shot_type: str = "Open Play"
    technique: str = "Normal"
    under_pressure: bool = False
    first_time: bool = False
    n_defenders_in_frame: int = 0
    goalkeeper_visible: bool = True


@app.get("/")
def root():
    return {"status": "ok", "docs": "/docs"}


@app.get("/matches")
def matches():
    df = _state["df"]
    return (
        df[["match_id", "home_team", "away_team"]]
        .drop_duplicates()
        .to_dict(orient="records")
    )


@app.get("/shots")
def shots(match_id: Optional[int] = None):
    df = _state["scored_shots"]
    if match_id is not None:
        df = df[df["match_id"] == match_id]
    cols = [
        "match_id", "player", "team", "minute", "x", "y", "body_part",
        "shot_type", "outcome", "goal", "statsbomb_xg", "our_xg_logreg", "our_xg_mlp",
    ]
    return df[cols].to_dict(orient="records")


@app.post("/predict")
def predict(shot: ShotInput):
    row = pd.DataFrame([{
        "x": shot.x, "y": shot.y, "body_part": shot.body_part,
        "shot_type": shot.shot_type, "technique": shot.technique,
        "under_pressure": shot.under_pressure, "first_time": shot.first_time,
        "n_defenders_in_frame": shot.n_defenders_in_frame,
        "goalkeeper_visible": shot.goalkeeper_visible,
        "goal": 0,
    }])
    X, _, _ = build_feature_matrix(row, encoder=_state["encoder"], fit=False)
    X = X.reindex(columns=_state["feature_columns"], fill_value=0)
    X_s = _state["scaler"].transform(X.values)

    logreg_xg = float(_state["logreg"].predict_proba(X_s)[:, 1][0])
    with torch.no_grad():
        mlp_xg = float(torch.sigmoid(_state["mlp"](torch.tensor(X_s, dtype=torch.float32)))[0])

    return {"xg_logreg": round(logreg_xg, 4), "xg_mlp": round(mlp_xg, 4)}


@app.get("/model-performance")
def model_performance():
    df = _state["scored_shots"]
    return {
        "n_shots": len(df),
        "n_goals": int(df["goal"].sum()),
        "conversion_rate": round(float(df["goal"].mean()), 4),
        "auc_logreg": round(roc_auc_score(df["goal"], df["our_xg_logreg"]), 4),
        "auc_mlp": round(roc_auc_score(df["goal"], df["our_xg_mlp"]), 4),
        "auc_statsbomb_reference": round(
            roc_auc_score(df["goal"], df["statsbomb_xg"].fillna(0)), 4
        ),
        "note": "StatsBomb's own model uses freeze-frame defender/GK positions "
                "as features; ours uses shot geometry and context only. Their "
                "number is a reference point, not a benchmark we're trying to beat.",
    }
