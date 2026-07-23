"""
Trains two xG models on the shots dataset and compares them against
StatsBomb's own published xG values (not used as a training feature --
only as a benchmark to sanity-check this model's calibration):

1. Logistic regression -- the classic, interpretable baseline used
   throughout the public xG literature (Opta, Understat, etc. all publish
   logistic-regression xG models).
2. A small PyTorch MLP -- a non-linear model that can pick up interaction
   effects the logistic model can't (e.g. angle mattering more at short
   range than long range).

Penalties are excluded from training: their scoring probability is a
near-constant ~76-78% regardless of geometry, so including them would
just teach the model "penalty = high xG" rather than anything about shot
quality. This mirrors how public xG models (e.g. StatsBomb's own) handle
penalties as a separate case.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from features import build_feature_matrix

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MODEL_DIR = Path(__file__).resolve().parent / "trained_models"


class ShotMLP(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(X_train, y_train, X_val, y_val, epochs=200, lr=1e-3):
    torch.manual_seed(42)
    model = ShotMLP(X_train.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)

    best_val_loss = float("inf")
    best_state = None
    patience, bad_epochs = 20, 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(X_train_t)
        loss = loss_fn(logits, y_train_t)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = loss_fn(val_logits, y_val_t).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    return model


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_DIR / "shots.csv")
    df = df[df["shot_type"] != "Penalty"].reset_index(drop=True)
    print(f"Training on {len(df)} non-penalty shots ({df['goal'].sum()} goals, "
          f"{df['goal'].mean():.1%} conversion rate)")

    X, y, encoder = build_feature_matrix(df, fit=True)
    (MODEL_DIR / "encoder.json").write_text(json.dumps(encoder))
    (MODEL_DIR / "feature_columns.json").write_text(json.dumps(list(X.columns)))

    X_train, X_val, y_train, y_val = train_test_split(
        X.values, y.values, test_size=0.2, random_state=42, stratify=y.values
    )

    # --- Logistic regression baseline ---
    scaler = StandardScaler().fit(X_train)
    X_train_s, X_val_s = scaler.transform(X_train), scaler.transform(X_val)

    logreg = LogisticRegression(max_iter=1000).fit(X_train_s, y_train)
    logreg_probs = logreg.predict_proba(X_val_s)[:, 1]

    # --- PyTorch MLP ---
    mlp = train_mlp(X_train_s, y_train.astype(np.float32), X_val_s, y_val.astype(np.float32))
    with torch.no_grad():
        mlp_logits = mlp(torch.tensor(X_val_s, dtype=torch.float32))
        mlp_probs = torch.sigmoid(mlp_logits).numpy()

    print("\n--- Validation metrics ---")
    for name, probs in [("Logistic Regression", logreg_probs), ("PyTorch MLP", mlp_probs)]:
        auc = roc_auc_score(y_val, probs)
        ll = log_loss(y_val, probs)
        brier = brier_score_loss(y_val, probs)
        print(f"{name:22s}  AUC={auc:.3f}  LogLoss={ll:.3f}  Brier={brier:.3f}")

    # sanity check against StatsBomb's own published xG on the same validation shots
    sb_xg = df.iloc[y.index][df["shot_type"] != "Penalty"]
    val_idx = train_test_split(
        np.arange(len(df)), test_size=0.2, random_state=42, stratify=y.values
    )[1]
    sb_val_xg = df.iloc[val_idx]["statsbomb_xg"].fillna(0).values
    sb_auc = roc_auc_score(y_val, sb_val_xg)
    print(f"{'StatsBomb (reference)':22s}  AUC={sb_auc:.3f}  "
          f"(their model uses freeze-frame defender positions ours simplifies -- "
          f"this is a sanity check, not a competition)")

    import joblib
    joblib.dump(logreg, MODEL_DIR / "logreg.joblib")
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")
    torch.save(mlp.state_dict(), MODEL_DIR / "mlp.pt")
    print(f"\nSaved models to {MODEL_DIR}")


if __name__ == "__main__":
    main()
