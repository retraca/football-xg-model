# Football xG Model

An Expected Goals (xG) model trained on real professional match data, served
through a small full-stack app: a Python/FastAPI backend running two trained
models (a logistic regression baseline and a PyTorch neural net), and a
React/TypeScript frontend that visualizes every shot on a pitch and lets you
click anywhere to get a live prediction.

**[→ Live interactive demo](https://claude.ai/code/artifact/7945cded-efa0-4f5f-86fc-2e2f6d4543ed)** — no setup needed, every prediction runs client-side off the actual trained model weights.

## Why this exists

A small, honest demonstration of applied ML in football analytics: real data,
a from-scratch model (not a wrapper around someone else's xG numbers), and a
straightforward comparison against a professional reference model rather than
an inflated claim of beating it.

## The data

[StatsBomb's free open-data project](https://github.com/statsbomb/open-data)
publishes full event data for real professional matches, free for
research/non-commercial use. This project uses the complete 2022 FIFA World
Cup: 64 matches, 1,494 shots, 195 goals.

Penalties are excluded from model training — their scoring probability is a
near-constant ~76-78% regardless of shot geometry, so including them would
just teach the model "penalty = high xG" instead of anything about shot
quality. This mirrors how public xG models handle them in practice.

## The models

**Features:** distance to goal, angle subtended by the goal mouth (the
standard geometry feature in public xG literature), body part, shot type,
technique, whether the shot was under pressure or first-time, and a count of
defenders visible in StatsBomb's freeze-frame data at the moment of the shot.

**Model 1 — Logistic regression.** The classic, interpretable baseline used
throughout the public xG literature.

**Model 2 — A small PyTorch MLP** (32 → 16 → 1, with dropout), to pick up
non-linear interaction effects the logistic model can't — e.g. angle
mattering more at short range than long range.

### Results (held-out validation set)

| Model | AUC | Log loss | Brier score |
|---|---|---|---|
| Logistic regression | 0.788 | 0.278 | 0.075 |
| PyTorch MLP | 0.793 | 0.276 | 0.077 |
| StatsBomb's own model (reference) | 0.829 | — | — |

StatsBomb's own published xG uses richer features than this project has
access to (full player-tracking freeze-frames, goalkeeper positioning
relative to the shot angle). Getting within ~0.04 AUC of a professional
model using just shot geometry and basic context is a reasonable, honest
result — not a claim of beating it.

**One observation worth being upfront about:** the two models sometimes
disagree meaningfully on close-range, dead-center shots — the MLP is
calibrated more conservatively there than the logistic model. Both are
monotonic and well-behaved with respect to distance and angle, so this reads
as a real calibration difference between the two model classes on a
relatively small dataset (1,430 shots), not a bug. More training data (more
seasons, more competitions) would be the natural next step to resolve it.

## Running it

```bash
# backend
cd backend
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cd app
python3 fetch_data.py     # pulls real shot data from StatsBomb's open-data repo (~2 min)
python3 train_model.py    # trains both models (~30 sec)
uvicorn main:app --port 8010

# frontend, in a second terminal
cd frontend
npm install
npm run dev
```

Then open the frontend URL Vite prints. Click anywhere on the pitch for a
live xG prediction.

## Structure

```
backend/app/
  fetch_data.py    -- downloads + parses StatsBomb open data into data/shots.csv
  features.py      -- geometry + feature engineering
  train_model.py   -- trains the logistic regression and PyTorch models
  main.py          -- FastAPI app serving shots, predictions, and model performance
frontend/src/
  Pitch.tsx        -- SVG pitch visualization + click-to-predict
  App.tsx          -- data fetching, stats panel
```

## Data attribution

Shot data © StatsBomb, used under their
[open data license](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf)
(free for research/non-commercial use, with attribution).
