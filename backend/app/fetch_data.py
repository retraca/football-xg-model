"""
Downloads real event data from StatsBomb's free open-data project
(https://github.com/statsbomb/open-data) for the 2022 FIFA World Cup,
extracts shot events, and writes a clean shots dataset to data/shots.csv.

StatsBomb's open data is free to use for research/non-commercial purposes,
with attribution. See their license: https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf
"""

import json
import time
from pathlib import Path

import pandas as pd
import requests

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
COMPETITION_ID = 43  # FIFA World Cup
SEASON_ID = 106  # 2022

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_DIR = DATA_DIR / "raw_events"


def fetch_json(url: str) -> dict:
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.json()


def get_matches() -> list[dict]:
    matches_path = DATA_DIR / "wc2022_matches.json"
    if matches_path.exists():
        return json.loads(matches_path.read_text())
    matches = fetch_json(f"{BASE}/matches/{COMPETITION_ID}/{SEASON_ID}.json")
    matches_path.write_text(json.dumps(matches))
    return matches


def get_events(match_id: int) -> list[dict]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RAW_DIR / f"{match_id}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    events = fetch_json(f"{BASE}/events/{match_id}.json")
    cache_path.write_text(json.dumps(events))
    return events


def extract_shots(events: list[dict], match_id: int, match_meta: dict) -> list[dict]:
    rows = []
    for e in events:
        if e.get("type", {}).get("name") != "Shot":
            continue
        shot = e.get("shot", {})
        loc = e.get("location")
        if not loc or len(loc) < 2:
            continue

        # count defenders in the freeze frame between the shooter and goal
        freeze = shot.get("freeze_frame", []) or []
        defenders_in_frame = sum(
            1 for p in freeze if not p.get("teammate", True)
        )
        goalkeeper_in_frame = any(
            (not p.get("teammate", True)) and p.get("position", {}).get("name") == "Goalkeeper"
            for p in freeze
        )

        rows.append({
            "match_id": match_id,
            "home_team": match_meta["home_team"]["home_team_name"],
            "away_team": match_meta["away_team"]["away_team_name"],
            "player": e.get("player", {}).get("name"),
            "team": e.get("team", {}).get("name"),
            "minute": e.get("minute"),
            "x": loc[0],
            "y": loc[1],
            "body_part": shot.get("body_part", {}).get("name"),
            "shot_type": shot.get("type", {}).get("name"),
            "technique": shot.get("technique", {}).get("name"),
            "under_pressure": bool(e.get("under_pressure", False)),
            "first_time": bool(shot.get("first_time", False)),
            "outcome": shot.get("outcome", {}).get("name"),
            "statsbomb_xg": shot.get("statsbomb_xg"),
            "n_defenders_in_frame": defenders_in_frame,
            "goalkeeper_visible": goalkeeper_in_frame,
            "goal": 1 if shot.get("outcome", {}).get("name") == "Goal" else 0,
        })
    return rows


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    matches = get_matches()
    print(f"Found {len(matches)} matches in WC 2022.")

    all_shots = []
    for i, m in enumerate(matches):
        match_id = m["match_id"]
        try:
            events = get_events(match_id)
        except Exception as exc:
            print(f"  [{i+1}/{len(matches)}] match {match_id} failed: {exc}")
            continue
        shots = extract_shots(events, match_id, m)
        all_shots.extend(shots)
        print(f"  [{i+1}/{len(matches)}] {m['home_team']['home_team_name']} vs "
              f"{m['away_team']['away_team_name']}: {len(shots)} shots")
        time.sleep(0.05)  # be polite to raw.githubusercontent.com

    df = pd.DataFrame(all_shots)
    out_path = DATA_DIR / "shots.csv"
    df.to_csv(out_path, index=False)
    print(f"\nWrote {len(df)} shots ({df['goal'].sum()} goals) to {out_path}")


if __name__ == "__main__":
    main()
