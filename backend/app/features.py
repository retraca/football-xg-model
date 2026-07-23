"""
Feature engineering for the xG model.

StatsBomb's pitch coordinate system is 120 (length) x 80 (width) yards,
attacking goal centered at x=120, y=40. The goal is 8 yards wide, so the
posts sit at y=36 and y=44.
"""

import numpy as np
import pandas as pd

GOAL_X = 120.0
GOAL_Y = 40.0
POST_TOP = 36.0
POST_BOTTOM = 44.0

CATEGORICAL_COLUMNS = ["body_part", "shot_type", "technique"]
NUMERIC_COLUMNS = [
    "distance_to_goal",
    "angle_to_goal",
    "under_pressure",
    "first_time",
    "n_defenders_in_frame",
    "goalkeeper_visible",
]


def add_geometry(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    dx = GOAL_X - df["x"]
    dy = GOAL_Y - df["y"]
    df["distance_to_goal"] = np.sqrt(dx**2 + dy**2)

    # angle subtended by the goal mouth from the shot location -- the
    # standard xG-model geometry feature. Wider angle = easier chance.
    angle_top = np.arctan2(POST_TOP - df["y"], dx)
    angle_bottom = np.arctan2(POST_BOTTOM - df["y"], dx)
    df["angle_to_goal"] = np.abs(angle_bottom - angle_top)

    df["under_pressure"] = df["under_pressure"].astype(int)
    df["first_time"] = df["first_time"].astype(int)
    df["goalkeeper_visible"] = df["goalkeeper_visible"].astype(int)
    return df


def build_feature_matrix(df: pd.DataFrame, encoder=None, fit: bool = False):
    """
    Returns (X, y, encoder). One-hot encodes the categorical columns and
    concatenates with the numeric ones. Pass a fitted `encoder` (a dict of
    {column: [known_categories]}) at inference time to keep columns aligned.
    """
    df = add_geometry(df)

    if fit:
        encoder = {col: sorted(df[col].dropna().unique().tolist()) for col in CATEGORICAL_COLUMNS}

    pieces = [df[NUMERIC_COLUMNS].reset_index(drop=True)]
    for col in CATEGORICAL_COLUMNS:
        for cat in encoder[col]:
            pieces.append((df[col] == cat).astype(int).rename(f"{col}__{cat}").reset_index(drop=True))

    X = pd.concat(pieces, axis=1)
    y = df["goal"].reset_index(drop=True) if "goal" in df.columns else None
    return X, y, encoder
