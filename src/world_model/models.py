"""The four classical world models, all behind one interface.

Every model sees the same features (the state plus both paddle moves) and predicts the same
target: the change in state, `next_state - state`. Predicting the change rather than the next
state means a model that has learned nothing useful predicts "nothing moves", which is a much
smaller error than an arbitrary next state, and the ball's motion becomes nearly a constant
(its velocity) outside of bounces.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from world_model.env import STATE_NAMES

FEATURE_NAMES: tuple[str, ...] = (*STATE_NAMES, "left_move", "right_move")

MODEL_NAMES: tuple[str, ...] = ("linear", "knn", "random_forest", "lightgbm")


def features(states: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Model input: each state followed by its two paddle moves. Shape (rows, 8)."""
    return np.column_stack([states, actions]).astype(np.float64)


def make_estimator(name: str, seed: int = 0) -> Any:
    """A fresh, unfitted scikit-learn estimator with 6 outputs.

    Settings are fixed here so every experiment trains the same models:
    - k-NN works on distances, so features are standardised first: velocities are about 0.01
      while positions span 0 to 1, and without scaling the velocities would barely count.
    - The Random Forest grows each tree on a 20 % sample with at least 5 rows per leaf. Fully
      grown trees on ~800k rows would need several gigabytes and fit noise-free data no better.
    - LightGBM predicts one value per model, so it is wrapped to fit one booster per state value.
    """
    if name == "linear":
        return LinearRegression()
    if name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5, n_jobs=-1))
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=50, min_samples_leaf=5, max_samples=0.2, n_jobs=-1, random_state=seed
        )
    if name == "lightgbm":
        return MultiOutputRegressor(
            LGBMRegressor(
                n_estimators=500,
                learning_rate=0.05,
                num_leaves=63,
                random_state=seed,
                verbose=-1,
            )
        )
    raise ValueError(f"unknown model {name!r}, expected one of {MODEL_NAMES}")


class WorldModel:
    """A fitted estimator that predicts the next state from a state and an action."""

    def __init__(self, name: str, seed: int = 0) -> None:
        self.name = name
        self.estimator = make_estimator(name, seed)

    def fit(self, states: np.ndarray, actions: np.ndarray, next_states: np.ndarray) -> WorldModel:
        self.estimator.fit(features(states, actions), next_states - states)
        return self

    def predict_delta(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        return np.asarray(self.estimator.predict(features(states, actions)))

    def predict_next(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """One imagined step: the input state plus the predicted change."""
        return states + self.predict_delta(states, actions)
