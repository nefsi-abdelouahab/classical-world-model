"""Autoregressive rollout: let a model imagine the game, and measure how long it stays right.

A rollout starts from one real state. The model predicts the next state, and that prediction,
not the real state, becomes its next input. The paddle moves are the ones really played in the
recorded episode, so the imagined game and the real one receive exactly the same actions and any
difference comes from the model alone.

The **imagination horizon** is the number of imagined steps before the imagined ball drifts
further than a threshold from the real ball. It is reported as a distribution over many start
states, and at several thresholds, never as a single number.

    python -m world_model.rollout

writes every horizon to `results/rollout_horizons.csv` and a summary per model to
`results/rollout_summary.csv`. It needs the trained models in `models/` (`python -m
world_model.train`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Protocol

import joblib
import numpy as np
import pandas as pd

from world_model.data import Dataset, load_dataset
from world_model.env import (
    BALL_VX,
    BALL_VY,
    BALL_X,
    BALL_Y,
    PADDLE_LEFT,
    PADDLE_RIGHT,
    PongConfig,
)
from world_model.events import step_events
from world_model.models import MODEL_NAMES

ROLLOUT_STEPS = 300
"""Length of every rollout. A start state is used only if its episode lasts that long after it,
so every rollout can be compared with the real game for all of its steps."""

THRESHOLDS: tuple[float, ...] = (0.02, 0.05, 0.1)
"""Drift thresholds. `0.05` is the main one (owner's decision); the others check that the
conclusions do not depend on it."""

MAIN_THRESHOLD = 0.05


class Predictor(Protocol):
    def predict_next(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray: ...


class KeepVelocity:
    """Rule-based baseline: the ball keeps its velocity and never bounces; paddles follow their
    moves. Exact in free flight, wrong from the first bounce on."""

    name = "keep_velocity"

    def __init__(self, config: PongConfig | None = None) -> None:
        self.config = config or PongConfig()

    def predict_next(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        cfg = self.config
        half = cfg.paddle_height / 2
        nxt = states.copy()
        nxt[:, BALL_X] += states[:, BALL_VX]
        nxt[:, BALL_Y] += states[:, BALL_VY]
        for column, move in ((PADDLE_LEFT, actions[:, 0]), (PADDLE_RIGHT, actions[:, 1])):
            nxt[:, column] = np.clip(states[:, column] + move * cfg.paddle_speed, half, 1 - half)
        return nxt


def pick_starts(
    dataset: Dataset,
    n_starts: int,
    steps: int,
    seed: int = 0,
    episodes: np.ndarray | None = None,
) -> np.ndarray:
    """Row indices of start states, drawn at random from the test episodes only.

    A row qualifies if its episode has at least `steps` rows from it onwards. Long rallies are
    therefore over-represented: that is the price of comparing every rollout with the real game
    over its full length. `episodes`, if given, further restricts the draw to those episodes.
    """
    ids = dataset.episode_id
    if ids[0] != 0 or not np.all(np.isin(np.diff(ids), (0, 1))):
        raise ValueError("rows must be ordered by episode, with episode ids 0, 1, 2, ...")
    last_row = np.flatnonzero(np.diff(dataset.episode_id, append=-1))
    episode_end = last_row[dataset.episode_id]
    remaining = episode_end - np.arange(len(dataset.episode_id)) + 1
    allowed = dataset.is_test() & (remaining >= steps)
    if episodes is not None:
        allowed &= np.isin(ids, episodes)
    candidates = np.flatnonzero(allowed)
    if len(candidates) < n_starts:
        raise ValueError(f"only {len(candidates)} test rows have {steps} steps left")
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(candidates, n_starts, replace=False))


def real_trajectories(
    dataset: Dataset, starts: np.ndarray, steps: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each start: the real start state, the moves played, and the real states that follow.

    Returns `(start_states (n, 6), actions (n, steps, 2), real (n, steps, 6))`, where
    `real[:, k]` is the real state after `k + 1` steps.
    """
    rows = starts[:, None] + np.arange(steps)
    return dataset.states[starts], dataset.actions[rows], dataset.next_states[rows]


def rollout(model: Predictor, start_states: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Imagine `actions.shape[1]` steps from each start state. Returns shape (n, steps, 6).

    All start states advance together, one model call per step.
    """
    n, steps = actions.shape[:2]
    imagined = np.empty((n, steps, start_states.shape[1]))
    state = start_states.copy()
    for t in range(steps):
        state = model.predict_next(state, actions[:, t])
        imagined[:, t] = state
    return imagined


def ball_drift(imagined: np.ndarray, real: np.ndarray) -> np.ndarray:
    """Distance between the imagined and the real ball after each step. Shape (n, steps)."""
    ball = [BALL_X, BALL_Y]
    return np.linalg.norm(imagined[..., ball] - real[..., ball], axis=-1)


def horizon(drift: np.ndarray, threshold: float) -> np.ndarray:
    """Steps survived before the drift first exceeds `threshold`. Shape (n,).

    A rollout that never exceeds it gets the full length: it is *censored*, its true horizon is
    at least that long. `0` means the very first imagined step was already too far.
    """
    exceeded = drift > threshold
    first = exceeded.argmax(axis=1)
    return np.where(exceeded.any(axis=1), first, drift.shape[1])


def first_event_step(dataset: Dataset, starts: np.ndarray, steps: int) -> np.ndarray:
    """Step number (1-based) of the first bounce or miss in the real game after each start.

    `steps + 1` if the ball flies freely for the whole rollout.
    """
    rows = starts[:, None] + np.arange(steps)
    events = step_events(dataset.states[rows.ravel()], dataset.next_states[rows.ravel()])
    not_free = (events != "free").reshape(rows.shape)
    return np.where(not_free.any(axis=1), not_free.argmax(axis=1) + 1, steps + 1)


def evaluate(
    models: dict[str, Predictor],
    dataset: Dataset,
    n_starts: int = 1000,
    steps: int = ROLLOUT_STEPS,
    thresholds: tuple[float, ...] = THRESHOLDS,
    seed: int = 0,
) -> pd.DataFrame:
    """Roll out every model from the same start states. One row per start, model and threshold."""
    starts = pick_starts(dataset, n_starts, steps, seed)
    start_states, actions, real = real_trajectories(dataset, starts, steps)
    first_event = first_event_step(dataset, starts, steps)

    frames = []
    for name, model in models.items():
        drift = ball_drift(rollout(model, start_states, actions), real)
        for threshold in thresholds:
            h = horizon(drift, threshold)
            frames.append(
                pd.DataFrame(
                    {
                        "start_row": starts,
                        "model": name,
                        "threshold": threshold,
                        "horizon": h,
                        "censored": h == steps,
                        "first_event_step": first_event,
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def summarise(horizons: pd.DataFrame) -> pd.DataFrame:
    """Distribution of the horizon per model and threshold."""
    grouped = horizons.groupby(["threshold", "model"], sort=False)["horizon"]
    summary = pd.DataFrame(
        {
            "p25": grouped.quantile(0.25),
            "median": grouped.median(),
            "p75": grouped.quantile(0.75),
            "mean": grouped.mean().round(1),
            "censored_share": horizons.groupby(["threshold", "model"], sort=False)[
                "censored"
            ].mean(),
        }
    )
    return summary.reset_index()


def load_models(model_dir: Path) -> dict[str, Predictor]:
    models: dict[str, Predictor] = {KeepVelocity.name: KeepVelocity()}
    for name in MODEL_NAMES:
        models[name] = joblib.load(model_dir / f"{name}.joblib")
    return models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data/raw/episodes.npz"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--starts", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=ROLLOUT_STEPS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    dataset = load_dataset(args.data)
    horizons = evaluate(
        load_models(args.model_dir), dataset, args.starts, args.steps, seed=args.seed
    )
    summary = summarise(horizons)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    horizons.to_csv(args.out_dir / "rollout_horizons.csv", index=False, lineterminator="\n")
    summary.to_csv(args.out_dir / "rollout_summary.csv", index=False, lineterminator="\n")
    print(f"{args.starts} start states, {args.steps} steps each, test episodes only\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
