"""Experiment E3: how do the models behave at ball speeds they never saw in training?

The models were trained on speeds `0.010 – 0.020` only. This experiment records new test
episodes with speeds spread evenly over `0.010 – 0.030`, with the same recording policy, and
scores the **same trained models** on them, in four speed bands:

| Band | Seen in training? |
|---|---|
| 0.010 – 0.015 | yes |
| 0.015 – 0.020 | yes |
| 0.020 – 0.025 | no, just above the training range |
| 0.025 – 0.030 | no, the range reserved for E3 |

A faster ball bounces more often per step, so even a perfect model has a shorter horizon in
steps at high speed. Two measures correct for that: the `keep_velocity` baseline, which fails at
the first bounce at every speed, and the **distance** the ball travels before the horizon
(`horizon x speed`, in field units). Bounces are spaced along the ball's path by distance, not
by steps, so the distance a model imagines does not depend on the speed by itself.

Rollouts are 150 steps here, not 300: fast balls end episodes sooner, and requiring 300 steps
left would keep only the rare long rallies at high speed.

    python -m world_model.speed_generalization

writes `results/speed_single_step.csv` and `results/speed_rollouts.csv`.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from world_model.bounces import relative_speed_error
from world_model.data import Dataset, record_dataset
from world_model.env import BALL_X, BALL_Y
from world_model.events import step_events
from world_model.rollout import (
    MAIN_THRESHOLD,
    Predictor,
    ball_drift,
    first_event_step,
    horizon,
    load_models,
    pick_starts,
    real_trajectories,
    rollout,
)

SPEED_RANGE = (0.010, 0.030)
BAND_EDGES = (0.010, 0.015, 0.020, 0.025, 0.030)
BANDS: tuple[str, ...] = ("0.010-0.015", "0.015-0.020", "0.020-0.025", "0.025-0.030")
SEEN_BANDS: tuple[str, ...] = BANDS[:2]
E3_STEPS = 150
RECORD_SEED = 1
"""Different from the training data's seed 0, so these are new episodes."""


def record_speed_sweep(n_episodes: int, seed: int = RECORD_SEED) -> Dataset:
    """New episodes with speeds uniform over SPEED_RANGE, all of them for testing."""
    dataset = record_dataset(n_episodes, seed, speed_range=SPEED_RANGE)
    return replace(dataset, test_episodes=np.arange(n_episodes))


def speed_band(speeds: np.ndarray) -> np.ndarray:
    """Band label of each speed, from BANDS."""
    index = np.clip(np.digitize(speeds, BAND_EDGES[1:-1]), 0, len(BANDS) - 1)
    return np.array(BANDS)[index]


def single_step_table(models: dict[str, Predictor], dataset: Dataset) -> pd.DataFrame:
    """One-step errors per speed band, over all steps and over free-flight steps only."""
    band = speed_band(dataset.episode_speed)[dataset.episode_id]
    free = step_events(dataset.states, dataset.next_states) == "free"
    rows = []
    for name, model in models.items():
        predicted = model.predict_next(dataset.states, dataset.actions)
        ball_error = np.linalg.norm(
            predicted[:, [BALL_X, BALL_Y]] - dataset.next_states[:, [BALL_X, BALL_Y]], axis=1
        )
        speed_error = relative_speed_error(predicted, dataset.next_states)
        for label in BANDS:
            in_band = band == label
            in_free = in_band & free
            rows.append(
                {
                    "model": name,
                    "band": label,
                    "seen": label in SEEN_BANDS,
                    "steps": int(in_band.sum()),
                    "ball_error_mean": float(ball_error[in_band].mean()),
                    "free_ball_error_mean": float(ball_error[in_free].mean()),
                    "free_speed_bias_mean": float(speed_error[in_free].mean()),
                }
            )
    return pd.DataFrame(rows)


def rollout_table(
    models: dict[str, Predictor],
    dataset: Dataset,
    starts_per_band: int = 250,
    steps: int = E3_STEPS,
    seed: int = 0,
) -> pd.DataFrame:
    """Rollouts from `starts_per_band` start states in each speed band.

    One row per start state and model.
    """
    band_of_episode = speed_band(dataset.episode_speed)
    frames = []
    for label in BANDS:
        episodes = np.flatnonzero(band_of_episode == label)
        starts = pick_starts(dataset, starts_per_band, steps, seed, episodes=episodes)
        start_states, actions, real = real_trajectories(dataset, starts, steps)
        first_event = first_event_step(dataset, starts, steps)
        for name, model in models.items():
            h = horizon(ball_drift(rollout(model, start_states, actions), real), MAIN_THRESHOLD)
            frames.append(
                pd.DataFrame(
                    {
                        "start_row": starts,
                        "band": label,
                        "seen": label in SEEN_BANDS,
                        "speed": dataset.episode_speed[dataset.episode_id[starts]],
                        "model": name,
                        "horizon": h,
                        "censored": h == steps,
                        "first_event_step": first_event,
                        "distance": h * dataset.episode_speed[dataset.episode_id[starts]],
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--starts-per-band", type=int, default=250)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    dataset = record_speed_sweep(args.episodes)
    models = load_models(args.model_dir)
    single = single_step_table(models, dataset)
    rollouts = rollout_table(models, dataset, args.starts_per_band)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    single.to_csv(args.out_dir / "speed_single_step.csv", index=False, lineterminator="\n")
    rollouts.to_csv(args.out_dir / "speed_rollouts.csv", index=False, lineterminator="\n")

    print(f"{dataset.n_episodes} new episodes, {len(dataset.states)} steps\n")
    with pd.option_context("display.width", 140):
        print("free-flight ball error after one step:")
        print(single.pivot(index="model", columns="band", values="free_ball_error_mean"), "\n")
        print("median horizon (steps):")
        print(
            rollouts.pivot_table(index="model", columns="band", values="horizon", aggfunc="median")
        )
        print("\nmedian distance imagined (field units):")
        print(
            rollouts.pivot_table(index="model", columns="band", values="distance", aggfunc="median")
        )


if __name__ == "__main__":
    main()
