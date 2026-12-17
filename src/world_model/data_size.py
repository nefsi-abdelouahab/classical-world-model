"""Experiment E2: does more training data extend the imagination horizon, and where does it stop?

Every model is trained on growing subsets of the training episodes and scored on the same test
episodes and the same 1,000 rollout start states, so the amount of training data is the only
thing that changes.

- **Nested subsets.** The 100-episode subset contains the 50-episode one, the 200 contains the
  100, and so on: a bigger size only *adds* episodes, it never swaps them.
- **Repeats.** A small subset can be lucky or unlucky by chance, so every size below the full
  training set is drawn several times, each repeat with its own random order of episodes.

    python -m world_model.data_size

writes one row per repeat, size and model to `results/data_size.csv`.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from world_model.bounces import relative_speed_error
from world_model.data import Dataset, load_dataset
from world_model.events import step_events
from world_model.models import MODEL_NAMES, WorldModel
from world_model.rollout import (
    MAIN_THRESHOLD,
    ROLLOUT_STEPS,
    ball_drift,
    horizon,
    pick_starts,
    real_trajectories,
    rollout,
)
from world_model.train import single_step_errors

SIZES: tuple[int, ...] = (50, 100, 200, 400, 800, 1600)
"""Numbers of training episodes. 1600 is the whole training set."""

REPEATS = 3
"""Random draws per size. The whole training set has only one possible draw."""


def train_episodes(dataset: Dataset) -> np.ndarray:
    """Indices of the episodes not held out for testing."""
    return np.setdiff1d(np.arange(dataset.n_episodes), dataset.test_episodes)


def nested_subsets(
    episodes: np.ndarray, sizes: tuple[int, ...], seed: int
) -> dict[int, np.ndarray]:
    """One random order of `episodes`; each size takes the first `size` of it, so they nest."""
    if max(sizes) > len(episodes):
        raise ValueError(f"largest size {max(sizes)} exceeds the {len(episodes)} episodes")
    order = np.random.default_rng(seed).permutation(episodes)
    return {size: np.sort(order[:size]) for size in sizes}


def run(
    dataset: Dataset,
    sizes: tuple[int, ...] = SIZES,
    repeats: int = REPEATS,
    model_names: tuple[str, ...] = MODEL_NAMES,
    n_starts: int = 1000,
    steps: int = ROLLOUT_STEPS,
    seed: int = 0,
    log: bool = False,
) -> pd.DataFrame:
    """Train and score every model on every subset. One row per repeat, size and model."""
    test = dataset.is_test()
    test_states, test_actions = dataset.states[test], dataset.actions[test]
    test_next = dataset.next_states[test]
    paddle = step_events(test_states, test_next) == "paddle"

    starts = pick_starts(dataset, n_starts, steps, seed)
    start_states, actions, real = real_trajectories(dataset, starts, steps)

    all_train = train_episodes(dataset)
    rows = []
    for repeat in range(repeats):
        subsets = nested_subsets(all_train, sizes, seed + repeat)
        for size, episodes in subsets.items():
            if size == len(all_train) and repeat > 0:
                continue  # the whole training set is the same in every repeat
            train = np.isin(dataset.episode_id, episodes)
            for name in model_names:
                started = time.perf_counter()
                model = WorldModel(name, seed).fit(
                    dataset.states[train], dataset.actions[train], dataset.next_states[train]
                )
                fit_seconds = time.perf_counter() - started
                predicted = model.predict_next(test_states, test_actions)
                drift = ball_drift(rollout(model, start_states, actions), real)
                h = horizon(drift, MAIN_THRESHOLD)
                rows.append(
                    {
                        "repeat": repeat,
                        "episodes": size,
                        "rows": int(train.sum()),
                        "model": name,
                        "single_step_error": single_step_errors(predicted, test_next)[
                            "ball_pos_mean"
                        ],
                        "paddle_speed_bias": float(
                            relative_speed_error(predicted[paddle], test_next[paddle]).mean()
                        ),
                        "horizon_p25": float(np.quantile(h, 0.25)),
                        "horizon_median": float(np.median(h)),
                        "horizon_p75": float(np.quantile(h, 0.75)),
                        "fit_seconds": round(fit_seconds, 1),
                    }
                )
                if log:
                    r = rows[-1]
                    print(
                        f"repeat {repeat} | {size:5d} episodes | {name:13s} | "
                        f"horizon {r['horizon_median']:5.0f} | fit {r['fit_seconds']:5.1f} s",
                        flush=True,
                    )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data/raw/episodes.npz"))
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--starts", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results/data_size.csv"))
    args = parser.parse_args()

    table = run(
        load_dataset(args.data),
        repeats=args.repeats,
        n_starts=args.starts,
        seed=args.seed,
        log=True,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, lineterminator="\n")
    summary = table.groupby(["model", "episodes"])["horizon_median"].mean().unstack()
    print(f"\nmedian horizon (mean over repeats):\n{summary.round(1)}\n-> {args.out}")


if __name__ == "__main__":
    main()
