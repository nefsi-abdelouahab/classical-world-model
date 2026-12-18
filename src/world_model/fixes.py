"""Experiment E6: can the imagination horizon be extended?

E1 to E4 diagnosed where the models fail. This experiment tries four fixes on LightGBM, the
model with the longest horizon, and keeps everything else fixed: the same hyperparameters, the
same training episodes, the same rollout start states as notebook 03.

- `bounce_weight`, for the slowdown at bounces (E4): bounce and miss steps count
  `BOUNCE_WEIGHT` times in training.
- `noise`, for errors compounding in a rollout (E1): a noisy copy of the data is added; its
  inputs are pushed slightly off, its targets stay the real next states.
- `dad` (Data as Demonstrator), for the same: the model imagines the *training* episodes, and
  every imagined state is paired with the real next state as a new training row.
- `hybrid`, for the speed ceiling (E3): linear regression predicts first, and LightGBM learns
  only what it got wrong.

Rejected on purpose: resetting the imagined speed to its starting value after every step. It
would remove the slowdown at once, but only by handing the model a law of physics ("the speed
never changes") instead of letting it learn one, which is the question the project asks.

    python -m world_model.fixes

writes `results/fixes_single_step.csv`, `results/fixes_rollouts.csv` and
`results/fixes_speed_rollouts.csv`. It needs only the recorded data: every model, including
the plain LightGBM it is compared with, is trained here.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from world_model.bounces import relative_speed_error
from world_model.data import Dataset, load_dataset
from world_model.env import BALL_VX, BALL_VY, BALL_X, BALL_Y
from world_model.events import step_events
from world_model.models import WorldModel, features, make_estimator
from world_model.rollout import (
    KeepVelocity,
    Predictor,
    ball_drift,
    evaluate,
    real_trajectories,
    rollout,
)
from world_model.speed_generalization import record_speed_sweep, rollout_table
from world_model.train import single_step_errors

VARIANTS: tuple[str, ...] = ("lightgbm", "bounce_weight", "noise", "dad", "hybrid")
"""`lightgbm` is the unfixed model, trained here exactly as in notebook 02."""

BOUNCE_WEIGHT = 10.0
"""How many times a bounce or miss step counts in training. They are 2 % of the steps; at 10
they weigh about as much as a fifth of the data."""

NOISE_STD: dict[int, float] = {BALL_X: 0.005, BALL_Y: 0.005, BALL_VX: 0.001, BALL_VY: 0.001}
"""Standard deviation of the noise added to each ball column. 0.005 is a tenth of the 0.05
horizon threshold; 0.001 is about 7 % of a typical speed, the size of the slowdown E4 measured
after one bounce. The paddles get none: their rollout error is negligible."""

DAD_ITERATIONS = 2
DAD_STARTS = 10_000
DAD_STEPS = 30
DAD_MAX_DRIFT = 0.1
"""Imagined states further than this from the real ball are dropped: from that far, "the real
next state" is no longer a correction of a small error, it is a jump to somewhere else."""


def train_mask(dataset: Dataset) -> np.ndarray:
    return ~dataset.is_test()


def bounce_weights(states: np.ndarray, next_states: np.ndarray) -> np.ndarray:
    """`BOUNCE_WEIGHT` for every bounce or miss step, 1 for free flight."""
    free = step_events(states, next_states) == "free"
    return np.where(free, 1.0, BOUNCE_WEIGHT)


def noisy_inputs(states: np.ndarray, seed: int = 0) -> np.ndarray:
    """A copy of `states` with Gaussian noise on the ball columns (see NOISE_STD)."""
    rng = np.random.default_rng(seed)
    noisy = states.copy()
    for column, std in NOISE_STD.items():
        noisy[:, column] += rng.normal(0.0, std, len(states))
    return noisy


def train_starts(dataset: Dataset, n_starts: int, steps: int, seed: int = 0) -> np.ndarray:
    """Start rows drawn from the training episodes, each with `steps` rows left in its episode."""
    last_row = np.flatnonzero(np.diff(dataset.episode_id, append=-1))
    remaining = last_row[dataset.episode_id] - np.arange(len(dataset.episode_id)) + 1
    candidates = np.flatnonzero(train_mask(dataset) & (remaining >= steps))
    n = min(n_starts, len(candidates))
    return np.sort(np.random.default_rng(seed).choice(candidates, n, replace=False))


def dad_rows(
    model: Predictor,
    dataset: Dataset,
    n_starts: int = DAD_STARTS,
    steps: int = DAD_STEPS,
    max_drift: float = DAD_MAX_DRIFT,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """New training rows from the model's own rollouts on training episodes.

    At each imagined step `t`, the row is (imagined state before `t`, the move really played,
    the real state after `t`): "from where you wrongly are, this is where the ball really went".
    Rows whose imagined ball is further than `max_drift` from the real one are dropped.
    """
    starts = train_starts(dataset, n_starts, steps, seed)
    start_states, actions, real = real_trajectories(dataset, starts, steps)
    imagined = rollout(model, start_states, actions)
    inputs = np.concatenate([start_states[:, None], imagined[:, :-1]], axis=1)
    real_before = np.concatenate([start_states[:, None], real[:, :-1]], axis=1)
    keep = ball_drift(inputs, real_before) <= max_drift
    return inputs[keep], actions[keep], real[keep]


class Hybrid:
    """Linear regression plus a LightGBM fitted to linear regression's mistakes.

    In free flight the linear model is right at any speed, so the residual LightGBM has little
    to add there; at bounces, where a straight line cannot jump, the residual does the work.
    """

    name = "hybrid"

    def __init__(self, seed: int = 0) -> None:
        self.linear = WorldModel("linear", seed)
        self.residual = make_estimator("lightgbm", seed)

    def fit(self, states: np.ndarray, actions: np.ndarray, next_states: np.ndarray) -> Hybrid:
        self.linear.fit(states, actions, next_states)
        mistakes = (next_states - states) - self.linear.predict_delta(states, actions)
        self.residual.fit(features(states, actions), mistakes)
        return self

    def predict_delta(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        correction = np.asarray(self.residual.predict(features(states, actions)))
        return self.linear.predict_delta(states, actions) + correction

    def predict_next(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        return states + self.predict_delta(states, actions)


def fit_variant(name: str, dataset: Dataset, seed: int = 0, log: bool = False) -> Predictor:
    """Train one variant on the training episodes."""
    train = train_mask(dataset)
    states, actions = dataset.states[train], dataset.actions[train]
    next_states = dataset.next_states[train]

    if name == "lightgbm":
        return WorldModel("lightgbm", seed).fit(states, actions, next_states)
    if name == "bounce_weight":
        model = WorldModel("lightgbm", seed)
        model.estimator.fit(
            features(states, actions),
            next_states - states,
            sample_weight=bounce_weights(states, next_states),
        )
        return model
    if name == "noise":
        all_states = np.concatenate([states, noisy_inputs(states, seed)])
        return WorldModel("lightgbm", seed).fit(
            all_states, np.concatenate([actions, actions]), np.concatenate([next_states] * 2)
        )
    if name == "dad":
        model = WorldModel("lightgbm", seed).fit(states, actions, next_states)
        extra_s, extra_a, extra_n = [states], [actions], [next_states]
        for iteration in range(DAD_ITERATIONS):
            new_s, new_a, new_n = dad_rows(model, dataset, seed=seed + iteration)
            extra_s.append(new_s)
            extra_a.append(new_a)
            extra_n.append(new_n)
            if log:
                print(f"  dad iteration {iteration + 1}: +{len(new_s)} rows", flush=True)
            model = WorldModel("lightgbm", seed).fit(
                np.concatenate(extra_s), np.concatenate(extra_a), np.concatenate(extra_n)
            )
        return model
    if name == "hybrid":
        return Hybrid(seed).fit(states, actions, next_states)
    raise ValueError(f"unknown variant {name!r}, expected one of {VARIANTS}")


def single_step_table(models: dict[str, Predictor], dataset: Dataset) -> pd.DataFrame:
    """One-step errors on the test episodes, overall and at paddle bounces."""
    test = dataset.is_test()
    states, actions, real = dataset.states[test], dataset.actions[test], dataset.next_states[test]
    paddle = step_events(states, real) == "paddle"
    rows = []
    for name, model in models.items():
        predicted = model.predict_next(states, actions)
        rows.append(
            {
                "model": name,
                "ball_error_mean": single_step_errors(predicted, real)["ball_pos_mean"],
                "paddle_speed_bias": float(
                    relative_speed_error(predicted[paddle], real[paddle]).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data/raw/episodes.npz"))
    parser.add_argument("--starts", type=int, default=1000)
    parser.add_argument("--speed-episodes", type=int, default=1000)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    dataset = load_dataset(args.data)
    models: dict[str, Predictor] = {KeepVelocity.name: KeepVelocity()}
    models["linear"] = WorldModel("linear").fit(
        dataset.states[train_mask(dataset)],
        dataset.actions[train_mask(dataset)],
        dataset.next_states[train_mask(dataset)],
    )
    for name in VARIANTS:
        started = time.perf_counter()
        models[name] = fit_variant(name, dataset, log=True)
        print(f"{name:14s} fitted in {time.perf_counter() - started:5.1f} s", flush=True)

    single = single_step_table(models, dataset)
    rollouts = evaluate(models, dataset, args.starts)
    speed = rollout_table(models, record_speed_sweep(args.speed_episodes))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    single.to_csv(args.out_dir / "fixes_single_step.csv", index=False, lineterminator="\n")
    rollouts.to_csv(args.out_dir / "fixes_rollouts.csv", index=False, lineterminator="\n")
    speed.to_csv(args.out_dir / "fixes_speed_rollouts.csv", index=False, lineterminator="\n")

    with pd.option_context("display.width", 140):
        print("\none step on the test episodes:")
        print(single.to_string(index=False))
        print("\nmedian horizon (steps), by threshold:")
        print(
            rollouts.pivot_table(
                index="model", columns="threshold", values="horizon", aggfunc="median"
            )
        )
        print("\nmedian horizon (steps) by speed band:")
        print(speed.pivot_table(index="model", columns="band", values="horizon", aggfunc="median"))


if __name__ == "__main__":
    main()
