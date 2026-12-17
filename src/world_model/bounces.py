"""Experiment E4: what happens to the ball's velocity at a bounce, in one step and in a rollout.

In the real game a bounce flips one velocity component and changes nothing else, so the ball's
**speed** (length of the velocity) and its **angle** (steepness of its path, ignoring which way
it goes) never change within an episode. Any change in them is model error. This module measures
that error, and classifies why each rollout ended.

    python -m world_model.bounces

writes three tables to `results/`:

- `bounce_single_step.csv`: speed and angle error after one step, per model and event.
- `bounce_rollout_distortion.csv`: speed and angle error in rollouts, by how many times the
  imagined ball has bounced so far.
- `rollout_failure_causes.csv`: at the step where each rollout crossed the threshold, was the
  imagined ball going the wrong way, or the right way at the wrong speed or angle?
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from world_model.data import Dataset, load_dataset
from world_model.env import BALL_VX, BALL_VY
from world_model.events import EVENTS, step_events
from world_model.rollout import (
    MAIN_THRESHOLD,
    ROLLOUT_STEPS,
    Predictor,
    ball_drift,
    horizon,
    load_models,
    pick_starts,
    real_trajectories,
    rollout,
)

CAUSES: tuple[str, ...] = (
    "wrong direction (x)",
    "wrong direction (y)",
    "wrong direction (x and y)",
    "right direction",
    "never crossed",
)
"""Why a rollout ended, judged at the step where it first crossed the threshold.

- `wrong direction (x)`: the imagined ball moves left where the real one moves right, or the
  reverse. A paddle bounce (or a miss) was missed, or one was imagined that did not happen.
- `wrong direction (y)`: the same for up and down, so a wall bounce.
- `right direction`: both directions agree; the ball drifted through wrong speed or angle.
- `never crossed`: the rollout stayed within the threshold for all its steps.
"""


def speed(states: np.ndarray) -> np.ndarray:
    """Length of the ball's velocity. Works on any array whose last axis is a state."""
    return np.hypot(states[..., BALL_VX], states[..., BALL_VY])


def angle_deg(states: np.ndarray) -> np.ndarray:
    """Angle of the ball's path to the horizontal, 0 to 90 degrees, ignoring its direction.

    A bounce does not change it: a paddle flips `vx`, a wall flips `vy`, and the absolute values
    stay the same.
    """
    return np.degrees(np.arctan2(np.abs(states[..., BALL_VY]), np.abs(states[..., BALL_VX])))


def relative_speed_error(predicted: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """(predicted speed - real speed) / real speed. Positive: the model speeds the ball up."""
    return (speed(predicted) - speed(actual)) / speed(actual)


def angle_error_deg(predicted: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Absolute difference between the predicted and real path angles, in degrees."""
    return np.abs(angle_deg(predicted) - angle_deg(actual))


def direction_right(predicted: np.ndarray, actual: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Whether the predicted ball moves the same way as the real one, horizontally and vertically.

    A vertical velocity of exactly zero counts as matching only another zero.
    """
    x = np.sign(predicted[..., BALL_VX]) == np.sign(actual[..., BALL_VX])
    y = np.sign(predicted[..., BALL_VY]) == np.sign(actual[..., BALL_VY])
    return x, y


def imagined_bounce_count(start_states: np.ndarray, imagined: np.ndarray) -> np.ndarray:
    """How many times the imagined ball has turned around so far, after each step. Shape (n, steps).

    A turn is a sign change of `vx` or of `vy` from one step to the next; a step that changes both
    counts once.
    """
    velocities = np.concatenate([start_states[:, None, :], imagined], axis=1)[
        ..., [BALL_VX, BALL_VY]
    ]
    flipped = np.any(np.sign(velocities[:, 1:]) != np.sign(velocities[:, :-1]), axis=2)
    return np.cumsum(flipped, axis=1)


def failure_cause(imagined: np.ndarray, real: np.ndarray, horizons: np.ndarray) -> np.ndarray:
    """One label from CAUSES per rollout, judged at the step where its drift first crossed.

    `horizons` comes from `rollout.horizon`: `h` steps survived means step `h` (0-based) is the
    first one beyond the threshold; `h == steps` means it never crossed.
    """
    steps = imagined.shape[1]
    labels = np.full(len(horizons), "never crossed", dtype=object)
    crossed = horizons < steps
    rows = np.flatnonzero(crossed)
    at = horizons[crossed]
    x_right, y_right = direction_right(imagined[rows, at], real[rows, at])
    labels[rows[~x_right & y_right]] = "wrong direction (x)"
    labels[rows[x_right & ~y_right]] = "wrong direction (y)"
    labels[rows[~x_right & ~y_right]] = "wrong direction (x and y)"
    labels[rows[x_right & y_right]] = "right direction"
    return labels.astype(str)


def single_step_table(models: dict[str, Predictor], dataset: Dataset) -> pd.DataFrame:
    """Velocity errors after one step on the test episodes, per model and event."""
    test = dataset.is_test()
    states, actions, real = dataset.states[test], dataset.actions[test], dataset.next_states[test]
    events = step_events(states, real)
    rows = []
    for name, model in models.items():
        predicted = model.predict_next(states, actions)
        speed_error = relative_speed_error(predicted, real)
        angle_error = angle_error_deg(predicted, real)
        x_right, y_right = direction_right(predicted, real)
        for event in EVENTS:
            mask = events == event
            rows.append(
                {
                    "model": name,
                    "event": event,
                    "steps": int(mask.sum()),
                    "speed_error_median": float(np.median(np.abs(speed_error[mask]))),
                    "speed_bias_mean": float(speed_error[mask].mean()),
                    "angle_error_median_deg": float(np.median(angle_error[mask])),
                    "direction_right_share": float((x_right & y_right)[mask].mean()),
                }
            )
    return pd.DataFrame(rows)


def rollout_tables(
    models: dict[str, Predictor],
    dataset: Dataset,
    n_starts: int = 1000,
    steps: int = ROLLOUT_STEPS,
    threshold: float = MAIN_THRESHOLD,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rollouts from the same start states as `rollout.evaluate`, and the two E4 tables on them.

    The real speed and angle are constant within an episode, so the imagined ones are compared
    with them at every step, even after the imagined ball has lost track of the real one.
    """
    starts = pick_starts(dataset, n_starts, steps, seed)
    start_states, actions, real = real_trajectories(dataset, starts, steps)
    distortion_rows, cause_rows = [], []
    for name, model in models.items():
        imagined = rollout(model, start_states, actions)
        speed_error = np.abs(relative_speed_error(imagined, real))
        angle_error = angle_error_deg(imagined, real)
        bounces = np.minimum(imagined_bounce_count(start_states, imagined), 4)
        for count in range(5):
            mask = bounces == count
            if not mask.any():
                continue
            distortion_rows.append(
                {
                    "model": name,
                    "imagined_bounces": "4+" if count == 4 else str(count),
                    "steps": int(mask.sum()),
                    "speed_error_median": float(np.median(speed_error[mask])),
                    "angle_error_median_deg": float(np.median(angle_error[mask])),
                }
            )
        causes = failure_cause(imagined, real, horizon(ball_drift(imagined, real), threshold))
        shares = pd.Series(causes).value_counts(normalize=True).reindex(CAUSES, fill_value=0.0)
        cause_rows += [{"model": name, "cause": c, "share": float(s)} for c, s in shares.items()]
    return pd.DataFrame(distortion_rows), pd.DataFrame(cause_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data/raw/episodes.npz"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--starts", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    dataset = load_dataset(args.data)
    models = load_models(args.model_dir)
    single = single_step_table(models, dataset)
    distortion, causes = rollout_tables(models, dataset, args.starts, seed=args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for table, name in (
        (single, "bounce_single_step.csv"),
        (distortion, "bounce_rollout_distortion.csv"),
        (causes, "rollout_failure_causes.csv"),
    ):
        table.to_csv(args.out_dir / name, index=False, lineterminator="\n")
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 140):
        print(single.to_string(index=False), "\n")
        print(distortion.to_string(index=False), "\n")
        print(causes.pivot(index="model", columns="cause", values="share")[list(CAUSES)])


if __name__ == "__main__":
    main()
