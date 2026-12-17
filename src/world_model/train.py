"""Train the classical world models on the recorded episodes and score them on one step.

    python -m world_model.train --data data/raw/episodes.npz

Each model is fitted on the training episodes and saved to `models/<name>.joblib` (never
committed: rerun this script to rebuild them). Single-step errors on the test episodes are
printed and written to `results/single_step.csv`.

Single-step error is only half the story: experiment E5 asks whether the best model on one step
is also the one that imagines furthest, which needs the rollout, not this table.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from world_model.data import Dataset, load_dataset
from world_model.env import BALL_VX, BALL_VY, BALL_X, BALL_Y, PADDLE_LEFT, PADDLE_RIGHT
from world_model.models import MODEL_NAMES, WorldModel


def single_step_errors(predicted: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    """Errors of predicted next states, in field units.

    `ball_pos_*` is the distance between the predicted and real ball positions: the quantity the
    imagination horizon thresholds, so it is the one to compare first.
    """
    ball = (BALL_X, BALL_Y)
    distance = np.linalg.norm(predicted[:, ball] - actual[:, ball], axis=1)
    velocity = predicted[:, (BALL_VX, BALL_VY)] - actual[:, (BALL_VX, BALL_VY)]
    paddles = predicted[:, (PADDLE_LEFT, PADDLE_RIGHT)] - actual[:, (PADDLE_LEFT, PADDLE_RIGHT)]
    return {
        "ball_pos_mean": float(distance.mean()),
        "ball_pos_median": float(np.median(distance)),
        "ball_pos_p99": float(np.quantile(distance, 0.99)),
        "ball_pos_max": float(distance.max()),
        "velocity_rmse": float(np.sqrt(np.mean(velocity**2))),
        "paddle_rmse": float(np.sqrt(np.mean(paddles**2))),
    }


def train_and_score(
    name: str, dataset: Dataset, model_dir: Path, seed: int = 0
) -> dict[str, float | str]:
    test = dataset.is_test()
    train = ~test

    model = WorldModel(name, seed)
    start = time.perf_counter()
    model.fit(dataset.states[train], dataset.actions[train], dataset.next_states[train])
    fit_seconds = time.perf_counter() - start

    start = time.perf_counter()
    predicted = model.predict_next(dataset.states[test], dataset.actions[test])
    predict_seconds = time.perf_counter() - start

    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / f"{name}.joblib")
    return {
        "model": name,
        **single_step_errors(predicted, dataset.next_states[test]),
        "fit_seconds": round(fit_seconds, 1),
        "predict_seconds": round(predict_seconds, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data/raw/episodes.npz"))
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("results/single_step.csv"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    dataset = load_dataset(args.data)
    test = dataset.is_test()
    print(f"train rows {(~test).sum()}, test rows {test.sum()}")

    rows = []
    for name in args.models:
        print(f"training {name} ...", flush=True)
        rows.append(train_and_score(name, dataset, args.model_dir, args.seed))
        print(pd.DataFrame([rows[-1]]).to_string(index=False), flush=True)

    table = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, lineterminator="\n")
    with pd.option_context("display.float_format", "{:.2e}".format):
        print(f"\n{table.to_string(index=False)}\n-> {args.out}")


if __name__ == "__main__":
    main()
