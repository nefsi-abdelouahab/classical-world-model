"""A small neural network world model, as a point of comparison for the classical models.

The network is a **reference only**, never the subject of the project: it answers "how far are
the classical models from what people usually use?". To keep the comparison fair it sees exactly
what the classical models see (the state plus both paddle moves), predicts the same target (the
change in state), and gets one fixed setting with no tuning, as the classical models did.

- **Architecture.** A multi-layer perceptron: 8 inputs, two hidden layers of `HIDDEN` units with
  ReLU, 6 outputs.
- **Scaling.** Inputs and targets are standardised with the training rows' mean and standard
  deviation. The changes in state are about 0.01 while positions span 0 to 1, and a network
  learns badly from numbers of such different sizes.
- **Training.** Adam, mean squared error, a fixed number of passes (epochs) over the data in
  shuffled batches, with the learning rate annealed to zero along a cosine. The default
  `EPOCHS` = 30 turned out too short: the loss was still falling when the learning rate reached
  zero. 150 epochs are run as well (`--epochs 150`), and both are reported.
- **Repeats.** Training starts from random weights, so it is repeated with `SEEDS` and every
  seed is reported.

    python -m world_model.neural

writes `results/neural_e<epochs>_single_step.csv`, `_rollouts.csv` and `_speed_rollouts.csv`,
scored exactly like E6 so they can be read next to
`results/fixes_*.csv`. It needs PyTorch: `pip install -e ".[reference]"`.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from world_model.data import load_dataset
from world_model.fixes import single_step_table, train_mask
from world_model.models import features
from world_model.rollout import Predictor, evaluate
from world_model.speed_generalization import record_speed_sweep, rollout_table

HIDDEN = 128
EPOCHS = 30
BATCH_SIZE = 4096
LEARNING_RATE = 1e-3
SEEDS: tuple[int, ...] = (0, 1, 2)


class NeuralWorldModel:
    """An MLP behind the same interface as `WorldModel`."""

    def __init__(
        self,
        seed: int = 0,
        hidden: int = HIDDEN,
        epochs: int = EPOCHS,
        batch_size: int = BATCH_SIZE,
        learning_rate: float = LEARNING_RATE,
    ) -> None:
        self.name = f"neural_e{epochs}_seed{seed}"
        self.seed = seed
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        torch.manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(8, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 6),
        )
        self.x_mean = self.x_std = self.y_mean = self.y_std = np.zeros(0)
        self.losses: list[float] = []

    def fit(
        self, states: np.ndarray, actions: np.ndarray, next_states: np.ndarray
    ) -> NeuralWorldModel:
        x = features(states, actions)
        y = next_states - states
        self.x_mean, self.x_std = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-12)
        self.y_mean, self.y_std = y.mean(axis=0), np.maximum(y.std(axis=0), 1e-12)
        x_t = torch.as_tensor((x - self.x_mean) / self.x_std, dtype=torch.float32)
        y_t = torch.as_tensor((y - self.y_mean) / self.y_std, dtype=torch.float32)

        optimiser = torch.optim.Adam(self.net.parameters(), lr=self.learning_rate)
        batches_per_epoch = -(-len(x_t) // self.batch_size)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=self.epochs * batches_per_epoch
        )
        generator = torch.Generator().manual_seed(self.seed)
        loss_fn = nn.MSELoss()
        self.net.train()
        for _ in range(self.epochs):
            order = torch.randperm(len(x_t), generator=generator)
            total = 0.0
            for start in range(0, len(x_t), self.batch_size):
                batch = order[start : start + self.batch_size]
                optimiser.zero_grad()
                loss = loss_fn(self.net(x_t[batch]), y_t[batch])
                loss.backward()
                optimiser.step()
                schedule.step()
                total += loss.item() * len(batch)
            self.losses.append(total / len(x_t))
        self.net.eval()
        return self

    def predict_delta(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        x = (features(states, actions) - self.x_mean) / self.x_std
        with torch.no_grad():
            out = self.net(torch.as_tensor(x, dtype=torch.float32)).numpy()
        return out.astype(np.float64) * self.y_std + self.y_mean

    def predict_next(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        return states + self.predict_delta(states, actions)

    def save(self, path: str | Path) -> None:
        """Save the weights, the scaling and the settings: plain tensors and numbers only, so the
        file loads wherever this module is importable, however the model was trained."""
        torch.save(
            {
                "settings": {
                    "seed": self.seed,
                    "hidden": self.hidden,
                    "epochs": self.epochs,
                    "batch_size": self.batch_size,
                    "learning_rate": self.learning_rate,
                },
                "weights": self.net.state_dict(),
                "scaling": [self.x_mean, self.x_std, self.y_mean, self.y_std],
                "losses": self.losses,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> NeuralWorldModel:
        saved = torch.load(path, weights_only=False)
        model = cls(**saved["settings"])
        model.net.load_state_dict(saved["weights"])
        model.net.eval()
        model.x_mean, model.x_std, model.y_mean, model.y_std = saved["scaling"]
        model.losses = saved["losses"]
        return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data/raw/episodes.npz"))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--starts", type=int, default=1000)
    parser.add_argument("--speed-episodes", type=int, default=1000)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    dataset = load_dataset(args.data)
    train = train_mask(dataset)
    models: dict[str, Predictor] = {}
    args.model_dir.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        started = time.perf_counter()
        model = NeuralWorldModel(seed, epochs=args.epochs).fit(
            dataset.states[train], dataset.actions[train], dataset.next_states[train]
        )
        print(
            f"{model.name} fitted in {time.perf_counter() - started:5.1f} s, "
            f"final loss {model.losses[-1]:.5f}",
            flush=True,
        )
        model.save(args.model_dir / f"{model.name}.pt")
        models[model.name] = model

    single = single_step_table(models, dataset)
    rollouts = evaluate(models, dataset, args.starts)
    speed = rollout_table(models, record_speed_sweep(args.speed_episodes))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"neural_e{args.epochs}"
    single.to_csv(args.out_dir / f"{tag}_single_step.csv", index=False, lineterminator="\n")
    rollouts.to_csv(args.out_dir / f"{tag}_rollouts.csv", index=False, lineterminator="\n")
    speed.to_csv(args.out_dir / f"{tag}_speed_rollouts.csv", index=False, lineterminator="\n")

    print("\none step on the test episodes:")
    print(single.to_string(index=False))
    print("\nmedian horizon (steps), by threshold:")
    print(
        rollouts.pivot_table(index="model", columns="threshold", values="horizon", aggfunc="median")
    )
    print("\nmedian horizon (steps) by speed band:")
    print(speed.pivot_table(index="model", columns="band", values="horizon", aggfunc="median"))


if __name__ == "__main__":
    main()
