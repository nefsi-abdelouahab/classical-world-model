"""The logic behind the Streamlit demo, kept out of the page so it can be tested.

The demo plays one real episode and lets a model imagine the same game from one of its states,
with the paddle moves really played, exactly as the rollout experiments do. The page then shows
both games side by side and where the imagined ball parts from the real one.

Models are loaded from `models/`, where `python -m world_model.train` (and, for the reference
network, `python -m world_model.neural --epochs 150`) puts them. The hybrid model from E6 is not
saved by the experiment, so it is trained here on first use and saved next to the others.

`models/` and `data/` are never committed, so a fresh copy of the repository (a deployed demo,
for instance) has neither. Then each missing classical model is trained on a smaller dataset
recorded here, and the page says so: those models are not the ones the experiments measured.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from world_model.data import Dataset, RecordingPolicy, load_dataset, record_dataset, record_episode
from world_model.env import BALL_X, BALL_Y, PongConfig, PongEnv
from world_model.fixes import Hybrid, fit_variant
from world_model.models import MODEL_NAMES, WorldModel
from world_model.rollout import MAIN_THRESHOLD, KeepVelocity, Predictor, ball_drift, horizon

DEMO_MODELS: tuple[str, ...] = (*MODEL_NAMES, "hybrid", "keep_velocity", "neural")
"""Every model the demo can show, in the order of the menu."""

NEURAL_FILE = "neural_e150_seed0.pt"
"""The reference network shown: the 150-epoch run, seed 0 (the three seeds score alike)."""

FALLBACK_EPISODES = 400
"""Episodes recorded to train a missing model, small enough to train in about a minute."""


@dataclass
class RealGame:
    states: np.ndarray
    """Shape (steps + 1, 6): the serve, then the state after every step."""
    actions: np.ndarray
    """Shape (steps, 2): the paddle moves played."""
    speed: float


@dataclass
class Imagination:
    real: np.ndarray
    """Shape (steps + 1, 6): the real game from the start state on."""
    imagined: np.ndarray
    """Shape (steps + 1, 6): the start state, then the model's imagined states."""
    drift: np.ndarray
    """Shape (steps,): distance between the imagined and the real ball after each step."""
    horizon: int
    """Steps before the drift first exceeds the threshold; `steps` if it never does."""


def play_real_game(seed: int, speed: float, config: PongConfig | None = None) -> RealGame:
    """Play one episode with the recording policy. The same seed and speed give the same game."""
    env_seed, policy_seed = np.random.SeedSequence(seed).spawn(2)
    env = PongEnv(config, seed=int(env_seed.generate_state(1)[0]))
    episode = record_episode(env, RecordingPolicy(), np.random.default_rng(policy_seed), speed)
    return RealGame(
        states=np.concatenate([episode.states[:1], episode.next_states]),
        actions=episode.actions,
        speed=speed,
    )


def imagine(
    model: Predictor,
    game: RealGame,
    start: int,
    steps: int,
    threshold: float = MAIN_THRESHOLD,
) -> Imagination:
    """Let `model` imagine up to `steps` steps of `game` from its state number `start`.

    The rollout is cut where the real episode ends, since there is no real game to compare with
    after it.
    """
    if not 0 <= start < len(game.actions):
        raise ValueError(f"start must be between 0 and {len(game.actions) - 1}, got {start}")
    steps = min(steps, len(game.actions) - start)
    state = game.states[start : start + 1]
    imagined = [state[0]]
    for t in range(steps):
        state = model.predict_next(state, game.actions[start + t : start + t + 1])
        imagined.append(state[0])
    real = game.states[start : start + steps + 1]
    imagined_arr = np.array(imagined)
    drift = ball_drift(imagined_arr[None, 1:], real[None, 1:])[0]
    return Imagination(
        real=real,
        imagined=imagined_arr,
        drift=drift,
        horizon=int(horizon(drift[None], threshold)[0]),
    )


def ball_is_on_field(state: np.ndarray) -> bool:
    return bool(0 <= state[BALL_X] <= 1 and 0 <= state[BALL_Y] <= 1)


def neural_available(model_dir: Path) -> bool:
    """The reference network needs PyTorch (an optional extra) and its trained weights."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return (model_dir / NEURAL_FILE).exists()


def available_models(model_dir: Path) -> list[str]:
    """The models the menu can offer: every classical one (trained if missing), and the network
    only when it can be loaded."""
    names = [name for name in DEMO_MODELS if name != "neural"]
    if neural_available(model_dir):
        names.append("neural")
    return names


def training_data(data_path: Path) -> Dataset:
    """The recorded dataset if it exists, otherwise a smaller one recorded with the same seed."""
    if data_path.exists():
        return load_dataset(data_path)
    return record_dataset(FALLBACK_EPISODES, seed=0)


def load_model(name: str, model_dir: Path, data_path: Path) -> tuple[Predictor, bool]:
    """Load one model. Returns it and whether it is the model the experiments measured.

    A classical model missing from `model_dir` is trained and saved there. Trained on the full
    recorded dataset it is the model the experiments measured (same data, settings and seed).
    Trained on the smaller fallback dataset it is not, and it is saved under its own name so it
    is never mistaken for the measured one later.
    """
    if name == "keep_velocity":
        return KeepVelocity(), True
    if name == "neural":
        from world_model.neural import NeuralWorldModel

        return NeuralWorldModel.load(model_dir / NEURAL_FILE), True
    if name not in (*MODEL_NAMES, "hybrid"):
        raise ValueError(f"unknown model {name!r}, expected one of {DEMO_MODELS}")

    path = model_dir / f"{name}.joblib"
    if path.exists():
        return joblib.load(path), True
    small_path = model_dir / f"{name}_small.joblib"
    full_data = data_path.exists()
    if not full_data and small_path.exists():
        return joblib.load(small_path), False
    dataset = training_data(data_path)
    model: WorldModel | Hybrid
    if name == "hybrid":
        model = fit_variant("hybrid", dataset)
    else:
        train = ~dataset.is_test()
        model = WorldModel(name).fit(
            dataset.states[train], dataset.actions[train], dataset.next_states[train]
        )
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path if full_data else small_path)
    return model, full_data
