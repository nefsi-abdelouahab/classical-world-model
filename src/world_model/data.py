"""Record Pong episodes as `(state, action, next_state)` rows, split into train and test by episode.

The recording policy plays both paddles. Each paddle follows the ball with some aim noise and,
now and then, loses focus for a few steps and moves at random. Without those lapses the paddles
would almost never miss, and the data would contain neither misses nor the unusual states a
rollout drifts into.

The split is by episode, never by row: consecutive steps of one episode are nearly identical, so
splitting rows would put near-copies of every test step into the training set.

Run as a script to write the dataset used by every experiment:

    python -m world_model.data --episodes 2000 --seed 0 --out data/raw/episodes.npz
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from world_model.env import (
    ACTIONS,
    BALL_VX,
    BALL_VY,
    BALL_X,
    BALL_Y,
    PADDLE_LEFT,
    PADDLE_RIGHT,
    STATE_NAMES,
    PongConfig,
    PongEnv,
)


@dataclass(frozen=True)
class RecordingPolicy:
    aim_noise: float = 0.05
    """Standard deviation of the error added to the ball height a paddle aims for."""
    lapse_prob: float = 0.02
    """Chance, per step and per paddle, of starting a lapse."""
    lapse_mean_steps: float = 15.0
    """Mean length of a lapse. During a lapse the paddle picks a random move every step."""


class _Paddle:
    """One paddle's controller. Keeps the lapse counter between steps."""

    def __init__(self, index: int, policy: RecordingPolicy, config: PongConfig) -> None:
        self.index = index
        self.policy = policy
        self.dead_zone = config.paddle_speed / 2
        self.lapse_left = 0

    def act(self, state: np.ndarray, rng: np.random.Generator) -> int:
        if self.lapse_left == 0 and rng.random() < self.policy.lapse_prob:
            self.lapse_left = int(rng.geometric(1 / self.policy.lapse_mean_steps))
        if self.lapse_left > 0:
            self.lapse_left -= 1
            return int(rng.choice(ACTIONS))
        target = state[BALL_Y] + rng.normal(0, self.policy.aim_noise)
        gap = target - state[self.index]
        if abs(gap) <= self.dead_zone:
            return 0
        return 1 if gap > 0 else -1


@dataclass
class Episode:
    states: np.ndarray
    """Shape (steps, len(STATE_NAMES))."""
    actions: np.ndarray
    """Shape (steps, 2): left paddle move, right paddle move."""
    next_states: np.ndarray
    """Shape (steps, len(STATE_NAMES)). The last row of a missed episode has the ball off-field."""
    missed: bool
    """True if the episode ended with a miss, False if it hit `config.max_steps`."""


def record_episode(
    env: PongEnv,
    policy: RecordingPolicy,
    rng: np.random.Generator,
    speed: float | None = None,
) -> Episode:
    """Play one episode to its end and return every step."""
    paddles = (_Paddle(PADDLE_LEFT, policy, env.config), _Paddle(PADDLE_RIGHT, policy, env.config))
    state = env.reset(speed)
    states, actions, next_states = [], [], []
    done = False
    while not done:
        action = (paddles[0].act(state, rng), paddles[1].act(state, rng))
        next_state, done = env.step(action)
        states.append(state)
        actions.append(action)
        next_states.append(next_state)
        state = next_state
    return Episode(
        states=np.array(states),
        actions=np.array(actions, dtype=np.int8),
        next_states=np.array(next_states),
        missed=not 0 <= next_states[-1][BALL_X] <= 1,
    )


@dataclass
class Dataset:
    """Every recorded step, flattened. Row `i` belongs to episode `episode_id[i]`."""

    states: np.ndarray
    actions: np.ndarray
    next_states: np.ndarray
    episode_id: np.ndarray
    """Shape (rows,). Episode index of each row."""
    episode_speed: np.ndarray
    """Shape (episodes,). Ball speed of each episode; constant within an episode."""
    episode_missed: np.ndarray
    """Shape (episodes,). Whether each episode ended with a miss."""
    test_episodes: np.ndarray
    """Sorted episode indices held out for testing. Every other episode is for training."""
    seed: int

    @property
    def n_episodes(self) -> int:
        return len(self.episode_speed)

    def is_test(self) -> np.ndarray:
        """Boolean mask over rows: True for rows of a test episode."""
        return np.isin(self.episode_id, self.test_episodes)

    @property
    def deltas(self) -> np.ndarray:
        """`next_state - state`: what the models learn to predict."""
        return self.next_states - self.states


def split_episodes(n_episodes: int, test_fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Pick the test episodes at random. Returns their sorted indices."""
    if not 0 < test_fraction < 1:
        raise ValueError(f"test_fraction must be between 0 and 1, got {test_fraction}")
    n_test = max(1, round(n_episodes * test_fraction))
    return np.sort(rng.permutation(n_episodes)[:n_test])


def record_dataset(
    n_episodes: int,
    seed: int,
    test_fraction: float = 0.2,
    config: PongConfig | None = None,
    policy: RecordingPolicy | None = None,
    speed_range: tuple[float, float] | None = None,
) -> Dataset:
    """Record `n_episodes` episodes, with speeds from the training range unless told otherwise.

    The same arguments always give the same dataset: the seed feeds separate random streams for
    the game, the policy, the split and the speeds, so changing one never shifts the others.
    `speed_range`, if given, draws each episode's speed uniformly from it instead of from
    `config.train_speed_range`; experiment E3 uses it to record speeds the models never saw.
    """
    config = config or PongConfig()
    policy = policy or RecordingPolicy()
    # Spawned children depend only on their position, so adding the fourth stream left the
    # first three, and every dataset recorded before it, unchanged.
    env_seed, policy_seed, split_seed, speed_seed = np.random.SeedSequence(seed).spawn(4)
    env = PongEnv(config, seed=int(env_seed.generate_state(1)[0]))
    policy_rng = np.random.default_rng(policy_seed)

    if speed_range is None:
        speeds: list[float | None] = [None] * n_episodes
    else:
        speeds = list(np.random.default_rng(speed_seed).uniform(*speed_range, n_episodes))
    episodes = [record_episode(env, policy, policy_rng, speed) for speed in speeds]
    lengths = [len(ep.states) for ep in episodes]
    return Dataset(
        states=np.concatenate([ep.states for ep in episodes]),
        actions=np.concatenate([ep.actions for ep in episodes]),
        next_states=np.concatenate([ep.next_states for ep in episodes]),
        episode_id=np.repeat(np.arange(n_episodes), lengths),
        episode_speed=np.array(
            [np.hypot(ep.states[0, BALL_VX], ep.states[0, BALL_VY]) for ep in episodes]
        ),
        episode_missed=np.array([ep.missed for ep in episodes]),
        test_episodes=split_episodes(n_episodes, test_fraction, np.random.default_rng(split_seed)),
        seed=seed,
    )


def save_dataset(dataset: Dataset, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        states=dataset.states,
        actions=dataset.actions,
        next_states=dataset.next_states,
        episode_id=dataset.episode_id,
        episode_speed=dataset.episode_speed,
        episode_missed=dataset.episode_missed,
        test_episodes=dataset.test_episodes,
        seed=dataset.seed,
        state_names=np.array(STATE_NAMES),
    )


def load_dataset(path: str | Path) -> Dataset:
    with np.load(path) as f:
        if tuple(f["state_names"]) != STATE_NAMES:
            raise ValueError(f"{path} was recorded with a different state layout")
        return Dataset(
            states=f["states"],
            actions=f["actions"],
            next_states=f["next_states"],
            episode_id=f["episode_id"],
            episode_speed=f["episode_speed"],
            episode_missed=f["episode_missed"],
            test_episodes=f["test_episodes"],
            seed=int(f["seed"]),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--out", type=Path, default=Path("data/raw/episodes.npz"))
    args = parser.parse_args()

    dataset = record_dataset(args.episodes, args.seed, args.test_fraction)
    save_dataset(dataset, args.out)
    lengths = np.bincount(dataset.episode_id)
    print(
        f"{dataset.n_episodes} episodes, {len(dataset.states)} rows -> {args.out}\n"
        f"episode length: median {np.median(lengths):.0f}, min {lengths.min()}, "
        f"max {lengths.max()}\n"
        f"ended with a miss: {dataset.episode_missed.mean():.1%}\n"
        f"test episodes: {len(dataset.test_episodes)}"
    )


if __name__ == "__main__":
    main()
