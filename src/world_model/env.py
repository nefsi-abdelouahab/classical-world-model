"""A minimal, deterministic Pong: the "real physics" every model is compared against.

The field is normalised to [0, 1] on both axes. The left paddle sits on the line x = 0 and the
right paddle on x = 1. The physics is deliberately simple: the ball moves in a straight line,
reflects off the top and bottom walls, and reflects off a paddle without changing its speed.
An episode ends when the ball gets past a paddle; the ball is never re-served, because a
re-serve is a jump no physics explains.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STATE_NAMES: tuple[str, ...] = (
    "ball_x",
    "ball_y",
    "ball_vx",
    "ball_vy",
    "paddle_left",
    "paddle_right",
)
"""Order of the values in a state vector. Paddle values are the paddle centres on the y axis."""

BALL_X, BALL_Y, BALL_VX, BALL_VY, PADDLE_LEFT, PADDLE_RIGHT = range(len(STATE_NAMES))

ACTIONS: tuple[int, ...] = (-1, 0, 1)
"""Move a paddle down, keep it still, or move it up."""


@dataclass(frozen=True)
class PongConfig:
    paddle_height: float = 0.2
    paddle_speed: float = 0.03
    max_angle_deg: float = 45.0
    # Speeds are distance per step. Training data only ever uses the first range; the second is
    # kept out of training entirely, so experiment E3 can test speeds no model has seen.
    train_speed_range: tuple[float, float] = (0.010, 0.020)
    unseen_speed_range: tuple[float, float] = (0.025, 0.030)
    max_steps: int = 1000


def _move_paddle(position: float, action: int, config: PongConfig) -> float:
    half = config.paddle_height / 2
    return float(np.clip(position + action * config.paddle_speed, half, 1 - half))


def _covers(paddle: float, ball_y: float, config: PongConfig) -> bool:
    return abs(ball_y - paddle) <= config.paddle_height / 2


def physics_step(
    state: np.ndarray, action: tuple[int, int], config: PongConfig
) -> tuple[np.ndarray, bool]:
    """Advance the game by one step. Returns the next state and whether the ball was missed.

    `action` is (left paddle move, right paddle move), each in ACTIONS. Paddles move first, then
    the ball. Pure function: the input state is not modified.
    """
    left_action, right_action = action
    if left_action not in ACTIONS or right_action not in ACTIONS:
        raise ValueError(f"each action must be one of {ACTIONS}, got {action}")

    x, y, vx, vy, left, right = (float(v) for v in state)
    left = _move_paddle(left, left_action, config)
    right = _move_paddle(right, right_action, config)

    x += vx
    y += vy

    if y < 0:
        y, vy = -y, -vy
    elif y > 1:
        y, vy = 2 - y, -vy

    missed = False
    if x < 0:
        if _covers(left, y, config):
            x, vx = -x, -vx
        else:
            missed = True
    elif x > 1:
        if _covers(right, y, config):
            x, vx = 2 - x, -vx
        else:
            missed = True

    return np.array([x, y, vx, vy, left, right]), missed


class PongEnv:
    """Stateful wrapper around `physics_step`, seeded so every run can be reproduced."""

    def __init__(self, config: PongConfig | None = None, seed: int | None = None) -> None:
        self.config = config or PongConfig()
        self._rng = np.random.default_rng(seed)
        self.state = np.zeros(len(STATE_NAMES))
        self.steps = 0

    def reset(self, speed: float | None = None) -> np.ndarray:
        """Serve the ball from the centre, in a random direction.

        Without `speed`, the speed is drawn from `config.train_speed_range`. Pass a speed to
        serve outside that range, as experiment E3 does.
        """
        cfg = self.config
        if speed is None:
            speed = self._rng.uniform(*cfg.train_speed_range)
        angle = np.deg2rad(self._rng.uniform(-cfg.max_angle_deg, cfg.max_angle_deg))
        direction = self._rng.choice((-1.0, 1.0))
        self.state = np.array(
            [0.5, 0.5, direction * speed * np.cos(angle), speed * np.sin(angle), 0.5, 0.5]
        )
        self.steps = 0
        return self.state.copy()

    def step(self, action: tuple[int, int]) -> tuple[np.ndarray, bool]:
        """Advance one step. Returns the next state and whether the episode is over.

        The episode is over when the ball is missed or `config.max_steps` is reached.
        """
        self.state, missed = physics_step(self.state, action, self.config)
        self.steps += 1
        done = missed or self.steps >= self.config.max_steps
        return self.state.copy(), done
