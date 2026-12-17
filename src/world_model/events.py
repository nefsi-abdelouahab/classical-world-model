"""Label each recorded step by what happened to the ball.

Most steps are free flight, where the ball moves by its velocity and a linear rule is exact.
Bounces and misses are rare and break that rule, so errors are compared per event type
(experiment E4) rather than only on average, where the rare events disappear.
"""

from __future__ import annotations

import numpy as np

from world_model.env import BALL_VX, BALL_VY, BALL_X

EVENTS: tuple[str, ...] = ("free", "wall", "paddle", "miss")
"""Event labels. A step with several events gets the last one in this order that applies."""


def step_events(states: np.ndarray, next_states: np.ndarray) -> np.ndarray:
    """One label per row, from EVENTS.

    - `miss`: the ball left the field (the last step of a missed episode).
    - `paddle`: the horizontal velocity flipped, so a paddle returned the ball.
    - `wall`: the vertical velocity flipped, so the ball bounced off the top or bottom.
    - `free`: none of the above.
    """
    labels = np.full(len(states), "free", dtype=object)
    wall = np.sign(states[:, BALL_VY]) != np.sign(next_states[:, BALL_VY])
    paddle = np.sign(states[:, BALL_VX]) != np.sign(next_states[:, BALL_VX])
    miss = (next_states[:, BALL_X] < 0) | (next_states[:, BALL_X] > 1)
    labels[wall] = "wall"
    labels[paddle] = "paddle"
    labels[miss] = "miss"
    return labels.astype(str)
