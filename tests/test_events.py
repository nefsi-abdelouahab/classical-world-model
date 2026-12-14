import numpy as np

from world_model.data import record_dataset
from world_model.env import PongConfig, physics_step
from world_model.events import EVENTS, step_events

CONFIG = PongConfig()


def label(x, y, vx, vy, left=0.5, right=0.5):
    state = np.array([x, y, vx, vy, left, right])
    next_state, _ = physics_step(state, (0, 0), CONFIG)
    return step_events(state[None], next_state[None])[0]


def test_free_flight():
    assert label(0.5, 0.5, 0.01, 0.01) == "free"


def test_wall_bounce():
    assert label(0.5, 0.995, 0.01, 0.01) == "wall"


def test_paddle_bounce():
    assert label(0.995, 0.5, 0.01, 0.0) == "paddle"


def test_miss():
    assert label(0.995, 0.5, 0.01, 0.0, right=0.05) == "miss"


def test_every_recorded_row_gets_a_known_label():
    dataset = record_dataset(n_episodes=10, seed=1)
    labels = step_events(dataset.states, dataset.next_states)
    assert set(labels) <= set(EVENTS)
    assert (labels == "miss").sum() == dataset.episode_missed.sum()
