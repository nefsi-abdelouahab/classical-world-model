import numpy as np
import pytest

from world_model.data import record_dataset
from world_model.env import BALL_X, PADDLE_LEFT, PADDLE_RIGHT, PongConfig, physics_step
from world_model.events import step_events
from world_model.fixes import (
    BOUNCE_WEIGHT,
    NOISE_STD,
    Hybrid,
    bounce_weights,
    dad_rows,
    noisy_inputs,
    train_mask,
    train_starts,
)
from world_model.models import features

CONFIG = PongConfig()


class TruePhysics:
    def predict_next(self, states, actions):
        pairs = zip(states, actions, strict=True)
        return np.array([physics_step(s, tuple(a), CONFIG)[0] for s, a in pairs])


@pytest.fixture(scope="module")
def dataset():
    return record_dataset(n_episodes=30, seed=5)


def test_bounce_weights_count_only_bounces_and_misses_extra(dataset):
    w = bounce_weights(dataset.states, dataset.next_states)
    free = step_events(dataset.states, dataset.next_states) == "free"
    assert np.all(w[free] == 1.0)
    assert np.all(w[~free] == BOUNCE_WEIGHT)
    assert (~free).any()


def test_noise_moves_only_the_ball_and_is_reproducible(dataset):
    a = noisy_inputs(dataset.states, seed=1)
    b = noisy_inputs(dataset.states, seed=1)
    np.testing.assert_array_equal(a, b)
    for column in (PADDLE_LEFT, PADDLE_RIGHT):
        np.testing.assert_array_equal(a[:, column], dataset.states[:, column])
    for column, std in NOISE_STD.items():
        shift = a[:, column] - dataset.states[:, column]
        assert 0.5 * std < shift.std() < 1.5 * std


def test_train_starts_come_from_training_episodes_with_enough_steps_left(dataset):
    starts = train_starts(dataset, 50, steps=20, seed=0)
    assert len(starts) == 50
    assert np.all(train_mask(dataset)[starts])
    np.testing.assert_array_equal(dataset.episode_id[starts], dataset.episode_id[starts + 19])


def test_dad_with_a_perfect_model_adds_only_real_rows(dataset):
    states, actions, next_states = dad_rows(TruePhysics(), dataset, n_starts=20, steps=15)
    assert len(states) == 20 * 15  # a perfect model never drifts, so nothing is dropped
    for s, a, n in zip(states, actions, next_states, strict=True):
        np.testing.assert_allclose(physics_step(s, tuple(a), CONFIG)[0], n, atol=1e-12)


def test_dad_drops_rows_that_drifted_too_far(dataset):
    class Frozen:  # the ball never moves, so it drifts away from the real one
        def predict_next(self, states, actions):
            return states.copy()

    states, _, _ = dad_rows(Frozen(), dataset, n_starts=20, steps=60, max_drift=0.1)
    assert 0 < len(states) < 20 * 60


def test_hybrid_is_linear_plus_its_correction(dataset):
    train = train_mask(dataset)
    model = Hybrid().fit(dataset.states[train], dataset.actions[train], dataset.next_states[train])
    s, a = dataset.states[:50], dataset.actions[:50]
    expected = model.linear.predict_delta(s, a) + model.residual.predict(features(s, a))
    np.testing.assert_allclose(model.predict_delta(s, a), expected)
    np.testing.assert_allclose(model.predict_next(s, a)[:, BALL_X], s[:, BALL_X] + expected[:, 0])
