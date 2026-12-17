import numpy as np
import pytest

from world_model.data import record_dataset
from world_model.env import BALL_X, PongConfig, physics_step
from world_model.models import WorldModel
from world_model.rollout import (
    KeepVelocity,
    ball_drift,
    evaluate,
    first_event_step,
    horizon,
    pick_starts,
    real_trajectories,
    rollout,
    summarise,
)

CONFIG = PongConfig()
STEPS = 40


class TruePhysics:
    """A 'model' that is the real game: its rollout must never drift."""

    def predict_next(self, states, actions):
        pairs = zip(states, actions, strict=True)
        return np.array([physics_step(s, tuple(a), CONFIG)[0] for s, a in pairs])


@pytest.fixture(scope="module")
def dataset():
    return record_dataset(n_episodes=40, seed=5)


@pytest.fixture(scope="module")
def trajectories(dataset):
    starts = pick_starts(dataset, n_starts=20, steps=STEPS, seed=0)
    return starts, *real_trajectories(dataset, starts, STEPS)


def test_starts_come_from_test_episodes_with_enough_steps_left(dataset, trajectories):
    starts = trajectories[0]
    assert np.all(dataset.is_test()[starts])
    last = starts + STEPS - 1
    np.testing.assert_array_equal(dataset.episode_id[starts], dataset.episode_id[last])


def test_starts_are_reproducible(dataset):
    a = pick_starts(dataset, 20, STEPS, seed=3)
    b = pick_starts(dataset, 20, STEPS, seed=3)
    np.testing.assert_array_equal(a, b)


def test_too_many_starts_is_an_error(dataset):
    with pytest.raises(ValueError):
        pick_starts(dataset, 10**7, STEPS)


def test_real_trajectory_follows_the_recording(dataset, trajectories):
    starts, start_states, actions, real = trajectories
    np.testing.assert_array_equal(start_states, dataset.states[starts])
    np.testing.assert_array_equal(real[:, 0], dataset.next_states[starts])
    np.testing.assert_array_equal(real[:, -1], dataset.next_states[starts + STEPS - 1])
    assert actions.shape == (len(starts), STEPS, 2)


def test_true_physics_never_drifts(trajectories):
    _, start_states, actions, real = trajectories
    drift = ball_drift(rollout(TruePhysics(), start_states, actions), real)
    np.testing.assert_allclose(drift, 0, atol=1e-12)
    assert np.all(horizon(drift, 0.05) == STEPS)


def test_rollout_feeds_predictions_back():
    class AddOne:
        def predict_next(self, states, actions):
            return states + 1

    out = rollout(AddOne(), np.zeros((2, 6)), np.zeros((2, 3, 2), dtype=int))
    np.testing.assert_array_equal(out[:, :, 0], [[1, 2, 3], [1, 2, 3]])


def test_keep_velocity_is_exact_until_the_first_event(dataset, trajectories):
    starts, start_states, actions, real = trajectories
    drift = ball_drift(rollout(KeepVelocity(), start_states, actions), real)
    first = first_event_step(dataset, starts, STEPS)
    for row, step in enumerate(first):
        np.testing.assert_allclose(drift[row, : step - 1], 0, atol=1e-12)


def test_horizon_counts_steps_before_the_first_exceedance():
    drift = np.array(
        [
            [0.00, 0.01, 0.06, 0.00],  # exceeds at the 3rd step -> survived 2
            [0.10, 0.00, 0.00, 0.00],  # exceeds at once -> 0
            [0.01, 0.02, 0.03, 0.04],  # never -> censored at full length
        ]
    )
    np.testing.assert_array_equal(horizon(drift, 0.05), [2, 0, 4])


def test_first_event_step_finds_the_first_velocity_flip(dataset, trajectories):
    starts, _, _, real = trajectories
    first = first_event_step(dataset, starts, STEPS)
    velocities = np.concatenate([dataset.states[starts][:, None, 2:4], real[:, :, 2:4]], axis=1)
    flips = np.any(np.sign(velocities[:, 1:]) != np.sign(velocities[:, :-1]), axis=2)
    expected = np.where(flips.any(axis=1), flips.argmax(axis=1) + 1, STEPS + 1)
    # A miss is an event without a flip, so the first event is never later than the first flip.
    assert np.all(first <= expected)
    assert np.any(first <= STEPS)


def test_evaluate_and_summarise(dataset):
    model = WorldModel("linear").fit(dataset.states, dataset.actions, dataset.next_states)
    table = evaluate(
        {"linear": model, "keep_velocity": KeepVelocity()},
        dataset,
        n_starts=10,
        steps=STEPS,
        thresholds=(0.05, 0.1),
    )
    assert len(table) == 2 * 2 * 10
    assert table["horizon"].between(0, STEPS).all()
    summary = summarise(table)
    assert set(summary["model"]) == {"linear", "keep_velocity"}
    # A looser threshold can only lengthen the horizon.
    wide = table.pivot_table(index=["model", "start_row"], columns="threshold", values="horizon")
    assert (wide[0.1] >= wide[0.05]).all()


def test_ball_drift_is_a_distance():
    imagined = np.zeros((1, 1, 6))
    real = np.zeros((1, 1, 6))
    imagined[0, 0, BALL_X], imagined[0, 0, 1] = 0.03, 0.04
    assert ball_drift(imagined, real)[0, 0] == pytest.approx(0.05)
