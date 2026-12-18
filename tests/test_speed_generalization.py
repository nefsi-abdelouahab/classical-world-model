import numpy as np
import pytest

from world_model.data import record_dataset
from world_model.rollout import KeepVelocity, pick_starts
from world_model.speed_generalization import (
    BANDS,
    SEEN_BANDS,
    record_speed_sweep,
    rollout_table,
    single_step_table,
    speed_band,
)


@pytest.fixture(scope="module")
def sweep():
    return record_speed_sweep(80, seed=3)


def test_sweep_covers_seen_and_unseen_speeds(sweep):
    assert np.all((sweep.episode_speed >= 0.010) & (sweep.episode_speed <= 0.030))
    assert (sweep.episode_speed > 0.025).any()
    assert (sweep.episode_speed < 0.020).any()
    assert sweep.is_test().all()


def test_speed_range_is_reproducible():
    a = record_dataset(10, 4, speed_range=(0.025, 0.030))
    b = record_dataset(10, 4, speed_range=(0.025, 0.030))
    np.testing.assert_array_equal(a.states, b.states)
    assert np.all(a.episode_speed >= 0.025)


def test_speed_bands():
    labels = speed_band(np.array([0.010, 0.0149, 0.015, 0.0199, 0.021, 0.026, 0.030]))
    assert list(labels) == [BANDS[0], BANDS[0], BANDS[1], BANDS[1], BANDS[2], BANDS[3], BANDS[3]]
    assert set(SEEN_BANDS) == set(BANDS[:2])


def test_pick_starts_can_be_limited_to_episodes(sweep):
    fast = np.flatnonzero(sweep.episode_speed > 0.020)
    starts = pick_starts(sweep, 10, 20, episodes=fast)
    assert np.isin(sweep.episode_id[starts], fast).all()


def test_tables_for_the_keep_velocity_rule(sweep):
    models = {"keep_velocity": KeepVelocity()}
    single = single_step_table(models, sweep)
    assert set(single["band"]) == set(BANDS)
    # The rule is exact in free flight, at every speed, seen or not.
    assert np.allclose(single["free_ball_error_mean"], 0)
    rollouts = rollout_table(models, sweep, starts_per_band=5, steps=30)
    assert len(rollouts) == 4 * 5
    # Distance imagined is the horizon in steps times the ball's speed.
    np.testing.assert_allclose(rollouts["distance"], rollouts["horizon"] * rollouts["speed"])
    # The rule is exact until the first bounce, so it never fails before it.
    assert (rollouts["horizon"] >= rollouts["first_event_step"] - 1).all()
