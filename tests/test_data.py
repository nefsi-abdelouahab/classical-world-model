import numpy as np
import pytest

from world_model.data import (
    RecordingPolicy,
    load_dataset,
    record_dataset,
    record_episode,
    save_dataset,
    split_episodes,
)
from world_model.env import ACTIONS, BALL_X, STATE_NAMES, PongConfig, PongEnv, physics_step

CONFIG = PongConfig()


@pytest.fixture(scope="module")
def dataset():
    return record_dataset(n_episodes=30, seed=7)


def test_same_seed_gives_same_data(dataset):
    again = record_dataset(n_episodes=30, seed=7)
    np.testing.assert_array_equal(dataset.states, again.states)
    np.testing.assert_array_equal(dataset.actions, again.actions)
    np.testing.assert_array_equal(dataset.test_episodes, again.test_episodes)


def test_different_seed_gives_different_data(dataset):
    other = record_dataset(n_episodes=30, seed=8)
    assert not np.array_equal(dataset.states[:10], other.states[:10])


def test_rows_follow_the_real_physics(dataset):
    for i in range(0, len(dataset.states), 97):
        expected, _ = physics_step(dataset.states[i], tuple(dataset.actions[i]), CONFIG)
        np.testing.assert_allclose(dataset.next_states[i], expected)


def test_each_episode_is_a_continuous_trajectory(dataset):
    same_episode = dataset.episode_id[1:] == dataset.episode_id[:-1]
    np.testing.assert_array_equal(
        dataset.states[1:][same_episode], dataset.next_states[:-1][same_episode]
    )


def test_shapes_and_action_values(dataset):
    rows = len(dataset.states)
    assert dataset.states.shape == dataset.next_states.shape == (rows, len(STATE_NAMES))
    assert dataset.actions.shape == (rows, 2)
    assert dataset.episode_id.shape == (rows,)
    assert set(np.unique(dataset.actions)) <= set(ACTIONS)


def test_speeds_stay_in_the_training_range(dataset):
    low, high = CONFIG.train_speed_range
    assert np.all((dataset.episode_speed >= low) & (dataset.episode_speed <= high))


def test_train_and_test_episodes_never_share_rows(dataset):
    test_mask = dataset.is_test()
    train_ids = set(dataset.episode_id[~test_mask])
    test_ids = set(dataset.episode_id[test_mask])
    assert train_ids and test_ids
    assert train_ids.isdisjoint(test_ids)
    assert test_ids == set(dataset.test_episodes)


def test_missed_flag_matches_the_last_step(dataset):
    last_rows = np.flatnonzero(np.diff(dataset.episode_id, append=-1))
    ball_off_field = ~(
        (dataset.next_states[last_rows, BALL_X] >= 0)
        & (dataset.next_states[last_rows, BALL_X] <= 1)
    )
    np.testing.assert_array_equal(ball_off_field, dataset.episode_missed)


def test_deltas_are_next_state_minus_state(dataset):
    np.testing.assert_allclose(dataset.deltas, dataset.next_states - dataset.states)


def test_split_size_and_validation():
    rng = np.random.default_rng(0)
    test = split_episodes(100, 0.2, rng)
    assert len(test) == 20
    assert len(set(test)) == 20
    with pytest.raises(ValueError):
        split_episodes(100, 1.0, rng)


def test_perfect_policy_never_misses_a_slow_ball():
    calm = RecordingPolicy(aim_noise=0.0, lapse_prob=0.0)
    config = PongConfig(max_steps=300)
    episode = record_episode(PongEnv(config, seed=0), calm, np.random.default_rng(0), speed=0.01)
    assert not episode.missed
    assert len(episode.states) == 300


def test_save_and_load_round_trip(dataset, tmp_path):
    path = tmp_path / "nested" / "episodes.npz"
    save_dataset(dataset, path)
    loaded = load_dataset(path)
    np.testing.assert_array_equal(loaded.states, dataset.states)
    np.testing.assert_array_equal(loaded.actions, dataset.actions)
    np.testing.assert_array_equal(loaded.episode_id, dataset.episode_id)
    np.testing.assert_array_equal(loaded.episode_missed, dataset.episode_missed)
    np.testing.assert_array_equal(loaded.test_episodes, dataset.test_episodes)
    assert loaded.seed == dataset.seed
