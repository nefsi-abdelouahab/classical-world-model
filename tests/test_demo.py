import numpy as np
import pytest

from world_model import demo
from world_model.env import PongConfig, physics_step
from world_model.rollout import KeepVelocity

CONFIG = PongConfig()


class TruePhysics:
    """A 'model' that is the real game: imagining with it must never drift."""

    def predict_next(self, states, actions):
        pairs = zip(states, actions, strict=True)
        return np.array([physics_step(s, tuple(a), CONFIG)[0] for s, a in pairs])


def test_the_same_seed_and_speed_give_the_same_game():
    a = demo.play_real_game(seed=3, speed=0.015)
    b = demo.play_real_game(seed=3, speed=0.015)
    np.testing.assert_array_equal(a.states, b.states)
    np.testing.assert_array_equal(a.actions, b.actions)


def test_the_real_game_follows_the_physics_at_the_chosen_speed():
    game = demo.play_real_game(seed=1, speed=0.028)
    assert len(game.states) == len(game.actions) + 1
    assert np.hypot(*game.states[0, 2:4]) == pytest.approx(0.028)
    for t in (0, len(game.actions) // 2, len(game.actions) - 1):
        nxt, _ = physics_step(game.states[t], tuple(game.actions[t]), CONFIG)
        np.testing.assert_allclose(nxt, game.states[t + 1])


def test_imagining_with_the_true_physics_never_drifts():
    game = demo.play_real_game(seed=2, speed=0.012)
    result = demo.imagine(TruePhysics(), game, start=0, steps=50)
    np.testing.assert_allclose(result.drift, 0, atol=1e-12)
    assert result.horizon == 50
    np.testing.assert_array_equal(result.imagined[0], game.states[0])


def test_the_rollout_is_cut_where_the_real_episode_ends():
    game = demo.play_real_game(seed=4, speed=0.02)
    start = len(game.actions) - 10
    result = demo.imagine(KeepVelocity(), game, start=start, steps=300)
    assert len(result.drift) == 10
    assert len(result.real) == len(result.imagined) == 11


def test_the_horizon_is_the_first_step_past_the_threshold():
    game = demo.play_real_game(seed=0, speed=0.015)
    result = demo.imagine(KeepVelocity(), game, start=0, steps=200, threshold=0.05)
    past = np.flatnonzero(result.drift > 0.05)
    assert result.horizon == (past[0] if len(past) else len(result.drift))


def test_a_start_outside_the_episode_is_refused():
    game = demo.play_real_game(seed=0, speed=0.015)
    with pytest.raises(ValueError):
        demo.imagine(KeepVelocity(), game, start=len(game.actions), steps=10)


def test_a_missing_model_is_trained_on_the_fallback_data_and_flagged(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "FALLBACK_EPISODES", 20)
    missing_data = tmp_path / "no_data.npz"
    model, measured = demo.load_model("linear", tmp_path, missing_data)
    assert not measured
    assert (tmp_path / "linear_small.joblib").exists()
    assert not (tmp_path / "linear.joblib").exists()

    again, measured_again = demo.load_model("linear", tmp_path, missing_data)
    assert not measured_again
    states = np.array([[0.5, 0.5, 0.01, 0.0, 0.5, 0.5]])
    actions = np.array([[0, 0]])
    np.testing.assert_allclose(
        again.predict_next(states, actions), model.predict_next(states, actions)
    )


def test_the_network_is_offered_only_when_it_can_be_loaded(tmp_path):
    assert "neural" not in demo.available_models(tmp_path)
    assert "keep_velocity" in demo.available_models(tmp_path)
