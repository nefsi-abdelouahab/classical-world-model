import numpy as np
import pytest

from world_model.env import (
    BALL_VX,
    BALL_VY,
    BALL_X,
    BALL_Y,
    PADDLE_LEFT,
    PADDLE_RIGHT,
    PongConfig,
    PongEnv,
    physics_step,
)

CONFIG = PongConfig()
STILL = (0, 0)


def state(x=0.5, y=0.5, vx=0.01, vy=0.0, left=0.5, right=0.5):
    return np.array([x, y, vx, vy, left, right])


def test_free_flight_moves_by_velocity():
    next_state, missed = physics_step(state(vx=0.01, vy=0.005), STILL, CONFIG)
    assert next_state[BALL_X] == pytest.approx(0.51)
    assert next_state[BALL_Y] == pytest.approx(0.505)
    assert not missed


def test_input_state_is_not_modified():
    before = state()
    physics_step(before, (1, -1), CONFIG)
    np.testing.assert_array_equal(before, state())


def test_top_wall_reflects_ball():
    next_state, _ = physics_step(state(y=0.995, vy=0.01), STILL, CONFIG)
    assert next_state[BALL_Y] == pytest.approx(0.995)
    assert next_state[BALL_VY] == pytest.approx(-0.01)


def test_bottom_wall_reflects_ball():
    next_state, _ = physics_step(state(y=0.005, vy=-0.01), STILL, CONFIG)
    assert next_state[BALL_Y] == pytest.approx(0.005)
    assert next_state[BALL_VY] == pytest.approx(0.01)


def test_left_paddle_returns_ball():
    next_state, missed = physics_step(state(x=0.005, vx=-0.01, left=0.5), STILL, CONFIG)
    assert not missed
    assert next_state[BALL_X] == pytest.approx(0.005)
    assert next_state[BALL_VX] == pytest.approx(0.01)


def test_right_paddle_returns_ball():
    next_state, missed = physics_step(state(x=0.995, vx=0.01, right=0.5), STILL, CONFIG)
    assert not missed
    assert next_state[BALL_VX] == pytest.approx(-0.01)


def test_ball_past_paddle_is_missed():
    _, missed = physics_step(state(x=0.005, vx=-0.01, left=0.9), STILL, CONFIG)
    assert missed


def test_paddles_move_and_stay_inside_field():
    next_state, _ = physics_step(state(left=0.5, right=0.5), (1, -1), CONFIG)
    assert next_state[PADDLE_LEFT] == pytest.approx(0.53)
    assert next_state[PADDLE_RIGHT] == pytest.approx(0.47)

    at_top, _ = physics_step(state(left=0.9), (1, 0), CONFIG)
    assert at_top[PADDLE_LEFT] == pytest.approx(1 - CONFIG.paddle_height / 2)


def test_invalid_action_is_rejected():
    with pytest.raises(ValueError):
        physics_step(state(), (2, 0), CONFIG)


def test_same_seed_gives_same_serve():
    np.testing.assert_array_equal(PongEnv(seed=7).reset(), PongEnv(seed=7).reset())


def test_reset_speed_is_in_training_range():
    env = PongEnv(seed=0)
    low, high = CONFIG.train_speed_range
    for _ in range(100):
        s = env.reset()
        assert low <= np.hypot(s[BALL_VX], s[BALL_VY]) <= high


def test_reset_accepts_an_unseen_speed():
    s = PongEnv(seed=0).reset(speed=0.028)
    assert np.hypot(s[BALL_VX], s[BALL_VY]) == pytest.approx(0.028)


def test_episode_ends_on_miss():
    env = PongEnv(seed=0)
    env.state = state(x=0.005, vx=-0.01, left=0.9)
    _, done = env.step(STILL)
    assert done


def test_episode_ends_at_max_steps():
    env = PongEnv(config=PongConfig(max_steps=3), seed=0)
    env.state = state(vx=0.0, vy=0.0)
    results = [env.step(STILL)[1] for _ in range(3)]
    assert results == [False, False, True]
