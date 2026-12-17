import numpy as np
import pytest

from world_model.bounces import (
    CAUSES,
    angle_deg,
    angle_error_deg,
    direction_right,
    failure_cause,
    imagined_bounce_count,
    relative_speed_error,
    rollout_tables,
    single_step_table,
    speed,
)
from world_model.data import record_dataset
from world_model.env import PongConfig, physics_step
from world_model.rollout import KeepVelocity


def state(vx, vy, x=0.5, y=0.5):
    return np.array([x, y, vx, vy, 0.5, 0.5])


def test_speed_and_angle():
    s = state(0.03, 0.04)
    assert speed(s) == pytest.approx(0.05)
    assert angle_deg(state(0.01, 0.01)) == pytest.approx(45)
    assert angle_deg(state(0.01, 0.0)) == pytest.approx(0)


def test_real_bounces_keep_speed_and_angle():
    config = PongConfig()
    for before in (state(0.01, 0.01, y=0.995), state(0.01, 0.005, x=0.995)):
        after, _ = physics_step(before, (0, 0), config)
        assert relative_speed_error(after, before) == pytest.approx(0)
        assert angle_error_deg(after, before) == pytest.approx(0)


def test_relative_speed_error_sign():
    real = state(0.01, 0.0)
    assert relative_speed_error(state(0.012, 0.0), real) == pytest.approx(0.2)
    assert relative_speed_error(state(0.008, 0.0), real) == pytest.approx(-0.2)


def test_direction_right():
    x, y = direction_right(state(-0.01, 0.01), state(0.01, 0.01))
    assert not x and y


def test_imagined_bounce_count():
    start = state(0.01, 0.01)[None]
    imagined = np.stack(
        [state(0.01, 0.01), state(-0.01, 0.01), state(-0.01, -0.01), state(0.01, 0.01)]
    )[None]
    np.testing.assert_array_equal(imagined_bounce_count(start, imagined), [[0, 1, 2, 3]])


def test_failure_cause_labels():
    real = np.stack([state(0.01, 0.01)] * 3)[None].repeat(5, axis=0)
    imagined = real.copy()
    imagined[0, 1, 2] = -0.01  # wrong vx at step 1
    imagined[1, 1, 3] = -0.01  # wrong vy at step 1
    imagined[2, 1, 2:4] = -0.01  # both wrong at step 1
    horizons = np.array([1, 1, 1, 1, 3])  # row 3: right direction; row 4: never crossed
    labels = failure_cause(imagined, real, horizons)
    assert list(labels) == [
        "wrong direction (x)",
        "wrong direction (y)",
        "wrong direction (x and y)",
        "right direction",
        "never crossed",
    ]
    assert set(labels) <= set(CAUSES)


@pytest.fixture(scope="module")
def dataset():
    return record_dataset(n_episodes=40, seed=5)


def test_keep_velocity_never_distorts_speed_or_angle(dataset):
    table = single_step_table({"keep_velocity": KeepVelocity()}, dataset)
    assert np.allclose(table["speed_error_median"], 0)
    assert np.allclose(table["angle_error_median_deg"], 0)
    # It never turns the ball around, so it is wrong at every bounce and right everywhere else.
    by_event = table.set_index("event")["direction_right_share"]
    assert by_event["free"] == 1.0
    assert by_event["wall"] == 0.0
    assert by_event["paddle"] == 0.0


def test_rollout_tables(dataset):
    distortion, causes = rollout_tables(
        {"keep_velocity": KeepVelocity()}, dataset, n_starts=10, steps=40
    )
    assert np.allclose(distortion["speed_error_median"], 0)
    assert set(distortion["imagined_bounces"]) == {"0"}
    assert causes["share"].sum() == pytest.approx(1.0)
    # The rule never turns the ball: when it fails, the ball goes the wrong way.
    right = causes.set_index("cause").loc["right direction", "share"]
    assert right == 0
