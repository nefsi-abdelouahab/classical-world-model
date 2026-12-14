import joblib
import numpy as np
import pytest

from world_model.data import record_dataset
from world_model.env import BALL_X, BALL_Y, STATE_NAMES
from world_model.models import FEATURE_NAMES, MODEL_NAMES, WorldModel, features
from world_model.train import single_step_errors, train_and_score


@pytest.fixture(scope="module")
def dataset():
    return record_dataset(n_episodes=12, seed=3)


def test_features_are_state_then_actions():
    states = np.arange(12, dtype=float).reshape(2, 6)
    actions = np.array([[1, -1], [0, 1]])
    x = features(states, actions)
    assert x.shape == (2, len(FEATURE_NAMES))
    np.testing.assert_array_equal(x[:, :6], states)
    np.testing.assert_array_equal(x[:, 6:], actions)


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):
        WorldModel("transformer")


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_predicts_one_next_state_per_row(name, dataset):
    model = WorldModel(name).fit(dataset.states, dataset.actions, dataset.next_states)
    predicted = model.predict_next(dataset.states[:50], dataset.actions[:50])
    assert predicted.shape == (50, len(STATE_NAMES))
    assert np.all(np.isfinite(predicted))


def test_predict_next_adds_the_predicted_change(dataset):
    model = WorldModel("linear").fit(dataset.states, dataset.actions, dataset.next_states)
    states, actions = dataset.states[:20], dataset.actions[:20]
    np.testing.assert_allclose(
        model.predict_next(states, actions), states + model.predict_delta(states, actions)
    )


def test_linear_model_learns_free_flight(dataset):
    # Away from walls and paddles the ball moves by its velocity: an exact linear rule.
    model = WorldModel("linear").fit(dataset.states, dataset.actions, dataset.next_states)
    middle = (np.abs(dataset.states[:, BALL_X] - 0.5) < 0.3) & (
        np.abs(dataset.states[:, BALL_Y] - 0.5) < 0.3
    )
    predicted = model.predict_next(dataset.states[middle], dataset.actions[middle])
    errors = np.abs(predicted[:, BALL_X] - dataset.next_states[middle, BALL_X])
    assert np.median(errors) < 1e-3


def test_single_step_errors_of_a_perfect_prediction_are_zero(dataset):
    errors = single_step_errors(dataset.next_states, dataset.next_states)
    assert all(value == 0 for value in errors.values())


def test_single_step_ball_error_is_a_distance():
    actual = np.zeros((1, 6))
    predicted = actual.copy()
    predicted[0, BALL_X], predicted[0, BALL_Y] = 0.03, 0.04
    assert single_step_errors(predicted, actual)["ball_pos_mean"] == pytest.approx(0.05)


def test_train_and_score_saves_a_reloadable_model(dataset, tmp_path):
    row = train_and_score("linear", dataset, tmp_path)
    assert row["model"] == "linear"
    reloaded = joblib.load(tmp_path / "linear.joblib")
    assert reloaded.predict_next(dataset.states[:3], dataset.actions[:3]).shape == (3, 6)
