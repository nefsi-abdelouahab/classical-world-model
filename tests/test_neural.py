import numpy as np
import pytest

pytest.importorskip("torch")

from world_model.data import record_dataset  # noqa: E402
from world_model.env import BALL_X, BALL_Y  # noqa: E402
from world_model.neural import NeuralWorldModel  # noqa: E402


@pytest.fixture(scope="module")
def dataset():
    return record_dataset(n_episodes=20, seed=5)


def small(seed):
    return NeuralWorldModel(seed, hidden=32, epochs=15, batch_size=256)


def ball_error(model, dataset):
    predicted = model.predict_next(dataset.states, dataset.actions)
    ball = [BALL_X, BALL_Y]
    return np.linalg.norm(predicted[:, ball] - dataset.next_states[:, ball], axis=1).mean()


def test_same_seed_gives_the_same_model(dataset):
    a = small(3).fit(dataset.states, dataset.actions, dataset.next_states)
    b = small(3).fit(dataset.states, dataset.actions, dataset.next_states)
    np.testing.assert_allclose(
        a.predict_next(dataset.states[:50], dataset.actions[:50]),
        b.predict_next(dataset.states[:50], dataset.actions[:50]),
    )


def test_training_lowers_the_loss_and_beats_nothing_moves(dataset):
    model = small(0).fit(dataset.states, dataset.actions, dataset.next_states)
    assert model.losses[-1] < model.losses[0]
    nothing_moves = np.linalg.norm(
        dataset.states[:, [BALL_X, BALL_Y]] - dataset.next_states[:, [BALL_X, BALL_Y]], axis=1
    ).mean()
    assert ball_error(model, dataset) < nothing_moves / 3


def test_prediction_is_the_state_plus_the_unscaled_change(dataset):
    model = small(0).fit(dataset.states, dataset.actions, dataset.next_states)
    s, a = dataset.states[:20], dataset.actions[:20]
    np.testing.assert_allclose(model.predict_next(s, a), s + model.predict_delta(s, a))
    assert model.predict_delta(s, a).shape == (20, 6)


def test_saved_model_loads_with_the_same_predictions(dataset, tmp_path):
    model = small(1).fit(dataset.states, dataset.actions, dataset.next_states)
    model.save(tmp_path / "net.pt")
    loaded = NeuralWorldModel.load(tmp_path / "net.pt")
    s, a = dataset.states[:30], dataset.actions[:30]
    np.testing.assert_allclose(loaded.predict_next(s, a), model.predict_next(s, a))
    assert loaded.losses == model.losses
    assert loaded.name == model.name
