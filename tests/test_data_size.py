import numpy as np
import pytest

from world_model.data import record_dataset
from world_model.data_size import nested_subsets, run, train_episodes


@pytest.fixture(scope="module")
def dataset():
    return record_dataset(n_episodes=40, seed=5)


def test_train_episodes_exclude_the_test_set(dataset):
    train = train_episodes(dataset)
    assert len(train) + len(dataset.test_episodes) == dataset.n_episodes
    assert not set(train) & set(dataset.test_episodes)


def test_subsets_nest_and_have_the_right_sizes(dataset):
    subsets = nested_subsets(train_episodes(dataset), (4, 8, 16), seed=0)
    assert [len(s) for s in subsets.values()] == [4, 8, 16]
    assert set(subsets[4]) <= set(subsets[8]) <= set(subsets[16])


def test_subsets_differ_between_repeats_and_are_reproducible(dataset):
    episodes = train_episodes(dataset)
    a = nested_subsets(episodes, (8,), seed=0)[8]
    b = nested_subsets(episodes, (8,), seed=1)[8]
    again = nested_subsets(episodes, (8,), seed=0)[8]
    assert not np.array_equal(a, b)
    np.testing.assert_array_equal(a, again)


def test_too_large_a_size_is_an_error(dataset):
    with pytest.raises(ValueError):
        nested_subsets(train_episodes(dataset), (10_000,), seed=0)


def test_run_gives_one_row_per_repeat_size_and_model(dataset):
    full = len(train_episodes(dataset))
    table = run(
        dataset,
        sizes=(8, full),
        repeats=2,
        model_names=("linear",),
        n_starts=5,
        steps=30,
    )
    # Two repeats of the small size, but the whole training set only once.
    assert sorted(table["episodes"].tolist()) == [8, 8, full]
    assert (table["rows"] > 0).all()
    assert table["horizon_median"].between(0, 30).all()
    assert table.groupby("episodes")["rows"].first()[full] == (~dataset.is_test()).sum()
