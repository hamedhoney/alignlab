import pytest

from alignlab.evaluation.scoring import prepare_preference_inputs


def test_shared_prompt_context():
    pair = prepare_preference_inputs(
        prompt_ids=list(range(20)),
        chosen_ids=[100, 101],
        rejected_ids=[200, 201, 202, 203],
        max_length=10,
    )

    assert pair.prompt_ids == tuple(range(14, 20))

    chosen, _ = pair.model_inputs(chosen=True)
    rejected, _ = pair.model_inputs(chosen=False)

    assert chosen[:6] == rejected[:6]
    assert len(chosen) == 8
    assert len(rejected) == 10


def test_completion_labels():
    pair = prepare_preference_inputs(
        [1, 2, 3],
        [4, 5],
        [6, 7],
        max_length=10,
    )

    ids, labels = pair.model_inputs(chosen=True)

    assert ids == [1, 2, 3, 4, 5]
    assert labels == [-100, -100, -100, 4, 5]


def test_no_truncation():
    pair = prepare_preference_inputs(
        [1, 2, 3],
        [4, 5],
        [6, 7],
        max_length=10,
    )

    assert not pair.truncated


def test_prompt_truncation():
    pair = prepare_preference_inputs(
        list(range(20)),
        [100, 101],
        [200, 201, 202],
        max_length=8,
    )

    assert pair.prompt_truncated
    assert not pair.chosen_truncated
    assert not pair.rejected_truncated


def test_completion_truncation():
    pair = prepare_preference_inputs(
        [1, 2, 3],
        list(range(10, 30)),
        [40, 41],
        max_length=8,
        min_prompt_tokens=2,
    )

    assert pair.chosen_truncated
    assert not pair.rejected_truncated
    assert len(pair.prompt_ids) == 2
    assert len(pair.chosen_ids) == 6


@pytest.mark.parametrize("max_length", [0, 1, 2])
def test_invalid_max_length(max_length):
    with pytest.raises(ValueError):
        prepare_preference_inputs(
            [1, 2],
            [3, 4],
            [5, 6],
            max_length=max_length,
        )


def test_empty_prompt():
    with pytest.raises(ValueError):
        prepare_preference_inputs(
            [],
            [1, 2],
            [3, 4],
            max_length=10,
        )


def test_short_completion():
    with pytest.raises(ValueError):
        prepare_preference_inputs(
            [1, 2],
            [3],
            [4, 5],
            max_length=10,
        )


def test_identical_completions():
    pair = prepare_preference_inputs(
        [1, 2, 3],
        [4, 5],
        [4, 5],
        max_length=10,
    )

    assert pair.model_inputs(True) == pair.model_inputs(False)


def test_reserved_prompt_tokens():
    pair = prepare_preference_inputs(
        list(range(20)),
        list(range(30, 50)),
        [60, 61],
        max_length=12,
        min_prompt_tokens=4,
    )

    assert len(pair.prompt_ids) == 4
    assert len(pair.chosen_ids) == 8
