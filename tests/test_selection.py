import pytest

from alignlab.data.integrity import DatasetRecord
from alignlab.data.selection import (
    select_clean_indices,
    verify_selection,
)


def make_records(count=20):
    return [
        DatasetRecord(
            prompt=[
                {
                    "role": "user",
                    "content": f"Question {index}",
                }
            ],
            chosen=f"Chosen {index}",
            rejected=f"Rejected {index}",
        )
        for index in range(count)
    ]


def test_no_contamination():
    records = make_records()

    selection = select_clean_indices(
        records,
        set(),
        start=2,
        count=5,
    )

    assert selection["selected_indices"] == [2, 3, 4, 5, 6]
    assert selection["excluded_count"] == 0
    assert selection["replacement_count"] == 0


def test_contaminated_example_replacement():
    records = make_records()

    blocked = {
        records[3].prompt_hash,
        records[5].prompt_hash,
    }

    selection = select_clean_indices(
        records,
        blocked,
        start=2,
        count=5,
    )

    assert selection["selected_indices"] == [2, 4, 6, 7, 8]
    assert selection["excluded_indices"] == [3, 5]
    assert selection["replacement_indices"] == [7, 8]
    assert selection["retained_count"] == 3
    assert selection["selected_count"] == 5


def test_contaminated_replacement_is_skipped():
    records = make_records()

    blocked = {
        records[3].prompt_hash,
        records[7].prompt_hash,
    }

    selection = select_clean_indices(
        records,
        blocked,
        start=2,
        count=5,
    )

    assert selection["replacement_indices"] == [8]


def test_deterministic_selection():
    records = make_records()
    blocked = {records[3].prompt_hash}

    first = select_clean_indices(
        records,
        blocked,
        start=2,
        count=5,
    )

    second = select_clean_indices(
        records,
        blocked,
        start=2,
        count=5,
    )

    assert first == second


def test_no_blocked_prompts_survive():
    records = make_records()

    blocked = {
        records[3].prompt_hash,
        records[4].prompt_hash,
    }

    selection = select_clean_indices(
        records,
        blocked,
        start=2,
        count=5,
    )

    assert not blocked.intersection(selection["prompt_hashes"])


def test_insufficient_clean_examples():
    records = make_records(5)

    blocked = {record.prompt_hash for record in records}

    with pytest.raises(
        RuntimeError,
        match="clean examples",
    ):
        select_clean_indices(
            records,
            blocked,
            start=0,
            count=5,
        )


def test_verify_selection():
    records = make_records()

    selection = select_clean_indices(
        records,
        set(),
        start=2,
        count=5,
    )

    assert verify_selection(selection, records)


def test_modified_selection_rejected():
    records = make_records()

    selection = select_clean_indices(
        records,
        set(),
        start=2,
        count=5,
    )

    selection["selected_indices"][0] = 10

    assert not verify_selection(selection, records)


def test_modified_dataset_rejected():
    records = make_records()

    selection = select_clean_indices(
        records,
        set(),
        start=2,
        count=5,
    )

    records[2] = DatasetRecord(
        prompt="Modified question",
        chosen="Modified response",
    )

    assert not verify_selection(selection, records)


@pytest.mark.parametrize(
    ("start", "count"),
    [
        (-1, 5),
        (0, 0),
        (0, -1),
        (19, 5),
    ],
)
def test_invalid_selection(start, count):
    with pytest.raises(ValueError):
        select_clean_indices(
            make_records(),
            set(),
            start=start,
            count=count,
        )
