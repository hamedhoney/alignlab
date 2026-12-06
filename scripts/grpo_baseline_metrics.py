"""Summarize generation rewards without GPU inference."""

from statistics import mean


def summarize(rows):
    if not rows or len({row["record_hash"] for row in rows}) != len(rows):
        raise ValueError("Missing or duplicate records")
    groups = []
    greedy = []
    completions = []
    for row in rows:
        samples = row["completions"]
        if len(samples) != 5 or any(c["reward"] not in (0, 1) for c in samples):
            raise ValueError("Invalid completion group")
        greedy.append(samples[0]["reward"])
        groups.append(sum(c["reward"] for c in samples[1:]))
        completions.extend(samples)
    return dict(
        greedy_accuracy=mean(greedy),
        sampled_pass1=mean(groups) / 4,
        pass4=mean(g > 0 for g in groups),
        mixed_rate=mean(0 < g < 4 for g in groups),
        all_correct_rate=mean(g == 4 for g in groups),
        all_incorrect_rate=mean(g == 0 for g in groups),
        extraction_rate=mean(c["parseable"] for c in completions),
        budget_reached_rate=mean(c["budget_reached"] for c in completions),
    )
