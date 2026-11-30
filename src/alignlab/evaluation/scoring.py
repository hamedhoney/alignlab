from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PreferenceInputs:
    prompt_ids: tuple[int, ...]
    chosen_ids: tuple[int, ...]
    rejected_ids: tuple[int, ...]
    original_prompt_tokens: int
    original_chosen_tokens: int
    original_rejected_tokens: int

    @property
    def prompt_truncated(self) -> bool:
        return len(self.prompt_ids) < self.original_prompt_tokens

    @property
    def chosen_truncated(self) -> bool:
        return len(self.chosen_ids) < self.original_chosen_tokens

    @property
    def rejected_truncated(self) -> bool:
        return len(self.rejected_ids) < self.original_rejected_tokens

    @property
    def truncated(self) -> bool:
        return self.prompt_truncated or self.chosen_truncated or self.rejected_truncated

    def model_inputs(
        self,
        chosen: bool,
    ) -> tuple[list[int], list[int]]:
        completion = self.chosen_ids if chosen else self.rejected_ids
        input_ids = list(self.prompt_ids + completion)
        labels = [-100] * len(self.prompt_ids) + list(completion)
        return input_ids, labels


def prepare_preference_inputs(
    prompt_ids: list[int],
    chosen_ids: list[int],
    rejected_ids: list[int],
    max_length: int,
    min_prompt_tokens: int = 1,
) -> PreferenceInputs:
    """Prepare both completions using an identical prompt context."""
    if max_length < 3:
        raise ValueError("max_length must be at least 3")

    if min_prompt_tokens < 1:
        raise ValueError("min_prompt_tokens must be positive")

    if min_prompt_tokens > max_length - 2:
        raise ValueError("Insufficient completion token budget")

    if not prompt_ids:
        raise ValueError("Prompt cannot be empty")

    if min(len(chosen_ids), len(rejected_ids)) < 2:
        raise ValueError("Each completion must contain at least two tokens")

    reserved_prompt = min(len(prompt_ids), min_prompt_tokens)
    completion_budget = max_length - reserved_prompt

    chosen = tuple(chosen_ids[:completion_budget])
    rejected = tuple(rejected_ids[:completion_budget])

    prompt_budget = max_length - max(len(chosen), len(rejected))
    prompt = tuple(prompt_ids[-prompt_budget:])

    return PreferenceInputs(
        prompt_ids=prompt,
        chosen_ids=chosen,
        rejected_ids=rejected,
        original_prompt_tokens=len(prompt_ids),
        original_chosen_tokens=len(chosen_ids),
        original_rejected_tokens=len(rejected_ids),
    )
