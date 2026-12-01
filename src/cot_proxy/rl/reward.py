"""Binary terminal rewards for AppWorld rollouts."""

from collections.abc import Iterable, Mapping, Sequence
from numbers import Real
from typing import Any


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any = None,
    extra_info: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> float:
    """Return the sandbox's binary TGC, or zero for missing or invalid scores."""
    tgc = extra_info.get("tgc") if isinstance(extra_info, Mapping) else None
    return float(tgc) if isinstance(tgc, Real) and tgc in (0, 1) else 0.0


def compute_batch_rewards(items: Iterable[Mapping[str, Any]]) -> list[float]:
    """Score a batch of verl reward argument records."""
    return [compute_score(**item) for item in items]


def filter_all_same_groups(
    rewards_by_group: Mapping[str, Sequence[float]],
) -> dict[str, Sequence[float]]:
    """Keep positive-variance binary TGC groups, as in DAPO's seq_reward filter."""
    return {
        group: rewards
        for group, rewards in rewards_by_group.items()
        if 0.0 in rewards and 1.0 in rewards
    }
