"""Binary and format-aware terminal rewards for AppWorld rollouts."""

from collections.abc import Iterable, Mapping, Sequence
from numbers import Real
from typing import Any

DEFAULT_UNCLOSED_THINK_STEP_PENALTY = 0.05
DEFAULT_UNCLOSED_THINK_MAX_PENALTY = 0.20
DEFAULT_OBS_OVERFLOW_STEP_PENALTY = 0.05
DEFAULT_OBS_OVERFLOW_MAX_PENALTY = 0.25


def _discount_factor(
    count: Any,
    step_penalty: Any,
    max_penalty: Any,
    default_max: float,
) -> float:
    if (
        isinstance(step_penalty, Real)
        and not isinstance(step_penalty, bool)
        and 0 < step_penalty <= 1
        and isinstance(count, Real)
        and not isinstance(count, bool)
        and 0 < count < float("inf")
        and count == int(count)
    ):
        cap = (
            float(max_penalty)
            if isinstance(max_penalty, Real)
            and not isinstance(max_penalty, bool)
            and 0 <= max_penalty < 1
            else default_max
        )
        return max(0.0, 1.0 - min(float(step_penalty) * int(count), cap))
    return 1.0


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any = None,
    extra_info: Mapping[str, Any] | None = None,
    *,
    unclosed_think_step_penalty: float | None = None,
    unclosed_think_max_penalty: float | None = None,
    obs_overflow_step_penalty: float | None = None,
    obs_overflow_max_penalty: float | None = None,
    **kwargs: Any,
) -> float:
    """Return binary TGC, optionally discounted on passing rollouts by format/overflow issues.

    When ``tgc == 1.0``, applies multiplicative capped discounts:
    ``1.0 * (1 - min(unclosed_step * U, unclosed_max)) * (1 - min(obs_step * O, obs_max))``.
    Failed rollouts (``tgc == 0.0``) always return ``0.0`` so all-fail groups stay
    filtered under ``filter_groups_all_same=true`` and never receive positive advantage.
    """
    info = extra_info if isinstance(extra_info, Mapping) else {}
    tgc = info.get("tgc")
    if not (isinstance(tgc, Real) and not isinstance(tgc, bool) and tgc in (0, 1)):
        return 0.0
    score = float(tgc)
    if score <= 0.0:
        return 0.0

    unclosed_step = (
        unclosed_think_step_penalty
        if unclosed_think_step_penalty is not None
        else info.get("unclosed_think_step_penalty", 0.0)
    )
    unclosed_cap = (
        unclosed_think_max_penalty
        if unclosed_think_max_penalty is not None
        else info.get("unclosed_think_max_penalty", DEFAULT_UNCLOSED_THINK_MAX_PENALTY)
    )
    obs_step = (
        obs_overflow_step_penalty
        if obs_overflow_step_penalty is not None
        else info.get("obs_overflow_step_penalty", 0.0)
    )
    obs_cap = (
        obs_overflow_max_penalty
        if obs_overflow_max_penalty is not None
        else info.get("obs_overflow_max_penalty", DEFAULT_OBS_OVERFLOW_MAX_PENALTY)
    )

    score *= _discount_factor(
        info.get("unclosed_think_turns", 0),
        unclosed_step,
        unclosed_cap,
        DEFAULT_UNCLOSED_THINK_MAX_PENALTY,
    )
    score *= _discount_factor(
        info.get("observation_truncated_turns", 0),
        obs_step,
        obs_cap,
        DEFAULT_OBS_OVERFLOW_MAX_PENALTY,
    )
    return max(0.0, score)


def compute_batch_rewards(items: Iterable[Mapping[str, Any]]) -> list[float]:
    """Score a batch of verl reward argument records."""
    return [compute_score(**item) for item in items]


def filter_all_same_groups(
    rewards_by_group: Mapping[str, Sequence[float]],
) -> dict[str, Sequence[float]]:
    """Keep positive-variance reward groups, as in DAPO's seq_reward filter."""
    return {
        group: rewards
        for group, rewards in rewards_by_group.items()
        if len(set(rewards)) > 1
    }
