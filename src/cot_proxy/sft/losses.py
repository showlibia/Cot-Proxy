"""Token-masked cross-entropy and forward KL for CoT-Proxy Eq. (1)."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class LossBreakdown:
    total_loss: Tensor
    teacher_ce_loss: Tensor
    replay_kl_loss: Tensor
    teacher_tokens: int
    replay_tokens: int


def _zero_loss(logits: Tensor) -> Tensor:
    # A differentiable zero, even if unused logit entries are non-finite.
    return logits[..., :0].sum(dtype=torch.float32)


def _chunk_sum(loss_fn, logits: Tensor, *targets: Tensor, chunk_size: int) -> Tensor:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if logits.size(1) == 0:
        return _zero_loss(logits)

    # Checkpoint the float32 work so softmax/CE activations are not retained
    # for every chunk until backward. Only the original logits are saved.
    chunks = (tensor.split(chunk_size, dim=1) for tensor in (logits, *targets))
    terms = []
    for inputs in zip(*chunks, strict=True):
        if torch.is_grad_enabled() and logits.requires_grad:
            terms.append(checkpoint(loss_fn, *inputs, use_reentrant=False))
        else:
            terms.append(loss_fn(*inputs))
    return torch.stack(terms).sum()


def _kl_chunk(student: Tensor, reference: Tensor, mask: Tensor) -> Tensor:
    student_logp = student[mask].float().log_softmax(dim=-1)
    ref_logp = reference[mask].float().log_softmax(dim=-1)
    return F.kl_div(student_logp, ref_logp, reduction="sum", log_target=True)


def _ce_chunk(logits: Tensor, labels: Tensor) -> Tensor:
    valid = labels != -100
    return F.cross_entropy(logits[valid].float(), labels[valid], reduction="sum")


def _forward_kl_sum(
    student_logits: Tensor, ref_logits: Tensor, mask: Tensor, chunk_size: int
) -> Tensor:
    if (
        student_logits.ndim != 3
        or ref_logits.shape != student_logits.shape
        or mask.shape != student_logits.shape[:2]
    ):
        raise ValueError("expected matching [B, L, V] logits and a [B, L] mask")
    return _chunk_sum(
        _kl_chunk, student_logits, ref_logits.detach(), mask, chunk_size=chunk_size
    )


def chunked_forward_kl(
    student_logits: Tensor, ref_logits: Tensor, mask: Tensor, chunk_size: int = 512
) -> Tensor:
    """Mean forward KL per valid position. Inputs are already token-aligned."""
    mask = mask.to(device=student_logits.device, dtype=torch.bool)
    kl_sum = _forward_kl_sum(student_logits, ref_logits, mask, chunk_size)
    return kl_sum / mask.count_nonzero().clamp_min(1)


def compute_cot_proxy_loss(
    student_logits: Tensor,
    ref_logits: Tensor | None,
    labels: Tensor,
    is_replay: Tensor,
    *,
    kl_chunk_size: int = 512,
    kl_loss_weight: float = 1.0,
    normalization: tuple[int, int] | None = None,
) -> LossBreakdown:
    """Apply the causal shift and independently normalize teacher CE and replay KL.

    For gradient accumulation, pass the complete optimizer step's (teacher,
    replay) token counts as normalization. Returned token counts are local.
    """
    if student_logits.ndim != 3 or labels.shape != student_logits.shape[:2]:
        raise ValueError("expected [B, L, V] logits and [B, L] labels")
    if is_replay.shape != labels.shape[:1]:
        raise ValueError("expected one is_replay flag per sequence")
    if kl_chunk_size <= 0:
        raise ValueError("kl_chunk_size must be positive")

    shifted_logits = student_logits[:, :-1, :]
    shifted_labels = labels[:, 1:].to(device=student_logits.device)
    replay_rows = is_replay.to(device=student_logits.device, dtype=torch.bool)[:, None]
    valid = shifted_labels != -100
    replay_mask = valid & replay_rows
    teacher_labels = shifted_labels.masked_fill(replay_rows, -100)
    teacher_tokens = int((valid & ~replay_rows).count_nonzero())
    replay_tokens = int(replay_mask.count_nonzero())
    teacher_denominator, replay_denominator = normalization or (
        teacher_tokens,
        replay_tokens,
    )

    zero = student_logits.new_zeros((), dtype=torch.float32)
    teacher_ce = zero
    if teacher_tokens:
        ce_sum = _chunk_sum(
            _ce_chunk, shifted_logits, teacher_labels, chunk_size=kl_chunk_size
        )
        teacher_ce = ce_sum / max(1, teacher_denominator)

    replay_kl = zero
    if replay_tokens:
        if ref_logits is None:
            raise ValueError("reference logits are required for supervised replay")
        kl_sum = _forward_kl_sum(
            shifted_logits, ref_logits[:, :-1, :], replay_mask, kl_chunk_size
        )
        replay_kl = kl_sum / max(1, replay_denominator)

    total_loss = (
        teacher_ce + kl_loss_weight * replay_kl
        if teacher_tokens or replay_tokens
        else _zero_loss(student_logits)
    )
    return LossBreakdown(
        total_loss,
        teacher_ce,
        replay_kl,
        teacher_tokens,
        replay_tokens,
    )


def _forward_logits(
    model: nn.Module, input_ids: Tensor, attention_mask: Tensor | None, **model_kwargs
) -> Tensor:
    if attention_mask is not None:
        model_kwargs["attention_mask"] = attention_mask
    output = model(input_ids=input_ids, **model_kwargs)
    return output if isinstance(output, Tensor) else output.logits


@torch.no_grad()
def compute_reference_logits_with_disabled_adapter(
    model: nn.Module,
    input_ids: Tensor,
    attention_mask: Tensor | None = None,
    *,
    ref_model: nn.Module | None = None,
    **model_kwargs,
) -> Tensor:
    """Run the frozen reference through the wrapper that owns its forward hooks."""
    disable_adapter = getattr(model, "disable_adapter", None)
    if not callable(disable_adapter):
        wrapped_model = getattr(model, "module", None)
        disable_adapter = getattr(wrapped_model, "disable_adapter", None)

    reference = model if callable(disable_adapter) else ref_model
    if reference is None:
        raise ValueError("reference forward needs disable_adapter() or a ref_model")

    training_modes = [(module, module.training) for module in reference.modules()]
    reference.eval()
    try:
        if callable(disable_adapter):
            with disable_adapter():
                return _forward_logits(
                    reference, input_ids, attention_mask, **model_kwargs
                )
        return _forward_logits(reference, input_ids, attention_mask, **model_kwargs)
    finally:
        for module, was_training in training_modes:
            module.training = was_training
