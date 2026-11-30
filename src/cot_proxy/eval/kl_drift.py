"""Measure initial-to-tuned forward KL on OOD replay continuations."""

import math
import re
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from ..schemas import ReplayRecord

if TYPE_CHECKING:
    import torch


_CHAT_THINK_PREFIX = re.compile(r"<think>[\r\n]*\Z")


def _replay_ids(
    record: ReplayRecord, tokenizer: Any, max_length: int | None
) -> tuple[list[int], int]:
    messages = []
    if record.system_prompt:
        messages.append({"role": "system", "content": record.system_prompt})
    messages.append({"role": "user", "content": record.prompt})
    template = getattr(tokenizer, "apply_chat_template", None)
    if template is not None and getattr(tokenizer, "chat_template", True):
        prompt = template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
    else:
        prompt = (
            "".join(
                f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
                for message in messages
            )
            + "<|im_start|>assistant\n"
        )
    response = record.response
    prefill = _CHAT_THINK_PREFIX.search(prompt)
    if prefill and response.strip():
        prompt = prompt[: prefill.start()]
        if not response.lstrip().startswith("<think>"):
            response = prefill[0] + response
    prompt_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    response_ids = (
        list(tokenizer.encode(response, add_special_tokens=False))
        if response.strip()
        else []
    )
    if not prompt_ids and response_ids:
        raise ValueError(f"Replay sample {record.sample_id!r} has no prompt token")
    return (prompt_ids + response_ids)[:max_length], len(prompt_ids)


def _model_device(model: "torch.nn.Module") -> "torch.device":
    import torch

    if hasattr(model, "get_input_embeddings"):
        embeddings = model.get_input_embeddings()
        if embeddings is not None:
            return embeddings.weight.device
    parameter = next(model.parameters(), None)
    if parameter is not None:
        return parameter.device
    buffer = next(model.buffers(), None)
    return buffer.device if buffer is not None else torch.device("cpu")


def _logits(
    model: "torch.nn.Module", ids: list[int], device: "torch.device"
) -> "torch.Tensor":
    import torch

    kwargs = {"use_cache": False} if hasattr(model, "config") else {}
    output = model(input_ids=torch.tensor([ids], device=device), **kwargs)
    return output if isinstance(output, torch.Tensor) else output.logits


def compute_holdout_kl_drift(
    init_model: "torch.nn.Module",
    tuned_model: "torch.nn.Module",
    tokenizer: Any,
    records: Iterable[ReplayRecord],
    *,
    chunk_size: int = 512,
    max_length: int | None = None,
) -> float:
    """Return token-weighted KL(initial || tuned) in units of 10⁻³ nats/token.

    Each record is evaluated independently. Only a sequence chunk of logits
    from each model is upcast to float32 for full-vocabulary normalization.
    """
    import torch
    from torch.nn import functional as F

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if max_length is not None and max_length < 2:
        raise ValueError("max_length must leave room for a prompt and response token")
    init_device, tuned_device = _model_device(init_model), _model_device(tuned_model)
    init_training, tuned_training = init_model.training, tuned_model.training

    num_tokens = 0
    kl_sum = 0.0
    try:
        init_model.eval()
        tuned_model.eval()
        with torch.inference_mode():
            for record in records:
                ids, first_response = _replay_ids(record, tokenizer, max_length)
                if first_response >= len(ids):
                    continue
                # A response token at position j is predicted by logits at j - 1.
                inputs = ids[:-1]
                init_logits = _logits(init_model, inputs, init_device)
                tuned_logits = _logits(tuned_model, inputs, tuned_device)
                if (
                    init_logits.ndim != 3
                    or init_logits.shape != tuned_logits.shape
                    or init_logits.shape[:2] != (1, len(inputs))
                ):
                    raise ValueError("Both models must return aligned causal logits")
                for start in range(first_response - 1, len(inputs), chunk_size):
                    stop = min(start + chunk_size, len(inputs))
                    log_init = F.log_softmax(init_logits[:, start:stop].float(), dim=-1)
                    tuned_chunk = tuned_logits[:, start:stop].to(
                        device=log_init.device, dtype=torch.float32
                    )
                    log_tuned = F.log_softmax(tuned_chunk, dim=-1)
                    difference = log_init - log_tuned
                    difference.masked_fill_(log_init.isneginf(), 0.0)
                    kl_sum += (
                        (log_init.exp() * difference).sum(dtype=torch.float64).item()
                    )
                num_tokens += len(ids) - first_response
                del init_logits, tuned_logits
    finally:
        init_model.train(init_training)
        tuned_model.train(tuned_training)
    if not num_tokens:
        raise ValueError("No replay response tokens to evaluate")
    if math.isnan(kl_sum):
        raise ValueError("KL drift received invalid logits")
    return max(kl_sum, 0.0) / num_tokens * 1000.0
