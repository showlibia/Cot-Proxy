"""Export a CoT-Proxy PEFT checkpoint as a standalone Hugging Face model."""

import json
from collections.abc import Callable
from pathlib import Path


def _load_adapter(base_path: str, adapter_path: str, dtype: str):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    aliases = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}
    model_dtype = getattr(torch, aliases.get(dtype, dtype), None)
    if model_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"unsupported model dtype: {dtype}")
    model = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=model_dtype)
    return PeftModel.from_pretrained(
        model, adapter_path
    ), AutoTokenizer.from_pretrained(base_path)


def _validate_export(directory: Path, safe_serialization: bool) -> None:
    weights = "model.safetensors" if safe_serialization else "pytorch_model.bin"
    index = directory / f"{weights}.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        if not weight_map or not all(
            (directory / name).is_file() for name in set(weight_map.values())
        ):
            raise OSError(f"missing checkpoint shards in {directory}")
    elif not (directory / weights).is_file():
        raise OSError(f"missing model weights in {directory}")

    if not (directory / "config.json").is_file():
        raise OSError(f"missing model config in {directory}")
    tokenizer_files = (
        "tokenizer.json",
        "tokenizer.model",
        "spiece.model",
        "sentencepiece.bpe.model",
        "vocab.json",
        "vocab.txt",
    )
    if not any((directory / name).is_file() for name in tokenizer_files):
        raise OSError(f"missing tokenizer vocabulary in {directory}")


def merge_lora_checkpoint(
    base_model_path: str | Path,
    adapter_path: str | Path,
    output_dir: str | Path,
    dtype: str = "bfloat16",
    safe_serialization: bool = True,
    *,
    loader: Callable[[str, str, str], tuple] | None = None,
) -> Path:
    """Merge and validate the export. A loader returns (PEFT model, tokenizer)."""
    base_path, adapter_path = str(base_model_path), str(adapter_path)
    model, tokenizer = (loader or _load_adapter)(base_path, adapter_path, dtype)
    merged_model = model.merge_and_unload()
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(directory, safe_serialization=safe_serialization)
    tokenizer.save_pretrained(directory)
    _validate_export(directory, safe_serialization)

    metadata = {
        "base_model_path": base_path,
        "adapter_path": adapter_path,
        "dtype": dtype,
        "safe_serialization": safe_serialization,
    }
    (directory / "cot_proxy_merge_meta.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return directory
