"""Merge a Stage 1 PEFT adapter into a standalone Hugging Face checkpoint."""

import argparse
import json
from pathlib import Path

from cot_proxy.sft.merge_lora import merge_lora_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-model", required=True, help="Hugging Face ID or local base model path."
    )
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16"
    )
    args = parser.parse_args()
    output = merge_lora_checkpoint(
        args.base_model, args.adapter_path, args.output_dir, dtype=args.dtype
    )

    weights = "model.safetensors"
    index = output / f"{weights}.index.json"
    verified = ["config.json"]
    if index.is_file():
        shards = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        verified.extend([index.name, *sorted(set(shards.values()))])
    else:
        verified.append(weights)
    verified.extend(
        name
        for name in (
            "tokenizer.json",
            "tokenizer.model",
            "spiece.model",
            "sentencepiece.bpe.model",
            "vocab.json",
            "vocab.txt",
        )
        if (output / name).is_file()
    )
    print(
        json.dumps(
            {"merged_checkpoint": str(output.resolve()), "verified_files": verified},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
