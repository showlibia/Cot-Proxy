"""Build fixed, disjoint training and holdout OOD replay JSONLs."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from cot_proxy.data.ood_replay import OODReplayConfig, build_ood_replay


def _mock_generate(prompts: list[str]) -> list[str]:
    return [
        f"<think>\nConsider the prompt.\n</think>\nOffline response to {prompt}"
        for prompt in prompts
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ood_replay.yaml"))
    parser.add_argument("--train-samples", type=int)
    parser.add_argument("--holdout-samples", type=int)
    parser.add_argument("--train-output", type=Path)
    parser.add_argument("--holdout-output", type=Path)
    parser.add_argument(
        "--use-mock",
        action="store_true",
        help="Generate deterministic replay without downloads or a GPU.",
    )
    args = parser.parse_args()

    config = OODReplayConfig.from_yaml(args.config)
    overrides = {
        "train_samples": args.train_samples,
        "holdout_drift_samples": args.holdout_samples,
        "train_jsonl_path": args.train_output,
        "holdout_jsonl_path": args.holdout_output,
    }
    config = replace(
        config, **{key: value for key, value in overrides.items() if value is not None}
    )
    if args.use_mock:
        config = replace(config, model="mock-student")

        def mock_source(source):
            count = config.train_samples + config.holdout_drift_samples
            return (f"{source.name} mock prompt {index}" for index in range(count))

        stats = build_ood_replay(
            config, generator=_mock_generate, source_loader=mock_source
        )
    else:
        stats = build_ood_replay(config)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
