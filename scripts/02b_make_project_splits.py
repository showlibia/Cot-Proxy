"""Generate stratified AppWorld train+dev scenario splits and filter SFT teacher JSONLs."""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from cot_proxy.data import (
    build_rl_dataset,
    build_stratified_appworld_splits,
    filter_trajectories_by_task_ids,
    load_scenario_metadata,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--appworld-root",
        type=Path,
        help="Path to AppWorld root (defaults to APPWORLD_ROOT env var).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("configs/appworld_project_splits.json"),
        help="Where to write the frozen split manifest JSON.",
    )
    parser.add_argument(
        "--filter-teacher-jsonls",
        type=Path,
        nargs="+",
        help="Optional raw teacher JSONLs (e.g. appworld_train.jsonl appworld_dev.jsonl) to filter to the SFT split.",
    )
    parser.add_argument(
        "--sft-teacher-output",
        type=Path,
        help="Output path for the filtered SFT teacher JSONL.",
    )
    parser.add_argument(
        "--rl-unseen-parquet",
        type=Path,
        help="Optional output Parquet path for the 48 unseen RL tasks.",
    )
    args = parser.parse_args()
    load_dotenv()

    scenarios = load_scenario_metadata(args.appworld_root)
    manifest = build_stratified_appworld_splits(scenarios, seed=args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    result: dict[str, object] = {
        "split_manifest": str(args.output),
        "summary": manifest["summary"],
    }

    if args.filter_teacher_jsonls:
        if not args.sft_teacher_output:
            parser.error(
                "--sft-teacher-output is required with --filter-teacher-jsonls"
            )
        result["filtered_sft_teacher"] = filter_trajectories_by_task_ids(
            args.filter_teacher_jsonls,
            manifest["splits"]["sft"],
            args.sft_teacher_output,
        )

    if args.rl_unseen_parquet:
        rows = build_rl_dataset(
            manifest["splits"]["rl_unseen"],
            args.rl_unseen_parquet,
            split="rl_unseen",
        )
        result["rl_unseen_parquet"] = {
            "path": str(args.rl_unseen_parquet),
            "rows": rows,
        }

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
