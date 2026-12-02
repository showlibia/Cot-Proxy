"""Analyze AppWorld rollout logs, bucket bad cases, and export closed-loop iteration lists."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from cot_proxy.eval.bad_case_analysis import analyze_rollouts
from cot_proxy.schemas import read_jsonl, write_jsonl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="One or more rollout JSONL or .jsonl.gz files (from 05b, 07, or ROLLOUT_LOG_PATH).",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=Path("outputs/bad_case_report.json"),
        help="Where to write the full JSON analysis report.",
    )
    parser.add_argument(
        "--export-zero-pass-tasks",
        type=Path,
        help="Optional output .txt file (one task_id per line) for residual 0%-pass tasks.",
    )
    parser.add_argument(
        "--export-rft-positives",
        type=Path,
        help="Optional output .jsonl or .jsonl.gz file containing passing (tgc == 1.0) rollouts for RFT.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    records = [row for path in args.inputs for row in read_jsonl(path)]
    report = analyze_rollouts(records)

    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if args.export_zero_pass_tasks:
        args.export_zero_pass_tasks.parent.mkdir(parents=True, exist_ok=True)
        args.export_zero_pass_tasks.write_text(
            "\n".join(report["zero_pass_task_ids"])
            + ("\n" if report["zero_pass_task_ids"] else ""),
            encoding="utf-8",
        )
    if args.export_rft_positives:
        positives = [r for r in records if float(r.get("tgc", 0.0)) >= 1.0]
        write_jsonl(args.export_rft_positives, positives)

    summary = {
        k: v for k, v in report.items() if k not in {"per_task", "failed_rollouts"}
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
