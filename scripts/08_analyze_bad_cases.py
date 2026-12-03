"""Audit AppWorld rollouts: metrics, loop detection, checkpoint diff, triage, and exports."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from cot_proxy.eval.bad_case_analysis import analyze_rollouts, render_audit_markdown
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
        "--baseline",
        nargs="+",
        type=Path,
        help="Optional earlier checkpoint rollout file(s) for 0->1 / 1->0 / efficiency diff.",
    )
    parser.add_argument(
        "--triage-top-k",
        type=int,
        default=5,
        help="Max priority trajectories per triage bucket (default: 5).",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=Path("outputs/bad_case_report.json"),
        help="Where to write the full JSON audit report.",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        help="Where to write the Markdown audit dossier (default: <output-report-dir>/audit_report.md).",
    )
    parser.add_argument(
        "--export-triage-jsonl",
        type=Path,
        help="Optional compact JSONL containing only the triaged full trajectories for human/agent reading.",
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
    baseline_records = (
        [row for path in args.baseline for row in read_jsonl(path)]
        if args.baseline
        else None
    )
    report = analyze_rollouts(
        records,
        baseline_records=baseline_records,
        triage_top_k=args.triage_top_k,
    )

    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if args.export_triage_jsonl:
        triage_ids: set[tuple[str, object]] = set()
        triage_task_ids: set[str] = set()
        for items in report["triage"].values():
            for item in items:
                if "rollout_idx" in item:
                    triage_ids.add((str(item["task_id"]), item.get("rollout_idx")))
                else:
                    triage_task_ids.add(str(item["task_id"]))
        selected_traces = [
            row
            for row in records
            if (str(row.get("task_id", "")), row.get("rollout_idx")) in triage_ids
            or str(row.get("task_id", "")) in triage_task_ids
        ]
        write_jsonl(args.export_triage_jsonl, selected_traces)

    md_path = args.output_markdown or args.output_report.with_name("audit_report.md")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(
        render_audit_markdown(
            report,
            triage_jsonl_path=(
                str(args.export_triage_jsonl) if args.export_triage_jsonl else None
            ),
        ),
        encoding="utf-8",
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
        k: v
        for k, v in report.items()
        if k not in {"per_task", "failed_rollouts", "triage"}
    }
    summary["audit_markdown"] = str(md_path)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
