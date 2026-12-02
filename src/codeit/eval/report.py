"""Trace-backed eval report generator.

Benchmark metrics are derived exclusively from the JSONL trace files on disk
(AGENTS.md: never hand-assemble benchmark tables).
"""

from __future__ import annotations

from collections import Counter

from codeit.eval.runner import EvalResult
from codeit.harness.trace import End, Step, read_trace


def format_report(results: list[EvalResult]) -> str:
    """Read each result's trace from disk and format a Markdown summary table."""
    if not results:
        return "No eval tasks ran."

    lines = [
        "| task | pass | status | steps | evict | prompt_tok | comp_tok "
        "| wall_s | parse_paths | trace |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    passed_count = 0
    status_counts: Counter[str] = Counter()
    for res in results:
        records = read_trace(res.trace_path)
        steps = [r for r in records if isinstance(r, Step)]
        end = next((r for r in reversed(records) if isinstance(r, End)), None)

        prompt_tok = sum(s.prompt_tokens or 0 for s in steps)
        comp_tok = sum(s.completion_tokens or 0 for s in steps)
        wall_s = sum(s.wall_time_s for s in steps)
        evicted = sum(s.evicted_steps for s in steps)
        paths = Counter(s.parse_path or "none" for s in steps)
        path_summary = ",".join(f"{k}:{v}" for k, v in sorted(paths.items())) or "-"
        status = end.status if end is not None else "incomplete"
        status_counts[status] += 1

        if res.passed:
            passed_count += 1
        mark = "PASS" if res.passed else "FAIL"
        lines.append(
            f"| {res.task_id} | {mark} | {status} | {len(steps)} | {evicted} | "
            f"{prompt_tok} | {comp_tok} | {wall_s:.2f} | {path_summary} | {res.trace_path.name} |"
        )

    total = len(results)
    pct = 100.0 * passed_count / total
    status_summary = ", ".join(f"{k}={v}" for k, v in sorted(status_counts.items()))
    lines.append("")
    lines.append(f"Score: {passed_count}/{total} ({pct:.1f}%) | End statuses: {status_summary}")
    return "\n".join(lines)
