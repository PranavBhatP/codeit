"""Trace-backed eval and sweep report generator.

Benchmark metrics, ablation tables, and failure taxonomy breakdowns are derived
exclusively from the JSONL trace files on disk (AGENTS.md: never hand-assemble
benchmark tables).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from pydantic import BaseModel

from codeit.actions import DEFAULT_EDIT_STRATEGY
from codeit.eval.runner import EvalResult
from codeit.eval.taxonomy import FailureClassification, classify_trace
from codeit.harness.budget import DEFAULT_MAX_EDIT_RETRIES
from codeit.harness.trace import End, EvalOutcome, Header, Step, read_trace
from codeit.tools import DEFAULT_RETRIEVAL_MODE


class TraceSummary(BaseModel):
    trace_name: str
    task_id: str
    category: str
    passed: bool
    status: str
    backend: str
    model: str
    mode: str = "direct"
    route_profile: str = "general"
    edit_strategy: str
    retrieval: str
    max_edit_retries: int
    constrain: bool
    sweep_label: str | None = None
    sweep_axis: str | None = None
    steps: int
    evicted: int
    prompt_tokens: int
    completion_tokens: int
    wall_time_s: float
    step_tps: list[float]
    step_ttft_s: list[float] = []
    step_decode_tps: list[float] = []
    cached_tokens: int = 0
    prefix_invalidations: int = 0
    fallback_steps: int
    failure: FailureClassification | None = None


def load_eval_traces(trace_dir: Path) -> list[TraceSummary]:
    """Read all self-contained eval `.jsonl` traces (those with an `EvalOutcome`) from disk."""
    summaries: list[TraceSummary] = []
    if not trace_dir.exists():
        return summaries

    for path in sorted(trace_dir.glob("*.jsonl")):
        try:
            records = read_trace(path)
        except Exception:
            continue
        hdr = next((r for r in records if isinstance(r, Header)), None)
        outcome = next((r for r in reversed(records) if isinstance(r, EvalOutcome)), None)
        if hdr is None or outcome is None:
            continue
        steps = [r for r in records if isinstance(r, Step)]
        end = next((r for r in reversed(records) if isinstance(r, End)), None)
        cfg = hdr.config

        classification = classify_trace(
            records,
            passed=outcome.passed,
            verify_output=outcome.verify_output,
        )
        summaries.append(
            TraceSummary(
                trace_name=path.name,
                task_id=outcome.task_id,
                category=outcome.category,
                passed=outcome.passed,
                status=end.status if end is not None else "incomplete",
                backend=str(cfg.get("backend", "unknown")),
                model=str(cfg.get("model", "unknown")),
                mode=str(cfg.get("mode", "direct")),
                route_profile=str(cfg.get("route_profile", "general")),
                edit_strategy=str(cfg.get("edit_strategy", DEFAULT_EDIT_STRATEGY)),
                retrieval=str(cfg.get("retrieval", DEFAULT_RETRIEVAL_MODE)),
                max_edit_retries=int(cfg.get("max_edit_retries", DEFAULT_MAX_EDIT_RETRIES)),
                constrain=bool(cfg.get("constrain", True)),
                sweep_label=cfg.get("sweep_label"),
                sweep_axis=cfg.get("sweep_axis"),
                steps=len(steps),
                evicted=sum(s.evicted_steps for s in steps),
                prompt_tokens=sum(s.prompt_tokens or 0 for s in steps),
                completion_tokens=sum(s.completion_tokens or 0 for s in steps),
                wall_time_s=sum(s.wall_time_s for s in steps),
                step_tps=[s.tokens_per_sec for s in steps if s.tokens_per_sec is not None],
                step_ttft_s=[s.ttft_s for s in steps if s.ttft_s is not None],
                step_decode_tps=[s.decode_tok_s for s in steps if s.decode_tok_s is not None],
                cached_tokens=sum(s.cached_tokens or 0 for s in steps),
                prefix_invalidations=sum(1 for s in steps if s.prefix_invalidated),
                fallback_steps=sum(1 for s in steps if s.parse_path in ("fallback", "failed")),
                failure=classification,
            )
        )
    return summaries


def format_taxonomy_table(classifications: list[FailureClassification]) -> str:
    """Format a Markdown breakdown table of failure taxonomy categories."""
    if not classifications:
        return ""
    counts = Counter(c.category for c in classifications)
    total = len(classifications)
    lines = [
        "### Failure Taxonomy",
        "",
        "| category | count | share |",
        "|---|---|---|",
    ]
    for category, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        share = 100.0 * count / total
        lines.append(f"| {category} | {count} | {share:.1f}% |")
    return "\n".join(lines)


def _metric_row(label: str, items: list[TraceSummary]) -> str:
    total = len(items)
    passed_items = [x for x in items if x.passed]
    passed = len(passed_items)
    pass_str = f"{passed}/{total} ({100.0 * passed / total:.1f}%)" if total else "0/0 (0.0%)"
    iters_str = f"{sum(x.steps for x in passed_items) / passed:.2f}" if passed else "-"
    mean_tok = sum(x.prompt_tokens + x.completion_tokens for x in items) / total if total else 0.0
    mean_wall = sum(x.wall_time_s for x in items) / total if total else 0.0
    all_tps = [t for x in items for t in x.step_tps]
    tps_str = f"{sum(all_tps) / len(all_tps):.1f}" if all_tps else "-"
    total_steps = sum(x.steps for x in items)
    fb_steps = sum(x.fallback_steps for x in items)
    fb_str = f"{100.0 * fb_steps / total_steps:.1f}%" if total_steps else "-"
    return (
        f"| {label} | {pass_str} | {iters_str} | {mean_tok:.0f} | "
        f"{mean_wall:.2f} | {tps_str} | {fb_str} |"
    )


def _metric_table(title: str, col_name: str, groups: list[tuple[str, list[TraceSummary]]]) -> str:
    lines = [
        f"### {title}",
        "",
        f"| {col_name} | pass@1 | iters_to_pass | tok/task | wall_s | tok/s | fallback% |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, items in groups:
        if items:
            lines.append(_metric_row(label, items))
    return "\n".join(lines)


def _is_baseline_config(item: TraceSummary) -> bool:
    return (
        item.mode == "direct"
        and item.edit_strategy == DEFAULT_EDIT_STRATEGY
        and item.retrieval == DEFAULT_RETRIEVAL_MODE
        and item.max_edit_retries == DEFAULT_MAX_EDIT_RETRIES
        and item.constrain is True
    )


def format_sweep_report(trace_dir: Path) -> str:
    """Reproduce all Phase 5 benchmark & ablation Markdown tables purely from traces on disk."""
    items = load_eval_traces(trace_dir)
    if not items:
        return f"No eval traces found in {trace_dir}."

    sections: list[str] = [f"## Sweep Report (`{trace_dir.name}`, {len(items)} runs)"]

    # 1. Model / Backend Comparison (baseline config rows when available, else all rows).
    baseline_items = [x for x in items if _is_baseline_config(x)]
    model_source = baseline_items or items
    by_model: dict[str, list[TraceSummary]] = defaultdict(list)
    for x in model_source:
        by_model[f"{x.backend} / {x.model}"].append(x)
    sections.append(
        _metric_table(
            "Model / Backend Comparison",
            "backend / model",
            sorted(by_model.items()),
        )
    )

    # 2. Harness Ablation tables (hold other 3 axes at default baseline values, direct mode).
    direct_items = [x for x in items if x.mode == "direct"]
    edit_groups = [
        (
            strat,
            [
                x
                for x in direct_items
                if x.edit_strategy == strat
                and x.retrieval == DEFAULT_RETRIEVAL_MODE
                and x.max_edit_retries == DEFAULT_MAX_EDIT_RETRIES
                and x.constrain is True
            ],
        )
        for strat in ("search_replace", "udiff", "whole_file")
    ]
    if sum(1 for _, g in edit_groups if g) >= 2:
        sections.append(_metric_table("Ablation: Edit Format", "edit_strategy", edit_groups))

    retrieval_groups = [
        (
            mode,
            [
                x
                for x in direct_items
                if x.edit_strategy == DEFAULT_EDIT_STRATEGY
                and x.retrieval == mode
                and x.max_edit_retries == DEFAULT_MAX_EDIT_RETRIES
                and x.constrain is True
            ],
        )
        for mode in ("tree_sitter", "grep")
    ]
    if sum(1 for _, g in retrieval_groups if g) >= 2:
        sections.append(_metric_table("Ablation: Retrieval Mode", "retrieval", retrieval_groups))

    retry_groups = [
        (
            str(r),
            [
                x
                for x in direct_items
                if x.edit_strategy == DEFAULT_EDIT_STRATEGY
                and x.retrieval == DEFAULT_RETRIEVAL_MODE
                and x.max_edit_retries == r
                and x.constrain is True
            ],
        )
        for r in (1, 3, 6)
    ]
    if sum(1 for _, g in retry_groups if g) >= 2:
        sections.append(_metric_table("Ablation: Retry Budget", "max_edit_retries", retry_groups))

    constrain_groups = [
        (
            "on" if flag else "off",
            [
                x
                for x in direct_items
                if x.edit_strategy == DEFAULT_EDIT_STRATEGY
                and x.retrieval == DEFAULT_RETRIEVAL_MODE
                and x.max_edit_retries == DEFAULT_MAX_EDIT_RETRIES
                and x.constrain is flag
            ],
        )
        for flag in (True, False)
    ]
    if sum(1 for _, g in constrain_groups if g) >= 2:
        sections.append(
            _metric_table("Ablation: Constrained Decoding", "constrain", constrain_groups)
        )

    # Router Mode comparison (direct baseline vs. routed).
    routed_items = [x for x in items if x.mode == "routed"]
    if baseline_items and routed_items:
        sections.append(
            _metric_table(
                "Ablation: Router Mode",
                "mode",
                [("direct", baseline_items), ("routed", routed_items)],
            )
        )

    # 3. Breakdown by task category.
    by_cat: dict[str, list[TraceSummary]] = defaultdict(list)
    for x in items:
        by_cat[x.category].append(x)
    if len(by_cat) >= 2:
        sections.append(
            _metric_table("Pass Rate by Task Category", "category", sorted(by_cat.items()))
        )

    # 4. Failure Taxonomy across all failed runs in the sweep.
    failures = [x.failure for x in items if x.failure is not None]
    if failures:
        sections.append(format_taxonomy_table(failures))

    # 5. Split Inference Telemetry (only emitted when streaming TTFT/decode data is present).
    streamed_items = [x for x in items if x.step_ttft_s or x.step_decode_tps]
    if streamed_items:
        by_bm: dict[str, list[TraceSummary]] = defaultdict(list)
        for x in streamed_items:
            by_bm[f"{x.backend} / {x.model}"].append(x)
        t_lines = [
            "### Inference Telemetry",
            "",
            "| backend / model | mean_ttft_s | decode_tok/s | cached_tok% | prefix_invalidations |",
            "|---|---|---|---|---|",
        ]
        for label, grp in sorted(by_bm.items()):
            ttfts = [t for x in grp for t in x.step_ttft_s]
            decs = [d for x in grp for d in x.step_decode_tps]
            total_prompt = sum(x.prompt_tokens for x in grp)
            total_cached = sum(x.cached_tokens for x in grp)
            inv = sum(x.prefix_invalidations for x in grp)
            ttft_s = f"{sum(ttfts) / len(ttfts):.3f}" if ttfts else "-"
            dec_s = f"{sum(decs) / len(decs):.1f}" if decs else "-"
            cache_pct = (
                f"{100.0 * total_cached / total_prompt:.1f}%"
                if total_prompt > 0 and total_cached > 0
                else "-"
            )
            t_lines.append(f"| {label} | {ttft_s} | {dec_s} | {cache_pct} | {inv} |")
        sections.append("\n".join(t_lines))

    return "\n\n".join(sections)


def format_report(results: list[EvalResult]) -> str:
    """Read each result's trace from disk and format a Markdown summary + taxonomy table."""
    if not results:
        return "No eval tasks ran."

    lines = [
        "| task | pass | status | failure | steps | evict | prompt_tok | comp_tok "
        "| wall_s | parse_paths | trace |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    passed_count = 0
    status_counts: Counter[str] = Counter()
    failures: list[FailureClassification] = []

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

        classification = classify_trace(
            records,
            passed=res.passed,
            verify_output=res.verify_output,
        )
        if classification is not None:
            failures.append(classification)
            failure_col = classification.category
        else:
            failure_col = "-"

        if res.passed:
            passed_count += 1
        mark = "PASS" if res.passed else "FAIL"
        lines.append(
            f"| {res.task_id} | {mark} | {status} | {failure_col} | {len(steps)} | {evicted} | "
            f"{prompt_tok} | {comp_tok} | {wall_s:.2f} | {path_summary} | {res.trace_path.name} |"
        )

    total = len(results)
    pct = 100.0 * passed_count / total
    status_summary = ", ".join(f"{k}={v}" for k, v in sorted(status_counts.items()))
    lines.append("")
    lines.append(f"Score: {passed_count}/{total} ({pct:.1f}%) | End statuses: {status_summary}")

    if failures:
        lines.append("")
        lines.append(format_taxonomy_table(failures))

    return "\n".join(lines)
