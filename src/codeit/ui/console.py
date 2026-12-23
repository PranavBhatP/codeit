"""Inline Claude-Code / Aider-style terminal UI built on Rich.

Stays strictly inline in the terminal scrollback (never hijacks the alternate screen
buffer) so output stays copy-pasteable and works cleanly over SSH/tmux. Automatically
degrades to plain raw output when stdout is piped or `--plain` is passed.
"""

from __future__ import annotations

import re
import time

from rich import box
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text

from codeit import __version__
from codeit.ui.events import (
    RunFinished,
    RunStarted,
    StepCompleted,
    StepStarted,
    SweepProgress,
    TokenDelta,
    UIEvent,
)

_MAX_DIFF_LINES = 28
_THOUGHT_PREVIEW_RE = re.compile(r'"thought"\s*:\s*"([^"]{1,120})')

_ACTION_COLORS: dict[str, str] = {
    "read_file": "cyan",
    "search": "magenta",
    "edit_file": "yellow",
    "run_command": "blue",
    "done": "green",
}


def render_diff_text(diff_text: str, *, max_lines: int = _MAX_DIFF_LINES) -> Text:
    """Format a unified git diff with Aider/Claude-Code style coloring."""
    lines = diff_text.splitlines()
    shown = lines[:max_lines]
    out = Text()
    for i, line in enumerate(shown):
        if i > 0:
            out.append("\n")
        if line.startswith(("diff --git ", "index ", "--- ", "+++ ")):
            out.append(line, style="dim")
        elif line.startswith("@@ "):
            out.append(line, style="cyan")
        elif line.startswith("+"):
            out.append(line, style="green")
        elif line.startswith("-"):
            out.append(line, style="red")
        else:
            out.append(line, style="dim")
    remaining = len(lines) - len(shown)
    if remaining > 0:
        out.append(f"\n... (+{remaining} more diff line(s))", style="dim italic")
    return out


def _budget_bar(
    *,
    steps_used: int,
    max_steps: int,
    retries_used: int,
    max_retries: int,
    ctx_est: int,
    max_ctx: int,
) -> Text:
    pct = (100.0 * ctx_est / max_ctx) if max_ctx > 0 else 0.0
    if pct >= 85.0:
        ctx_style = "bold red"
    elif pct >= 60.0:
        ctx_style = "yellow"
    else:
        ctx_style = "green"

    bar = Text("  ")
    bar.append(f"Step {steps_used}/{max_steps}", style="dim")
    bar.append(" · ", style="dim")
    retry_style = "yellow" if retries_used > 0 else "dim"
    bar.append(f"Retries {retries_used}/{max_retries}", style=retry_style)
    bar.append(" · ", style="dim")
    bar.append(f"Ctx {ctx_est:,}/{max_ctx:,} ({pct:.0f}%)", style=ctx_style)
    return bar


def _tail_snippet(text: str, *, max_lines: int = 4, max_chars: int = 280) -> str:
    non_empty = [line.rstrip() for line in text.splitlines() if line.strip()]
    tail = "\n".join(non_empty[-max_lines:]) if non_empty else text.strip()
    if len(tail) > max_chars:
        return "..." + tail[-max_chars:]
    return tail


class RichLoopUI:
    """Inline Rich renderer implementing `EventSink` for `codeit edit`."""

    def __init__(
        self,
        console: Console | None = None,
        *,
        live_spinner: bool = True,
    ) -> None:
        self.console = console or Console()
        self._live_spinner = live_spinner and self.console.is_terminal
        self._live: Live | None = None
        self._stream_buf: list[str] = []
        self._step_start_t: float = 0.0
        self._last_live_refresh: float = 0.0
        self._current_step: int = 0
        self._current_max_steps: int = 0
        self._streaming_answer: bool = False
        self.answer_rendered: bool = False

    def _stop_live(self) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None

    def _answer_panel(self, markdown_text: str, *, streaming: bool = False) -> Panel:
        body = (
            Markdown(markdown_text)
            if markdown_text.strip()
            else Text("Drafting answer...", style="dim")
        )
        title = "[bold cyan]Answer[/bold cyan]"
        if streaming:
            title += " [dim]· streaming[/dim]"
        return Panel(
            body,
            title=title,
            title_align="left",
            border_style="cyan",
            box=box.ROUNDED,
            padding=(0, 1),
        )

    def _spinner_renderable(self, status_msg: str) -> Text:
        text = Text("  ⠋ ", style="cyan")
        text.append(status_msg, style="dim")
        return text

    def emit(self, event: UIEvent) -> None:
        if isinstance(event, RunStarted):
            self._on_run_started(event)
        elif isinstance(event, StepStarted):
            self._on_step_started(event)
        elif isinstance(event, TokenDelta):
            self._on_token_delta(event)
        elif isinstance(event, StepCompleted):
            self._on_step_completed(event)
        elif isinstance(event, RunFinished):
            self._on_run_finished(event)

    def _on_run_started(self, ev: RunStarted) -> None:
        self.answer_rendered = False
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="dim", justify="right", no_wrap=True)
        grid.add_column(overflow="fold")

        repo_label = f"{ev.repo_name} @ {ev.head_sha}" if ev.head_sha else ev.repo_name
        model_label = f"{ev.backend} / {ev.model}" if ev.model else ev.backend
        if ev.read_only and ev.mode == "routed":
            mode_label = (
                f"routed -> {ev.route_profile} "
                f"({ev.route_source}, {ev.route_confidence:.0%}) [read-only]"
            )
        elif ev.read_only:
            mode_label = "ask (read-only)"
        elif ev.mode == "routed":
            mode_label = (
                f"routed -> {ev.route_profile} ({ev.route_source}, {ev.route_confidence:.0%})"
            )
        else:
            mode_label = "direct"

        grid.add_row("Repo", Text(repo_label, style="bold"))
        grid.add_row("Model", Text(model_label, style="cyan"))
        mode_style = "cyan" if ev.read_only else ("magenta" if ev.mode == "routed" else "")
        grid.add_row("Mode", Text(mode_label, style=mode_style))
        harness_label = (
            f"read-only · {ev.retrieval} · {ev.prompt_version}"
            if ev.read_only
            else f"{ev.edit_strategy} · {ev.retrieval} · {ev.prompt_version}"
        )
        grid.add_row("Harness", Text(harness_label))
        ctx_src = (
            f" [{ev.context_limit_source}]"
            if ev.context_limit_source and ev.context_limit_source != "default"
            else ""
        )
        grid.add_row(
            "Budget",
            Text(
                f"{ev.max_steps} steps · {ev.max_edit_retries} retries · "
                f"{ev.max_context_tokens:,} ctx tok{ctx_src}",
                style="dim",
            ),
        )
        grid.add_row("Task", Text(ev.instruction, style="bold white"))

        panel = Panel(
            grid,
            title=f"[bold cyan]codeit[/bold cyan] [dim]v{__version__}[/dim]",
            title_align="left",
            border_style="bright_black",
            box=box.ROUNDED,
            padding=(0, 1),
        )
        self.console.print(panel)

    def _on_step_started(self, ev: StepStarted) -> None:
        self._stop_live()
        self._stream_buf = []
        self._step_start_t = time.perf_counter()
        self._last_live_refresh = 0.0
        self._current_step = ev.step + 1
        self._current_max_steps = ev.max_steps
        self._streaming_answer = ev.is_answer

        if ev.prefix_invalidated and ev.evicted_steps > 0:
            self.console.print(
                f"  [dim]↻ context compacted (evicted {ev.evicted_steps} stale turn(s))[/dim]"
            )

        if self._live_spinner:
            if ev.is_answer:
                self._live = Live(
                    self._answer_panel("", streaming=True),
                    console=self.console,
                    transient=False,
                    refresh_per_second=12,
                )
                self._live.start()
            else:
                msg = (
                    f"Step {self._current_step}/{ev.max_steps} · "
                    f"prefilling (~{ev.est_context_tokens:,} ctx tok)..."
                )
                self._live = Live(
                    self._spinner_renderable(msg),
                    console=self.console,
                    transient=True,
                    refresh_per_second=12,
                )
                self._live.start()

    def _on_token_delta(self, ev: TokenDelta) -> None:
        self._stream_buf.append(ev.delta)
        if self._live is None:
            return
        now = time.perf_counter()
        if now - self._last_live_refresh < 0.06:
            return
        self._last_live_refresh = now
        joined = "".join(self._stream_buf)
        if self._streaming_answer:
            self._live.update(self._answer_panel(joined, streaming=True))
            return
        elapsed = max(0.01, now - self._step_start_t)
        est_tok = max(1, len(joined) // 4)
        m = _THOUGHT_PREVIEW_RE.search(joined)
        if m:
            preview = m.group(1).replace("\\n", " ")
            msg = f'Step {self._current_step}/{self._current_max_steps} · "{preview}..."'
        else:
            msg = (
                f"Step {self._current_step}/{self._current_max_steps} · "
                f"streaming ~{est_tok} tok ({est_tok / elapsed:.0f} tok/s)..."
            )
        self._live.update(self._spinner_renderable(msg))

    def _on_step_completed(self, ev: StepCompleted) -> None:
        if ev.is_answer and ev.tool_ok and ev.tool_output.strip():
            if self._live is not None:
                # Finalize live-streamed panel cleanly without the "streaming" badge.
                self._live.update(self._answer_panel(ev.tool_output, streaming=False))
                self._stop_live()
            else:
                self.console.print(self._answer_panel(ev.tool_output, streaming=False))
            self.answer_rendered = True
        else:
            self._stop_live()
        self._streaming_answer = False

        if ev.thought:
            thought_clean = " ".join(ev.thought.split())
            t_line = Text("  · ", style="dim")
            t_line.append(thought_clean, style="dim")
            self.console.print(t_line)

        bullet = "●" if ev.tool_ok else "✗"
        bullet_style = "green" if ev.tool_ok else "bold red"
        action_name = ev.action_name or "parse_error"
        action_style = _ACTION_COLORS.get(action_name, "red" if not ev.tool_ok else "white")

        timing_parts: list[str] = []
        if ev.ttft_s is not None:
            timing_parts.append(f"TTFT {ev.ttft_s:.2f}s")
        rate = ev.decode_tok_s or ev.tokens_per_sec
        if rate is not None:
            timing_parts.append(f"{rate:.1f} tok/s")
        elif ev.wall_time_s > 0:
            timing_parts.append(f"{ev.wall_time_s:.2f}s")
        timing = " · ".join(timing_parts)

        line = Text()
        line.append(f"{bullet} ", style=bullet_style)
        line.append(f"{action_name}", style=f"bold {action_style}")
        if ev.action_summary:
            line.append(f" {ev.action_summary}", style="white")
        if timing:
            line.append(f"  ({timing})", style="dim")
        self.console.print(line)

        if ev.diff_text and ev.diff_text.strip():
            self.console.print(
                Panel(
                    render_diff_text(ev.diff_text),
                    border_style="bright_black",
                    box=box.ROUNDED,
                    padding=(0, 1),
                )
            )
        elif not ev.tool_ok and ev.tool_output:
            snippet = _tail_snippet(ev.tool_output, max_lines=3, max_chars=220)
            for err_line in snippet.splitlines():
                self.console.print(Text(f"    {err_line}", style="red"))

        if ev.verify_ok is True:
            self.console.print(Text("  ✓ Verification passed", style="green"))
        elif ev.verify_ok is False:
            self.console.print(Text("  ✗ Verification failed", style="bold red"))
            if ev.verify_output:
                snippet = _tail_snippet(ev.verify_output, max_lines=4, max_chars=280)
                for v_line in snippet.splitlines():
                    self.console.print(Text(f"    {v_line}", style="dim red"))

        if ev.guard_event:
            reason = f": {ev.guard_reason}" if ev.guard_reason else ""
            self.console.print(Text(f"  ⚠ Loop guard ({ev.guard_event}){reason}", style="yellow"))

        self.console.print(
            _budget_bar(
                steps_used=ev.steps_used,
                max_steps=ev.max_steps,
                retries_used=ev.retries_used,
                max_retries=ev.max_retries,
                ctx_est=ev.context_tokens_est,
                max_ctx=ev.max_context_tokens,
            )
        )

    def _on_run_finished(self, ev: RunFinished) -> None:
        self._stop_live()

        if ev.status == "ok":
            if ev.read_only:
                badge, color = ("✓ Answered", "cyan")
            elif ev.verified is True:
                badge, color = ("✓ Done (verified)", "green")
            elif ev.verified is None:
                badge, color = ("✓ Done (unverified)", "yellow")
            else:
                badge, color = ("✓ Done", "green")
        else:
            status_map = {
                "cancelled": ("✗ Cancelled", "yellow"),
                "budget_exhausted": ("✗ Budget Exhausted", "yellow"),
                "loop_detected": ("✗ Loop Detected", "yellow"),
                "context_exhausted": ("✗ Context Exhausted", "red"),
                "error": ("✗ Error", "red"),
            }
            badge, color = status_map.get(ev.status, (ev.status, "white"))

        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="dim", justify="right", no_wrap=True)
        grid.add_column(overflow="fold")
        grid.add_row("Status", Text(badge, style=f"bold {color}"))
        if ev.error:
            grid.add_row("Detail", Text(ev.error, style=color))
        if ev.diff_stat.strip():
            grid.add_row("Changes", Text(ev.diff_stat.strip()))

        metrics = f"{ev.total_steps} step(s) · {ev.total_tokens:,} tok · {ev.total_wall_s:.2f}s"
        if ev.mean_ttft_s is not None:
            metrics += f" · avg TTFT {ev.mean_ttft_s:.2f}s"
        if ev.mean_decode_tok_s is not None:
            metrics += f" · {ev.mean_decode_tok_s:.1f} decode tok/s"
        grid.add_row("Metrics", Text(metrics, style="dim"))
        grid.add_row("Trace", Text(ev.trace_path, style="dim"))

        self.console.print(
            Panel(
                grid,
                border_style=color,
                box=box.ROUNDED,
                padding=(0, 1),
            )
        )


class RichEvalUI:
    """Live Rich progress bar + styled Markdown table renderer for `codeit eval`."""

    def __init__(self, console: Console | None = None, *, plain: bool = False) -> None:
        self.console = console or Console()
        self.plain = plain
        self._use_rich = (not plain) and self.console.is_terminal
        self._progress: Progress | None = None
        self._task_id: TaskID | None = None

    def start(self, total: int, description: str = "Evaluating") -> None:
        if not self._use_rich or total <= 0:
            return
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}[/bold cyan]"),
            BarColumn(bar_width=24),
            MofNCompleteColumn(),
            TextColumn("{task.fields[score]}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=self.console,
            transient=True,
        )
        self._progress.start()
        self._task_id = self._progress.add_task(description, total=total, score="")

    def emit(self, event: UIEvent) -> None:
        if not isinstance(event, SweepProgress):
            return
        if self._progress is None or self._task_id is None:
            return
        desc = f"[{event.point_index}/{event.total_points} {event.point_label}] {event.task_id}"
        score = f"[green]{event.passed_so_far}P[/green]/[red]{event.failed_so_far}F[/red]"
        self._progress.update(
            self._task_id,
            completed=event.completed,
            total=event.total,
            description=desc,
            score=score,
        )

    def stop(self) -> None:
        if self._progress is not None:
            self._progress.stop()
            self._progress = None
            self._task_id = None

    def print_report(self, markdown_text: str) -> None:
        """Render Rich Markdown on interactive TTY; print raw Markdown when piped or --plain."""
        self.stop()
        if self._use_rich:
            self.console.print(Markdown(markdown_text))
        else:
            print(markdown_text)
