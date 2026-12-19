"""Compact, token-budgeted repository map with append-only structural deltas.

Provides zero-turn repository discovery for small local LLMs on a 6GB VRAM budget:
  - Before Turn 0, snapshots tracked + untracked non-ignored files and extracts
    top-level Python symbols via tree-sitter, rendering a tree-grouped `[Repo]` block.
  - After mutating steps (`edit_file`, `run_command`), diffs snapshots and emits a
    1-line `[Repo delta: ...]` only when files or top-level symbols actually change,
    keeping the prompt strictly append-only for KV-cache prefix reuse.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from codeit.tools.retrieval import extract_python_symbols
from codeit.tools.search import _SKIP_DIRS, _iter_files
from codeit.tools.workspace import Workspace

DEFAULT_REPO_MAP_MAX_FILES = 500
DEFAULT_REPO_MAP_MAX_CHARS = 2_100  # ~600 tokens at 3.5 chars/tok
DEFAULT_REPO_MAP_CTX_RATIO = 0.15
_WORD_RE = re.compile(r"[a-zA-Z0-9_]{3,}")


@dataclass(frozen=True)
class FileSummary:
    rel_path: str
    lines: int
    symbols: tuple[str, ...] = ()


@dataclass(frozen=True)
class RepoSnapshot:
    files: dict[str, FileSummary]


def _list_repo_files(workspace: Workspace, *, max_files: int) -> list[Path]:
    """List tracked and untracked non-ignored files inside the workspace."""
    if workspace.is_git_repo():
        proc = workspace._git("ls-files", "--cached", "--others", "--exclude-standard", "-z")
        if proc.returncode == 0:
            found: list[Path] = []
            seen: set[str] = set()
            for raw in proc.stdout.split("\0"):
                if not raw or raw in seen:
                    continue
                seen.add(raw)
                parts = Path(raw).parts
                if any(p in _SKIP_DIRS for p in parts):
                    continue
                full = workspace.root / raw
                if full.is_file():
                    found.append(full)
                    if len(found) >= max_files:
                        break
            return sorted(found, key=lambda p: p.relative_to(workspace.root).as_posix())
    return _iter_files(workspace.root)[:max_files]


def snapshot_repo(
    workspace: Workspace,
    *,
    max_files: int = DEFAULT_REPO_MAP_MAX_FILES,
) -> RepoSnapshot:
    """Capture a lightweight structural snapshot of files, line counts, and top-level symbols."""
    files: dict[str, FileSummary] = {}
    for file_path in _list_repo_files(workspace, max_files=max_files):
        rel = file_path.relative_to(workspace.root).as_posix()
        try:
            text = file_path.read_text(encoding="utf-8")
            line_count = len(text.splitlines())
        except (UnicodeDecodeError, OSError):
            files[rel] = FileSummary(rel_path=rel, lines=0, symbols=())
            continue

        symbols: tuple[str, ...] = ()
        if file_path.suffix == ".py":
            seen_syms: list[str] = []
            for sym in extract_python_symbols(file_path, workspace.root):
                if sym.kind in ("function", "class") and sym.name not in seen_syms:
                    seen_syms.append(sym.name)
            symbols = tuple(seen_syms)

        files[rel] = FileSummary(rel_path=rel, lines=line_count, symbols=symbols)
    return RepoSnapshot(files=files)


def _group_by_dir(summaries: list[FileSummary]) -> list[tuple[str, list[FileSummary]]]:
    groups: dict[str, list[FileSummary]] = defaultdict(list)
    for item in summaries:
        parent = Path(item.rel_path).parent.as_posix()
        key = "" if parent == "." else f"{parent}/"
        groups[key].append(item)
    return sorted(groups.items(), key=lambda kv: (kv[0] != "", kv[0]))


def _format_tier1(summaries: list[FileSummary]) -> str:
    lines = ["[Repo]"]
    for directory, items in _group_by_dir(summaries):
        indent = "  " if directory else ""
        if directory:
            lines.append(directory)
        for item in items:
            name = Path(item.rel_path).name
            meta = f" ({item.lines}L)" if item.lines > 0 else ""
            if item.symbols:
                sym_str = ", ".join(item.symbols[:8])
                if len(item.symbols) > 8:
                    sym_str += f", +{len(item.symbols) - 8}"
                lines.append(f"{indent}{name}{meta}: {sym_str}")
            else:
                lines.append(f"{indent}{name}{meta}")
    return "\n".join(lines)


def _format_tier2(summaries: list[FileSummary], *, max_chars: int, instruction: str) -> str:
    keywords = {w.lower() for w in _WORD_RE.findall(instruction)}

    def _rank(item: FileSummary) -> tuple[int, int, str]:
        lower = item.rel_path.lower()
        hits = sum(1 for kw in keywords if kw in lower)
        depth = item.rel_path.count("/")
        return (-hits, depth, item.rel_path)

    ranked = sorted(summaries, key=_rank)
    lines = ["[Repo]"]
    used = len(lines[0])
    included = 0
    for item in ranked:
        entry = f"{item.rel_path} ({item.lines}L)" if item.lines > 0 else item.rel_path
        if used + 1 + len(entry) + 28 > max_chars:
            break
        lines.append(entry)
        used += 1 + len(entry)
        included += 1
    omitted = len(ranked) - included
    if omitted > 0:
        lines.append(f"... (+{omitted} more files)")
    return "\n".join(lines)


def _format_tier3(summaries: list[FileSummary], *, max_chars: int) -> str:
    root_files: list[str] = []
    dir_counts: dict[str, int] = defaultdict(int)
    for item in summaries:
        parts = Path(item.rel_path).parts
        if len(parts) == 1:
            root_files.append(parts[0])
        else:
            dir_counts[f"{parts[0]}/"] += 1
    lines = ["[Repo]"]
    for name in sorted(root_files):
        lines.append(name)
    for d, count in sorted(dir_counts.items()):
        lines.append(f"{d} ({count} files)")
    text = "\n".join(lines)
    if len(text) > max_chars:
        return text[: max(20, max_chars - 4)] + "\n..."
    return text


def render_repo_map(
    snapshot: RepoSnapshot,
    *,
    max_chars: int = DEFAULT_REPO_MAP_MAX_CHARS,
    instruction: str = "",
) -> str:
    """Render a compact, token-budgeted `[Repo]` block with 3-tier degradation."""
    if not snapshot.files:
        return "[Repo]\n(empty repository)"

    summaries = list(snapshot.files.values())
    tier1 = _format_tier1(summaries)
    if len(tier1) <= max_chars:
        return tier1

    tier2 = _format_tier2(summaries, max_chars=max_chars, instruction=instruction)
    if len(tier2) <= max_chars and "... (+" not in tier2:
        return tier2

    # If Tier 2 had to omit a large fraction of files, check whether Tier 3 is cleaner;
    # otherwise prefer Tier 2's keyword-ranked file paths.
    if len(summaries) > 40 and "... (+" in tier2:
        return _format_tier3(summaries, max_chars=max_chars)
    return tier2


def diff_repo_snapshots(before: RepoSnapshot, after: RepoSnapshot) -> str | None:
    """Return a compact 1-line `[Repo delta: ...]` if files or top-level symbols changed."""
    parts: list[str] = []

    before_keys = set(before.files)
    after_keys = set(after.files)

    for path in sorted(after_keys - before_keys):
        item = after.files[path]
        if item.symbols:
            sym_str = ", ".join(item.symbols[:6])
            parts.append(f"+{path} ({item.lines}L: {sym_str})")
        elif item.lines > 0:
            parts.append(f"+{path} ({item.lines}L)")
        else:
            parts.append(f"+{path}")

    for path in sorted(before_keys - after_keys):
        parts.append(f"-{path}")

    for path in sorted(before_keys & after_keys):
        old_item = before.files[path]
        new_item = after.files[path]
        if old_item.symbols == new_item.symbols:
            continue
        old_set = set(old_item.symbols)
        new_set = set(new_item.symbols)
        added = [s for s in new_item.symbols if s not in old_set]
        removed = [s for s in old_item.symbols if s not in new_set]
        sym_changes = [*(f"+{s}" for s in added), *(f"-{s}" for s in removed)]
        if sym_changes:
            parts.append(f"~{path} ({new_item.lines}L: {', '.join(sym_changes[:6])})")

    if not parts:
        return None
    return f"[Repo delta: {' | '.join(parts)}]"
