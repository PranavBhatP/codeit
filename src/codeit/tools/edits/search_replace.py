"""Exact-match search/replace edit strategy (default).

Requires `old_string` to appear exactly once in the target file. Rejecting 0 or >1
matches avoids silent mis-edits without making the model compute line numbers.
"""

from __future__ import annotations

import difflib
import re

from pydantic import BaseModel

from codeit.actions.schema import EditFileSearchReplace, EditStrategyName
from codeit.harness.trace import ToolResult
from codeit.tools.edits.validate import (
    restore_snapshot,
    snapshot_files,
    validate_python_syntax,
)
from codeit.tools.workspace import PathContainmentError, Workspace

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_LEAD_WS_RE = re.compile(r"^[ \t]*")


def _is_word_token(tok: str) -> bool:
    return bool(tok) and (tok[0].isalnum() or tok[0] == "_")


def _build_ws_tolerant_pattern(old_string: str) -> re.Pattern[str] | None:
    """Build a regex that tolerates horizontal whitespace / indentation drift safely.

    Requires at least one horizontal space between adjacent word tokens (so `return a`
    never matches `returna`), while allowing optional spaces around punctuation/operators
    (so `latency_ms = int(parts[4])` matches `latency_ms=int(parts[4])`).
    """
    line_patterns: list[str] = []
    has_tokens = False
    for raw_line in old_string.splitlines():
        tokens = _TOKEN_RE.findall(raw_line)
        if not tokens:
            line_patterns.append(r"[ \t]*")
            continue
        has_tokens = True
        pieces = [re.escape(tokens[0])]
        for prev, cur in zip(tokens, tokens[1:], strict=False):
            sep = r"[ \t]+" if (_is_word_token(prev) and _is_word_token(cur)) else r"[ \t]*"
            pieces.append(sep + re.escape(cur))
        line_patterns.append("".join(pieces))
    if not has_tokens:
        return None
    return re.compile(r"[ \t]*\r?\n[ \t]*".join(line_patterns))


def _adjust_replacement_indent(
    original: str,
    match_start: int,
    old_string: str,
    new_string: str,
) -> str:
    """Preserve the file's base indentation when applying a whitespace-tolerant match."""
    old_lead = _LEAD_WS_RE.match(old_string).group(0)  # type: ignore[union-attr]
    if not old_lead:
        return new_string
    line_start = original.rfind("\n", 0, match_start) + 1
    file_lead = original[line_start:match_start]
    if not file_lead.strip() == "":
        # Match started mid-line rather than after leading indentation.
        return new_string.lstrip(" \t") if new_string.startswith(old_lead) else new_string

    new_lines = new_string.splitlines(keepends=True)
    if not new_lines:
        return new_string
    adjusted: list[str] = []
    for idx, line in enumerate(new_lines):
        if idx == 0:
            # `original[:match_start]` already supplies `file_lead` for line 1.
            adjusted.append(line[len(old_lead) :] if line.startswith(old_lead) else line)
        elif line.startswith(old_lead):
            adjusted.append(file_lead + line[len(old_lead) :])
        else:
            adjusted.append(line)
    return "".join(adjusted)


def _closest_lines_hint(
    original: str,
    old_string: str,
    *,
    max_hints: int = 3,
    min_ratio: float = 0.45,
) -> str:
    """Return up to `max_hints` closest lines from `original` to help the model self-correct."""
    anchor = ""
    for line in old_string.splitlines():
        if line.strip():
            anchor = line.strip()
            break
    if not anchor:
        return ""
    scored: list[tuple[float, int, str]] = []
    for lineno, line in enumerate(original.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        ratio = difflib.SequenceMatcher(None, anchor, stripped).ratio()
        if ratio >= min_ratio:
            scored.append((ratio, lineno, line))
    if not scored:
        return ""
    top = sorted(scored, key=lambda item: (-item[0], item[1]))[:max_hints]
    top_by_line = sorted(top, key=lambda item: item[1])
    rendered = "\n".join(f"  {lineno}: {line}" for _, lineno, line in top_by_line)
    return (
        f"\nClosest lines in file:\n{rendered}\nCopy the exact text from above or call read_file."
    )


class SearchReplaceStrategy:
    name: EditStrategyName = "search_replace"
    action_model: type[BaseModel] = EditFileSearchReplace
    prompt_spec: str = (
        "exact search/replace in one file (old_string must match uniquely)\n"
        '   {"action":"edit_file","path":"...","old_string":"...",'
        '"new_string":"...","thought":"..."}'
    )

    def apply(self, workspace: Workspace, action: BaseModel) -> ToolResult:
        if not isinstance(action, EditFileSearchReplace):
            return ToolResult(ok=False, output="expected search_replace edit action")

        try:
            target = workspace.resolve_path(action.path)
        except PathContainmentError as exc:
            return ToolResult(ok=False, output=str(exc))

        # Allow creating a brand-new file when `old_string == ""` on a non-existent path
        # (small models naturally attempt this when asked to create a file). Existing files
        # still require a non-empty `old_string` so accidental wipes remain impossible.
        if not target.exists():
            if not action.old_string:
                if not action.new_string or not action.new_string.strip():
                    return ToolResult(
                        ok=False,
                        output="new_string must not be empty when creating a new file",
                    )
                syntax_err = validate_python_syntax(action.path, action.new_string)
                if syntax_err is not None:
                    return ToolResult(ok=False, output=f"edit rejected: {syntax_err}")
                snap = snapshot_files([target])
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(action.new_string, encoding="utf-8")
                except OSError as exc:
                    restore_snapshot(snap, workspace_root=workspace.root)
                    return ToolResult(ok=False, output=f"failed to write {action.path}: {exc}")
                return ToolResult(ok=True, output=f"created {action.path} (search_replace)")
            return ToolResult(ok=False, output=f"file not found: {action.path}")

        if not action.old_string:
            return ToolResult(ok=False, output="old_string must not be empty")
        if action.old_string == action.new_string:
            return ToolResult(
                ok=False,
                output="no-op edit: old_string and new_string are identical",
            )

        if not target.is_file():
            return ToolResult(ok=False, output=f"not a regular file: {action.path}")

        try:
            original = target.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError) as exc:
            return ToolResult(ok=False, output=f"failed to read {action.path}: {exc}")

        count = original.count(action.old_string)
        match_note = ""
        if count == 1:
            updated = original.replace(action.old_string, action.new_string, 1)
        elif count > 1:
            return ToolResult(
                ok=False,
                output=(
                    f"old_string matched {count} times in {action.path}; "
                    "include more surrounding lines so it matches uniquely"
                ),
            )
        else:
            # Fallback: try a unique whitespace-tolerant match before failing so minor
            # spacing/indentation drift (e.g. `a = 1` vs `a=1`) doesn't stall small models.
            pattern = _build_ws_tolerant_pattern(action.old_string)
            ws_matches = list(pattern.finditer(original)) if pattern is not None else []
            if len(ws_matches) == 1:
                m = ws_matches[0]
                replacement = _adjust_replacement_indent(
                    original, m.start(), action.old_string, action.new_string
                )
                updated = original[: m.start()] + replacement + original[m.end() :]
                if updated == original:
                    return ToolResult(
                        ok=False,
                        output="no-op edit: replacement produced identical content",
                    )
                match_note = " (whitespace-tolerant match)"
            elif len(ws_matches) > 1:
                return ToolResult(
                    ok=False,
                    output=(
                        f"old_string matched {len(ws_matches)} times in {action.path} "
                        "(whitespace-normalized); include more surrounding lines to match uniquely"
                    ),
                )
            else:
                hint = _closest_lines_hint(original, action.old_string)
                if hint:
                    return ToolResult(
                        ok=False,
                        output=f"old_string not found in {action.path}.{hint}",
                    )
                return ToolResult(
                    ok=False,
                    output=(
                        f"old_string not found in {action.path}; read the file to verify exact text"
                    ),
                )

        syntax_err = validate_python_syntax(action.path, updated)
        if syntax_err is not None:
            return ToolResult(ok=False, output=f"edit rejected: {syntax_err}")

        snap = snapshot_files([target])
        try:
            target.write_text(updated, encoding="utf-8")
        except OSError as exc:
            restore_snapshot(snap, workspace_root=workspace.root)
            return ToolResult(ok=False, output=f"failed to write {action.path}: {exc}")

        return ToolResult(
            ok=True, output=f"applied search_replace edit to {action.path}{match_note}"
        )
