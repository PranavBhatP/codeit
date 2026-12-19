"""Code-aware symbol/definition retrieval using tree-sitter.

Replaces noisy grep dumps with compact symbol definitions (file, line range,
signature, and first docstring line) to conserve the 6GB VRAM context budget.
Plain grep (`search.py`) stays intact behind `RetrievalMode` as a Phase 5 ablation
axis and as a fallback when a query matches no Python symbol (e.g. string literals
or non-Python files).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

from codeit.harness.trace import ToolResult
from codeit.tools.search import (
    DEFAULT_MAX_MATCHES,
    DEFAULT_MAX_SEARCH_CHARS,
    _iter_files,
)
from codeit.tools.search import (
    search as grep_search,
)
from codeit.tools.workspace import PathContainmentError, Workspace

RetrievalMode = Literal["grep", "tree_sitter"]
DEFAULT_RETRIEVAL_MODE: RetrievalMode = "tree_sitter"

_PY_LANGUAGE = Language(tspython.language())
_PY_PARSER = Parser(_PY_LANGUAGE)


@dataclass(frozen=True)
class SymbolInfo:
    rel_path: str
    qualified_name: str
    name: str
    kind: Literal["function", "class", "method"]
    start_line: int
    end_line: int
    signature: str
    doc_first_line: str | None = None

    def format(self) -> str:
        base = f"{self.rel_path}:{self.start_line}-{self.end_line}: {self.signature}"
        if self.doc_first_line:
            return f"{base}  # {self.doc_first_line}"
        return base


def _first_docstring_line(body: Node | None, source: bytes) -> str | None:
    if body is None or not body.named_children:
        return None
    first_stmt = body.named_children[0]
    if first_stmt.type != "expression_statement" or not first_stmt.named_children:
        return None
    expr = first_stmt.named_children[0]
    if expr.type != "string":
        return None
    raw = source[expr.start_byte : expr.end_byte].decode("utf-8", errors="replace").strip()
    # Strip leading string prefixes (r, f, u, b) and surrounding quotes.
    raw = raw.lstrip("rRuUbBfF")
    for quote in ('"""', "'''", '"', "'"):
        if raw.startswith(quote) and raw.endswith(quote) and len(raw) >= 2 * len(quote):
            raw = raw[len(quote) : -len(quote)]
            break
    for line in raw.splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned
    return None


def _collect_symbols(
    node: Node,
    source: bytes,
    lines: list[str],
    rel_path: str,
    out: list[SymbolInfo],
    *,
    class_prefix: str | None = None,
) -> None:
    for child in node.named_children:
        target = child
        if child.type == "decorated_definition":
            inner = child.child_by_field_name("definition")
            if inner is None:
                continue
            target = inner

        if target.type == "function_definition":
            name_node = target.child_by_field_name("name")
            if name_node is None:
                continue
            name = source[name_node.start_byte : name_node.end_byte].decode(
                "utf-8", errors="replace"
            )
            qualified = f"{class_prefix}.{name}" if class_prefix else name
            kind: Literal["function", "method"] = "method" if class_prefix else "function"
            start_line = child.start_point.row + 1
            end_line = child.end_point.row + 1
            sig_row = target.start_point.row
            sig = lines[sig_row].strip() if sig_row < len(lines) else f"def {name}(...):"
            doc = _first_docstring_line(target.child_by_field_name("body"), source)
            out.append(
                SymbolInfo(
                    rel_path=rel_path,
                    qualified_name=qualified,
                    name=name,
                    kind=kind,
                    start_line=start_line,
                    end_line=end_line,
                    signature=sig,
                    doc_first_line=doc,
                )
            )
        elif target.type == "class_definition":
            name_node = target.child_by_field_name("name")
            if name_node is None:
                continue
            name = source[name_node.start_byte : name_node.end_byte].decode(
                "utf-8", errors="replace"
            )
            qualified = f"{class_prefix}.{name}" if class_prefix else name
            start_line = child.start_point.row + 1
            end_line = child.end_point.row + 1
            sig_row = target.start_point.row
            sig = lines[sig_row].strip() if sig_row < len(lines) else f"class {name}:"
            body = target.child_by_field_name("body")
            doc = _first_docstring_line(body, source)
            out.append(
                SymbolInfo(
                    rel_path=rel_path,
                    qualified_name=qualified,
                    name=name,
                    kind="class",
                    start_line=start_line,
                    end_line=end_line,
                    signature=sig,
                    doc_first_line=doc,
                )
            )
            if body is not None:
                _collect_symbols(body, source, lines, rel_path, out, class_prefix=qualified)


def extract_python_symbols(file_path: Path, rel_path: str) -> list[SymbolInfo]:
    """Parse one Python file with tree-sitter and return its symbol definitions."""
    try:
        source = file_path.read_bytes()
    except OSError:
        return []
    text = source.decode("utf-8", errors="replace")
    lines = text.splitlines()
    tree = _PY_PARSER.parse(source)
    symbols: list[SymbolInfo] = []
    _collect_symbols(tree.root_node, source, lines, rel_path, symbols)
    return symbols


def _score_symbol(sym: SymbolInfo, query_lower: str) -> int:
    """Higher score = better match; 0 = no match."""
    name_l = sym.name.lower()
    qual_l = sym.qualified_name.lower()
    if name_l == query_lower or qual_l == query_lower:
        return 3
    if query_lower in name_l or query_lower in qual_l:
        return 2
    haystack = f"{sym.signature} {sym.doc_first_line or ''}".lower()
    if query_lower in haystack:
        return 1
    return 0


_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DEF_HEADER_RE = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+")
DEFAULT_MAX_REFERENCES = 15


def _find_symbol_references(
    workspace: Workspace,
    search_root: Path,
    cleaned_query: str,
    def_spans: list[tuple[str, int, int]],
    *,
    max_refs: int = DEFAULT_MAX_REFERENCES,
) -> tuple[list[str], bool]:
    """Find non-definition references (imports, call sites) for a matched symbol."""
    if not cleaned_query:
        return [], False
    # Use word-boundary matching for identifier queries so `load_cfg` doesn't match `reload_cfg_v2`.
    pattern = (
        re.compile(rf"\b{re.escape(cleaned_query)}\b")
        if _IDENT_RE.match(cleaned_query)
        else re.compile(re.escape(cleaned_query), re.I)
    )
    spans_by_file: dict[str, list[tuple[int, int]]] = {}
    for rel_p, s_ln, e_ln in def_spans:
        spans_by_file.setdefault(rel_p, []).append((s_ln, e_ln))

    refs: list[str] = []
    truncated = False
    for file_path in _iter_files(search_root):
        try:
            content = file_path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        rel = file_path.relative_to(workspace.root).as_posix()
        file_spans = spans_by_file.get(rel, ())
        for lineno, line in enumerate(content.splitlines(), start=1):
            if _DEF_HEADER_RE.match(line) and any(s <= lineno <= e for s, e in file_spans):
                continue
            if pattern.search(line):
                refs.append(f"{rel}:{lineno}: {line.rstrip()}")
                if len(refs) >= max_refs:
                    truncated = True
                    break
        if truncated:
            break
    return refs, truncated


def search_symbols(
    workspace: Workspace,
    query: str,
    path: str | None = None,
    *,
    max_matches: int = DEFAULT_MAX_MATCHES,
    max_chars: int = DEFAULT_MAX_SEARCH_CHARS,
) -> ToolResult:
    """Search Python symbol definitions + references with tree-sitter; fall back to grep."""
    if not query or not query.strip():
        return ToolResult(ok=False, output="query must not be empty")

    if path:
        try:
            search_root = workspace.resolve_path(path)
        except PathContainmentError as exc:
            return ToolResult(ok=False, output=str(exc))
        if not search_root.exists():
            return ToolResult(ok=False, output=f"search path not found: {path}")
    else:
        search_root = workspace.root

    query_lower = query.strip().lower()
    # Also strip trailing `()` or leading `def `/`class ` if the model queried like code.
    cleaned = query_lower
    for prefix in ("def ", "class "):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    cleaned = cleaned.rstrip("():")

    scored: list[tuple[int, SymbolInfo]] = []
    for file_path in _iter_files(search_root):
        if file_path.suffix != ".py":
            continue
        rel = file_path.relative_to(workspace.root).as_posix()
        for sym in extract_python_symbols(file_path, rel):
            score = _score_symbol(sym, cleaned)
            if score > 0:
                scored.append((score, sym))

    if not scored:
        fallback = grep_search(
            workspace, query, path=path, max_matches=max_matches, max_chars=max_chars
        )
        if fallback.ok and fallback.output != "No matches found.":
            return ToolResult(ok=True, output=f"[grep fallback]\n{fallback.output}")
        return fallback

    scored.sort(key=lambda item: (-item[0], item[1].rel_path, item[1].start_line))
    truncated = len(scored) > max_matches
    chosen = [sym for _, sym in scored[:max_matches]]
    selected = [sym.format() for sym in chosen]
    output = "\n".join(selected)

    # Append compact non-definition references (imports & call sites) so multi-file
    # refactors find both definitions and callers in a single search turn.
    def_spans = [(sym.rel_path, sym.start_line, sym.end_line) for sym in chosen]
    # Preserve original case for identifier reference matching when available.
    raw_cleaned = query.strip()
    for prefix in ("def ", "class "):
        if raw_cleaned.lower().startswith(prefix):
            raw_cleaned = raw_cleaned[len(prefix) :].strip()
    raw_cleaned = raw_cleaned.rstrip("():")
    refs, refs_truncated = _find_symbol_references(workspace, search_root, raw_cleaned, def_spans)
    if refs:
        ref_block = "\n[References]\n" + "\n".join(refs)
        if refs_truncated:
            ref_block += f"\n... [capped at {DEFAULT_MAX_REFERENCES} references]"
        output += ref_block

    if len(output) > max_chars:
        output = output[:max_chars] + f"\n... [truncated at {max_chars} chars]"
    elif truncated:
        output += f"\n... [capped at {max_matches} symbols; narrow your query or path]"
    return ToolResult(ok=True, output=output)
