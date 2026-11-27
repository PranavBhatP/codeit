"""Versioned prompt templates loaded by name from package data.

The eval attributes results to a prompt version recorded in the trace header —
so templates live here as files, never as string literals in the loop.
"""

from __future__ import annotations

from importlib.resources import files


def load_prompt(name: str) -> str:
    """Load `prompts/{name}.txt`. `name` is the version id (e.g. ``system_v1``)."""
    path = files("codeit.prompts").joinpath(f"{name}.txt")
    return path.read_text(encoding="utf-8")
