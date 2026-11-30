"""Versioned prompt templates loaded by name from package data.

The eval attributes results to a prompt version recorded in the trace header —
so templates live here as files, never as string literals in the loop.
"""

from __future__ import annotations

from importlib.resources import files


def load_prompt(name: str, **variables: str) -> str:
    """Load `prompts/{name}.txt`. `name` is the version id (e.g. ``system_v2``).

    Optional keyword variables substitute placeholders like `{edit_file_spec}`
    without touching literal JSON braces in the template.
    """
    path = files("codeit.prompts").joinpath(f"{name}.txt")
    text = path.read_text(encoding="utf-8")
    for key, value in variables.items():
        text = text.replace(f"{{{key}}}", value)
    return text
