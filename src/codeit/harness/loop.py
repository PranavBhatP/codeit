import time
from pathlib import Path

from codeit.harness.trace import ToolResult, Trace

# Canned (action, result) pairs standing in for model output. Phase 1 replaces this loop
# body with a real model call; the Trace usage around it should not need to change.
_FAKE_STEPS = [
    ({"action": "read_file", "path": "example.py"}, "def f(): ..."),
    ({"action": "edit_file", "path": "example.py"}, "edit applied"),
    ({"action": "done"}, "finished"),
]


def run_stub_loop(
    instruction: str,
    trace_dir: Path,
    fail_at: int | None = None,
) -> Path:
    """Run a fake agent loop and return the path of its trace file.

    `fail_at` raises inside that step so the error path of the trace can be tested.
    """
    with Trace(trace_dir, config={"instruction": instruction, "backend": "stub"}) as trace:
        for i, (action, output) in enumerate(_FAKE_STEPS):
            start = time.perf_counter()
            if i == fail_at:
                raise RuntimeError(f"injected failure at step {i}")
            trace.log_step(
                parsed_action=action,
                tool_result=ToolResult(ok=True, output=output),
                wall_time_s=time.perf_counter() - start,
            )
    return trace.path
