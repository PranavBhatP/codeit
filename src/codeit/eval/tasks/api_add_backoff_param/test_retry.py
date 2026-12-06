import inspect

from retry import compute_delay


def test_backward_compatible_default_and_backoff() -> None:
    assert compute_delay(0) == 0.5
    assert compute_delay(3) == 0.5
    assert compute_delay(0, base_delay=1.0, backoff=2.0) == 1.0
    assert compute_delay(3, base_delay=0.5, backoff=2.0) == 4.0


def test_signature_and_docstring_updated() -> None:
    sig = inspect.signature(compute_delay)
    assert "backoff" in sig.parameters
    assert sig.parameters["backoff"].default == 1.0
    doc = inspect.getdoc(compute_delay) or ""
    assert "backoff" in doc.lower()
