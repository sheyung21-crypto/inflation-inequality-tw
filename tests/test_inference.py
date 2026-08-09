import pytest


@pytest.mark.skip(reason="Inference is prohibited until the external-consistency gate passes.")
def test_inference_is_blocked_by_external_gate() -> None:
    """Document the preregistered stop; no inferential result is fabricated."""
