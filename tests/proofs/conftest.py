"""Every item in this folder is in the proof tier."""

from __future__ import annotations

from pathlib import Path

import pytest


HERE = Path(__file__).parent


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark the claims, which noether collects itself, and any plain test."""
    for item in items:
        if HERE in item.path.parents:
            item.add_marker(pytest.mark.proof)
