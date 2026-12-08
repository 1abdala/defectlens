"""The README updater only replaces the marked block."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "update_readme", Path(__file__).parents[1] / "scripts" / "update_readme.py"
)
update_readme = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(update_readme)


def test_replace_block_keeps_surroundings() -> None:
    text = "intro\n<!-- BEGIN:results -->\nold\n<!-- END:results -->\noutro\n"
    new = update_readme.replace_block(text, "results", "| a |\n")
    assert new == "intro\n<!-- BEGIN:results -->\n| a |\n<!-- END:results -->\noutro\n"


def test_missing_markers_raise() -> None:
    with pytest.raises(KeyError):
        update_readme.replace_block("no markers", "results", "x")
