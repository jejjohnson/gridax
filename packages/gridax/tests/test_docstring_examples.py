"""Every ``Examples:`` section in gridax's docstrings runs as written.

The examples are doctests, so they are collected here, one test per module,
rather than with ``--doctest-modules``, which would import the modules that
need JAX in the job that runs without it. A module that needs a missing extra
is skipped, and so is any single docstring whose examples raise an
``ImportError`` (JAX, xarray or pipekit-jax absent).
"""

from __future__ import annotations

import doctest
import importlib
import pkgutil

import gridax
import pytest


OPTIONS = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE


class _Runner(doctest.DocTestRunner):
    """A runner that notes when an example needs a package that is absent."""

    missing_extra = False

    def report_unexpected_exception(self, out, test, example, exc_info):
        if issubclass(exc_info[0], ImportError):
            self.missing_extra = True
        super().report_unexpected_exception(out, test, example, exc_info)


def _module_names() -> list[str]:
    walk = pkgutil.walk_packages(gridax.__path__, prefix="gridax.")
    return ["gridax", *sorted(info.name for info in walk)]


@pytest.mark.parametrize("name", _module_names())
def test_docstring_examples(name: str) -> None:
    try:
        module = importlib.import_module(name)
    except ImportError as error:
        pytest.skip(f"{name} needs an extra that is not installed: {error}")
    finder = doctest.DocTestFinder(exclude_empty=True)
    # a public name re-exported here is tested in the module that defines it
    tests = [test for test in finder.find(module) if test.name.startswith(name)]
    failed = []
    for test in tests:
        runner = _Runner(optionflags=OPTIONS)
        result = runner.run(test)
        # a docstring whose example needs an absent extra is skipped, not failed
        if result.failed and not runner.missing_extra:
            failed.append(test.name)
    assert not failed, f"doctest examples failed in {failed}"
