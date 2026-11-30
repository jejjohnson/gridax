"""Every private helper in gridax says what it does.

A private function, class or method is reused across gridax, so a one-line
docstring is what lets the next contributor find it instead of writing it
again. A method that overrides a hook a base class documents (``_apply``,
``_ghost``, ``_ladder``, ...) is covered by that base and needs none. Closures
nested inside a function cannot be reused and are not checked.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from typing import Any

import gridax
import pytest


def _module_names() -> list[str]:
    walk = pkgutil.walk_packages(gridax.__path__, prefix="gridax.")
    return ["gridax", *sorted(info.name for info in walk)]


def _private(name: str) -> bool:
    """Whether ``name`` is private and not a dunder."""
    return name.startswith("_") and not name.endswith("__")


def _documented_in_base(cls: type, name: str) -> bool:
    """Whether a base class of ``cls`` defines ``name`` with a docstring."""
    for base in cls.__mro__[1:]:
        hook = base.__dict__.get(name)
        if hook is not None and inspect.getdoc(hook):
            return True
    return False


def _own_doc(cls: type) -> bool:
    """Whether ``cls`` has a docstring of its own, not one dataclass wrote."""
    doc = cls.__dict__.get("__doc__") or ""
    return bool(doc) and not doc.startswith(f"{cls.__name__}(")


def _function(obj: Any) -> Any:
    """The plain function behind a method, property or static method."""
    if isinstance(obj, property):
        return obj.fget
    fn = getattr(obj, "__func__", obj)
    return inspect.unwrap(fn) if callable(fn) else fn


def _undocumented(module: Any) -> list[str]:
    """The private names defined in ``module`` that have no docstring."""
    missing = []
    for name, obj in vars(module).items():
        if getattr(obj, "__module__", None) != module.__name__:
            continue
        fn = inspect.unwrap(obj) if callable(obj) else obj
        if inspect.isfunction(fn) and _private(name) and not fn.__doc__:
            missing.append(name)
        if not inspect.isclass(obj):
            continue
        if _private(name) and not _own_doc(obj):
            missing.append(name)
        for attr, member in obj.__dict__.items():
            fn = _function(member)
            if not _private(attr) or not inspect.isfunction(fn):
                continue
            if fn.__module__ != module.__name__ or fn.__doc__:
                continue
            if not _documented_in_base(obj, attr):
                missing.append(f"{obj.__name__}.{attr}")
    return missing


@pytest.mark.parametrize("name", _module_names())
def test_private_helpers_have_docstrings(name: str) -> None:
    try:
        module = importlib.import_module(name)
    except ImportError as error:
        pytest.skip(f"{name} needs an extra that is not installed: {error}")
    missing = _undocumented(module)
    assert not missing, f"private names without a docstring in {name}: {missing}"
