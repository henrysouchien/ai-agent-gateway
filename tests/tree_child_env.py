"""PYTHONPATH for runtime children so they import the tree under test, not the venv's checkout.

The checkout `.venv` installs the in-repo packages editable from the SHARED checkout
(scripts/pinned_interpreter.py). Run from another worktree, `pytest.ini` `pythonpath`
puts this tree's roots first in the test process, but a child started with
`sys.executable` would resolve those packages from the shared checkout. PYTHONPATH
precedes the editable finders, so the child is given the test process's in-tree roots.
"""
from __future__ import annotations

import os
import subprocess
import sys
from functools import cache
from pathlib import Path

import pytest

_CHECKOUT = Path(__file__).resolve().parents[3]
# The editable in-repo packages a runtime child imports. Compare with api/requirements-local.txt
# when a runtime child starts importing another one, and add it here.
_PACKAGES = ("agent_gateway", "hank_model_transport", "agent_workflow_contracts")


def _in_tree_roots() -> list[str]:
  roots: list[str] = []
  for entry in sys.path:
    if not entry:
      continue
    path = Path(entry).resolve()
    if ".venv" in path.parts or "site-packages" in path.parts:
      continue
    if path != _CHECKOUT and _CHECKOUT not in path.parents:
      continue
    if str(path) not in roots:
      roots.append(str(path))
  return roots


@cache
def _check_children_import_this_tree(pythonpath: str) -> None:
  probe = (
    "import importlib\n"
    f"for name in {_PACKAGES!r}:\n"
    "  print(name, importlib.import_module(name).__file__)\n"
  )
  result = subprocess.run(
    [sys.executable, "-c", probe], env={**os.environ, "PYTHONPATH": pythonpath},
    capture_output=True, text=True, timeout=60,
  )
  if result.returncode != 0:
    pytest.fail(f"runtime child import probe failed under {sys.executable}: {result.stderr[-800:]}")
  for line in result.stdout.splitlines():
    name, _, location = line.partition(" ")
    if _CHECKOUT not in Path(location).resolve().parents:
      pytest.fail(
        f"runtime children of {sys.executable} import {name} from {location}, not this tree "
        f"{_CHECKOUT}: the venv's editable installs name another checkout and this PYTHONPATH "
        "does not cover the package (scripts/pinned_interpreter.py)"
      )


def tree_pythonpath(*first: str | os.PathLike[str]) -> str:
  """`first`, then this tree's sys.path roots, then the inherited PYTHONPATH; verified once per value."""
  parts = [os.fspath(item) for item in first] + _in_tree_roots()
  parts.append(os.environ.get("PYTHONPATH", ""))
  pythonpath = os.pathsep.join(dict.fromkeys(part for part in parts if part))
  _check_children_import_this_tree(pythonpath)
  return pythonpath
