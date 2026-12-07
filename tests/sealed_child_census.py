"""Development-only: the census of environment names the sealed fmp-mcp child's code reads.

No product code imports this module. It owns three things:

- The census: the import closure of Risk's `scripts/run_fmp_server.py`, by parsing, and every
  literal environment name that closure reads, directly or through a helper.
- Where the census is taken: Risk at one commit, read from the Risk repository's objects
  (`git archive`), never from its working tree. An uncommitted edit there is in no census.
- The recorded census, `sealed_child_census.json` beside this file: the names read at the Risk
  commit it names. `test_runtime_placement.py` checks the names registry
  (`sealed_child_names.json`) against the record, so that check moves only when the add-in changes
  the record, not when the Risk repository gains a commit.

The add-in holds no committed statement of the Risk revision it is paired with: a gate, an isolated
start and a shared deploy each take the Risk checkout's HEAD unless told a revision. So the record
is refreshed by whoever moves the Risk revision a deployment or instance runs, before the move:

  .venv/bin/python3 packages/agent-gateway/tests/sealed_child_census.py --risk-revision <risk-commit>

prints what that commit reads that the record lacks and what the record holds that it no longer
reads, and exits 1 when either list is non-empty. Then

  .venv/bin/python3 packages/agent-gateway/tests/sealed_child_census.py --refresh --risk-revision <risk-commit>

rewrites the record at that commit; `test_every_name_fmp_mcp_reads_is_handed_or_decided` then names
each read to hand or decide and each decision to remove, and the record lands with them.
Design: docs/design/runtime-seal-v4-names-table-2026-11-16.md, section 4.3 test 4.
"""
from __future__ import annotations

import argparse
import ast
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

CHECKOUT = Path(__file__).resolve().parents[3]
SNAPSHOT = Path(__file__).with_name("sealed_child_census.json")
SERVER = "fmp-mcp"
ENTRY = "scripts/run_fmp_server.py"
COMMAND = ".venv/bin/python3 packages/agent-gateway/tests/sealed_child_census.py"
REGISTRY_CHECK = (
  "testbudget request --label sealed-child-census -- .venv/bin/python3 -m pytest "
  "packages/agent-gateway/tests/test_runtime_placement.py::test_every_name_fmp_mcp_reads_is_handed_or_decided"
)
_SNAPSHOT_DOC = (
  "Development-only: no product code reads this file. Recorded data, never edited by hand. For each "
  "server, every environment name its code reads (the census of its import closure, "
  "packages/agent-gateway/tests/sealed_child_census.py) at the Risk commit `risk_revision`, and the "
  "number of modules in that closure. test_runtime_placement.py checks sealed_child_names.json "
  "against `reads`, and that this record is the census at the commit it names. Whoever moves the "
  f"Risk revision a deployment or instance runs refreshes it first: {COMMAND} --refresh "
  "--risk-revision <risk-commit>"
)

# Inside these every import is followed, function-level ones included; elsewhere only the imports a
# module runs when it is imported.
_FOLLOW_ALL = ("scripts/run_fmp_server.py", "fmp-mcp/fmp/", "fmp_runtime.py", "bootstrap_env.py", "risk_app/api_budget/")
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_Helpers = dict[str, tuple[set[int], set[str]]]


class CensusSourceError(RuntimeError):
  """The Risk repository, the commit, or the code at it cannot be read; the message says which."""


class CensusCommitUnreadable(CensusSourceError):
  """The repository does not hold the commit (never fetched, a shallow or re-synced clone) or
  cannot archive it: nothing is known about what that commit reads."""


@dataclass(frozen=True)
class Census:
  """What a server's code reads at one Risk commit."""

  risk_revision: str
  modules: int
  reads: frozenset[str]


def _is_environ(node: ast.AST) -> bool:
  return (isinstance(node, ast.Attribute) and node.attr == "environ") or (
    isinstance(node, ast.Name) and node.id == "environ"
  )


def _called(node: ast.Call) -> str | None:
  return node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None)


def _direct_read(node: ast.AST) -> ast.expr | None:
  """The name expression a direct environment read reads: `getenv(n)`, `environ.get(n)`,
  `environ.setdefault(n, ...)`, `environ[n]`, `n in environ`; else None."""
  if isinstance(node, ast.Call) and node.args:
    called = _called(node)
    if called == "getenv" or (
      called in {"get", "setdefault"} and isinstance(node.func, ast.Attribute) and _is_environ(node.func.value)
    ):
      return node.args[0]
  if isinstance(node, ast.Subscript) and _is_environ(node.value):
    return node.slice
  if (
    isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.In, ast.NotIn))
    and _is_environ(node.comparators[0])
  ):
    return node.left
  return None


def _helper_reads(node: ast.AST, helpers: Mapping[str, tuple[set[int], set[str]]]) -> list[ast.expr]:
  """The arguments a call passes to a helper's parameters that the helper reads as a name."""
  if not isinstance(node, ast.Call):
    return []
  called = _called(node)
  if called is None or called not in helpers:
    return []
  positions, names = helpers[called]
  return [arg for index, arg in enumerate(node.args) if index in positions] + [
    keyword.value for keyword in node.keywords if keyword.arg in names
  ]


def _read_targets(node: ast.AST, helpers: Mapping[str, tuple[set[int], set[str]]]) -> list[ast.expr]:
  direct = _direct_read(node)
  return ([direct] if direct is not None else []) + _helper_reads(node, helpers)


def _helpers(trees: Iterable[ast.AST]) -> _Helpers:
  """Functions whose parameter is read as an environment name: directly (one level), or by passing
  it to such a function (two levels)."""
  helpers: _Helpers = {}
  trees = list(trees)
  for _level in range(2):
    found: _Helpers = {name: (set(positions), set(names)) for name, (positions, names) in helpers.items()}
    for tree in trees:
      for function in ast.walk(tree):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
          continue
        positional = [arg.arg for arg in (*function.args.posonlyargs, *function.args.args)]
        if positional[:1] in (["self"], ["cls"]):
          positional = positional[1:]
        keyword_only = [arg.arg for arg in function.args.kwonlyargs]
        used: set[str] = set()
        for node in ast.walk(function):
          for target in _read_targets(node, helpers):
            if isinstance(target, ast.Name):
              used.add(target.id)
        if used & {*positional, *keyword_only}:
          positions, names = found.setdefault(function.name, (set(), set()))
          positions.update(index for index, name in enumerate(positional) if name in used)
          names.update(name for name in (*positional, *keyword_only) if name in used)
    helpers = found
  return helpers


def _module_files(roots: tuple[Path, ...], module: str) -> list[Path]:
  parts = module.split(".")
  for root in roots:
    found: list[Path] = []
    for depth in range(1, len(parts) + 1):
      base = root.joinpath(*parts[:depth])
      if (base / "__init__.py").is_file():
        found.append(base / "__init__.py")
      elif base.with_name(base.name + ".py").is_file():
        found.append(base.with_name(base.name + ".py"))
        break
      elif not (base.is_dir() and depth < len(parts)):
        break
    if found:
      return found
  return []


def census_closure(root: Path, entry: Path) -> dict[Path, ast.Module]:
  """The parsed import closure of `entry`, resolved against `root` and `root/fmp-mcp`."""
  roots = (root, root / "fmp-mcp")
  trees: dict[Path, ast.Module] = {}
  pending = [entry]
  while pending:
    path = pending.pop()
    if path in trees:
      continue
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=path.relative_to(root).as_posix())
    trees[path] = tree
    relative = path.relative_to(root).as_posix()
    follow_all = any(relative == prefix or relative.startswith(prefix) for prefix in _FOLLOW_ALL)
    module_root = next(base for base in reversed(roots) if path.is_relative_to(base))
    package = list(path.relative_to(module_root).with_suffix("").parts)[:-1]
    in_function: set[ast.AST] = set()
    for scope in ast.walk(tree):
      if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        in_function.update(node for node in ast.walk(scope) if node is not scope)

    for node in ast.walk(tree):
      if not isinstance(node, (ast.Import, ast.ImportFrom)) or (not follow_all and node in in_function):
        continue
      if isinstance(node, ast.Import):
        modules = [alias.name for alias in node.names]
      else:
        base_parts = package[: len(package) - (node.level - 1)] if node.level > 1 else package
        base = ".".join([*(base_parts if node.level else []), *([node.module] if node.module else [])])
        modules = ([base] if base else []) + [f"{base}.{alias.name}" if base else alias.name for alias in node.names]
      for module in modules:
        pending.extend(_module_files(roots, module))
  return trees


def census_reads(trees: Mapping[Path, ast.AST]) -> set[str]:
  """Every literal environment name the parsed modules read, directly or through a helper."""
  helpers = _helpers(trees.values())
  names: set[str] = set()
  for tree in trees.values():
    for node in ast.walk(tree):
      for target in _read_targets(node, helpers):
        if isinstance(target, ast.Constant) and isinstance(target.value, str) and _NAME.match(target.value):
          names.add(target.value)
  return names


def risk_repository() -> Path | None:
  """The Risk repository beside this checkout, or where `RISK_MODULE_ROOT` names it (a gate's
  pinned sibling tree, a test box); None when there is no repository there."""
  risk = Path(os.environ.get("RISK_MODULE_ROOT") or CHECKOUT.parent / "risk_module")
  return risk if (risk / ".git").exists() else None


def git_env() -> dict[str, str]:
  # `tests/git_env.py` owns the environment for git against another repository (a hook's GIT_DIR
  # would otherwise answer for this checkout). By path: under pytest `tests` is this directory.
  spec = importlib.util.spec_from_file_location("_sealed_child_census_git_env", CHECKOUT / "tests" / "git_env.py")
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  env: dict[str, str] = module.git_env()
  return env


def _git(repository: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
  return subprocess.run(
    ["git", "-C", str(repository), *args], capture_output=True, env=git_env(), timeout=300, check=False,
  )


def census_at(repository: Path, revision: str) -> Census:
  """The census of Risk at commit `revision`, read from `repository`'s objects, never its working
  tree. CensusCommitUnreadable names a revision the repository does not hold or cannot archive;
  any other CensusSourceError a commit that was read and has no server entry, or a module at it
  that does not parse."""
  resolved = _git(repository, "rev-parse", "--verify", "--quiet", f"{revision}^{{commit}}")
  if resolved.returncode != 0:
    raise CensusCommitUnreadable(
      f"{revision!r} is not a commit of the Risk repository at {repository}: fetch it there, or record a commit "
      f"it has ({COMMAND} --refresh --risk-revision <risk-commit>)"
    )
  sha = resolved.stdout.decode().strip()
  archived = _git(repository, "archive", "--format=tar", sha, "--", ":(glob)**/*.py")
  if archived.returncode != 0:
    raise CensusCommitUnreadable(
      f"cannot read Risk at {sha} from {repository}: {archived.stderr.decode(errors='replace').strip()}"
    )
  with tempfile.TemporaryDirectory(prefix="sealed-child-census-") as scratch:
    root = Path(scratch)
    with tarfile.open(fileobj=io.BytesIO(archived.stdout)) as archive:
      archive.extractall(root, filter="data")
    if not (root / ENTRY).is_file():
      raise CensusSourceError(f"Risk at {sha} has no {ENTRY}, the entry {SERVER}'s census starts from")
    try:
      trees = census_closure(root, root / ENTRY)
    except SyntaxError as error:
      raise CensusSourceError(f"Risk at {sha}: {error.filename} does not parse ({error.msg}, line {error.lineno})") from error
    return Census(sha, len(trees), frozenset(census_reads(trees)))


def load_snapshot(path: Path = SNAPSHOT) -> Census:
  """The recorded census of `SERVER`."""
  recorded = json.loads(path.read_text(encoding="utf-8"))[SERVER]
  return Census(str(recorded["risk_revision"]), int(recorded["modules"]), frozenset(recorded["reads"]))


def snapshot_text(census: Census) -> str:
  return json.dumps(
    {"_doc": _SNAPSHOT_DOC, SERVER: {
      "risk_revision": census.risk_revision, "modules": census.modules, "reads": sorted(census.reads),
    }},
    indent=2,
  ) + "\n"


def census_drift(recorded: Census, other: Census) -> dict[str, list[str]]:
  """How `other`'s reads differ from the record's, by direction; empty when they are the same names."""
  moved = {
    "read, not in the record": sorted(other.reads - recorded.reads),
    "in the record, no longer read": sorted(recorded.reads - other.reads),
  }
  return {direction: names for direction, names in moved.items() if names}


def drift_report(recorded: Census, other: Census) -> str:
  """One line per direction of drift between the record and `other`, after a line naming both commits."""
  lines = [
    f"sealed-child census of {SERVER}: the record is Risk {recorded.risk_revision[:12]} ({len(recorded.reads)} "
    f"names read); Risk {other.risk_revision[:12]} reads {len(other.reads)}"
  ]
  lines += [f"  {direction}: {', '.join(names)}" for direction, names in census_drift(recorded, other).items()]
  return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
    description=f"Compare the recorded census of the names {SERVER} reads with Risk at a commit, or record it there.",
  )
  parser.add_argument("--risk-revision", default="HEAD", help="the Risk commit to read (default: the Risk repository's HEAD)")
  parser.add_argument("--refresh", action="store_true", help=f"rewrite {SNAPSHOT.name} as the census at that commit")
  args = parser.parse_args(argv)
  repository = risk_repository()
  try:
    if repository is None:
      raise CensusSourceError("no Risk repository beside this checkout; name one with RISK_MODULE_ROOT")
    census = census_at(repository, args.risk_revision)
  except CensusSourceError as error:
    print(f"sealed-child census: {error}", file=sys.stderr)
    return 2
  recorded = load_snapshot()
  print(drift_report(recorded, census))
  if args.refresh:
    SNAPSHOT.write_text(snapshot_text(census), encoding="utf-8")
    print(f"recorded {SNAPSHOT.relative_to(CHECKOUT)} at Risk {census.risk_revision}; now check the registry:\n  {REGISTRY_CHECK}")
    return 0
  if census_drift(recorded, census):
    print(f"refresh the record before a deployment or instance runs this Risk commit:\n  {COMMAND} --refresh --risk-revision {census.risk_revision}")
    return 1
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
