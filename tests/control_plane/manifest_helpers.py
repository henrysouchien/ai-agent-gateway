"""The one test helper for autonomous run records: rows in the run owner's store.

A test reads, writes or removes a run's manifest through these functions, which
open the same store ``AutonomousRegistry(log_dir=...)`` opens.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from agent_gateway.artifact_paths import autonomous_run_store_path
from agent_gateway.autonomous_run_store import AutonomousRunStore
from agent_gateway.launch_nonce_store import prepare_launch_nonce_store
from agent_gateway.autonomous_launch_envelope import AutonomousControlAuthority
from model_authority.bind import CapabilityBind
from model_authority.current import INITIAL_MODEL_REGISTRY, INITIAL_MODEL_SELECTION_POLICY


TASK_MANIFEST_VERSION = 8
DEFAULT_CREDENTIAL_HANDLE_ID = "service:test-product:anthropic"
_DEFAULT_MODEL_ENTRY = INITIAL_MODEL_REGISTRY.require("anthropic.claude-opus-5")


def run_store(log_dir: Path) -> AutonomousRunStore:
  """The store a registry with this ``log_dir`` keeps its run rows in, opened as the registry opens it.

  Like the registry's construction, the first open runs the one-time import of the
  directory's manifest files, so readers of the store see it as committed.
  """
  store = AutonomousRunStore(autonomous_run_store_path(Path(log_dir)))
  store.import_manifest_files(Path(log_dir), manifest_version=TASK_MANIFEST_VERSION)
  return store


def read_run_manifest(log_dir: Path, task_id: str = "bg_0") -> dict[str, Any]:
  """The run's stored manifest; raises KeyError when no live row holds it."""
  stored = run_store(log_dir).row(task_id)
  if stored is None:
    raise KeyError(task_id)
  return stored.payload


def run_manifest_exists(log_dir: Path, task_id: str = "bg_0") -> bool:
  return run_store(log_dir).row(task_id) is not None


def store_run_manifest(log_dir: Path, manifest: dict[str, Any]) -> None:
  """Write ``manifest`` as its run's row: insert it, or replace the live row's manifest."""
  store = run_store(log_dir)
  if not store.update(manifest):
    assert store.insert(manifest), f"run row {manifest.get('task_id')} could not be written"


def remove_run_manifest(log_dir: Path, task_id: str = "bg_0") -> None:
  run_store(log_dir).delete(task_id)


def write_v6_manifest(
  log_dir: Path,
  task_id: str,
  **overrides: Any,
) -> dict[str, Any]:
  """Write a structurally valid v6 autonomous manifest for gateway tests."""
  log_dir.mkdir(parents=True, exist_ok=True)
  operator_path = (log_dir / f"{task_id}.operator-messages.jsonl").resolve()
  operator_path.touch(exist_ok=True)
  operator_path.chmod(0o600)
  operator_stat = operator_path.stat()
  owner_lease_path = (log_dir / f"{task_id}.owner-lease").resolve()
  owner_lease_path.touch(exist_ok=True)
  owner_lease_path.chmod(0o600)
  owner_lease_stat = owner_lease_path.stat()
  ledger = prepare_launch_nonce_store(
    (log_dir / ".autonomous-admission-ledger.sqlite3").resolve()
  )
  control_authority = AutonomousControlAuthority(
    control_mode="file",
    admission_ledger_path=ledger.path,
    admission_ledger_device=ledger.device,
    admission_ledger_inode=ledger.inode,
    operator_inbox_path=str(operator_path),
    operator_inbox_device=operator_stat.st_dev,
    operator_inbox_inode=operator_stat.st_ino,
  )
  default_bind = CapabilityBind(
    schema_version="1.0",
    capability_id="session.driver",
    model_key=_DEFAULT_MODEL_ENTRY.key,
    provider=_DEFAULT_MODEL_ENTRY.provider,
    upstream_model=_DEFAULT_MODEL_ENTRY.upstream_model,
    adapter=_DEFAULT_MODEL_ENTRY.adapter,
    protocol_profile=_DEFAULT_MODEL_ENTRY.protocol_profile,
    route=_DEFAULT_MODEL_ENTRY.route,
    effort="high",
    credential_principal="service",
    credential_ref=DEFAULT_CREDENTIAL_HANDLE_ID,
    run_mode="autonomous",
    registry_revision=INITIAL_MODEL_REGISTRY.revision,
    policy_revision=INITIAL_MODEL_SELECTION_POLICY.revision,
    selection_source="capability_default",
  )
  manifest: dict[str, Any] = {
    "manifest_version": TASK_MANIFEST_VERSION,
    "task_id": task_id,
    "control_run_id": task_id,
    "session_id": task_id,
    "channel_id": hashlib.sha256(task_id.encode("utf-8")).hexdigest(),
    "user_id": "alice",
    "user_email": "alice@example.com",
    "role": "owner",
    "profile": "analyst",
    "mode": "skill",
    "task": None,
    "skill": "earnings-review",
    "pack": None,
    "deliver": True,
    "skill_resume_allowed": False,
    "admitted_skill_execution_limits": {"max_tokens": None},
    "context": "Original work packet",
    "ticker": "MSFT",
    "channel": "tui",
    "dev_mode": False,
    "cmd": ["python3", "-m", "agent.autonomous", "--profile", "analyst"],
    "log_path": str((log_dir / f"{task_id}.log").resolve()),
    "operator_inbox_path": str(operator_path),
    "approval_decisions_path": None,
    "owner_lease_path": str(owner_lease_path),
    "owner_lease_device": owner_lease_stat.st_dev,
    "owner_lease_inode": owner_lease_stat.st_ino,
    "control_authority": control_authority.receipt(),
    "started_at": 100.0,
    "state": "completed",
    "exit_code": 0,
    "error": None,
    "terminal_reason": None,
    "completed_at": 125.0,
    "resumed_from": None,
    "resumed_as": [],
    "capability_bind": default_bind.to_json(),
  }
  manifest.update(overrides)
  # The gateway's writer stores owner_user_id beside user_id on every run.
  manifest.setdefault("owner_user_id", manifest["user_id"])
  if "admitted_skill_execution_limits" not in overrides:
    manifest["admitted_skill_execution_limits"] = (
      {"max_tokens": None}
      if manifest.get("mode") == "skill"
      else None
    )
  store_run_manifest(log_dir, manifest)
  return manifest
