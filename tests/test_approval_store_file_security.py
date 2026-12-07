from __future__ import annotations
from agent_gateway.registry_scope import RegistryScope

import asyncio
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import sqlite3
import stat
from threading import Barrier, Event, get_ident
from typing import Any

from agent_workflow_contracts import models as workflow_models

import pytest

from agent_gateway import approval_store_rows
from agent_gateway.approval_policy import (
  ApprovalRequest,
  ApprovalState,
  ApprovalVote,
  RunContext,
  build_approval_request,
  sha256_args,
  utc_now,
)
from agent_gateway.approval_store import (
  ApprovalExecutableBindingError,
  ExecutableApprovalBinding,
  PolicyGenerationMismatch,
  RootTurnRecordError,
  SQLiteApprovalStore,
  verify_policy_generation,
)
from agent_gateway.approvals import _approval_request_to_dict
from agent_gateway.tool_policy_registry import PreparedToolCall


def test_approval_store_creates_private_inode_and_sidecars(
  tmp_path: Path,
) -> None:
  path = tmp_path / "approvals.sqlite3"

  prior_umask = os.umask(0o022)
  try:
    store = SQLiteApprovalStore(path)
  finally:
    os.umask(prior_umask)

  file_stat = path.stat()
  assert stat.S_IMODE(file_stat.st_mode) == 0o600
  assert file_stat.st_uid == os.geteuid()
  assert file_stat.st_nlink == 1

  with store._connection():
    for suffix in ("-wal", "-shm"):
      sidecar_stat = Path(f"{path}{suffix}").stat()
      assert stat.S_IMODE(sidecar_stat.st_mode) == 0o600
      assert sidecar_stat.st_uid == os.geteuid()
      assert sidecar_stat.st_nlink == 1


def test_approval_store_rejects_bound_inode_replacement(
  tmp_path: Path,
) -> None:
  path = tmp_path / "approvals.sqlite3"
  store = SQLiteApprovalStore(path)
  original = path.stat()
  os.rename(path, tmp_path / "approvals.original.sqlite3")
  replacement_fd = os.open(
    path,
    os.O_RDWR | os.O_CREAT | os.O_EXCL,
    0o600,
  )
  os.close(replacement_fd)

  with pytest.raises(RuntimeError), store._connection():
    pass

  assert path.stat().st_ino != original.st_ino


def test_signed_approval_store_rejects_permission_drift(
  tmp_path: Path,
) -> None:
  path = tmp_path / "approvals.sqlite3"
  SQLiteApprovalStore(path)
  identity = path.stat()
  path.chmod(0o640)

  with pytest.raises(RuntimeError, match="permissions"):
    SQLiteApprovalStore(
      path,
      expected_device=identity.st_dev,
      expected_inode=identity.st_ino,
    )


def test_approval_store_rejects_writable_parent(
  tmp_path: Path,
) -> None:
  parent = tmp_path / "unsafe"
  parent.mkdir(mode=0o700)
  parent.chmod(0o777)

  with pytest.raises(RuntimeError, match="parent"):
    SQLiteApprovalStore(parent / "approvals.sqlite3")


def test_approval_store_rejects_missing_parent_without_creating_it(
  tmp_path: Path,
) -> None:
  parent = tmp_path / "missing"

  with pytest.raises(RuntimeError, match="parent is unavailable"):
    SQLiteApprovalStore(parent / "approvals.sqlite3")

  assert not parent.exists()


def test_approval_store_rejects_sidecar_symlink(
  tmp_path: Path,
) -> None:
  path = tmp_path / "approvals.sqlite3"
  target = tmp_path / "target"
  target.write_bytes(b"")
  Path(f"{path}-wal").symlink_to(target)

  with pytest.raises(RuntimeError, match="unavailable"):
    SQLiteApprovalStore(path)


def _binding_arguments(
  request: ApprovalRequest,
  prepared: PreparedToolCall,
) -> dict[str, Any]:
  return {
    "approval_id": request.approval_id,
    "job_id": "job-original",
    "tool_call_id": request.tool_call_id,
    "nonce": "nonce-original",
    "tenant_storage_id": "alice",
    "tool_name": request.tool_name,
    "prepared_call": prepared,
    "dispatch_context": {
      "registry_scope": {"scope_type": "run", "scope_id": "test-run", "store_dir": "/tmp/test-store"},
      "skill_run_id": "skill-original",
      "step_id": "step-original",
      "workspace_dir": "/workspace/original",
      "batch_id": "batch-original",
      "call_index": 2,
      "capture_readable_resource_snapshot": True,
      "allow_uncertain_mcp_replay": False,
    },
    "credential_generation_ref": "grant-generation-original",
  }


async def _persist_binding(
  store: SQLiteApprovalStore,
) -> tuple[ApprovalRequest, PreparedToolCall]:
  prepared = PreparedToolCall(
    prepared_input={
      "token": "secret-original-operand",
      "orders": [{"ticker": "AAPL", "quantity": 3}],
    },
    exact_backend="remote",
  )
  request = build_approval_request(
    tool_call_id="call-original",
    tool_name="registered_write",
    tool_class="external_write",
    tool_args_redacted={
      "token": "[REDACTED]",
      "orders": [{"ticker": "AAPL", "quantity": 3}],
    },
    args_hash=sha256_args(prepared.materialize_input()),
    run_context=RunContext(
      user_id="alice",
      request_id="request-original",
      session_id="session-original",
      run_id="run-original",
      tenant_id="tenant-public-id",
      registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store'),
    ),
    state="pending_user",
  )
  await store.create(request)
  await store.record_executable_binding(**_binding_arguments(request, prepared))
  return request, prepared


def test_last_connection_close_cannot_unlink_sidecars_during_secure_preflight(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  path = tmp_path / "approvals.sqlite3"
  first = SQLiteApprovalStore(path)
  request, _ = asyncio.run(_persist_binding(first))
  second = SQLiteApprovalStore(path)
  ready = Event()
  start_close = Event()
  close_observed = Event()
  closing_thread = 0
  opening_thread = 0
  real_open = os.open
  real_flock = fcntl.flock

  def observe_flock(fd: int, operation: int) -> None:
    if (
      get_ident() == closing_thread
      and operation == fcntl.LOCK_EX
      and start_close.is_set()
    ):
      close_observed.set()
    real_flock(fd, operation)

  def pause_existing_wal(
    filename: str | os.PathLike[str],
    flags: int,
    mode: int = 0o777,
    *,
    dir_fd: int | None = None,
  ) -> int:
    try:
      return real_open(filename, flags, mode, dir_fd=dir_fd)
    except FileExistsError:
      if (
        get_ident() == opening_thread
        and os.fspath(filename) == f"{path.name}-wal"
        and flags & os.O_EXCL
      ):
        # Stop at the real existing-WAL preflight, then let the other real
        # connection try its last close. Only production custody can defer it.
        start_close.set()
        assert close_observed.wait(timeout=10)
      raise

  def close_first() -> None:
    nonlocal closing_thread
    closing_thread = get_ident()
    with first._connection() as conn:
      assert conn.execute(
        "SELECT state FROM approval_requests WHERE approval_id = ?",
        (request.approval_id,),
      ).fetchone()[0] == "pending_user"
      ready.set()
      assert start_close.wait(timeout=10)
    # Without custody, this signal follows SQLite's actual WAL/SHM unlink.
    close_observed.set()

  def open_second() -> str:
    nonlocal opening_thread
    opening_thread = get_ident()
    assert ready.wait(timeout=10)
    with second._connection() as conn:
      return str(conn.execute(
        "SELECT state FROM approval_requests WHERE approval_id = ?",
        (request.approval_id,),
      ).fetchone()[0])

  monkeypatch.setattr(os, "open", pause_existing_wal)
  monkeypatch.setattr(fcntl, "flock", observe_flock)
  with ThreadPoolExecutor(max_workers=2) as pool:
    closing = pool.submit(close_first)
    opening = pool.submit(open_second)
    assert opening.result(timeout=15) == "pending_user"
    closing.result(timeout=15)


def test_private_binding_cold_reopen_preserves_secret_and_current_decision(
  tmp_path: Path,
) -> None:
  async def case() -> None:
    path = tmp_path / "approvals.sqlite3"
    request, prepared = await _persist_binding(SQLiteApprovalStore(path))
    reopened = SQLiteApprovalStore(path)
    binding, pending = await reopened._read_executable_binding_for_executor(approval_id=request.approval_id, job_id="job-original",
    tool_call_id=request.tool_call_id,
    nonce="nonce-original",
    tenant_storage_id="alice",)
    assert pending.state == "pending_user"
    assert pending.decision is None
    await reopened.record_vote(
      request.approval_id,
      ApprovalVote(
        vote_id="vote-original",
        approval_id=request.approval_id,
        decider_id="alice",
        decider_role=None,
        decision="approved",
        decision_reason=None,
        decided_at=utc_now(),
        decider_signed_in=True,
      ),
    )
    binding, approved = await SQLiteApprovalStore(
      path,
    )._read_executable_binding_for_executor(approval_id=request.approval_id, job_id="job-original",
    tool_call_id=request.tool_call_id,
    nonce="nonce-original",
    tenant_storage_id="alice",)
    executable = PreparedToolCall(
      prepared_input=binding.prepared_input,
      exact_backend=binding.exact_backend,
    )
    assert executable.materialize_input() == prepared.materialize_input()
    assert executable.exact_backend == "remote"
    assert binding.credential_generation_ref == "grant-generation-original"
    assert binding.dispatch_context == _binding_arguments(
      request, prepared,
    )["dispatch_context"]
    assert approved.approval_id == request.approval_id
    assert approved.state == "approved"
    assert approved.decision == "approved"
    assert approved.state_version == pending.state_version + 1
    with pytest.raises(TypeError):
      binding.prepared_input["token"] = "replacement"  # type: ignore[index]
    with pytest.raises(TypeError):
      binding.dispatch_context["step_id"] = "replacement"  # type: ignore[index]
    detached = executable.materialize_input()
    detached["token"] = "replacement"
    assert executable.materialize_input()["token"] == "secret-original-operand"

    for public in (
      await reopened.get(request.approval_id),
      await reopened.get_for_run(
        request.approval_id,
        owner_user_id=request.user_id,
        request_id=request.request_id,
      ),
    ):
      assert public is not None
      projection = _approval_request_to_dict(public)
      assert projection["tool_args_redacted"]["token"] == "[REDACTED]"
      serialized = json.dumps(projection)
      assert "secret-original-operand" not in serialized
      assert "grant-generation-original" not in serialized
      assert "/workspace/original" not in serialized
    assert "secret-original-operand" not in repr(binding)
    assert "secret-original-operand" not in str(binding)

  asyncio.run(case())


@pytest.mark.parametrize(
  ("scope", "code"),
  [
    ({"nonce": "nonce-other"}, "nonce_mismatch"),
    ({"tenant_storage_id": "bob"}, "tenant_mismatch"),
    ({"job_id": "job-other"}, "call_identity_mismatch"),
    ({"tool_call_id": "call-other"}, "call_identity_mismatch"),
  ],
)
def test_private_binding_checks_scope_before_decoding_operands(
  tmp_path: Path,
  scope: dict[str, str],
  code: str,
) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    request, _ = await _persist_binding(store)
    with store._connection() as conn:
      conn.execute(
        """
        UPDATE approval_executable_bindings SET prepared_input_json = ?
        WHERE approval_id = ?
        """,
        ("invalid JSON secret-original-operand", request.approval_id),
      )
    lookup = {
      "job_id": "job-original",
      "tool_call_id": request.tool_call_id,
      "nonce": "nonce-original",
      "tenant_storage_id": "alice",
      **scope,
    }
    with pytest.raises(ApprovalExecutableBindingError) as error:
      await store._read_executable_binding_for_executor(approval_id=request.approval_id, **lookup)
    assert error.value.code == code
    assert "secret-original-operand" not in str(error.value)
    assert "secret-original-operand" not in repr(error.value)

  asyncio.run(case())


@pytest.mark.parametrize(
  ("field", "replacement", "code"),
  [
    ("nonce", "nonce-other", "nonce_mismatch"),
    ("tenant_storage_id", "bob", "tenant_mismatch"),
    ("job_id", "job-other", "call_identity_mismatch"),
    ("tool_call_id", "call-other", "call_identity_mismatch"),
    (
      "prepared_call",
      PreparedToolCall({"token": "different-secret"}, exact_backend="remote"),
      "operand_mismatch",
    ),
    (
      "prepared_call",
      PreparedToolCall(
        {"token": "secret-original-operand", "orders": [{"ticker": "AAPL", "quantity": 3}]},
        exact_backend="local",
      ),
      "operand_mismatch",
    ),
    ("credential_generation_ref", "grant-generation-other", "operand_mismatch"),
    (
      "dispatch_context",
      {
        "step_id": "step-other",
        "registry_scope": {"scope_type": "run", "scope_id": "test-run", "store_dir": "/tmp/test-store"},
      },
      "operand_mismatch",
    ),
  ],
)
def test_private_binding_contradiction_does_not_replace_original(
  tmp_path: Path,
  field: str,
  replacement: object,
  code: str,
) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    request, prepared = await _persist_binding(store)
    arguments = _binding_arguments(request, prepared)
    await store.record_executable_binding(**arguments)
    with pytest.raises(ApprovalExecutableBindingError) as error:
      await store.record_executable_binding(**{**arguments, field: replacement})
    assert error.value.code == code
    binding, current = await store._read_executable_binding_for_executor(approval_id=request.approval_id, job_id="job-original",
    tool_call_id=request.tool_call_id,
    nonce="nonce-original",
    tenant_storage_id="alice",)
    assert PreparedToolCall(binding.prepared_input).materialize_input() == prepared.materialize_input()
    assert binding.exact_backend == "remote"
    assert binding.credential_generation_ref == "grant-generation-original"
    assert current.state == "pending_user"
    assert "secret-original-operand" not in str(error.value)
    assert "different-secret" not in str(error.value)

  asyncio.run(case())


@pytest.mark.parametrize(
  ("column", "replacement"),
  [
    ("prepared_input_json", '{"token":"different-secret"}'),
    (
      "dispatch_context_json",
      '{"step_id":"step-other","registry_scope":{"scope_type":"run","scope_id":"test-run","store_dir":"/tmp/test-store"}}',
    ),
    ("nonce", "nonce-corrupted"),
  ],
)
def test_private_binding_detects_operand_or_identity_corruption(
  tmp_path: Path,
  column: str,
  replacement: str,
) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    request, prepared = await _persist_binding(store)
    with store._connection() as conn:
      conn.execute(
        f"UPDATE approval_executable_bindings SET {column} = ? WHERE approval_id = ?",
        (replacement, request.approval_id),
      )
    with pytest.raises(ApprovalExecutableBindingError) as error:
      await store._read_executable_binding_for_executor(approval_id=request.approval_id, job_id="job-original",
      tool_call_id=request.tool_call_id,
      nonce="nonce-corrupted" if column == "nonce" else "nonce-original",
      tenant_storage_id="alice",)
    assert error.value.code == "operand_mismatch"
    assert "different-secret" not in str(error.value)
    assert "secret-original-operand" not in str(error.value)
    with pytest.raises(ApprovalExecutableBindingError) as replay:
      await store.record_executable_binding(**_binding_arguments(request, prepared))
    assert replay.value.code == (
      "nonce_mismatch" if column == "nonce" else "operand_mismatch"
    )

  asyncio.run(case())


def test_bound_approval_arguments_cannot_change_after_binding(
  tmp_path: Path,
) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    request, _ = await _persist_binding(store)
    with pytest.raises(ApprovalExecutableBindingError) as error:
      await store.update_request(
        replace(
          request,
          args_hash="changed-operand-hash",
          tool_args_redacted={"token": "[CHANGED]"},
        ),
      )
    assert error.value.code == "operand_mismatch"
    public = await store.get(request.approval_id)
    assert public is not None
    assert public.args_hash == request.args_hash
    assert public.tool_args_redacted == request.tool_args_redacted

  asyncio.run(case())


def test_first_private_binding_cannot_reassign_approval_tenant(
  tmp_path: Path,
) -> None:
  async def case() -> None:
    original = SQLiteApprovalStore(tmp_path / "original.sqlite3")
    request, prepared = await _persist_binding(original)
    store = SQLiteApprovalStore(tmp_path / "reopened-copy.sqlite3")
    await store.create(request)
    arguments = _binding_arguments(request, prepared)
    with pytest.raises(ApprovalExecutableBindingError) as error:
      await store.record_executable_binding(
        **{**arguments, "tenant_storage_id": "bob"},
      )
    assert error.value.code == "tenant_mismatch"
    with pytest.raises(ApprovalExecutableBindingError) as missing:
      await store._read_executable_binding_for_executor(approval_id=request.approval_id, job_id="job-original",
      tool_call_id=request.tool_call_id,
      nonce="nonce-original",
      tenant_storage_id="bob",)
    assert missing.value.code == "missing_binding"
    await store.record_executable_binding(**arguments)
    binding, _ = await store._read_executable_binding_for_executor(approval_id=request.approval_id, job_id="job-original",
    tool_call_id=request.tool_call_id,
    nonce="nonce-original",
    tenant_storage_id="alice",)
    assert binding.prepared_input["token"] == "secret-original-operand"

  asyncio.run(case())


def test_private_bindings_keep_distinct_approval_identities(
  tmp_path: Path,
) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    request, prepared = await _persist_binding(store)
    other = replace(
      request,
      approval_id="approval-other",
      approval_chain_id="approval-other",
    )
    await store.create(other)
    await store.record_executable_binding(**{
      **_binding_arguments(other, prepared), "nonce": "nonce-other",
    })
    second, _ = await store._read_executable_binding_for_executor(
      approval_id=other.approval_id, job_id="job-original",
      tool_call_id=other.tool_call_id, nonce="nonce-other", tenant_storage_id="alice",
    )
    assert second.approval_id == other.approval_id
    binding, decision = await store._read_executable_binding_for_executor(approval_id=request.approval_id, job_id="job-original",
    tool_call_id=request.tool_call_id,
    nonce="nonce-original",
    tenant_storage_id="alice",)
    assert binding.approval_id == request.approval_id
    assert decision.approval_id == request.approval_id
    assert binding.prepared_input["token"] == "secret-original-operand"

  asyncio.run(case())


def _binding_identities(store: SQLiteApprovalStore) -> list[tuple[str, str, str, str]]:
  with store._connection() as conn:
    return [
      (row["approval_id"], row["job_id"], row["tool_call_id"], row["nonce"])
      for row in conn.execute(
        "SELECT approval_id, job_id, tool_call_id, nonce FROM approval_executable_bindings",
      )
    ]


@pytest.mark.parametrize(
  ("field", "value", "code"),
  [
    ("job_id", "job-successor", "call_identity_mismatch"),
    ("tool_call_id", "call-pending", "call_identity_mismatch"),
    (
      "prepared_call",
      PreparedToolCall({"token": "different-secret"}, exact_backend="remote"),
      "operand_mismatch",
    ),
    ("credential_generation_ref", "grant-generation-other", "operand_mismatch"),
    ("dispatch_context", {"different": True}, "operand_mismatch"),
  ],
)
def test_park_binding_cannot_rewrite_the_same_ask(
  tmp_path: Path, field: str, value: Any, code: str,
) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    request, prepared = await _persist_binding(store)
    with pytest.raises(ApprovalExecutableBindingError) as error:
      await store.park_executable_binding(**{
        **_binding_arguments(request, prepared), field: value,
      })
    assert error.value.code == code
    assert await store.get(request.approval_id) == request
    assert _binding_identities(store) == [
      (request.approval_id, "job-original", request.tool_call_id, "nonce-original"),
    ]

  asyncio.run(case())


def test_park_binding_of_a_pending_ask_keeps_its_stored_nonce(tmp_path: Path) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    request, prepared = await _persist_binding(store)
    arguments = _binding_arguments(request, prepared)
    published = await store.park_executable_binding(**{
      **arguments,
      "nonce": "nonce-fresh",
      "dispatch_context": {**arguments["dispatch_context"], "call_index": 7},
    })
    assert published == "nonce-original"
    assert _binding_identities(store) == [
      (request.approval_id, "job-original", request.tool_call_id, "nonce-original"),
    ]
    binding, _decision = await store._read_executable_binding_for_executor(
      approval_id=request.approval_id, job_id="job-original",
      tool_call_id=request.tool_call_id, nonce="nonce-original", tenant_storage_id="alice",
    )
    assert binding.dispatch_context["call_index"] == 7
    assert binding.prepared_input["token"] == "secret-original-operand"

  asyncio.run(case())


@pytest.mark.parametrize("settled", ["approved", "claimed"])
def test_park_binding_never_moves_a_decided_or_claimed_call(
  tmp_path: Path,
  settled: str,
) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    request, prepared = await _persist_binding(store)
    if settled == "approved":
      await store.transition_state(
        request.approval_id, "approved", expected_state_version=request.state_version,
      )
    else:
      with store._connection() as conn:
        conn.execute(
          "UPDATE approval_executable_bindings SET execution_state = 'claimed'",
        )
    with pytest.raises(ApprovalExecutableBindingError) as error:
      await store.park_executable_binding(**{
        **_binding_arguments(request, prepared),
        "tool_call_id": "call-pending",
        "nonce": "nonce-repark",
      })
    assert error.value.code == "call_identity_mismatch"
    assert _binding_identities(store) == [
      (request.approval_id, "job-original", "call-original", "nonce-original"),
    ]
    current = await store.get(request.approval_id)
    assert current is not None and current.tool_call_id == "call-original"

  asyncio.run(case())


@pytest.mark.parametrize("holder_state", ["denied", "auto_denied", "expired", "pending_user", "approved"])
def test_park_binding_preserves_another_ask_even_with_the_same_provider_id(
  tmp_path: Path, holder_state: ApprovalState,
) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    holder, prepared = await _persist_binding(store)
    if holder_state != "pending_user":
      await store.transition_state(
        holder.approval_id, holder_state, expected_state_version=holder.state_version,
      )
    original = await store.get(holder.approval_id)
    with store._connection() as conn:
      original_binding = dict(conn.execute(
        "SELECT * FROM approval_executable_bindings WHERE approval_id = ?", (holder.approval_id,),
      ).fetchone())
    repark = replace(holder, approval_id="approval-repark", approval_chain_id="approval-repark")
    await store.create(repark)
    assert await store.park_executable_binding(**{
      **_binding_arguments(repark, prepared), "nonce": "nonce-repark",
    }) == "nonce-repark"
    assert await store.get(holder.approval_id) == original
    with store._connection() as conn:
      assert dict(conn.execute(
        "SELECT * FROM approval_executable_bindings WHERE approval_id = ?", (holder.approval_id,),
      ).fetchone()) == original_binding
    binding, decision = await store._read_executable_binding_for_executor(
      approval_id=repark.approval_id, job_id="job-original",
      tool_call_id=holder.tool_call_id, nonce="nonce-repark", tenant_storage_id="alice",
    )
    assert binding.approval_id == decision.approval_id == repark.approval_id
    assert decision.state == "pending_user"

  asyncio.run(case())


def test_list_job_approvals_lists_open_requests_and_bound_expired_ones_with_their_locator(
  tmp_path: Path,
) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    bound, prepared = await _persist_binding(store)
    for approval_id, state in (
      ("approval-open", "created"), ("approval-expired", "expired"), ("approval-denied", "denied"),
    ):
      await store.create(replace(
        bound, approval_id=approval_id, tool_call_id=f"call-{approval_id}",
        approval_chain_id=approval_id, state=state,
      ))
    about = frozenset({"job-original"})

    def read(rows):
      return [(request.approval_id, request.state, locator.job_id) for request, locator in rows]

    listed = await store.list_job_approvals(tenant_storage_id="alice", job_ids=about)
    assert sorted(read(listed)) == sorted([
      (bound.approval_id, "pending_user", "job-original"), ("approval-open", "created", None),
    ])
    assert [request.approval_id for request, _ in listed] == sorted(
      request.approval_id for request, _ in listed
    )
    await store.transition_state(
      bound.approval_id, "expired", expected_state_version=bound.state_version,
    )
    assert sorted(read(await store.list_job_approvals(tenant_storage_id="alice", job_ids=about))) == sorted([
      (bound.approval_id, "expired", "job-original"), ("approval-open", "created", None),
    ])
    assert await store.list_job_approvals(tenant_storage_id="bob", job_ids=frozenset()) == []
    # Another tenant's binding that names a job the reader asks about refuses; no row crosses.
    foreign = replace(
      bound, approval_id="approval-bob", tool_call_id="call-bob", approval_chain_id="approval-bob",
      user_id="bob", state="pending_user",
    )
    await store.create(foreign)
    await store.record_executable_binding(**{
      **_binding_arguments(foreign, prepared), "tenant_storage_id": "bob", "nonce": "nonce-bob",
    })
    with pytest.raises(ApprovalExecutableBindingError) as refused:
      await store.list_job_approvals(tenant_storage_id="alice", job_ids=about)
    assert refused.value.code == "tenant_mismatch"
    assert sorted(read(await store.list_job_approvals(tenant_storage_id="alice", job_ids=frozenset()))) == sorted([
      (bound.approval_id, "expired", "job-original"), ("approval-open", "created", None),
    ])

  asyncio.run(case())


async def _approved_executable_binding(
  store: SQLiteApprovalStore,
) -> tuple[ExecutableApprovalBinding, ApprovalRequest]:
  request, _ = await _persist_binding(store)
  await store.record_vote(
    request.approval_id,
    ApprovalVote(
      vote_id="vote-original",
      approval_id=request.approval_id,
      decider_id="alice",
      decider_role=None,
      decision="approved",
      decision_reason=None,
      decided_at=utc_now(),
      decider_signed_in=True,
    ),
  )
  return await store._read_executable_binding_for_executor(approval_id=request.approval_id, job_id="job-original",
  tool_call_id=request.tool_call_id,
  nonce="nonce-original",
  tenant_storage_id="alice",)


def test_original_call_claim_is_atomic_across_independent_store_connections(
  tmp_path: Path,
) -> None:
  path = tmp_path / "approvals.sqlite3"
  first = SQLiteApprovalStore(path)
  binding, decision = asyncio.run(_approved_executable_binding(first))
  second = SQLiteApprovalStore(path)
  barrier = Barrier(2)

  def claim(store: SQLiteApprovalStore, token: str) -> str:
    barrier.wait()
    try:
      result = asyncio.run(store._claim_executable_binding_for_executor(
        binding=binding,
        decision_state_version=decision.state_version,
        claim_token=token,
      ))
    except ApprovalExecutableBindingError as error:
      return error.code
    assert result is None
    return token

  with ThreadPoolExecutor(max_workers=2) as pool:
    futures = [
      pool.submit(claim, first, "token-first"),
      pool.submit(claim, second, "token-second"),
    ]
    outcomes = [future.result() for future in futures]
  winners = [
    outcome for outcome in outcomes
    if outcome in {"token-first", "token-second"}
  ]
  assert len(winners) == 1
  assert outcomes.count("execution_outcome_unknown") == 1
  known_result = ({"committed": True, "secret": "secret-returned-result"}, None)
  asyncio.run(first._complete_executable_binding_for_executor(
    binding=binding,
    decision_state_version=decision.state_version,
    claim_token=winners[0],
    tool_result=known_result,
  ))
  replay = asyncio.run(SQLiteApprovalStore(path)._claim_executable_binding_for_executor(
    binding=binding,
    decision_state_version=decision.state_version,
    claim_token="token-later",
  ))
  assert replay == known_result


def test_claim_without_returned_result_stays_unknown_after_cold_reopen(
  tmp_path: Path,
) -> None:
  async def case() -> None:
    path = tmp_path / "approvals.sqlite3"
    store = SQLiteApprovalStore(path)
    binding, decision = await _approved_executable_binding(store)
    assert await store._read_completed_executable_result_for_executor(
      binding=binding,
    ) is None
    assert await store._claim_executable_binding_for_executor(
      binding=binding,
      decision_state_version=decision.state_version,
      claim_token="token-original",
    ) is None
    reopened = SQLiteApprovalStore(path)
    with pytest.raises(ApprovalExecutableBindingError) as readonly_error:
      await reopened._read_completed_executable_result_for_executor(
        binding=binding,
      )
    assert readonly_error.value.code == "execution_outcome_unknown"
    for alteration, expected_code in (
      ({"nonce": "nonce-other"}, "nonce_mismatch"),
      ({"tenant_storage_id": "bob"}, "tenant_mismatch"),
      ({"operand_digest": "sha256:corrupted"}, "operand_mismatch"),
    ):
      with pytest.raises(ApprovalExecutableBindingError) as scope_error:
        await reopened._read_completed_executable_result_for_executor(
          binding=replace(binding, **alteration),
        )
      assert scope_error.value.code == expected_code
    for token in ("token-original", "token-after-process-loss"):
      with pytest.raises(ApprovalExecutableBindingError) as error:
        await reopened._claim_executable_binding_for_executor(
          binding=binding,
          decision_state_version=decision.state_version,
          claim_token=token,
        )
      assert error.value.code == "execution_outcome_unknown"
    public = await reopened.get(binding.approval_id)
    assert public is not None
    assert public.state == "approved"
    assert public.state_version == decision.state_version

  asyncio.run(case())


@pytest.mark.parametrize(
  "tool_result",
  [
    ({"secret": "secret-returned-result", "rows": [1, 2]}, None),
    (
      None,
      {
        "code": "trade_preview_stale",
        "next_call": {"tool": "preview_trade", "arguments": {"ticker": "AAPL"}},
      },
    ),
    (None, None),
  ],
)
def test_completed_original_attempt_cold_replays_exact_private_tool_result(
  tmp_path: Path,
  tool_result: tuple[Any, dict[str, Any] | None],
) -> None:
  async def case() -> None:
    path = tmp_path / "approvals.sqlite3"
    store = SQLiteApprovalStore(path)
    binding, decision = await _approved_executable_binding(store)
    assert await store._read_completed_executable_result_for_executor(
      binding=binding,
    ) is None
    assert await store._read_completed_executable_result_for_executor(
      binding=binding,
    ) is None
    assert await store._claim_executable_binding_for_executor(
      binding=binding,
      decision_state_version=decision.state_version,
      claim_token="token-original",
    ) is None
    await store._complete_executable_binding_for_executor(
      binding=binding,
      decision_state_version=decision.state_version,
      claim_token="token-original",
      tool_result=tool_result,
    )
    reopened = SQLiteApprovalStore(path)
    assert await reopened._read_completed_executable_result_for_executor(
      binding=binding,
    ) == tool_result
    assert await reopened._claim_executable_binding_for_executor(
      binding=binding,
      decision_state_version=decision.state_version,
      claim_token="token-next",
    ) == tool_result
    await reopened._complete_executable_binding_for_executor(
      binding=binding,
      decision_state_version=decision.state_version,
      claim_token="token-original",
      tool_result=tool_result,
    )
    public = await reopened.get(binding.approval_id)
    assert public is not None
    assert public.state == "approved"
    assert public.state_version == decision.state_version
    projection = _approval_request_to_dict(public)
    assert "secret-returned-result" not in json.dumps(projection)
    assert "execution_result_json" not in projection
    assert "execution_claim_token" not in projection

  asyncio.run(case())


def test_pending_and_stale_decision_claims_do_not_burn_original_attempt(
  tmp_path: Path,
) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    request, _ = await _persist_binding(store)
    binding, pending = await store._read_executable_binding_for_executor(approval_id=request.approval_id, job_id="job-original",
    tool_call_id=request.tool_call_id,
    nonce="nonce-original",
    tenant_storage_id="alice",)
    with pytest.raises(ApprovalExecutableBindingError) as pending_error:
      await store._claim_executable_binding_for_executor(
        binding=binding,
        decision_state_version=pending.state_version,
        claim_token="token-pending",
      )
    assert pending_error.value.code == "decision_mismatch"
    approved = await store.record_vote(
      request.approval_id,
      ApprovalVote(
        vote_id="vote-original",
        approval_id=request.approval_id,
        decider_id="alice",
        decider_role=None,
        decision="approved",
        decision_reason=None,
        decided_at=utc_now(),
        decider_signed_in=True,
      ),
    )
    with pytest.raises(ApprovalExecutableBindingError) as stale_error:
      await store._claim_executable_binding_for_executor(
        binding=binding,
        decision_state_version=pending.state_version,
        claim_token="token-stale-decision",
      )
    assert stale_error.value.code == "decision_mismatch"
    assert await store._claim_executable_binding_for_executor(
      binding=binding,
      decision_state_version=approved.state_version,
      claim_token="token-current-decision",
    ) is None

  asyncio.run(case())


@pytest.mark.parametrize(
  ("alteration", "code"),
  [
    ({"nonce": "nonce-other"}, "nonce_mismatch"),
    ({"tenant_storage_id": "bob"}, "tenant_mismatch"),
    ({"credential_generation_ref": "grant-other"}, "operand_mismatch"),
    ({"operand_digest": "sha256:corrupted"}, "operand_mismatch"),
  ],
)
def test_claim_reverifies_original_binding_before_reserving_call(
  tmp_path: Path,
  alteration: dict[str, Any],
  code: str,
) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    binding, decision = await _approved_executable_binding(store)
    with pytest.raises(ApprovalExecutableBindingError) as error:
      await store._claim_executable_binding_for_executor(
        binding=replace(binding, **alteration),
        decision_state_version=decision.state_version,
        claim_token="token-altered",
      )
    assert error.value.code == code
    assert await store._claim_executable_binding_for_executor(
      binding=binding,
      decision_state_version=decision.state_version,
      claim_token="token-original",
    ) is None

  asyncio.run(case())


def test_completion_requires_original_token_and_cannot_replace_returned_result(
  tmp_path: Path,
) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    binding, decision = await _approved_executable_binding(store)
    assert await store._claim_executable_binding_for_executor(
      binding=binding,
      decision_state_version=decision.state_version,
      claim_token="token-original",
    ) is None
    result = ({"secret": "secret-returned-result"}, None)
    with pytest.raises(ApprovalExecutableBindingError) as wrong_token:
      await store._complete_executable_binding_for_executor(
        binding=binding,
        decision_state_version=decision.state_version,
        claim_token="token-other",
        tool_result=result,
      )
    assert wrong_token.value.code == "claim_token_mismatch"
    await store._complete_executable_binding_for_executor(
      binding=binding,
      decision_state_version=decision.state_version,
      claim_token="token-original",
      tool_result=result,
    )
    with pytest.raises(ApprovalExecutableBindingError) as contradiction:
      await store._complete_executable_binding_for_executor(
        binding=binding,
        decision_state_version=decision.state_version,
        claim_token="token-original",
        tool_result=({"secret": "replacement-result"}, None),
      )
    assert contradiction.value.code == "result_mismatch"
    assert await store._claim_executable_binding_for_executor(
      binding=binding,
      decision_state_version=decision.state_version,
      claim_token="token-next",
    ) == result

  asyncio.run(case())


@pytest.mark.parametrize(
  "column",
  [
    "execution_result_json",
    "execution_claim_token",
    "execution_decision_state_version",
  ],
)
def test_completed_result_corruption_never_replays_or_exposes_private_result(
  tmp_path: Path,
  column: str,
) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    binding, decision = await _approved_executable_binding(store)
    assert await store._claim_executable_binding_for_executor(
      binding=binding,
      decision_state_version=decision.state_version,
      claim_token="token-original",
    ) is None
    await store._complete_executable_binding_for_executor(
      binding=binding,
      decision_state_version=decision.state_version,
      claim_token="token-original",
      tool_result=({"secret": "secret-returned-result"}, None),
    )
    replacement = {
      "execution_result_json": '[{"kind":"json","value":{"secret":"corrupted-secret"}},null]',
      "execution_claim_token": "token-corrupted",
      "execution_decision_state_version": decision.state_version + 1,
    }[column]
    with store._connection() as conn:
      conn.execute(
        f"UPDATE approval_executable_bindings SET {column} = ? WHERE approval_id = ?",
        (replacement, binding.approval_id),
      )
    with pytest.raises(ApprovalExecutableBindingError) as error:
      await store._claim_executable_binding_for_executor(
        binding=binding,
        decision_state_version=decision.state_version,
        claim_token="token-next",
      )
    assert error.value.code == "result_mismatch"
    assert "secret-returned-result" not in str(error.value)
    assert "corrupted-secret" not in str(error.value)

  asyncio.run(case())


@pytest.mark.parametrize("as_completion", [False, True])
def test_completed_attempt_preserves_canonical_result_models_and_child_evidence(
  tmp_path: Path,
  as_completion: bool,
) -> None:
  async def case() -> None:
    digest = "sha256:" + "a" * 64
    result = workflow_models.TaskResult(
      task_result_id="result-original",
      logical_task=workflow_models.OrdinaryDelegationTaskRef(
        delegation_id="delegation-original",
        operation=workflow_models.AgentOperationRef(
          namespace="research",
          name="original",
          version="1.0",
          digest=digest,
        ),
      ),
      attempt=workflow_models.AttemptRef(
        attempt_number=1,
        attempt_id="attempt-original",
        physical_task_id="child-original",
      ),
      execution=workflow_models.ExecutionSettlement(
        status="failed", terminal_reason="runtime_error",
      ),
      observation=workflow_models.TaskObservation(
        transcript=workflow_models.TranscriptHandle(
          kind="child_transcript", owner_id="child-original",
        ),
        activity=workflow_models.ActivityHandle(
          kind="child_activity", owner_id="child-original",
        ),
      ),
      provenance=workflow_models.TaskResultProvenance(
        admitted_task_digest=digest,
        model_bind_digest=digest,
        capability_binding_digest=digest,
        tool_grant_digest=digest,
      ),
    )
    value = (
      workflow_models.AgentCompletionEnvelope(
        message_id="message-original",
        task_result_ref=workflow_models.TaskResultRef.from_result(result),
        settlement_projection=workflow_models.SettlementProjection(
          execution_status="failed", terminal_reason="runtime_error",
        ),
        parent_materialization=None,
        child_evidence=workflow_models.ChildEvidenceProjection(
          evidence_tools=("memory_write",),
        ),
        stage_refs={"private_context": "secret-returned-result"},
      )
      if as_completion else result
    )
    path = tmp_path / "approvals.sqlite3"
    store = SQLiteApprovalStore(path)
    binding, decision = await _approved_executable_binding(store)
    assert await store._claim_executable_binding_for_executor(
      binding=binding,
      decision_state_version=decision.state_version,
      claim_token="token-original",
    ) is None
    await store._complete_executable_binding_for_executor(
      binding=binding,
      decision_state_version=decision.state_version,
      claim_token="token-original",
      tool_result=(value, None),
    )
    reopened = SQLiteApprovalStore(path)
    replay = await reopened._claim_executable_binding_for_executor(
      binding=binding,
      decision_state_version=decision.state_version,
      claim_token="token-next",
    )
    assert replay is not None
    assert replay[1] is None
    assert type(replay[0]) is type(value)
    assert replay[0] == value
    if as_completion:
      assert isinstance(replay[0], workflow_models.AgentCompletionEnvelope)
      assert replay[0].child_evidence is not None
      assert replay[0].child_evidence.evidence_tools == ("memory_write",)
      assert replay[0].stage_refs["private_context"] == "secret-returned-result"
    public = await reopened.get(binding.approval_id)
    assert public is not None
    assert "secret-returned-result" not in json.dumps(_approval_request_to_dict(public))

  asyncio.run(case())


def test_claimed_result_completes_after_expiry_clock_without_changing_approval(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  async def case() -> None:
    path = tmp_path / "approvals.sqlite3"
    clock = utc_now()
    def clock_ns() -> int:
      return int(clock.timestamp()) * 1_000_000_000 + clock.microsecond * 1_000
    store = SQLiteApprovalStore(path, clock_ns=clock_ns)
    request, _ = await _persist_binding(store)
    clock = request.requested_at
    monkeypatch.setattr("agent_gateway.approval_policy.utc_now", lambda: clock)
    expires_at = request.requested_at + timedelta(minutes=20)
    await store.transition_state(
      request.approval_id, "pending_user",
      expires_at=expires_at,
      expected_state_version=request.state_version,
    )
    await store.record_vote(
      request.approval_id,
      ApprovalVote(
        vote_id="vote-original",
        approval_id=request.approval_id,
        decider_id="alice",
        decider_role=None,
        decision="approved",
        decision_reason=None,
        decided_at=clock,
        decider_signed_in=True,
      ),
    )
    binding, decision = await store._read_executable_binding_for_executor(approval_id=request.approval_id, job_id="job-original",
    tool_call_id=request.tool_call_id,
    nonce="nonce-original",
    tenant_storage_id="alice",)
    assert decision.expires_at == expires_at
    assert clock < expires_at
    assert await store._claim_executable_binding_for_executor(
      binding=binding,
      decision_state_version=decision.state_version,
      claim_token="token-original",
    ) is None
    # Advance the owners' clock past the recorded expiry: a maintenance pass no
    # longer relabels the row, so the authenticated decision stands and the
    # claimed completion still works.
    clock = expires_at + timedelta(seconds=1)
    await store.maintain_pending()
    still_approved = await store.get(binding.approval_id)
    assert still_approved is not None and still_approved.state == "approved"
    result = ({"committed": True, "secret": "secret-returned-result"}, None)
    await store._complete_executable_binding_for_executor(
      binding=binding,
      decision_state_version=decision.state_version,
      claim_token="token-original",
      tool_result=result,
    )
    reopened = SQLiteApprovalStore(path, clock_ns=clock_ns)
    assert await reopened._read_completed_executable_result_for_executor(
      binding=binding,
    ) == result
    assert await reopened._claim_executable_binding_for_executor(
      binding=binding,
      decision_state_version=decision.state_version,
      claim_token="token-next",
    ) == result
    public = await reopened.get(binding.approval_id)
    assert public is not None
    assert _approval_request_to_dict(public) == _approval_request_to_dict(decision)

  asyncio.run(case())


def test_claimed_outcome_settlement_and_readback_do_not_reauthorize_invocation(
  tmp_path: Path,
) -> None:
  async def case() -> None:
    path = tmp_path / "approvals.sqlite3"
    store = SQLiteApprovalStore(path)
    binding, original_decision = await _approved_executable_binding(store)
    assert await store._claim_executable_binding_for_executor(
      binding=binding,
      decision_state_version=original_decision.state_version,
      claim_token="token-original",
    ) is None
    # This is a real later owner decision, not a clock-manufactured denial.
    later_decision = await store.transition_state(
      binding.approval_id, "denied",
      expected_state_version=original_decision.state_version,
      decider_id="alice",
      decision_reason="Owner changed authorization after invocation began",
    )
    result = ({"committed": True, "secret": "secret-returned-result"}, None)
    with pytest.raises(ApprovalExecutableBindingError) as wrong_version:
      await store._complete_executable_binding_for_executor(
        binding=binding,
        decision_state_version=later_decision.state_version,
        claim_token="token-original",
        tool_result=result,
      )
    assert wrong_version.value.code == "decision_mismatch"
    await store._complete_executable_binding_for_executor(
      binding=binding,
      decision_state_version=original_decision.state_version,
      claim_token="token-original",
      tool_result=result,
    )
    reopened = SQLiteApprovalStore(path)
    assert await reopened._read_completed_executable_result_for_executor(
      binding=binding,
    ) == result
    assert await reopened._claim_executable_binding_for_executor(
      binding=binding,
      decision_state_version=later_decision.state_version,
      claim_token="token-readback",
    ) == result
    public = await reopened.get(binding.approval_id)
    assert public is not None
    assert public.state == "denied"
    assert public.state_version == later_decision.state_version
    assert _approval_request_to_dict(public) == _approval_request_to_dict(later_decision)

  asyncio.run(case())


async def _root_turn_arguments(
  store: SQLiteApprovalStore,
  *,
  turn_id: str = "turn-original",
) -> dict[str, Any]:
  from agent_gateway.single_user_policy import SingleUserApprovalPolicy

  policy = SingleUserApprovalPolicy()
  generation = await store.record_policy_generation(
    policy_id=policy.policy_id,
    policy_version=policy.policy_version,
    policy_bundle_hash=policy.policy_bundle_hash,
  )
  return {
    "job_id": "job-original",
    "turn_id": turn_id,
    "tenant_storage_id": "alice",
    "capability_bind": {
      "model_key": "session.driver",
      "provider": "anthropic",
      "credential_ref": "grant-generation-original",
    },
    "credential_generation_ref": "grant-generation-original",
    "effective_grant": {"tool_ids": ["registered_write"], "withheld_tools": []},
    "research_binding": {"file_id": 12, "revision": "research-original"},
    "selection_snapshot": {"role": "analyst", "effort": "high"},
    "approval_route_kind": "DurableLocalApprovalRoute",
    "policy_generation_ref": generation.generation_ref,
  }


def _open_approval_store_holding_schema(
  path: str,
  reached: Any,
  first_inside: Any,
  release_first: Any,
) -> None:
  real_connect = sqlite3.connect

  class HoldingConnection(sqlite3.Connection):
    _started_schema_transaction = False

    def execute(
      self,
      sql: str,
      parameters: Any = (),
      /,
    ) -> sqlite3.Cursor:
      if sql == "BEGIN IMMEDIATE" and not self._started_schema_transaction:
        self._started_schema_transaction = True
        with reached.get_lock():
          reached.value += 1
          first = reached.value == 1
        if first:
          # Hold the first opener inside its schema transaction.
          first_inside.set()
          if not release_first.wait(20):
            raise TimeoutError("schema holder was never released")
      return super().execute(sql, parameters)

  def connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
    return real_connect(*args, factory=HoldingConnection, **kwargs)

  with pytest.MonkeyPatch.context() as patch:
    patch.setattr(sqlite3, "connect", connect)
    SQLiteApprovalStore(Path(path))


@pytest.mark.parametrize("schema", ["fresh", "pre-provenance", "released"])
def test_concurrent_process_opens_serialize_root_turn_schema_migrations(
  tmp_path: Path,
  schema: str,
) -> None:
  path = tmp_path / "approvals.sqlite3"
  if schema != "fresh":
    store = SQLiteApprovalStore(path)
    with store._connection() as conn:
      conn.execute(
        "ALTER TABLE approval_root_turns DROP COLUMN selection_provenance_json",
      )
      if schema == "released":
        conn.execute(
          "ALTER TABLE approval_root_turns "
          "RENAME COLUMN grant_digest TO grant_routes_digest",
        )
        conn.execute(
          "ALTER TABLE approval_root_turns "
          "ADD COLUMN routes_json TEXT NOT NULL DEFAULT '{}'",
        )
  # This fcntl-backed store is POSIX-only. Fork also avoids pickling pytest's
  # importlib-loaded test module; setup has closed its SQLite connection.
  context = multiprocessing.get_context("fork")
  reached = context.Value("i", 0)
  first_inside = context.Event()
  release_first = context.Event()

  def worker() -> Any:
    return context.Process(
      target=_open_approval_store_holding_schema,
      args=(str(path), reached, first_inside, release_first),
    )

  workers = [worker(), worker()]
  try:
    workers[0].start()
    assert first_inside.wait(20)
    workers[1].start()
    # The second opener waits for the store's custody while the first is in
    # its schema transaction: it never starts one of its own meanwhile.
    workers[1].join(1.0)
    assert workers[1].is_alive()
    assert reached.value == 1
    release_first.set()
    for process in workers:
      process.join(30)
    assert [process.exitcode for process in workers] == [0, 0]
    assert reached.value == 2
  finally:
    release_first.set()
    for process in workers:
      if process.is_alive():
        process.terminate()
      process.join(10)

  async def case() -> None:
    reopened = SQLiteApprovalStore(path)
    arguments = await _root_turn_arguments(reopened)
    await reopened.record_root_turn(**arguments)
    record = await reopened._read_root_turn_for_executor(
      job_id=arguments["job_id"],
      turn_id=arguments["turn_id"],
      tenant_storage_id=arguments["tenant_storage_id"],
    )
    assert record is not None
    assert json.loads(record.effective_grant_json) == arguments["effective_grant"]
    assert record.selection_provenance_json == "null"

  asyncio.run(case())


def test_an_open_past_the_custody_bound_is_a_named_refusal(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  from agent_gateway import approval_store

  path = tmp_path / "approvals.sqlite3"
  store = SQLiteApprovalStore(path)
  monkeypatch.setattr(approval_store, "_CUSTODY_WAIT_SECONDS", 0.05)
  holder = os.open(tmp_path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
  try:
    # Another opener holds the ledger's custody (its schema init, say).
    fcntl.flock(holder, fcntl.LOCK_EX)
    with pytest.raises(approval_store.ApprovalLedgerUnavailable, match="approval ledger busy"):
      with store._connection():
        pass
    with pytest.raises(approval_store.ApprovalLedgerUnavailable, match="approval ledger busy"):
      SQLiteApprovalStore(path)
  finally:
    os.close(holder)
  with store._connection() as conn:
    assert conn.execute("SELECT count(*) FROM approval_requests").fetchone()[0] == 0


def test_an_open_against_a_writer_held_past_sqlites_wait_is_a_named_refusal(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  from agent_gateway import approval_store

  path = tmp_path / "approvals.sqlite3"
  store = SQLiteApprovalStore(path)
  monkeypatch.setattr(approval_store, "_SQLITE_BUSY_TIMEOUT_SECONDS", 0.05)
  with store._connection() as writer:
    # Another opener's write transaction, held outside the custody lock.
    writer.execute("BEGIN IMMEDIATE")
    with pytest.raises(approval_store.ApprovalLedgerUnavailable, match="approval ledger busy"):
      SQLiteApprovalStore(path)
    writer.execute("ROLLBACK")
  with store._connection() as conn:
    assert conn.execute("SELECT count(*) FROM approval_requests").fetchone()[0] == 0


def test_an_ordinary_operation_on_a_busy_ledger_is_the_typed_retryable_refusal(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  from agent_gateway import approval_store

  path = tmp_path / "approvals.sqlite3"
  store = SQLiteApprovalStore(path)
  monkeypatch.setattr(approval_store, "_SQLITE_BUSY_TIMEOUT_SECONDS", 0.05)
  request = build_approval_request(
    tool_call_id="call-busy-1",
    tool_name="file_write",
    tool_class="external_write",
    tool_args_redacted={"path": "report.xlsx"},
    args_hash=sha256_args({"path": "report.xlsx"}),
    run_context=RunContext(
      user_id="alice",
      request_id="req-busy",
      session_id="sess-busy",
      run_id="run-busy",
      tenant_id="tenant-1",
      registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store'),
    ),
    state="pending_user",
  )

  async def case() -> None:
    # Another connection holds the ledger's write lock, outside the store.
    holder = sqlite3.connect(path, isolation_level=None)
    try:
      holder.execute("BEGIN IMMEDIATE")
      for refused in (
        store.autonomous_approval_delivery_high_water(),
        store.create(request),
      ):
        with pytest.raises(
          approval_store.ApprovalLedgerUnavailable, match="approval ledger busy",
        ) as raised:
          await refused
        assert raised.value.retryable is True
        assert isinstance(raised.value.__cause__, sqlite3.OperationalError)
    finally:
      holder.close()
    # The refusal was not a failure of the ledger: the same calls succeed once it is free.
    assert await store.autonomous_approval_delivery_high_water() == 0
    await store.create(request)
    stored = await store.get(request.approval_id)
    assert stored is not None and stored.approval_id == request.approval_id

  asyncio.run(case())


def test_a_ledger_refusal_that_is_not_busy_is_not_retryable(tmp_path: Path) -> None:
  from agent_gateway import approval_store

  path = tmp_path / "approvals.sqlite3"
  store = SQLiteApprovalStore(path)
  path.rename(tmp_path / "moved.sqlite3")
  with pytest.raises(approval_store.ApprovalLedgerUnavailable) as raised:
    with store._connection():
      pass
  assert raised.value.retryable is False


@pytest.mark.parametrize(
  ("with_row", "tampered", "future_shape_digest"),
  [(False, False, False), (True, False, False), (True, True, False), (True, False, True)],
  ids=["empty", "untampered", "expanded-grant", "future-shape-digest"],
)
def test_released_root_turn_schema_migrates_and_accepts_new_records(
  tmp_path: Path,
  with_row: bool,
  tampered: bool,
  future_shape_digest: bool,
) -> None:
  from agent_gateway.approval_store import RootTurnRecordError, _root_turn_snapshot_digest
  from agent_gateway import approval_store_rows

  async def case() -> None:
    path = tmp_path / "released.sqlite3"
    store = SQLiteApprovalStore(path)
    arguments = await _root_turn_arguments(store)
    request, _ = await _persist_binding(store)
    # The root table shipped in ai-agent-gateway 0.23.1 (2ab1eb1ed9c5).
    with store._connection() as conn:
      conn.execute("DROP TABLE approval_root_turns")
      conn.execute("""
        CREATE TABLE IF NOT EXISTS approval_root_turns (
          job_id TEXT NOT NULL,
          turn_id TEXT NOT NULL,
          tenant_storage_id TEXT NOT NULL,
          capability_bind_json TEXT NOT NULL,
          credential_generation_ref TEXT,
          effective_grant_json TEXT NOT NULL,
          routes_json TEXT NOT NULL,
          grant_routes_digest TEXT NOT NULL,
          research_binding_json TEXT NOT NULL,
          selection_snapshot_json TEXT NOT NULL,
          approval_route_kind TEXT NOT NULL,
          policy_generation_ref TEXT NOT NULL
            REFERENCES approval_policy_generations(generation_ref),
          created_at TEXT NOT NULL,
          snapshot_digest TEXT NOT NULL,
          executable_refs_json TEXT NOT NULL DEFAULT '[]',
          PRIMARY KEY (job_id, turn_id)
        );
      """)
      old_snapshot = {
        key: value for key, value in arguments.items()
        if key not in {
          "capability_bind", "effective_grant", "research_binding", "selection_snapshot",
        }
      }
      for key in (
        "capability_bind", "effective_grant", "research_binding", "selection_snapshot",
      ):
        old_snapshot[f"{key}_json"] = approval_store_rows.identity_json_dumps(
          arguments[key],
        )
      old_snapshot["routes_json"] = '{"registered_write":{"route_kind":"mcp"}}'
      old_snapshot["grant_routes_digest"] = _root_turn_snapshot_digest({
        key: old_snapshot[key] for key in ("effective_grant_json", "routes_json")
      })
      old_snapshot["created_at"] = utc_now().isoformat()
      old_digest = _root_turn_snapshot_digest(old_snapshot)
      retained = {
        **old_snapshot,
        "snapshot_digest": old_digest,
        "executable_refs_json": approval_store_rows.identity_json_dumps([
          {"tool_call_id": request.tool_call_id, "nonce": "nonce-original"},
        ]),
      }
      expanded_grant = {
        "tool_ids": ["registered_write", "another_write"], "withheld_tools": [],
      }
      if with_row:
        conn.execute(
          f"INSERT INTO approval_root_turns ({', '.join(retained)}) "
          f"VALUES ({', '.join(':' + key for key in retained)})",
          retained,
        )
        stored = conn.execute("SELECT * FROM approval_root_turns").fetchone()
        assert stored is not None
        assert stored["snapshot_digest"] == _root_turn_snapshot_digest({
          key: stored[key] for key in stored.keys()
          if key not in {"snapshot_digest", "executable_refs_json"}
        })
        if tampered:
          conn.execute(
            "UPDATE approval_root_turns SET effective_grant_json = ?",
            (approval_store_rows.identity_json_dumps(expanded_grant),),
          )
        if future_shape_digest:
          # A stored value crafted to equal the post-migration shape's digest
          # fails the 0.23.1 check and must not become readable.
          new_shape = {
            key: value for key, value in old_snapshot.items()
            if key not in {"routes_json", "grant_routes_digest"}
          }
          new_shape["grant_digest"] = _root_turn_snapshot_digest({
            "effective_grant_json": new_shape["effective_grant_json"],
          })
          new_shape["selection_provenance_json"] = "null"
          old_digest = _root_turn_snapshot_digest(new_shape)
          conn.execute("UPDATE approval_root_turns SET snapshot_digest = ?", (old_digest,))
      conn.commit()
    unverified = tampered or future_shape_digest
    reopened = SQLiteApprovalStore(path)
    if unverified:
      for reader in (reopened, SQLiteApprovalStore(path)):
        with pytest.raises(RootTurnRecordError) as error:
          await reader._read_root_turn_for_executor(
            job_id=arguments["job_id"], turn_id=arguments["turn_id"],
            tenant_storage_id="alice",
          )
        assert error.value.code == "snapshot_mismatch"
    with reopened._connection() as conn:
      columns = {row["name"] for row in conn.execute("PRAGMA table_info(approval_root_turns)")}
      assert "routes_json" not in columns
      assert "grant_routes_digest" not in columns
      assert "grant_digest" in columns
      assert "selection_provenance_json" in columns
      migrated = conn.execute("SELECT * FROM approval_root_turns").fetchone()
      expected = {
        key: value for key, value in old_snapshot.items()
        if key not in {"routes_json", "grant_routes_digest"}
      }
      if tampered:
        expected["effective_grant_json"] = approval_store_rows.identity_json_dumps(
          expanded_grant,
        )
      expected["grant_digest"] = _root_turn_snapshot_digest({
        "effective_grant_json": expected["effective_grant_json"],
      })
      expected["selection_provenance_json"] = "null"
      if with_row:
        assert migrated is not None
        if unverified:
          assert migrated["snapshot_digest"] == "migration-unverified:" + old_digest
          assert migrated["snapshot_digest"] != _root_turn_snapshot_digest(expected)
        else:
          assert migrated["snapshot_digest"] == _root_turn_snapshot_digest(expected)
          assert migrated["snapshot_digest"] != old_digest
        for key, value in expected.items():
          assert migrated[key] == value
        assert approval_store_rows.identity_json_loads(migrated["executable_refs_json"]) == [
          {"approval_id": request.approval_id, "tool_call_id": request.tool_call_id, "nonce": "nonce-original"},
        ]
    if with_row and not unverified:
      record = await reopened._read_root_turn_for_executor(
        job_id=arguments["job_id"], turn_id=arguments["turn_id"], tenant_storage_id="alice",
      )
      assert record is not None
      assert json.loads(record.effective_grant_json) == arguments["effective_grant"]
      assert record.grant_digest == expected["grant_digest"]
      assert record.selection_provenance_json == "null"
      assert record.executable_refs[0].tool_call_id == request.tool_call_id
      assert record.executable_refs[0].nonce == "nonce-original"
      assert await reopened._locate_root_turn_for_approval(
        approval_id=request.approval_id, tenant_storage_id="alice",
      ) == ("job-original", request.tool_call_id, "nonce-original", "turn-original")
      twice = SQLiteApprovalStore(path)
      assert await twice._read_root_turn_for_executor(
        job_id=arguments["job_id"], turn_id=arguments["turn_id"], tenant_storage_id="alice",
      ) == record
      with twice._connection() as conn:
        assert dict(conn.execute("SELECT * FROM approval_root_turns").fetchone()) == dict(migrated)
    await reopened.record_root_turn(**{**arguments, "turn_id": "turn-after-upgrade"})
    assert await SQLiteApprovalStore(path)._read_root_turn_for_executor(
      job_id=arguments["job_id"], turn_id="turn-after-upgrade", tenant_storage_id="alice",
    ) is not None

  asyncio.run(case())


def test_root_turn_cold_reopen_preserves_exact_private_authority(
  tmp_path: Path,
) -> None:
  async def case() -> None:
    path = tmp_path / "approvals.sqlite3"
    store = SQLiteApprovalStore(path)
    arguments = await _root_turn_arguments(store)
    await store.record_root_turn(**arguments)
    await store.record_root_turn(**{**arguments, "turn_id": "turn-second"})
    reopened = SQLiteApprovalStore(path)
    record = await reopened._read_root_turn_for_executor(
      job_id="job-original", turn_id="turn-original", tenant_storage_id="alice",
    )
    assert record is not None
    assert record.job_id == "job-original"
    assert record.turn_id == "turn-original"
    assert record.tenant_storage_id == "alice"
    assert json.loads(record.capability_bind_json) == arguments["capability_bind"]
    assert record.credential_generation_ref == arguments["credential_generation_ref"]
    assert json.loads(record.effective_grant_json) == arguments["effective_grant"]
    assert json.loads(record.research_binding_json) == arguments["research_binding"]
    assert json.loads(record.selection_snapshot_json) == arguments["selection_snapshot"]
    assert record.approval_route_kind == arguments["approval_route_kind"]
    assert record.policy_generation_ref == arguments["policy_generation_ref"]
    assert record.created_at.tzinfo is not None
    assert record.executable_refs == ()
    second = await reopened._read_root_turn_for_executor(
      job_id="job-original", turn_id="turn-second", tenant_storage_id="alice",
    )
    assert second is not None
    assert second.turn_id == "turn-second"
    assert second.capability_bind_json == record.capability_bind_json
    assert await reopened._read_root_turn_for_executor(
      job_id="job-original", turn_id="turn-original", tenant_storage_id="bob",
    ) is None
    assert await reopened._read_root_turn_for_executor(
      job_id="job-original", turn_id="absent", tenant_storage_id="alice",
    ) is None

  asyncio.run(case())


def test_root_turn_replay_preserves_creation_time_and_attached_call(
  tmp_path: Path,
) -> None:
  async def case() -> None:
    path = tmp_path / "approvals.sqlite3"
    store = SQLiteApprovalStore(path)
    arguments = await _root_turn_arguments(store)
    await store.record_root_turn(**arguments)
    request, _ = await _persist_binding(store)
    await store.link_root_turn_executable_binding(approval_id=request.approval_id, job_id="job-original", turn_id="turn-original",
    tool_call_id=request.tool_call_id, nonce="nonce-original",
    tenant_storage_id="alice",)
    before = await store._read_root_turn_for_executor(
      job_id="job-original", turn_id="turn-original", tenant_storage_id="alice",
    )
    assert before is not None
    reopened = SQLiteApprovalStore(path)
    await reopened.record_root_turn(**arguments)
    await reopened.record_root_turn(**{**arguments, "created_at": before.created_at})
    after = await reopened._read_root_turn_for_executor(
      job_id="job-original", turn_id="turn-original", tenant_storage_id="alice",
    )
    assert after == before
    assert after is not None
    assert [(ref.tool_call_id, ref.nonce) for ref in after.executable_refs] == [
      (request.tool_call_id, "nonce-original"),
    ]

  asyncio.run(case())


@pytest.mark.parametrize(
  ("field", "replacement", "code"),
  [
    ("tenant_storage_id", "bob", "tenant_mismatch"),
    ("capability_bind", {"credential_ref": "replacement"}, "snapshot_mismatch"),
    ("credential_generation_ref", "replacement", "snapshot_mismatch"),
    ("effective_grant", {"tool_ids": ["another_tool"]}, "snapshot_mismatch"),
    ("research_binding", None, "snapshot_mismatch"),
    ("selection_snapshot", {"effort": "low"}, "snapshot_mismatch"),
    ("approval_route_kind", "ControlPlaneApprovalRoute", "snapshot_mismatch"),
    ("policy_generation_ref", "replacement", "snapshot_mismatch"),
  ],
)
def test_root_turn_cold_replay_cannot_replace_original_authority(
  tmp_path: Path,
  field: str,
  replacement: object,
  code: str,
) -> None:
  async def case() -> None:
    path = tmp_path / "approvals.sqlite3"
    store = SQLiteApprovalStore(path)
    arguments = await _root_turn_arguments(store)
    await store.record_root_turn(**arguments)
    before = await store._read_root_turn_for_executor(
      job_id="job-original", turn_id="turn-original", tenant_storage_id="alice",
    )
    reopened = SQLiteApprovalStore(path)
    with pytest.raises(RootTurnRecordError) as error:
      await reopened.record_root_turn(**{**arguments, field: replacement})
    assert error.value.code == code
    assert await reopened._read_root_turn_for_executor(
      job_id="job-original", turn_id="turn-original", tenant_storage_id="alice",
    ) == before

  asyncio.run(case())


def test_root_turn_approval_locator_derives_exact_cold_binding_and_turn(
  tmp_path: Path,
) -> None:
  async def case() -> None:
    path = tmp_path / "approvals.sqlite3"
    store = SQLiteApprovalStore(path)
    arguments = await _root_turn_arguments(store)
    await store.record_root_turn(**arguments)
    await store.record_root_turn(**{**arguments, "turn_id": "turn-second"})
    request, _ = await _persist_binding(store)
    assert await store._locate_root_turn_for_approval(
      approval_id=request.approval_id, tenant_storage_id="alice",
    ) is None
    await store.link_root_turn_executable_binding(approval_id=request.approval_id, job_id="job-original", turn_id="turn-original",
    tool_call_id=request.tool_call_id, nonce="nonce-original",
    tenant_storage_id="alice",)
    reopened = SQLiteApprovalStore(path)
    await reopened.link_root_turn_executable_binding(approval_id=request.approval_id, job_id="job-original", turn_id="turn-original",
    tool_call_id=request.tool_call_id, nonce="nonce-original",
    tenant_storage_id="alice",)
    assert await reopened._locate_root_turn_for_approval(
      approval_id=request.approval_id, tenant_storage_id="alice",
    ) == ("job-original", request.tool_call_id, "nonce-original", "turn-original")
    with pytest.raises(RootTurnRecordError) as tenant_error:
      await reopened._locate_root_turn_for_approval(
        approval_id=request.approval_id, tenant_storage_id="bob",
      )
    assert tenant_error.value.code == "tenant_mismatch"
    assert await reopened._locate_root_turn_for_approval(
      approval_id="absent", tenant_storage_id="alice",
    ) is None
    with pytest.raises(RootTurnRecordError) as conflict:
      await reopened.link_root_turn_executable_binding(approval_id=request.approval_id, job_id="job-original", turn_id="turn-second",
      tool_call_id=request.tool_call_id, nonce="nonce-original",
      tenant_storage_id="alice",)
    assert conflict.value.code == "turn_link_mismatch"
    public = await reopened.get(request.approval_id)
    assert public is not None
    assert _approval_request_to_dict(public) == _approval_request_to_dict(request)
    assert "grant-generation-original" not in json.dumps(_approval_request_to_dict(public))

  asyncio.run(case())


@pytest.mark.parametrize(
  ("tenant", "nonce", "code"),
  [
    ("bob", "nonce-original", "tenant_mismatch"),
    ("alice", "wrong-nonce", "nonce_mismatch"),
  ],
)
def test_root_turn_link_cannot_adopt_other_tenant_or_nonce(
  tmp_path: Path,
  tenant: str,
  nonce: str,
  code: str,
) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    await store.record_root_turn(**await _root_turn_arguments(store))
    request, _ = await _persist_binding(store)
    with pytest.raises((RootTurnRecordError, ApprovalExecutableBindingError)) as error:
      await store.link_root_turn_executable_binding(approval_id=request.approval_id, job_id="job-original", turn_id="turn-original",
      tool_call_id=request.tool_call_id, nonce=nonce, tenant_storage_id=tenant,)
    assert error.value.code == code
    assert await store._locate_root_turn_for_approval(
      approval_id=request.approval_id, tenant_storage_id="alice",
    ) is None

  asyncio.run(case())


@pytest.mark.parametrize(
  ("field", "replacement"),
  [
    ("policy_id", "another-policy"),
    ("policy_version", "next-version"),
    ("policy_bundle_hash", "b" * 64),
  ],
)
def test_policy_generation_cold_reverify_reports_typed_mismatch(
  tmp_path: Path,
  field: str,
  replacement: str,
) -> None:
  async def case() -> None:
    path = tmp_path / "approvals.sqlite3"
    store = SQLiteApprovalStore(path)
    arguments = await _root_turn_arguments(store)
    await store.record_root_turn(**arguments)
    original = await store.current_policy_generation()
    assert original is not None
    identity = {
      "policy_id": original.policy_id,
      "policy_version": original.policy_version,
      "policy_bundle_hash": original.policy_bundle_hash,
    }
    changed_identity = {**identity, field: replacement}
    changed = await store.record_policy_generation(
      policy_id=changed_identity["policy_id"],
      policy_version=changed_identity["policy_version"],
      policy_bundle_hash=changed_identity["policy_bundle_hash"],
    )
    reopened = SQLiteApprovalStore(path)
    record = await reopened._read_root_turn_for_executor(
      job_id="job-original", turn_id="turn-original", tenant_storage_id="alice",
    )
    assert record is not None
    assert await reopened.read_policy_generation(
      generation_ref=record.policy_generation_ref,
    ) == original
    current = await reopened.current_policy_generation()
    assert current == changed
    assert current is not None
    assert verify_policy_generation(
      record.policy_generation_ref, original.generation_ref,
    ) is None
    mismatch = verify_policy_generation(
      record.policy_generation_ref, current.generation_ref,
    )
    assert isinstance(mismatch, PolicyGenerationMismatch)
    assert mismatch.code == "approval_policy_generation_mismatch"
    assert mismatch.recorded == original.generation_ref
    assert mismatch.current == changed.generation_ref
    # Resolving/re-recording historical A must not move the current B pointer.
    assert await reopened.record_policy_generation(
      **identity, make_current=False,
    ) == original
    assert await reopened.current_policy_generation() == changed

  asyncio.run(case())


def test_policy_generation_records_and_current_pointer_survive_reopen(
  tmp_path: Path,
) -> None:
  async def case() -> None:
    path = tmp_path / "approvals.sqlite3"
    store = SQLiteApprovalStore(path)
    assert await store.current_policy_generation() is None
    assert await store.read_policy_generation(generation_ref="absent") is None
    generation_a = await store.record_policy_generation(
      policy_id="single-user", policy_version="4", policy_bundle_hash="a" * 64,
    )
    generation_b = await store.record_policy_generation(
      policy_id="single-user", policy_version="4", policy_bundle_hash="b" * 64,
    )
    reopened = SQLiteApprovalStore(path)
    assert await reopened.current_policy_generation() == generation_b
    assert await reopened.read_policy_generation(
      generation_ref=generation_a.generation_ref,
    ) == generation_a
    assert await reopened.record_policy_generation(
      policy_id="single-user", policy_version="4", policy_bundle_hash="b" * 64,
    ) == generation_b
    assert await reopened.current_policy_generation() == generation_b

  asyncio.run(case())


def test_existing_approval_store_gains_root_tables_without_rebinding_calls(
  tmp_path: Path,
) -> None:
  async def case() -> None:
    path = tmp_path / "approvals.sqlite3"
    store = SQLiteApprovalStore(path)
    request, prepared = await _persist_binding(store)
    # Retain a real pre-root schema/database: only the two new empty tables go.
    with store._connection() as conn:
      conn.execute("DROP TABLE approval_root_turns")
      conn.execute("DROP TABLE approval_policy_generations")
    reopened = SQLiteApprovalStore(path)
    binding, decision = await reopened._read_executable_binding_for_executor(approval_id=request.approval_id, job_id="job-original", tool_call_id=request.tool_call_id,
    nonce="nonce-original", tenant_storage_id="alice",)
    assert binding.prepared_input == prepared.prepared_input
    assert decision.approval_id == request.approval_id
    await reopened.record_root_turn(**await _root_turn_arguments(reopened))
    await reopened.link_root_turn_executable_binding(approval_id=request.approval_id, job_id="job-original", turn_id="turn-original",
    tool_call_id=request.tool_call_id, nonce="nonce-original",
    tenant_storage_id="alice",)
    cold = SQLiteApprovalStore(path)
    assert await cold._locate_root_turn_for_approval(
      approval_id=request.approval_id, tenant_storage_id="alice",
    ) == ("job-original", request.tool_call_id, "nonce-original", "turn-original")

  asyncio.run(case())


@pytest.mark.parametrize("root_linked", [False, True], ids=["native-child", "native-root"])
def test_safe_approval_locator_cold_reads_original_native_call_without_private_payload(
  tmp_path: Path,
  root_linked: bool,
) -> None:
  from dataclasses import asdict

  async def case() -> None:
    path = tmp_path / "approvals.sqlite3"
    store = SQLiteApprovalStore(path)
    request, prepared = await _persist_binding(store)
    assert request.session_id != "job-original"
    if root_linked:
      arguments = await _root_turn_arguments(store)
      await store.record_root_turn(**arguments)
      await store.record_root_turn(**{**arguments, "turn_id": "turn-unrelated"})
      await store.link_root_turn_executable_binding(approval_id=request.approval_id, job_id="job-original", turn_id="turn-original",
      tool_call_id=request.tool_call_id, nonce="nonce-original",
      tenant_storage_id="alice",)
    reopened = SQLiteApprovalStore(path)
    locator = await reopened.locate_request(
      approval_id=request.approval_id, tenant_storage_id="alice",
    )
    assert locator is not None
    assert asdict(locator) == {
      "approval_id": request.approval_id,
      "tool_call_id": request.tool_call_id,
      "job_id": "job-original",
      "root_turn_id": "turn-original" if root_linked else None,
      "executable_binding_state": "captured",
      "continuation_refusal": None,
    }
    decision_lookup = await reopened._locate_request_for_decision(
      tenant_storage_id="alice", tool_call_id=request.tool_call_id,
      nonce="nonce-original",
    )
    assert decision_lookup is not None
    durable_request, decision_locator, original_nonce = decision_lookup
    assert _approval_request_to_dict(durable_request) == _approval_request_to_dict(request)
    assert decision_locator == locator
    assert original_nonce == "nonce-original"
    assert await reopened._locate_request_for_decision(
      tenant_storage_id="alice", approval_id=request.approval_id,
    ) == decision_lookup
    for tool_call_id, nonce, code in (
      (request.tool_call_id, "replacement-nonce", "unknown_nonce"),
      ("replacement-call", "nonce-original", "call_identity_mismatch"),
    ):
      with pytest.raises(ApprovalExecutableBindingError) as error:
        await reopened._locate_request_for_decision(
          tenant_storage_id="alice", tool_call_id=tool_call_id, nonce=nonce,
        )
      assert error.value.code == code
    assert await reopened._locate_request_for_decision(
      tenant_storage_id="alice", approval_id="replacement-approval",
      tool_call_id=request.tool_call_id, nonce="nonce-original",
    ) is None
    for other_tenant in ("bob", "tenant-public-id"):
      assert await reopened.locate_request(
        approval_id=request.approval_id, tenant_storage_id=other_tenant,
      ) is None
      with pytest.raises(ApprovalExecutableBindingError) as error:
        await reopened._locate_request_for_decision(
          tenant_storage_id=other_tenant, tool_call_id=request.tool_call_id,
          nonce="nonce-original",
        )
      assert error.value.code == "unknown_nonce"
    assert await reopened.locate_request(
      approval_id="absent", tenant_storage_id="alice",
    ) is None
    assert locator.job_id == "job-original"
    binding, original_request = await reopened._read_executable_binding_for_executor(approval_id=request.approval_id, job_id=locator.job_id, tool_call_id=locator.tool_call_id,
    nonce="nonce-original", tenant_storage_id="alice",)
    assert binding.prepared_input == prepared.prepared_input
    assert binding.credential_generation_ref == "grant-generation-original"
    assert original_request.approval_id == request.approval_id
    public = await reopened.get(request.approval_id)
    assert public is not None
    assert _approval_request_to_dict(public) == _approval_request_to_dict(request)
    safe_projection = json.dumps({
      "locator": asdict(locator),
      "request": _approval_request_to_dict(public),
    })
    for private_value in (
      "nonce-original", "secret-original-operand", "grant-generation-original",
      "/workspace/original",
    ):
      assert private_value not in safe_projection

  asyncio.run(case())


@pytest.mark.parametrize("root_linked", [False, True], ids=["uncaptured-child", "sdk-root"])
def test_safe_approval_locator_missing_capture_is_not_restorable_without_invented_job(
  tmp_path: Path,
  root_linked: bool,
) -> None:
  from dataclasses import asdict

  async def case() -> None:
    source = SQLiteApprovalStore(tmp_path / "source.sqlite3")
    original, _ = await _persist_binding(source)
    request = replace(original, session_id="job-original")
    path = tmp_path / "uncaptured.sqlite3"
    store = SQLiteApprovalStore(path)
    await store.create(request)
    # An owning root session alone does not identify an uncaptured child job.
    arguments = await _root_turn_arguments(store)
    await store.record_root_turn(**arguments)
    if root_linked:
      await store.link_root_turn_executable_binding(approval_id=request.approval_id, job_id="job-original", turn_id="turn-original",
      tool_call_id=request.tool_call_id, nonce="nonce-sdk-original",
      tenant_storage_id="alice",)
    reopened = SQLiteApprovalStore(path)
    locator = await reopened.locate_request(
      approval_id=request.approval_id, tenant_storage_id="alice",
    )
    assert locator is not None
    assert asdict(locator) == {
      "approval_id": request.approval_id,
      "tool_call_id": request.tool_call_id,
      "job_id": "job-original" if root_linked else None,
      "root_turn_id": "turn-original" if root_linked else None,
      "executable_binding_state": "not_restorable",
      "continuation_refusal": None,
    }
    decision_lookup = await reopened._locate_request_for_decision(
      tenant_storage_id="alice", approval_id=request.approval_id,
    )
    assert decision_lookup is not None
    durable_request, decision_locator, original_nonce = decision_lookup
    assert _approval_request_to_dict(durable_request) == _approval_request_to_dict(request)
    assert decision_locator == locator
    assert original_nonce == ("nonce-sdk-original" if root_linked else None)
    if root_linked:
      assert await reopened._locate_request_for_decision(
        tenant_storage_id="alice", tool_call_id=request.tool_call_id, nonce="nonce-sdk-original",
      ) == decision_lookup
    for missing_nonce in ("replacement-nonce",) if root_linked else ("replacement-nonce", "nonce-sdk-original"):
      with pytest.raises(ApprovalExecutableBindingError) as error:
        await reopened._locate_request_for_decision(
          tenant_storage_id="alice", tool_call_id=request.tool_call_id, nonce=missing_nonce,
        )
      assert error.value.code == "unknown_nonce"
    assert await reopened._locate_request_for_decision(
      tenant_storage_id="bob", approval_id=request.approval_id,
    ) is None
    assert await reopened.locate_request(
      approval_id=request.approval_id, tenant_storage_id="bob",
    ) is None
    with pytest.raises(ApprovalExecutableBindingError) as missing:
      await reopened._read_executable_binding_for_executor(approval_id=request.approval_id, job_id="job-original", tool_call_id=request.tool_call_id,
      nonce="nonce-sdk-original", tenant_storage_id="alice",)
    assert missing.value.code == "missing_binding"
    public = await reopened.get(request.approval_id)
    assert public is not None
    assert _approval_request_to_dict(public) == _approval_request_to_dict(request)
    assert "nonce-sdk-original" not in json.dumps(asdict(locator))
    assert "grant-generation-original" not in json.dumps(asdict(locator))
    assert "secret-original-operand" not in json.dumps(asdict(locator))

  asyncio.run(case())


def test_approval_store_get_and_get_for_run_are_owner_scoped(
  tmp_path: Path,
) -> None:
  """Owner B gets None from get and get_for_run for Owner A's approval; another run gets None from get_for_run."""
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "owner-scoped.sqlite3")
    request = build_approval_request(
      tool_call_id="call-alice-1",
      tool_name="file_write",
      tool_class="external_write",
      tool_args_redacted={"path": "report.xlsx"},
      args_hash=sha256_args({"path": "report.xlsx"}),
      run_context=RunContext(
        user_id="alice",
        request_id="req-1",
        session_id="sess-1",
        run_id="run-1",
        tenant_id="tenant-1",
        registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store'),
      ),
      state="pending_user",
    )
    await store.create(request)

    # Owner A gets the record:
    record = await store.get(request.approval_id, owner_user_id="alice")
    assert record is not None
    assert record.approval_id == request.approval_id
    own_run = await store.get_for_run(
      request.approval_id, owner_user_id="alice", request_id="req-1",
    )
    assert own_run is not None
    assert own_run.approval_id == request.approval_id

    # Owner B gets None for Owner A's approval, and so does another run of Owner A:
    assert await store.get(request.approval_id, owner_user_id="bob") is None
    assert await store.get_for_run(
      request.approval_id, owner_user_id="bob", request_id="req-1",
    ) is None
    assert await store.get_for_run(
      request.approval_id, owner_user_id="alice", request_id="req-2",
    ) is None

  asyncio.run(case())


@pytest.mark.parametrize("provider_id", ["call_0", ""])
@pytest.mark.parametrize("writer", ["record_executable_binding", "park_executable_binding"])
def test_repeated_provider_ids_execute_only_their_own_approved_bytes(
  tmp_path: Path, provider_id: str, writer: str,
) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "asks.sqlite3")
    source, prepared = await _persist_binding(store)
    roots = await _root_turn_arguments(store)
    await store.record_root_turn(**roots)
    requests = []
    for index in range(2):
      prepared = PreparedToolCall({"value": index}, exact_backend="remote")
      request = replace(
        source, approval_id=f"ask-{index}", approval_chain_id=f"chain-{index}",
        tool_call_id=provider_id,
        args_hash=sha256_args(prepared.materialize_input()), tool_args_redacted={"value": index},
      )
      requests.append(request)
      await store.create(request)
      await getattr(store, writer)(**{
        **_binding_arguments(request, prepared), "nonce": f"nonce-{index}",
      })
      await store.link_root_turn_executable_binding(
        approval_id=request.approval_id, job_id="job-original", turn_id="turn-original",
        tool_call_id=provider_id, nonce=f"nonce-{index}", tenant_storage_id="alice",
      )
    for index, request in enumerate(requests):
      located = await store._locate_request_for_decision(
        tenant_storage_id="alice", tool_call_id=provider_id, nonce=f"nonce-{index}",
      )
      assert located is not None and located[0].approval_id == request.approval_id
      approved = await store.record_vote(
        request.approval_id,
        ApprovalVote(
          vote_id=f"vote-{index}",
          approval_id=request.approval_id,
          decider_id="alice",
          decider_role=None,
          decision="approved",
          decision_reason=None,
          decided_at=utc_now(),
          decider_signed_in=True,
        ),
      )
      binding, decision = await store._read_executable_binding_for_executor(
        approval_id=request.approval_id, job_id="job-original", tool_call_id=provider_id,
        nonce=f"nonce-{index}", tenant_storage_id="alice",
      )
      assert decision.approval_id == binding.approval_id == request.approval_id
      assert binding.prepared_input == {"value": index}
      assert approved is not None
      assert await store._claim_executable_binding_for_executor(
        binding=binding, decision_state_version=decision.state_version, claim_token=f"claim-{index}",
      ) is None
      result = ({"result": index}, None)
      await store._complete_executable_binding_for_executor(
        binding=binding, decision_state_version=decision.state_version,
        claim_token=f"claim-{index}", tool_result=result,
      )
      assert await store._claim_executable_binding_for_executor(
        binding=binding, decision_state_version=decision.state_version, claim_token="retry",
      ) == result
      with pytest.raises(ApprovalExecutableBindingError) as stale:
        await store._read_executable_binding_for_executor(
          approval_id=request.approval_id, job_id="job-original", tool_call_id=provider_id,
          nonce=f"nonce-{1-index}", tenant_storage_id="alice",
        )
      assert stale.value.code == "nonce_mismatch"
    record = await store._read_root_turn_for_executor(job_id="job-original", turn_id="turn-original", tenant_storage_id="alice",)
    assert record is not None
    assert {ref.approval_id for ref in record.executable_refs} == {r.approval_id for r in requests}

  asyncio.run(case())


@pytest.mark.parametrize("claimed", [False, True])
def test_explicit_generation_reissue_moves_only_unclaimed_predecessor_bytes(
  tmp_path: Path, claimed: bool,
) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "reissue.sqlite3")
    request, _ = await _persist_binding(store)
    await store.record_root_turn(**await _root_turn_arguments(store))
    await store.link_root_turn_executable_binding(
      approval_id=request.approval_id, job_id="job-original", turn_id="turn-original",
      tool_call_id=request.tool_call_id, nonce="nonce-original", tenant_storage_id="alice",
    )
    if claimed:
      await store.record_vote(
        request.approval_id,
        ApprovalVote(
          vote_id="vote-original",
          approval_id=request.approval_id,
          decider_id="alice",
          decider_role=None,
          decision="approved",
          decision_reason=None,
          decided_at=utc_now(),
          decider_signed_in=True,
        ),
      )
      binding, decision = await store._read_executable_binding_for_executor(
        approval_id=request.approval_id, job_id="job-original", tool_call_id=request.tool_call_id,
        nonce="nonce-original", tenant_storage_id="alice",
      )
      await store._claim_executable_binding_for_executor(
        binding=binding, decision_state_version=decision.state_version, claim_token="claimed-original",
      )
    with store._connection() as conn:
      before = dict(conn.execute(
        "SELECT * FROM approval_executable_bindings WHERE approval_id = ?", (request.approval_id,),
      ).fetchone())
    generation = await store.record_policy_generation(
      policy_id="new-policy", policy_version="2", policy_bundle_hash="b" * 64,
    )
    async def reissue():
      return await store.reissue_parked_approval(
        approval_id=request.approval_id, job_id="job-original", tool_call_id=request.tool_call_id,
        nonce="nonce-original", turn_id="turn-original", tenant_storage_id="alice", generation=generation,
      )
    if claimed:
      with pytest.raises(ApprovalExecutableBindingError):
        await reissue()
      predecessor = await store.get(request.approval_id)
      assert predecessor is not None and predecessor.state == "approved"
    else:
      successor, nonce, turn, created = await reissue()
      assert created and successor.approval_id != request.approval_id
      assert nonce != "nonce-original" and turn != "turn-original"
      assert successor.parent_approval_id == request.approval_id
      with store._connection() as conn:
        copied = conn.execute(
          "SELECT * FROM approval_executable_bindings WHERE approval_id = ?", (successor.approval_id,),
        ).fetchone()
        assert copied is not None
        for key in ("prepared_input_json", "dispatch_context_json", "exact_backend", "credential_generation_ref", "request_args_hash"):
          assert copied[key] == before[key]
      predecessor = await store.get(request.approval_id)
      assert predecessor is not None and predecessor.state == "expired"
      assert await reissue() == (successor, nonce, turn, False)
    with store._connection() as conn:
      remaining = conn.execute(
        "SELECT * FROM approval_executable_bindings WHERE approval_id = ?", (request.approval_id,),
      ).fetchone()
      if claimed:
        assert remaining is not None and dict(remaining) == before
      else:
        assert remaining is None

  asyncio.run(case())


def _restore_legacy_binding_schema(store: SQLiteApprovalStore) -> None:
  with store._connection() as conn:
    schema = conn.execute(
      "SELECT sql FROM sqlite_master WHERE name = 'approval_executable_bindings'"
    ).fetchone()["sql"]
    columns = schema.split("(", 1)[1].replace("UNIQUE(nonce)", "UNIQUE(job_id, tool_call_id)")
    conn.execute("CREATE TABLE legacy_bindings (" + columns)
    conn.execute("INSERT INTO legacy_bindings SELECT * FROM approval_executable_bindings")
    conn.execute("DROP TABLE approval_executable_bindings")
    conn.execute("ALTER TABLE legacy_bindings RENAME TO approval_executable_bindings")
    conn.commit()


def test_legacy_bound_refs_gain_ask_identity_and_unbound_refs_match_nothing(tmp_path: Path) -> None:
  async def case() -> None:
    path = tmp_path / "legacy.sqlite3"
    store = SQLiteApprovalStore(path)
    request, prepared = await _persist_binding(store)
    await store.record_root_turn(**await _root_turn_arguments(store))
    orphan = replace(request, approval_id="unbound-ask", approval_chain_id="unbound-chain")
    await store.create(orphan)
    with store._connection() as conn:
      conn.execute(
        "UPDATE approval_root_turns SET executable_refs_json = ?",
        (approval_store_rows.identity_json_dumps([
          {"tool_call_id": request.tool_call_id, "nonce": "nonce-original"},
          {"tool_call_id": orphan.tool_call_id, "nonce": "nonce-unbound"},
        ]),),
      )
      conn.commit()
    _restore_legacy_binding_schema(store)
    reopened = SQLiteApprovalStore(path)
    root = await reopened._read_root_turn_for_executor(job_id="job-original", turn_id="turn-original", tenant_storage_id="alice",)
    assert root is not None
    assert [ref.approval_id for ref in root.executable_refs] == [request.approval_id, None]
    locator = await reopened.locate_request(approval_id=orphan.approval_id, tenant_storage_id="alice")
    assert locator is not None and locator.executable_binding_state == "not_restorable"
    assert locator.root_turn_id is None
    from agent_gateway.approval_continuation import ApprovalContinuationOwner, RootContinueOutcome, RootContinueRequest
    outcome = await ApprovalContinuationOwner.locate_root_turn(
      approval_store=reopened,
      request=RootContinueRequest(orphan.approval_id, "alice"),
      undelivered=lambda status, **fields: RootContinueOutcome(status, **fields),
    )
    assert isinstance(outcome, RootContinueOutcome) and outcome.status == "not_restorable"
    with pytest.raises(ApprovalExecutableBindingError) as missing:
      await reopened._locate_request_for_decision(
        tenant_storage_id="alice", tool_call_id=orphan.tool_call_id, nonce="nonce-unbound",
      )
    assert missing.value.code == "unknown_nonce"
    await reopened.record_executable_binding(**{
      **_binding_arguments(orphan, prepared), "nonce": "new-nonce",
    })
    assert len(_binding_identities(reopened)) == 2

  asyncio.run(case())


def test_legacy_missing_request_refuses_without_changing_database_bytes(tmp_path: Path) -> None:
  from agent_gateway.approval_store import ApprovalLedgerMigrationRefused

  async def case() -> None:
    path = tmp_path / "invalid-legacy.sqlite3"
    store = SQLiteApprovalStore(path)
    request, _ = await _persist_binding(store)
    _restore_legacy_binding_schema(store)
    with closing(sqlite3.connect(path)) as conn:
      conn.execute("PRAGMA foreign_keys = OFF")
      conn.execute("DELETE FROM approval_requests WHERE approval_id = ?", (request.approval_id,))
      conn.execute("DROP INDEX idx_approval_requests_state_expires")
      conn.commit()
    with closing(sqlite3.connect(path)) as conn:
      conn.execute("PRAGMA journal_mode = DELETE")
    before = path.read_bytes()
    with pytest.raises(ApprovalLedgerMigrationRefused) as refused:
      SQLiteApprovalStore(path)
    assert refused.value.table == "approval_executable_bindings"
    assert refused.value.key == request.approval_id
    assert path.read_bytes() == before

  asyncio.run(case())


@pytest.mark.parametrize("same_args", [False, True])
def test_prepared_changes_with_repeated_call_ids_are_distinct_asks(
  tmp_path: Path, same_args: bool,
) -> None:
  import hashlib
  from agent_gateway.prepared_business_model_store import PreparedBusinessModelChange, PreparedBusinessModelLifecycle

  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "prepared.sqlite3")
    payload = b'{"change_set_id":"model-change"}'
    asks = []
    for index in range(2):
      args = {"company": "AAPL" if same_args or index == 0 else "MSFT"}
      request = build_approval_request(
        tool_call_id="call_0", tool_name="build_model", tool_class="state_write",
        tool_args_redacted=args, args_hash=sha256_args(args),
        run_context=RunContext(
          user_id="alice", request_id="one-turn", session_id="one-session", run_id="one-run",
          registry_scope=RegistryScope("run", "test-run", "/tmp/test-store"),
        ),
        state="pending_user",
      )
      record = PreparedBusinessModelChange(
        schema_version="prepared-business-model-change.v1", caller_kind="research_http",
        user_scope="alice", idempotency_locator=f"plan-{index}",
        intent_digest=sha256_args(args), prepared_payload=payload,
        change_set_id="2" * 64, change_hash="3" * 64, base_vector_hash="4" * 64,
        prepared_payload_digest=hashlib.sha256(payload).hexdigest(),
        lifecycle=PreparedBusinessModelLifecycle.PENDING, created_at=request.requested_at.isoformat(),
        expires_at=None, approval_id=request.approval_id, approval_chain_id=request.approval_chain_id,
      )
      stored, plan, created = await store.create_or_get_with_prepared_business_model_change(request, record)
      assert created and stored.approval_id == request.approval_id == plan.approval_id
      assert await store.create_or_get_with_prepared_business_model_change(request, record) == (stored, plan, False)
      asks.append(stored)
    assert asks[0].approval_id != asks[1].approval_id
    assert await store.get(asks[0].approval_id) == asks[0]

  asyncio.run(case())


def test_a_nonce_cannot_bind_two_asks_and_ambiguous_legacy_refs_refuse(tmp_path: Path) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "nonces.sqlite3")
    original, prepared = await _persist_binding(store)
    other = replace(original, approval_id="other-ask", approval_chain_id="other-chain", session_id="job-original")
    await store.create(other)
    with pytest.raises(sqlite3.IntegrityError):
      await store.record_executable_binding(**_binding_arguments(other, prepared))
    assert _binding_identities(store) == [
      (original.approval_id, "job-original", original.tool_call_id, "nonce-original"),
    ]
    # Corrupt historical refs cannot make a nonce-only door choose an ask.
    await store.record_root_turn(**await _root_turn_arguments(store))
    with store._connection() as conn:
      conn.execute("UPDATE approval_root_turns SET executable_refs_json = ?", (approval_store_rows.identity_json_dumps([
        {"approval_id": original.approval_id, "tool_call_id": original.tool_call_id, "nonce": "nonce-original"},
        {"approval_id": other.approval_id, "tool_call_id": other.tool_call_id, "nonce": "nonce-original"},
      ]),))
      conn.commit()
    with pytest.raises(ApprovalExecutableBindingError) as ambiguous:
      await store._locate_request_for_decision(
        tenant_storage_id="alice", tool_call_id=original.tool_call_id, nonce="nonce-original",
      )
    assert ambiguous.value.code == "ambiguous_nonce"

  asyncio.run(case())


def test_denied_binding_cannot_claim_after_a_fresh_ask_is_approved(tmp_path: Path) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "denied.sqlite3")
    original, prepared = await _persist_binding(store)
    await store.transition_state(original.approval_id, "denied", expected_state_version=original.state_version)
    denied_binding, denied = await store._read_executable_binding_for_executor(
      approval_id=original.approval_id, job_id="job-original", tool_call_id=original.tool_call_id,
      nonce="nonce-original", tenant_storage_id="alice",
    )
    fresh = replace(original, approval_id="fresh-ask", approval_chain_id="fresh-chain")
    await store.create(fresh)
    await store.park_executable_binding(**{**_binding_arguments(fresh, prepared), "nonce": "fresh-nonce"})
    await store.record_vote(
      fresh.approval_id,
      ApprovalVote(
        vote_id="vote-fresh",
        approval_id=fresh.approval_id,
        decider_id="alice",
        decider_role=None,
        decision="approved",
        decision_reason=None,
        decided_at=utc_now(),
        decider_signed_in=True,
      ),
    )
    binding, decision = await store._read_executable_binding_for_executor(
      approval_id=fresh.approval_id, job_id="job-original", tool_call_id=fresh.tool_call_id,
      nonce="fresh-nonce", tenant_storage_id="alice",
    )
    assert await store._claim_executable_binding_for_executor(
      binding=binding, decision_state_version=decision.state_version, claim_token="fresh-claim",
    ) is None
    with pytest.raises(ApprovalExecutableBindingError) as refused:
      await store._claim_executable_binding_for_executor(
        binding=denied_binding, decision_state_version=denied.state_version, claim_token="denied-claim",
      )
    assert refused.value.code == "decision_mismatch"
    assert await store.get(original.approval_id) == denied

  asyncio.run(case())
