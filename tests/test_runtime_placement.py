from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import FrozenInstanceError, replace
import errno
import hashlib
import hmac
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from textwrap import dedent
import threading
import time
from typing import Any, Iterator, Literal, Mapping
from v1_bundle_fixture import downgrade_bundle
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import warnings

import psutil
import pytest

from excel_mcp.relay_store import SqliteRelayRequestStore, default_relay_request_store_path
from hank_contracts.agent_api import AGENT_API_CLAIM_ENV_VARS
from hank_contracts.user_claims import derive_user_claim_key
from tree_child_env import tree_pythonpath
from sealed_child_census import (
  COMMAND as CENSUS_COMMAND,
  Census,
  CensusCommitUnreadable,
  CensusSourceError,
  census_at,
  census_drift,
  drift_report,
  git_env as _git_env,
  load_snapshot,
  risk_repository,
)
from agent_gateway import AgentSessionLog, AgentSessionRef, resolve_agent_session_id
from agent_gateway.artifact_paths import user_desk_gateway_root, user_desk_root
from agent_gateway.child_environment import (
  AUTONOMOUS_CHILD_ENVIRONMENT,
  PLACEMENT_EPOCH_TOKEN_ENV,
  filter_child_environment,
)
from agent_gateway.claim_signing_authority import GatewayClaimSigningAuthority
from agent_gateway.runtime_placement import (
  DESK_LEASE_SECONDS,
  DeskLeaseRefused,
  LocalProcessRuntimeBackend,
  PlacementKindConflictError,
  RestoreEpoch,
  RestoreRefused,
  RestoreResult,
  RuntimePlacement,
  RuntimePlacementStore,
  RuntimeBusy,
  RuntimeReadiness,
  RuntimeStartupError,
  RuntimeState,
  WriterRecord,
  clear_shared_tier_data_dir_marker,
  placement_owner_marker_path,
  read_shared_tier_data_dir_marker,
  record_shared_tier_data_dir_marker,
  parse_positive_pid,
  pid_birth_token,
)
import agent_gateway.runtime_placement as placement_module
from agent_gateway.user_identity_mapping import StorageIdentityFinding
from hank_model_transport.providers import api_key_store
from hank_model_transport.providers.anthropic_oauth import (
  ANTHROPIC_CREDENTIAL_POOL_ENV_NAMES,
  ANTHROPIC_STORE_BASE_ENV,
  AnthropicOAuthRecord,
  load_anthropic_oauth_store,
  upsert_anthropic_oauth_record,
)
from hank_model_transport.providers.codex import CODEX_PERSONAL_OAUTH_ENV_NAMES
from hank_model_transport.providers.copilot_oauth import COPILOT_PERSONAL_OAUTH_ENV_NAMES
from hank_model_transport.providers.google_antigravity_oauth import GOOGLE_ANTIGRAVITY_PERSONAL_OAUTH_ENV_NAMES
from hank_model_transport.providers.openai import OPENAI_PERSONAL_OAUTH_ENV_NAMES
from hank_model_transport.providers.google_oauth import GOOGLE_PERSONAL_OAUTH_ENV_NAMES
from hank_model_transport.providers.kimi_code_oauth import KIMI_CODE_PERSONAL_OAUTH_ENV_NAMES
from hank_model_transport.providers.muse_oauth import MUSE_PERSONAL_OAUTH_ENV_NAMES
from hank_model_transport.providers.xai_oauth import XAI_PERSONAL_OAUTH_ENV_NAMES
from hank_model_transport.providers.ollama_cloud import resolve_ollama_cloud_pool_candidates
from hank_model_transport.user_runtime_credentials import (
  DeskReplica,
  PredecessorInstance,
  USER_RUNTIME_CREDENTIALS_FILE_ENV,
  USER_STORAGE_ID_ENV,
  UserRuntimeIdentity,
  bundle_from_json,
  bundle_to_json,
  claim_user_id,
  derive_runtime_channel_key,
  placement_approval_claim_key,
  load_user_runtime_credentials,
  mint_placement_secret,
  mint_user_runtime_credentials,
  write_user_runtime_credentials,
)
import investment_tools.state_paths as investment_state_paths
from investment_tools._state_migration import Desk, NoDesk, canonical_json_sha256
from investment_tools.state_paths import ready_state_paths


# Resolve by path because importlib collection binds `tests` to this package.
_signal_fence_spec = importlib.util.spec_from_file_location(
  "_test_signal_fence",
  Path(__file__).resolve().parents[3] / "tests" / "scripts" / "signal_fence.py",
)
assert _signal_fence_spec is not None and _signal_fence_spec.loader is not None
_signal_fence_module = importlib.util.module_from_spec(_signal_fence_spec)
_signal_fence_spec.loader.exec_module(_signal_fence_module)
_signal_fence = _signal_fence_module.signal_fence_fixture()

# Real desk_sync restore/replicate here runs the host-wide replica-writer census. Every placement and replica
# below is private to its test (tmp_path file replica; _ReplicaWriters matches resolved replica paths, so
# shared storage_id 17 across disjoint tmp_paths never collides), and unreadable/unidentifiable processes are
# stubbed via psutil in-worker (_unreadable_environ), so tests fan out across xdist workers instead of
# serializing 8.4 min on one.

from census_lock import desk_census_lock

_CHECKOUT = Path(__file__).resolve().parents[3]

def test_shared_tier_marker_absent_does_not_create_state(tmp_path):
  root = tmp_path / "unconfigured"
  marker = placement_owner_marker_path(root)
  assert read_shared_tier_data_dir_marker(root) is None
  clear_shared_tier_data_dir_marker(root)
  assert record_shared_tier_data_dir_marker(root) == marker
  assert not root.exists()
  assert list(tmp_path.iterdir()) == []


def test_shared_tier_marker_round_trip_and_clear(tmp_path):
  marker = record_shared_tier_data_dir_marker(tmp_path)
  assert marker == tmp_path / "gateway/placement-owner.json"
  assert json.loads(marker.read_text(encoding="utf-8")) == {"placement_owner": "edge"}
  assert stat.S_IMODE(marker.stat().st_mode) == 0o600
  assert read_shared_tier_data_dir_marker(tmp_path) == "edge"
  clear_shared_tier_data_dir_marker(tmp_path)
  assert not marker.exists()
  assert read_shared_tier_data_dir_marker(tmp_path) is None
  before = list(tmp_path.rglob("*"))
  clear_shared_tier_data_dir_marker(tmp_path)
  assert list(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("component", ["root", "gateway", "marker"])
def test_shared_tier_marker_rejects_symlinks(tmp_path, component):
  root = tmp_path / "data"
  root.mkdir()
  target = tmp_path / "target"
  if component == "root":
    root.rmdir()
    target.mkdir()
    root.symlink_to(target, target_is_directory=True)
  elif component == "gateway":
    target.mkdir()
    (root / "gateway").symlink_to(target, target_is_directory=True)
  else:
    (root / "gateway").mkdir()
    target.write_text('{"placement_owner": "edge"}\n', encoding="utf-8")
    (root / "gateway/placement-owner.json").symlink_to(target)
  before = list(tmp_path.rglob("*"))
  for operation in (
    placement_owner_marker_path, record_shared_tier_data_dir_marker,
    read_shared_tier_data_dir_marker, clear_shared_tier_data_dir_marker,
  ):
    with pytest.raises(ValueError, match="must not traverse a symlink"):
      operation(root)
  assert list(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("contents", [
  "{", "[]", "null", '{"placement_owner": "edge", "extra": true}',
  '{"placement_owner": "local"}', "{}", '{"placement_owner": null}',
])
def test_shared_tier_marker_rejects_invalid_payload(tmp_path, contents):
  marker = record_shared_tier_data_dir_marker(tmp_path)
  marker.write_text(contents, encoding="utf-8")
  with pytest.raises(ValueError, match="invalid shared-tier placement-owner marker"):
    read_shared_tier_data_dir_marker(tmp_path)
  assert marker.read_text(encoding="utf-8") == contents


def test_shared_tier_marker_rejects_non_file(tmp_path):
  marker = tmp_path / "gateway/placement-owner.json"
  marker.mkdir(parents=True)
  for operation in (read_shared_tier_data_dir_marker, clear_shared_tier_data_dir_marker):
    with pytest.raises(ValueError, match="must be a regular file"):
      operation(tmp_path)
  assert marker.is_dir()


def test_shared_tier_marker_record_rejects_non_directory_root(tmp_path):
  root = tmp_path / "data"
  root.write_text("not a directory", encoding="utf-8")
  with pytest.raises(ValueError, match="data directory must be a directory"):
    record_shared_tier_data_dir_marker(root)
  assert root.read_text(encoding="utf-8") == "not a directory"




# Autouse so every test that builds a backend (all of them reach restore/replicate/takeover/
# confirmed-stop census) holds the machine-wide census lock; set up first, torn down last,
# so each backend's stop runs, and its litestream is reaped, before the lock is released.
@pytest.fixture(autouse=True)
def _census_serialized(desk_census_lock: None) -> None:
  return None


ORG_KEY = "placement-test-org-authority-at-least-32-bytes"
IDENTITY = UserRuntimeIdentity(
  slug="alice",
  email="alice@example.test", risk_user_id=17, role="invite", capabilities=("research",),
)

SUBJECT_PUBLIC_KEYS = json.dumps({"risk-test": "public-assertion-verification-key"})
APPROVALS_EGRESS_URL = "http://127.0.0.1:18350/egress/approvals"


def test_store_records_placement_kind_durably(tmp_path: Path) -> None:
  store = RuntimePlacementStore(tmp_path / "runtime_host.sqlite3")
  assert store.placement_kind() is None
  store.record_placement_kind("agentcore")
  assert RuntimePlacementStore(store.path).placement_kind() == "agentcore"
  store.record_placement_kind("agentcore")
  assert RuntimePlacementStore(store.path, placement_kind="agentcore").placement_kind() == "agentcore"
  assert store.list() == []


@pytest.mark.parametrize("stored_kind", ["local", "agentcore"])
@pytest.mark.parametrize("action", ["record", "open"])
def test_store_refuses_conflicting_placement_kind(
  tmp_path: Path, stored_kind: Literal["local", "agentcore"], action: str,
) -> None:
  requested_kind = "local" if stored_kind == "agentcore" else "agentcore"
  store = RuntimePlacementStore(tmp_path / "runtime_host.sqlite3", placement_kind=stored_kind)
  with pytest.raises(PlacementKindConflictError) as exc:
    if action == "record":
      store.record_placement_kind(requested_kind)
    else:
      RuntimePlacementStore(store.path, placement_kind=requested_kind)
  assert exc.value.stored_kind == stored_kind
  assert exc.value.requested_kind == requested_kind
  assert str(exc.value) == f"placement root is stamped for backend {stored_kind!r}, refusing {requested_kind!r}"
  assert store.placement_kind() == stored_kind


def test_local_backend_refuses_agentcore_stamp_without_changing_it(tmp_path: Path) -> None:
  store = RuntimePlacementStore(tmp_path / "runtime_host.sqlite3", placement_kind="agentcore")
  with pytest.raises(PlacementKindConflictError) as exc:
    LocalProcessRuntimeBackend(checkout=_CHECKOUT, placement_root=tmp_path, org_claim_key=ORG_KEY)
  assert exc.value.stored_kind == "agentcore"
  assert exc.value.requested_kind == "local"
  assert store.placement_kind() == "agentcore"


def test_local_backend_stamps_placement_kind_before_any_session(tmp_path: Path) -> None:
  backend = LocalProcessRuntimeBackend(checkout=_CHECKOUT, placement_root=tmp_path, org_claim_key=ORG_KEY)
  assert RuntimePlacementStore(backend.store.path).placement_kind() == "local"
  assert backend.store.list() == []


@pytest.mark.parametrize("invalid", ["", "local-process", "unknown"])
def test_store_rejects_invalid_placement_kind(tmp_path: Path, invalid: str) -> None:
  store = RuntimePlacementStore(tmp_path / "runtime_host.sqlite3")
  with pytest.raises(ValueError, match="invalid placement_kind"):
    store.record_placement_kind(invalid)  # type: ignore[arg-type]
  assert store.placement_kind() is None
  store.record_placement_kind("local")
  with sqlite3.connect(store.path) as connection:
    connection.execute("PRAGMA ignore_check_constraints = ON")
    connection.execute("UPDATE runtime_host_meta SET placement_kind = ?", (invalid,))
  with pytest.raises(ValueError, match="invalid placement_kind"):
    store.placement_kind()


def test_store_round_trip_wal_and_states(tmp_path: Path) -> None:
  store = RuntimePlacementStore(tmp_path / "host" / "runtime_host.sqlite3")
  placement = RuntimePlacement(
    storage_id="17", url="http://127.0.0.1:12345", state="starting",
    backend="local-process", handle="123", bundle_path=str(tmp_path / "17" / "bundle.json"),
    generation=1, started_at=1791849600.0, updated_at=1791849600.0,
  )
  assert store.path == tmp_path / "host" / "runtime_host.sqlite3"
  assert store.get("17") is None
  assert store.mark("missing", "stopped") is None
  assert store.upsert(placement) == placement
  assert RuntimePlacementStore(store.path).get("17") == placement
  states: tuple[RuntimeState, ...] = ("ready", "stopped", "replaced", "starting")
  for state in states:
    marked = store.mark("17", state)
    assert marked is not None
    assert marked.state == state
    assert marked.generation == 1
    assert marked.started_at == placement.started_at
    assert marked.updated_at != placement.updated_at
  newer = replace(placement, generation=2, handle="456", state="ready")
  store.upsert(newer)
  assert store.list() == [newer]
  with sqlite3.connect(store.path) as connection:
    assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    columns = {row[1]: row[2] for row in connection.execute("PRAGMA table_info(runtime_placements)")}
    assert columns["started_at"] == "REAL"
    assert columns["updated_at"] == "REAL"
  with pytest.raises(FrozenInstanceError):
    setattr(placement, "generation", 9)


def test_the_store_records_each_generations_instance_once_and_hands_back_the_latest_earlier_one(
  tmp_path: Path,
) -> None:
  store = RuntimePlacementStore(tmp_path / "host" / "runtime_host.sqlite3")
  assert store.instance("17", 3) is None
  assert store.latest_instance_before("17", 9) is None
  store.record_instance("17", 3, 1000.0, 28800)
  # One instance per generation: a later ready for the same generation records nothing.
  store.record_instance("17", 3, 5000.0, 60)
  assert store.instance("17", 3) == PredecessorInstance(3, 1000.0, 28800)
  store.record_instance("17", 5, 2000.0, None)
  store.record_instance("18", 4, 3000.0, 28800)
  reopened = RuntimePlacementStore(store.path)
  assert reopened.instance("17", 5) == PredecessorInstance(5, 2000.0, None)
  assert reopened.latest_instance_before("17", 9) == PredecessorInstance(5, 2000.0, None)
  assert reopened.latest_instance_before("17", 5) == PredecessorInstance(3, 1000.0, 28800)
  assert reopened.latest_instance_before("17", 3) is None
  assert reopened.latest_instance_before("18", 9) == PredecessorInstance(4, 3000.0, 28800)
  assert reopened.latest_instance_before("19", 9) is None
  store.record_instance("20", 1, 10.0, 60, 0.003)
  assert reopened.instance("20", 1) == PredecessorInstance(1, 10.0, 60, 0.003)


def test_a_store_written_before_instances_were_recorded_opens_and_records(tmp_path: Path) -> None:
  path = tmp_path / "host" / "runtime_host.sqlite3"
  path.parent.mkdir()
  with closing(sqlite3.connect(path)) as connection, connection:
    connection.execute("""
      CREATE TABLE runtime_placements (
        storage_id TEXT PRIMARY KEY, url TEXT NOT NULL, state TEXT NOT NULL,
        backend TEXT NOT NULL, handle TEXT, bundle_path TEXT NOT NULL,
        generation INTEGER NOT NULL, started_at REAL NOT NULL, updated_at REAL NOT NULL,
        handle_birth TEXT
      )
    """)
  store = RuntimePlacementStore(path)
  assert store.instance("17", 1) is None
  store.record_instance("17", 1, 10.0, 60)
  assert store.instance("17", 1) == PredecessorInstance(1, 10.0, 60)


@pytest.mark.parametrize("epoch", [0, -1, True, "23", 23.0, None])
def test_restore_epoch_refuses_non_positive_integer_epochs(epoch: object) -> None:
  with pytest.raises(ValueError):
    RestoreEpoch.model_validate({"epoch": epoch})


def test_lease_boundary_models_are_frozen_and_forbid_extra_fields() -> None:
  epoch = RestoreEpoch.model_validate_json('{"epoch":23}')
  record = WriterRecord.model_validate_json(
    '{"epoch":23,"holder":"host:17","expires_at":1791849600.0,"state":"held"}',
  )
  assert epoch.epoch == record.epoch == 23
  with pytest.raises(ValueError):
    setattr(epoch, "epoch", 24)
  with pytest.raises(ValueError):
    setattr(record, "state", "released")
  with pytest.raises(ValueError):
    RestoreEpoch.model_validate({"epoch": 23, "generation": 23})
  with pytest.raises(ValueError):
    WriterRecord.model_validate({**record.model_dump(), "generation": 23})
  refused = RestoreRefused(refused=record)
  with pytest.raises(ValueError):
    setattr(refused, "refused", None)
  with pytest.raises(ValueError):
    RestoreRefused.model_validate({"refused": None, "epoch": 23})


@pytest.mark.parametrize("raw", [
  "{}", '{"epoch":23,"refused":null}', '{"refused":false}',
  '{"refused":{"epoch":23}}', '{"refused":null,"holder":"host:17"}',
])
def test_restore_result_refuses_malformed_union_members(raw: str) -> None:
  with pytest.raises(ValueError):
    RestoreResult.validate_json(raw)


def test_restore_result_parses_success_and_structured_refusals() -> None:
  success = RestoreResult.validate_json('{"epoch":23}')
  assert isinstance(success, RestoreEpoch)
  assert success.epoch == 23
  known_holder = RestoreResult.validate_json(
    '{"refused":{"epoch":23,"holder":"host:17","expires_at":1791849600.0,"state":"held"}}',
  )
  assert isinstance(known_holder, RestoreRefused)
  assert known_holder.refused == WriterRecord(
    epoch=23, holder="host:17", expires_at=1791849600.0, state="held",
  )
  unknown_holder = RestoreResult.validate_json('{"refused":null}')
  assert isinstance(unknown_holder, RestoreRefused)
  assert unknown_holder.refused is None


@pytest.mark.parametrize("change", [
  {"epoch": "23"}, {"epoch": True}, {"epoch": 0}, {"holder": 17},
  {"expires_at": "1791849600"}, {"expires_at": float("inf")},
  {"expires_at": float("nan")}, {"state": "expired"},
])
def test_writer_record_refuses_malformed_lease_events(change: dict[str, object]) -> None:
  with pytest.raises(ValueError):
    WriterRecord.model_validate({
      "epoch": 23, "holder": "host:17", "expires_at": 1791849600.0,
      "state": "held", **change,
    })


@pytest.mark.parametrize("took_over", ["first", "termination_proven", "expired"])
@pytest.mark.parametrize("released", [False, True])
def test_restore_stdout_and_the_writer_record_carry_how_the_epoch_was_won(
  took_over: str, released: bool,
) -> None:
  facts = {"took_over": took_over, "predecessor_released": released}
  won = RestoreResult.validate_json(json.dumps({"epoch": 23, **facts}))
  assert isinstance(won, RestoreEpoch)
  assert (won.epoch, won.took_over, won.predecessor_released) == (23, took_over, released)
  record = WriterRecord.model_validate({
    "epoch": 23, "holder": "host:17", "expires_at": 1791849600.0, "state": "held", **facts,
  })
  assert (record.took_over, record.predecessor_released) == (took_over, released)
  assert WriterRecord.model_validate_json(record.model_dump_json()) == record


def test_restore_stdout_and_the_writer_record_of_an_older_desk_sync_state_nothing_about_it() -> None:
  won = RestoreResult.validate_json('{"epoch":23}')
  assert isinstance(won, RestoreEpoch)
  assert (won.took_over, won.predecessor_released) == (None, None)
  record = WriterRecord.model_validate_json(
    '{"epoch":23,"holder":"host:17","expires_at":1791849600.0,"state":"held"}',
  )
  assert (record.took_over, record.predecessor_released) == (None, None)


@pytest.mark.parametrize("change", [
  {"took_over": "adopted"}, {"took_over": True}, {"took_over": 1},
  {"predecessor_released": "yes"}, {"predecessor_released": 1},
])
def test_the_epoch_facts_of_a_restore_or_a_lease_event_are_validated(change: dict[str, object]) -> None:
  with pytest.raises(ValueError):
    RestoreEpoch.model_validate({"epoch": 23, **change})
  with pytest.raises(ValueError):
    WriterRecord.model_validate({
      "epoch": 23, "holder": "host:17", "expires_at": 1791849600.0, "state": "held", **change,
    })


@pytest.fixture
def backend(tmp_path: Path) -> Iterator[LocalProcessRuntimeBackend]:
  (tmp_path / "placement_smoke_app.py").write_text(dedent("""
    import os
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route
    from agent_gateway.claim_signing_authority import GatewayClaimSigningAuthority, configured_gateway_claim_signing_authority
    from hank_model_transport.user_runtime_credentials import load_user_runtime_credentials

    async def health(request):
      return JSONResponse({"status": "ok"})

    async def claim(request):
      bundle = load_user_runtime_credentials(os.environ)
      authority = configured_gateway_claim_signing_authority(required=True)
      approval_authority = GatewayClaimSigningAuthority(bundle.approval_claim_signing.key)
      return JSONResponse({
        "claim_environment": authority.sign_user_claim(
          user_id=bundle.claim_signing.user_id, user_email=bundle.user.email,
        ),
        "approval_claim_environment": approval_authority.sign_user_claim(
          user_id=bundle.approval_claim_signing.user_id, user_email=bundle.user.email,
        ),
        "storage_id": bundle.storage_id,
        "pid": os.getpid(),
        "data_dir": os.environ["USER_DATA_DIR"],
        "approval_local_paths": [
          name for name in (
            "GATEWAY_APPROVAL_DB_PATH", "AGENT_AUTONOMOUS_APPROVALS_DB_PATH",
            "AGENT_AUTONOMOUS_APPROVAL_DECISIONS_PATH", "GATEWAY_APPROVAL_AUDIT_DIR",
          ) if name in os.environ
        ],
        "approvals_egress_url": os.environ.get("HANK_APPROVALS_EGRESS_URL"),
        "chat_log_dir": os.environ.get("GATEWAY_CHAT_LOG_DIR"),
        "subject_public_keys": os.environ.get("GATEWAY_SUBJECT_ASSERTION_ED25519_PUBLIC_KEYS"),
        "gateway_base_url": os.environ.get("GATEWAY_BASE_URL"),
        "unsafe_environment": [
          name for name in (
            "AGENT_API_USER_CLAIM_HMAC_KEY", "GATEWAY_USER_KEYS", "GATEWAY_API_KEY_WEB",
          ) if name in os.environ
        ],
      })

    async def detach(request):
      # What a run's sentinel does: a child in its own session, environment inherited.
      import subprocess
      import sys
      child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(600)"],
        start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
      )
      return JSONResponse({"pid": child.pid})

    async def run_bash_detach(request):
      # The real run_bash path: a command that leaves its lifeline group with a new session.
      from api.local_tools import run_bash

      command = (
        "python3 -c 'import subprocess, sys; "
        "print(subprocess.Popen([sys.executable, \\"-c\\", \\"import time; time.sleep(600)\\"], "
        "start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, "
        "stderr=subprocess.DEVNULL).pid)'"
      )
      # On the app's own loop: the placement serves on uvicorn's, which is uvloop.
      result, error = await run_bash({"command": command, "timeout_ms": 20000})
      assert error is None, error
      return JSONResponse({"pid": int(result["stdout"].strip())})

    async def setsid_child(request):
      # What a run tool spawned from the placement's group does when it daemonizes: a child
      # that leaves the group and session at once, under a curated env that holds no token.
      import subprocess
      import sys

      child = subprocess.Popen(
        [sys.executable, "-c", "import os, time; os.setsid(); time.sleep(600)"],
        env={"PATH": os.environ["PATH"]}, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
      )
      return JSONResponse({"child": child.pid})

    async def scrubbed_child(request):
      # A run process (own session, environment inherited) whose subprocess is started with a
      # curated env: it keeps PATH and nothing else, so it carries no epoch token.
      import subprocess
      import sys

      run = subprocess.Popen(
        [sys.executable, "-c",
         "import os, subprocess, sys, time; "
         "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'], "
         "env={'PATH': os.environ['PATH']}); print(child.pid, flush=True); time.sleep(600)"],
        start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, text=True,
      )
      return JSONResponse({"run": run.pid, "child": int(run.stdout.readline())})

    async def nondumpable_detach(request):
      # A run: a sentinel in its own session, whose contained child (own session, non-dumpable
      # as `child_containment` makes it) writes the desk. Its parent chain is the only link.
      import subprocess
      import sys
      from pathlib import Path

      sentinel = subprocess.Popen(
        [sys.executable, str(Path(__file__).with_name("nondumpable_sentinel.py"))],
        start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, text=True,
      )
      return JSONResponse({"sentinel": sentinel.pid, "child": int(sentinel.stdout.readline())})

    app = Starlette(routes=[
      Route("/health", health), Route("/claim", claim), Route("/detach", detach),
      Route("/run_bash_detach", run_bash_detach), Route("/nondumpable_detach", nondumpable_detach),
      Route("/scrubbed_child", scrubbed_child), Route("/setsid_child", setsid_child),
    ])
  """))
  (tmp_path / "nondumpable_sentinel.py").write_text(dedent("""
    import subprocess
    import sys
    import time

    child = subprocess.Popen(
      [sys.executable, "-c",
       "import ctypes, time; assert ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) == 0; "
       "print('ready', flush=True); time.sleep(600)"],
      start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True,
    )
    assert child.stdout.readline().strip() == "ready"
    print(child.pid, flush=True)
    time.sleep(600)
  """))
  checkout = Path(__file__).resolve().parents[3]
  runtime = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path / "placements", org_claim_key=ORG_KEY,
    app="placement_smoke_app:app", python=sys.executable,
    extra_env={
      **os.environ,
      "PYTHONPATH": tree_pythonpath(tmp_path, checkout),
      "AGENT_API_USER_CLAIM_HMAC_KEY": ORG_KEY,
      "GATEWAY_USER_KEYS": json.dumps([{"slug": "other-user", "risk_user_id": 18, "key": "other-user-secret"}]),
      "GATEWAY_API_KEY_WEB": "shared-web-operator-authority",
      "GATEWAY_SUBJECT_ASSERTION_ED25519_PUBLIC_KEYS": SUBJECT_PUBLIC_KEYS,
      # The shared tier's own state roots must not reach a user runtime.
      "GATEWAY_APPROVAL_DB_PATH": str(tmp_path / "shared" / "approvals.sqlite3"),
      "AGENT_AUTONOMOUS_APPROVALS_DB_PATH": str(tmp_path / "shared" / "approvals.sqlite3"),
      "AGENT_AUTONOMOUS_APPROVAL_DECISIONS_PATH": str(tmp_path / "shared" / "decisions.jsonl"),
      "GATEWAY_APPROVAL_AUDIT_DIR": str(tmp_path / "shared" / "audit"),
      "HANK_APPROVALS_EGRESS_URL": APPROVALS_EGRESS_URL,
      "GATEWAY_CHAT_LOG_DIR": str(tmp_path / "shared" / "chat"),
      # The edge's own origin (the shared pair's .env value) must not name a user runtime's gateway.
      "GATEWAY_BASE_URL": "https://localhost:8000",
    },
  )
  try:
    yield runtime
  finally:
    for placement in runtime.store.list():
      runtime.stop(placement)


def _desk(tmp_path: Path) -> DeskReplica:
  return DeskReplica(
    url=str(tmp_path / "replicas"), aws_access_key_id=None, aws_secret_access_key=None,
    aws_session_token=None, expires_at=None,
  )


def _gone(pid: str | None) -> None:
  assert pid is not None
  with pytest.raises(ProcessLookupError):
    os.kill(int(pid), 0)


def test_refused_desk_lease_never_mints_or_starts_a_runtime(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
  desk = _desk(tmp_path)
  writer_path = Path(desk.url) / "users" / "17" / "writer.json"
  writer_path.parent.mkdir(parents=True)
  writer = WriterRecord(
    epoch=31, holder="other-host:123", expires_at=time.time() + DESK_LEASE_SECONDS,
    state="held",
  )
  writer_path.write_text(writer.model_dump_json())

  def unexpected_spawn(*args: object, **kwargs: object) -> None:
    pytest.fail("a refused lease must not spawn a runtime")

  monkeypatch.setattr(backend, "_spawn", unexpected_spawn)
  with pytest.raises(DeskLeaseRefused, match="holder epoch 31") as caught:
    backend.start("17", IDENTITY, desk)

  assert "other-host:123" in str(caught.value)
  assert "Finding: desk writer lease LOST/refused" in str(caught.value)
  assert caught.value.record == writer
  assert backend.store.get("17") is None
  assert not (backend.placement_root / "17" / "bundle.json").exists()
  assert WriterRecord.model_validate_json(writer_path.read_bytes()) == writer


def test_won_replica_epoch_is_the_generation_despite_local_history(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  desk = _desk(tmp_path)
  writer_path = Path(desk.url) / "users" / "17" / "writer.json"
  writer_path.parent.mkdir(parents=True)
  writer_path.write_text(WriterRecord(
    epoch=40, holder="previous-host:123", expires_at=time.time(), state="released",
  ).model_dump_json())
  backend.store.upsert(RuntimePlacement(
    storage_id="17", url="http://127.0.0.1:12345", state="stopped",
    backend="local-process", handle=None,
    bundle_path=str(backend.placement_root / "17" / "bundle.json"),
    generation=999, started_at=1791849600.0, updated_at=1791849600.0,
  ))
  replica_note = writer_path.parent / "files" / "workspace" / "replica-only.txt"
  replica_note.parent.mkdir(parents=True)
  replica_note.write_text("not restored without Litestream")

  placement = backend.start("17", IDENTITY, desk)

  assert placement.generation == 41
  assert backend.store.get("17") == placement
  bundle = load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: placement.bundle_path})
  assert bundle is not None
  assert bundle.generation == 41
  assert bundle.approval_claim_signing.key == placement_approval_claim_key(bundle.placement_secret)
  writer = WriterRecord.model_validate_json(writer_path.read_bytes())
  assert writer.epoch == 41
  assert writer.state == "held"
  assert not (
    backend.placement_root / "17" / "user-data" / "users" / "17"
    / "workspace" / "replica-only.txt"
  ).exists()
  backend.stop(placement)
  assert WriterRecord.model_validate_json(writer_path.read_bytes()).state == "released"
  assert replica_note.read_text() == "not restored without Litestream"


def _bundle_of(placement: RuntimePlacement):
  bundle = load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: placement.bundle_path})
  assert bundle is not None
  return bundle


def test_a_first_local_start_hands_how_the_epoch_was_won_and_no_fence(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  placement = backend.start("17", IDENTITY, _desk(tmp_path))
  bundle = _bundle_of(placement)
  assert (bundle.generation, bundle.took_over, bundle.predecessor_released) == (1, "first", False)
  assert bundle.fence is False
  # The local backend has no instance whose start the edge could time.
  assert bundle.predecessor_instance is None
  assert backend.store.instance("17", 1) is None


def _confirmed_stops(runtime: LocalProcessRuntimeBackend) -> dict[str, int]:
  with sqlite3.connect(runtime.store.path) as connection:
    return dict(connection.execute("SELECT storage_id, generation FROM confirmed_stops").fetchall())


def _reloaded(backend: LocalProcessRuntimeBackend) -> LocalProcessRuntimeBackend:
  return LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=backend.placement_root, org_claim_key=ORG_KEY,
    app="placement_smoke_app:app", python=sys.executable, extra_env=backend._extra_env,
  )


def test_a_confirmed_stop_then_start_hands_predecessor_stopped_generation(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  desk = _desk(tmp_path)
  first = backend.start("17", IDENTITY, desk)
  assert _bundle_of(first).predecessor_stopped_generation is None
  assert _bundle_of(first).placement == "local"
  backend.stop(first)
  assert _confirmed_stops(backend) == {"17": first.generation}
  bundle = _bundle_of(backend.start("17", IDENTITY, desk))
  assert (bundle.generation, bundle.took_over, bundle.predecessor_stopped_generation) == (
    first.generation + 1, "termination_proven", first.generation,
  )
  assert _confirmed_stops(backend) == {}


def test_an_unconfirmed_stop_hands_no_predecessor_stopped_generation(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
  desk = _desk(tmp_path)
  first = backend.start("17", IDENTITY, desk)
  monkeypatch.setattr(backend, "_kill_epoch_processes", lambda *args, **kwargs: False)
  backend.stop(first)
  assert _confirmed_stops(backend) == {}
  monkeypatch.undo()
  bundle = _bundle_of(backend.start("17", IDENTITY, desk))
  assert bundle.predecessor_stopped_generation is None


def test_the_confirmed_stop_survives_a_backend_restart(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  desk = _desk(tmp_path)
  first = backend.start("17", IDENTITY, desk)
  backend.stop(first)
  runtime = _reloaded(backend)
  try:
    started = runtime.start("17", IDENTITY, desk)
    bundle = _bundle_of(started)
    assert (bundle.generation, bundle.predecessor_stopped_generation) == (
      first.generation + 1, first.generation,
    )
  finally:
    current = runtime.store.get("17")
    assert current is not None
    runtime.stop(current)


@pytest.mark.parametrize("state", ["held", "released"])
def test_an_expired_win_hands_no_predecessor_stopped_generation(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
  state: Literal["held", "released"],
) -> None:
  desk = _desk(tmp_path)
  writer_path = Path(desk.url) / "users" / "17" / "writer.json"
  writer_path.parent.mkdir(parents=True)
  writer_path.write_text(WriterRecord(
    epoch=40, holder="previous-host:123", expires_at=time.time() - 1, state=state,
  ).model_dump_json())
  assert _bundle_of(backend.start("17", IDENTITY, desk)).predecessor_stopped_generation is None


def test_a_retried_start_after_a_failed_restore_hands_no_predecessor_stopped_generation(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
  desk = _desk(tmp_path)
  first = backend.start("17", IDENTITY, desk)
  backend.stop(first)
  real = backend._run_restore

  def failing(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("restore failed")

  monkeypatch.setattr(backend, "_run_restore", failing)
  with pytest.raises(RuntimeError):
    backend.start("17", IDENTITY, desk)
  assert _confirmed_stops(backend) == {}
  monkeypatch.setattr(backend, "_run_restore", real)
  assert _bundle_of(backend.start("17", IDENTITY, desk)).predecessor_stopped_generation is None


def test_predecessor_stopped_generation_round_trips_and_old_bundles_read_none() -> None:
  bundle = mint_user_runtime_credentials(
    org_claim_key=ORG_KEY, identity=IDENTITY, storage_id="17",
    desk=_desk(Path("/tmp")), generation=2,
    took_over="termination_proven", predecessor_released=False, predecessor_stopped_generation=1,
    placement="local",
  )
  assert bundle_from_json(bundle_to_json(bundle)).predecessor_stopped_generation == 1
  old = bundle_to_json(bundle)
  del old["predecessor_stopped_generation"]
  assert bundle_from_json(old).predecessor_stopped_generation is None
  for bad in (0, -1, True, "1", 1.5):
    old["predecessor_stopped_generation"] = bad
    with pytest.raises(ValueError):
      bundle_from_json(old)


def _mint_for_parse(**fields: Any) -> dict[str, Any]:
  bundle = mint_user_runtime_credentials(
    org_claim_key=ORG_KEY, identity=IDENTITY, storage_id="17", desk=_desk(Path("/tmp")),
    generation=2, took_over="termination_proven", predecessor_released=False,
    predecessor_stopped_generation=1, placement="local",
  )
  return {**bundle_to_json(bundle), **fields}


def test_an_old_bundle_without_placement_parses_as_none() -> None:
  old = _mint_for_parse()
  del old["placement"], old["predecessor_stopped_generation"]
  assert bundle_from_json(old).placement is None


@pytest.mark.parametrize("fields", [
  {"placement": "agentcore"},
  {"placement": None},
  {"took_over": "expired"},
  {"took_over": "first", "predecessor_released": True},
  {"fence": True},
  {"predecessor_stopped_generation": 2},
  {"predecessor_stopped_generation": 3},
  {"placement": "lambda"},
  {"placement": 1},
], ids=[
  "hosted", "unplaced", "expired", "first", "fenced", "equals-generation", "later-than-generation",
  "unknown-kind", "non-string",
])
def test_a_bundle_names_its_placement_and_hands_stop_only_from_local_termination_proven(
  fields: dict[str, Any],
) -> None:
  assert bundle_from_json(_mint_for_parse()).predecessor_stopped_generation == 1
  with pytest.raises(ValueError):
    bundle_from_json(_mint_for_parse(**fields))


def test_a_confirmed_local_takeover_is_termination_proven_and_hands_no_fence(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  desk = _desk(tmp_path)
  first = backend.start("17", IDENTITY, desk)
  assert first.handle is not None
  os.killpg(int(first.handle), signal.SIGKILL)
  backend._processes["17"].wait(timeout=5)
  replacement = backend.start("17", IDENTITY, desk)
  bundle = _bundle_of(replacement)
  assert (bundle.generation, bundle.took_over, bundle.predecessor_released) == (
    first.generation + 1, "termination_proven", False,
  )
  assert bundle.fence is False
  assert bundle.predecessor_instance is None


@pytest.mark.parametrize(("state", "released"), [("held", False), ("released", True)])
def test_a_local_takeover_after_expiry_is_expired_and_hands_no_fence(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
  state: Literal["held", "released"], released: bool,
) -> None:
  desk = _desk(tmp_path)
  writer_path = Path(desk.url) / "users" / "17" / "writer.json"
  writer_path.parent.mkdir(parents=True)
  writer_path.write_text(WriterRecord(
    epoch=40, holder="previous-host:123", expires_at=time.time() - 1, state=state,
  ).model_dump_json())
  bundle = _bundle_of(backend.start("17", IDENTITY, desk))
  assert (bundle.generation, bundle.took_over, bundle.predecessor_released) == (41, "expired", released)
  assert bundle.fence is False
  assert bundle.predecessor_instance is None


@pytest.mark.parametrize("action", ["start", "replace"])
@pytest.mark.parametrize("reload_backend", [False, True], ids=["managed", "persisted"])
def test_killed_placement_takes_over_its_held_epoch_without_waiting(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, action: str, reload_backend: bool,
) -> None:
  desk = _desk(tmp_path)
  first = backend.start("17", IDENTITY, desk)
  assert first.handle is not None and first.handle_birth
  writer_path = Path(desk.url) / "users" / "17" / "writer.json"
  os.killpg(int(first.handle), signal.SIGKILL)
  backend._processes["17"].wait(timeout=5)
  held = WriterRecord.model_validate_json(writer_path.read_bytes())
  assert held.state == "held"
  assert held.epoch == first.generation
  assert time.time() < held.expires_at
  runtime = (
    LocalProcessRuntimeBackend(
      checkout=_CHECKOUT,
      placement_root=backend.placement_root, org_claim_key=ORG_KEY,
      app="placement_smoke_app:app", python=sys.executable, extra_env=backend._extra_env,
    )
    if reload_backend else backend
  )
  try:
    replacement = (
      runtime.start("17", IDENTITY, desk) if action == "start" else runtime.replace(first)
    )
    assert replacement.state == "ready"
    assert replacement.generation == first.generation + 1
    assert time.time() < held.expires_at
    assert runtime.health(replacement)
    writer = WriterRecord.model_validate_json(writer_path.read_bytes())
    assert writer.epoch == replacement.generation
    assert writer.state == "held"
    bundle = load_user_runtime_credentials({
      USER_RUNTIME_CREDENTIALS_FILE_ENV: replacement.bundle_path,
    })
    assert bundle is not None and bundle.generation == writer.epoch
    runtime.stop(first)
    assert runtime.store.get("17") == replacement
    assert runtime.health(replacement)
  finally:
    if reload_backend:
      current = runtime.store.get("17")
      assert current is not None
      runtime.stop(current)


def test_killed_leader_cannot_leave_a_gateway_alive_during_takeover(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  desk = _desk(tmp_path)
  first = backend.start("17", IDENTITY, desk)
  assert first.handle is not None
  with urlopen(first.url + "/claim") as response:
    gateway_pid = json.load(response)["pid"]
  os.kill(int(first.handle), signal.SIGKILL)
  backend._processes["17"].wait(timeout=5)
  assert not backend.health(first)
  writer_path = Path(desk.url) / "users" / "17" / "writer.json"
  held = WriterRecord.model_validate_json(writer_path.read_bytes())
  assert held.state == "held"
  assert time.time() < held.expires_at
  replacement = backend.start("17", IDENTITY, desk)
  assert replacement.generation == first.generation + 1
  assert time.time() < held.expires_at
  assert backend.health(replacement)
  _gone(str(gateway_pid))
  writer = WriterRecord.model_validate_json(writer_path.read_bytes())
  assert writer.epoch == replacement.generation
  assert writer.state == "held"


def test_confirmed_takeover_refuses_other_epoch_and_consumes_the_proof(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  desk = _desk(tmp_path)
  first = backend.start("17", IDENTITY, desk)
  assert first.handle is not None
  os.killpg(int(first.handle), signal.SIGKILL)
  backend._processes["17"].wait(timeout=5)
  writer_path = Path(desk.url) / "users" / "17" / "writer.json"
  held = WriterRecord.model_validate_json(writer_path.read_bytes())
  other = held.model_copy(update={"epoch": held.epoch + 1, "holder": "other-host:123"})
  writer_path.write_text(other.model_dump_json())
  with pytest.raises(DeskLeaseRefused) as caught:
    backend.start("17", IDENTITY, desk)
  assert caught.value.record == other
  assert WriterRecord.model_validate_json(writer_path.read_bytes()) == other
  assert not backend._processes
  writer_path.write_text(held.model_dump_json())
  with pytest.raises(DeskLeaseRefused) as caught:
    backend.start("17", IDENTITY, desk)
  assert caught.value.record == held
  assert WriterRecord.model_validate_json(writer_path.read_bytes()) == held


def test_confirmed_takeover_does_not_cross_replica_urls(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  desk = _desk(tmp_path)
  first = backend.start("17", IDENTITY, desk)
  assert first.handle is not None
  os.killpg(int(first.handle), signal.SIGKILL)
  backend._processes["17"].wait(timeout=5)
  other_desk = _desk(tmp_path / "other")
  writer_path = Path(other_desk.url) / "users" / "17" / "writer.json"
  writer_path.parent.mkdir(parents=True)
  other = WriterRecord(
    epoch=first.generation, holder="other-host:123",
    expires_at=time.time() + DESK_LEASE_SECONDS, state="held",
  )
  writer_path.write_text(other.model_dump_json())
  with pytest.raises(DeskLeaseRefused) as caught:
    backend.start("17", IDENTITY, other_desk)
  assert caught.value.record == other
  assert WriterRecord.model_validate_json(writer_path.read_bytes()) == other
  assert not backend._processes


@pytest.mark.parametrize(("state", "proof"), [
  ("ready", "missing-handle"), ("ready", "missing-birth"), ("ready", "mismatched-birth"),
  ("ready", "unknown-birth"), ("stopped", "missing-handle"),
])
def test_unconfirmed_placement_cannot_take_over_a_held_writer(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, monkeypatch: pytest.MonkeyPatch,
  proof: str, state: RuntimeState,
) -> None:
  desk = _desk(tmp_path)
  first = backend.start("17", IDENTITY, desk)
  assert first.handle is not None and first.handle_birth
  reloaded = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=backend.placement_root, org_claim_key=ORG_KEY,
    app="placement_smoke_app:app", python=sys.executable, extra_env=backend._extra_env,
  )
  unconfirmed = replace(
    first, state=state,
    handle=None if proof == "missing-handle" else first.handle,
    handle_birth=None if proof == "missing-birth" else first.handle_birth,
  )
  backend.store.upsert(unconfirmed)
  signals: list[tuple[int, int]] = []
  real_killpg = os.killpg

  def killpg(pid: int, signum: int) -> None:
    signals.append((pid, signum))
    assert signum == 0, "unconfirmed ownership must never signal a placement"
    real_killpg(pid, signum)

  with monkeypatch.context() as patched:
    patched.setattr(reloaded, "_probe", lambda url: RuntimeReadiness(False, "unreachable", url))
    patched.setattr(placement_module.os, "killpg", killpg)
    if proof in ("mismatched-birth", "unknown-birth"):
      patched.setattr(
        placement_module, "pid_birth_token",
        lambda pid: "another-process-birth" if proof == "mismatched-birth" else "",
      )
    with pytest.raises(DeskLeaseRefused) as caught:
      reloaded.start("17", IDENTITY, desk)
  assert caught.value.record is not None
  assert caught.value.record.epoch == first.generation
  assert caught.value.record.state == "held"
  assert not reloaded._processes
  assert all(signum == 0 for _, signum in signals)
  assert backend._processes["17"].poll() is None
  assert backend.health(first)


def test_two_backend_roots_share_exactly_one_replica_writer(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  other = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path / "other-placements", org_claim_key=ORG_KEY,
    app="placement_smoke_app:app", python=sys.executable, extra_env=backend._extra_env,
  )
  desk = _desk(tmp_path)

  def start(runtime: LocalProcessRuntimeBackend) -> RuntimePlacement | DeskLeaseRefused:
    try:
      return runtime.start("17", IDENTITY, desk)
    except DeskLeaseRefused as exc:
      return exc

  try:
    with ThreadPoolExecutor(max_workers=2) as threads:
      outcomes = list(threads.map(start, (backend, other)))
    started = [outcome for outcome in outcomes if isinstance(outcome, RuntimePlacement)]
    refused = [outcome for outcome in outcomes if isinstance(outcome, DeskLeaseRefused)]
    assert len(started) == len(refused) == 1
    assert started[0].state == "ready"
    assert started[0].generation == 1
    assert sum(
      runtime.store.get("17") is not None for runtime in (backend, other)
    ) == 1
    writer = WriterRecord.model_validate_json(
      (Path(desk.url) / "users" / "17" / "writer.json").read_bytes(),
    )
    assert writer.epoch == started[0].generation
    assert writer.state == "held"
  finally:
    for placement in other.store.list():
      other.stop(placement)


def test_runtime_retains_subject_public_keys_without_shared_secrets(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  placement = backend.start("17", IDENTITY, _desk(tmp_path))
  with urlopen(placement.url + "/claim") as response:
    runtime_environment = json.load(response)
  assert runtime_environment["subject_public_keys"] == SUBJECT_PUBLIC_KEYS
  assert runtime_environment["unsafe_environment"] == []


def test_a_placed_runtime_names_its_own_origin_as_its_gateway(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  placement = backend.start("17", IDENTITY, _desk(tmp_path))
  with urlopen(placement.url + "/claim") as response:
    runtime_environment = json.load(response)
  assert runtime_environment["gateway_base_url"] == placement.url
  assert runtime_environment["approvals_egress_url"] == APPROVALS_EGRESS_URL
  assert runtime_environment["approval_local_paths"] == []


@pytest.mark.parametrize("approval_url", [
  "http://127.0.0.1:18350/egress/approvals", "https://edge.example.test/egress/approvals",
])
def test_local_approvals_egress_uses_explicit_url(
  tmp_path: Path, approval_url: str,
) -> None:
  runtime = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path / "placements", org_claim_key=ORG_KEY,
    extra_env={"HANK_APPROVALS_EGRESS_URL": approval_url, "GATEWAY_BASE_URL": "https://other.test"},
  )
  environ = runtime._environment(tmp_path / "placements" / "17" / "user-data", "17")
  assert environ["HANK_APPROVALS_EGRESS_URL"] == approval_url
  assert environ["HANK_APPROVAL_TRANSPORT"] == "local"


def test_a_placed_runtime_keeps_its_research_store_in_its_own_desk(tmp_path: Path) -> None:
  # On :8010 the edge's RESEARCH_WORKSPACE_DATA_DIR reached the runtime: research.db and every
  # scan payload were written under the edge's user-data root, outside the desk, and a manual
  # idea answered accepted_pending with "<file> is outside the desk" (2026-11-17).
  edge_root = tmp_path / "edge-user-data"
  runtime = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path / "placements", org_claim_key=ORG_KEY,
    extra_env={
      "HANK_APPROVALS_EGRESS_URL": APPROVALS_EGRESS_URL,
      "USER_DATA_DIR": str(edge_root), "RESEARCH_WORKSPACE_DATA_DIR": str(edge_root),
    },
  )
  own = tmp_path / "placements" / "17" / "user-data"
  environ = runtime._environment(own, "17")
  assert environ["USER_DATA_DIR"] == str(own)
  assert environ["RESEARCH_WORKSPACE_DATA_DIR"] == str(own)


@pytest.mark.parametrize("source", ["dotenv", "parameter_store"])
def test_a_placed_runtime_after_bootstrap_holds_none_of_the_names_the_router_keeps_from_it(
  tmp_path: Path, source: str,
) -> None:
  # On :8010 a placed runtime's bootstrap_env refilled the web key, the whole roster and the claim
  # key: first from the host's root dotenv the router's environment named, then from the
  # development parameter store (USE_SSM_SECRETS inherited, setdefault). The launcher seals the
  # environment, and the start loads no source at all.
  kept = ("GATEWAY_API_KEY_WEB", "GATEWAY_USER_KEYS", "AGENT_API_USER_CLAIM_HMAC_KEY", "GATEWAY_RELAY_KEYS")
  root_dotenv = tmp_path / "root.env"
  root_dotenv.write_text("".join(f"{name}=host-{name.lower()}\n" for name in kept), encoding="utf-8")
  api_dotenv = tmp_path / "api.env"
  api_dotenv.write_text("GATEWAY_API_KEY_WEB=host-api-web\n", encoding="utf-8")
  extra_env = {"HANK_APPROVALS_EGRESS_URL": APPROVALS_EGRESS_URL, "PATH": os.environ.get("PATH", "")}
  if source == "dotenv":
    extra_env.update({
      "USE_SSM_SECRETS": "false",
      "AI_EXCEL_ADDIN_DOTENV": str(root_dotenv), "AI_EXCEL_ADDIN_API_DOTENV": str(api_dotenv),
    })
  else:
    extra_env.update({"USE_SSM_SECRETS": "true", "ENVIRONMENT": "development"})
  runtime = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT, placement_root=tmp_path / "placements", org_claim_key=ORG_KEY, extra_env=extra_env,
  )
  environ = runtime._environment(tmp_path / "placements" / "17" / "user-data", "17")
  # The parameter store stands in as what bootstrap_env would hydrate: every kept name, by setdefault.
  probe = (
    "import json, os, sys; sys.path.insert(0, sys.argv[1]); import bootstrap_env\n"
    "def store(environment):\n"
    "  for name in sys.argv[2:]:\n"
    "    os.environ.setdefault(name, 'parameter-store-' + name.lower())\n"
    "  return {name: 'x' for name in sys.argv[2:]}\n"
    "bootstrap_env._hydrate_from_ssm = store\n"
    "bootstrap_env.bootstrap()\n"
    "print(json.dumps(sorted(n for n in sys.argv[2:] if os.environ.get(n))))\n"
  )
  completed = subprocess.run(
    [sys.executable, "-c", probe, str(_CHECKOUT), *kept],
    env={**environ, "PYTHONPATH": os.environ.get("PYTHONPATH", "")}, cwd=tmp_path,
    capture_output=True, text=True, timeout=60, check=False,
  )
  assert completed.returncode == 0, completed.stderr[-2000:]
  assert json.loads(completed.stdout.strip().splitlines()[-1]) == []


def test_a_placed_runtimes_risk_servers_are_handed_a_dotenv_without_the_names_the_router_keeps(
  tmp_path: Path,
) -> None:
  # Risk's MCP servers load RISK_MODULE_DOTENV with Risk's own bootstrap, which does not know the
  # seal. On :8010 that file was the gateway's copy, holding the claim key the router strips.
  from dotenv import dotenv_values

  kept = ("AGENT_API_USER_CLAIM_HMAC_KEY", "GATEWAY_USER_KEYS", "GATEWAY_API_KEY_WEB", "IBKR_RELAY_INTERNAL_TOKEN")
  risk_dotenv = tmp_path / "risk.env"
  source_text = (
    "# Risk\nDATABASE_URL=postgresql://risk@localhost/risk\n"
    + "".join(f"{name}=host-{name.lower()}\n" for name in kept)
    + "export FMP_API_KEY='fmp value'\nRISK_API_URL=\"http://127.0.0.1:5001\"\n"
  )
  risk_dotenv.write_text(source_text, encoding="utf-8")
  runtime = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT, placement_root=tmp_path / "placements", org_claim_key=ORG_KEY,
    extra_env={
      "HANK_APPROVALS_EGRESS_URL": APPROVALS_EGRESS_URL, "RISK_MODULE_DOTENV": str(risk_dotenv),
      "PATH": os.environ.get("PATH", ""),
    },
  )
  user_data = tmp_path / "placements" / "17" / "user-data"
  environ = runtime._environment(user_data, "17")

  handed = Path(environ["RISK_MODULE_DOTENV"])
  assert handed != risk_dotenv
  assert stat.S_IMODE(handed.stat().st_mode) == 0o600
  assert dotenv_values(handed) == {
    "DATABASE_URL": "postgresql://risk@localhost/risk", "FMP_API_KEY": "fmp value",
    "RISK_API_URL": "http://127.0.0.1:5001",
  }
  assert risk_dotenv.read_text(encoding="utf-8") == source_text  # the router's own file is untouched

  # A stripped name whose value spans lines cannot be dropped line by line: the placement refuses.
  risk_dotenv.write_text('AGENT_API_USER_CLAIM_HMAC_KEY="first\nsecond"\nDATABASE_URL=x\n', encoding="utf-8")
  with pytest.raises(RuntimeStartupError) as refused:
    runtime._environment(user_data, "17")
  assert refused.value.reason == "risk_dotenv_unusable"
  assert not (user_data.parent / "risk_module_dotenv.env").exists()


_DOTENV_PATH_NAME = re.compile(r"\b([A-Z][A-Z0-9_]*_DOTENV)\b")
# Code that runs in a placed runtime or decides what its children are handed.
_RUNTIME_CODE_ROOTS = ("api", "packages/agent-gateway/agent_gateway", "mcp_servers")


def _runtime_code_files() -> list[Path]:
  files = [_CHECKOUT / "bootstrap_env.py"]
  for root in _RUNTIME_CODE_ROOTS:
    files.extend(
      path for path in sorted((_CHECKOUT / root).rglob("*.py"))
      if "tests" not in path.relative_to(_CHECKOUT).parts
    )
  return files


def test_every_dotenv_path_the_runtime_can_be_handed_reaches_it_without_a_router_kept_name(
  tmp_path: Path,
) -> None:
  # Every *_DOTENV name a template or the runtime code mentions is a path some code may load:
  # each one the router hands on is a copy without the list's names.
  from dotenv import dotenv_values

  from agent_gateway.autonomous_child_server_dotenv import AUTONOMOUS_CHILD_SERVER_DOTENV_ENV
  from agent_gateway.child_environment import ROUTER_KEPT_ENV_NAMES

  sources = [*_runtime_code_files(), *sorted((_CHECKOUT / "deploy").rglob("*.json"))]
  path_names = {
    name for path in sources for name in _DOTENV_PATH_NAME.findall(path.read_text(encoding="utf-8"))
  } - {AUTONOMOUS_CHILD_SERVER_DOTENV_ENV}
  assert "RISK_MODULE_DOTENV" in path_names, "the search missed the Risk servers' dotenv"
  extra_env = {"HANK_APPROVALS_EGRESS_URL": APPROVALS_EGRESS_URL, "PATH": os.environ.get("PATH", "")}
  for name in sorted(path_names):
    source = tmp_path / f"{name}.source"
    source.write_text(
      "OWN_SETTING=kept\n" + "".join(f"{kept}=host-value\n" for kept in sorted(ROUTER_KEPT_ENV_NAMES)),
      encoding="utf-8",
    )
    extra_env[name] = str(source)
  runtime = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT, placement_root=tmp_path / "placements", org_claim_key=ORG_KEY, extra_env=extra_env,
  )
  environ = runtime._environment(tmp_path / "placements" / "17" / "user-data", "17")

  for name in sorted(path_names):
    if name in ROUTER_KEPT_ENV_NAMES:
      assert name not in environ, name
      continue
    assert dotenv_values(environ[name]) == {"OWN_SETTING": "kept"}, name


def test_a_sibling_servers_dotenv_delivers_no_router_kept_name_to_any_child(tmp_path: Path) -> None:
  # The sibling-dotenv route: even a template that declares a kept name on a server's env block
  # (the declared exemption) gets none of them, and no child projection admits one.
  from agent_gateway.autonomous_child_server_dotenv import decode_server_dotenv, server_dotenv_payload
  from agent_gateway.child_environment import CHILD_ENVIRONMENT_ALLOWLISTS, ROUTER_KEPT_ENV_NAMES
  from agent_gateway.mcp_client_config import DEFAULT_ENV_ALLOWLIST

  sibling = tmp_path / "sibling"
  sibling.mkdir()
  (sibling / ".env").write_text(
    "SIBLING_SETTING=its-own\n" + "".join(f"{name}=sibling-value\n" for name in sorted(ROUTER_KEPT_ENV_NAMES)),
    encoding="utf-8",
  )
  template = tmp_path / "template.json"
  template.write_text(json.dumps({"mcpServers": {"sibling-mcp": {
    "command": "sibling-server", "cwd": str(sibling),
    "env": {name: f"${{{name}}}" for name in sorted(ROUTER_KEPT_ENV_NAMES)},
  }}}), encoding="utf-8")

  payload = decode_server_dotenv(server_dotenv_payload({"MCP_CONFIG_TEMPLATE": str(template)}, gateway_environ={}))

  assert payload == {"sibling-mcp": {"SIBLING_SETTING": "its-own"}}
  # The kept secrets never pass a child projection. The kept dotenv PATHS may (an unplaced
  # gateway's autonomous child reads its host's file); a placed runtime never holds one to pass,
  # since the launcher pops them, and its children's starts are sealed.
  kept_secrets = frozenset(name for name in ROUTER_KEPT_ENV_NAMES if not name.endswith("_DOTENV"))
  assert kept_secrets
  for purpose, allowed in CHILD_ENVIRONMENT_ALLOWLISTS.items():
    assert not kept_secrets & allowed, purpose
  assert not kept_secrets & DEFAULT_ENV_ALLOWLIST


def test_every_mcp_child_is_handed_a_dotenv_holding_only_what_its_server_reads(tmp_path: Path) -> None:
  # Every tier, shared included: :8000's fmp-mcp was handed the Risk checkout .env whole, signing
  # keys and all. A server gets a private copy of only the names its template entry declares.
  from dotenv import dotenv_values

  from agent_gateway.child_environment import ROUTER_KEPT_ENV_NAMES
  from agent_gateway.mcp_client_config import McpDotenvRefused, narrow_handed_dotenvs

  handed = tmp_path / "risk.env"
  handed.write_text(
    "FMP_API_KEY=fmp\nGATEWAY_SUBJECT_ASSERTION_ED25519_PRIVATE_KEY=private\nAWS_SECRET_ACCESS_KEY=aws\n"
    "QUOTED='a value with spaces and \\\\ a backslash'\nUSE_SSM_SECRETS=true\n"
    + "".join(f"{name}=kept\n" for name in sorted(ROUTER_KEPT_ENV_NAMES)),
    encoding="utf-8",
  )
  config = {"dotenv_reads": ["FMP_API_KEY", "QUOTED", "USE_SSM_SECRETS", "AGENT_API_USER_CLAIM_HMAC_KEY"]}
  env = narrow_handed_dotenvs(
    {"RISK_MODULE_DOTENV": str(handed), "AUTONOMOUS_MCP_SERVER_DOTENV": '{"x": {}}', "PATH": "/bin"},
    config, server="fmp-mcp",
  )

  copy = Path(env["RISK_MODULE_DOTENV"])
  assert copy != handed and stat.S_IMODE(copy.stat().st_mode) == 0o600
  # A declared router-kept name is still withheld; an undeclared secret never travels. Unsealed
  # (the shared tier), the parameter-store switch the server declares travels as it is.
  assert dotenv_values(copy) == {
    "FMP_API_KEY": "fmp", "QUOTED": dotenv_values(handed)["QUOTED"], "USE_SSM_SECRETS": "true",
  }
  assert "USE_SSM_SECRETS" not in env
  assert env["AUTONOMOUS_MCP_SERVER_DOTENV"] == '{"x": {}}'  # a payload, not a path
  with pytest.raises(McpDotenvRefused, match="dotenv_reads"):
    narrow_handed_dotenvs({"RISK_MODULE_DOTENV": str(handed)}, {}, server="fmp-mcp")

  # Sealed (a person's placed runtime): the copy never carries the switch, and the environment
  # turns the server's parameter store off. A declared read the file lacks comes from what the
  # router already hydrated; an undeclared or router-kept one does not.
  sealed = narrow_handed_dotenvs(
    {"RISK_MODULE_DOTENV": str(handed), "HANK_ENVIRONMENT_SEALED": "1"},
    {"dotenv_reads": [*config["dotenv_reads"], "EDGAR_API_KEY"]}, server="fmp-mcp",
    launcher_environ={
      "EDGAR_API_KEY": "from-the-store", "FMP_API_KEY": "router-copy", "AWS_SECRET_ACCESS_KEY": "aws",
      "USE_SSM_SECRETS": "true", "AGENT_API_USER_CLAIM_HMAC_KEY": "kept",
    },
  )
  assert sealed["USE_SSM_SECRETS"] == "false"
  assert dotenv_values(sealed["RISK_MODULE_DOTENV"]) == {
    "FMP_API_KEY": "fmp", "QUOTED": dotenv_values(handed)["QUOTED"], "EDGAR_API_KEY": "from-the-store",
  }


@pytest.mark.parametrize("value", ["", "0", "true", "yes", " 1", "1 ", "01"])
def test_a_malformed_seal_refuses_the_mcp_spawn(tmp_path: Path, value: str) -> None:
  # The seal's one reader: a value the launcher never writes is refused at the spawn, before any
  # copy, rather than read as unsealed (which would hand the server its whole file).
  from agent_gateway.child_environment import EnvironmentSealInvalid
  from agent_gateway.mcp_client_config import narrow_handed_dotenvs

  handed = tmp_path / "risk.env"
  handed.write_text("FMP_API_KEY=fmp\nUSE_SSM_SECRETS=true\n", encoding="utf-8")
  env = {"RISK_MODULE_DOTENV": str(handed), "HANK_ENVIRONMENT_SEALED": value}

  with pytest.raises(EnvironmentSealInvalid):
    narrow_handed_dotenvs(env, {"dotenv_reads": ["FMP_API_KEY", "USE_SSM_SECRETS"]}, server="fmp-mcp")

  assert env == {"RISK_MODULE_DOTENV": str(handed), "HANK_ENVIRONMENT_SEALED": value}


class _Spawned(Exception):
  """Raised by the capturing stdio client: the spawn's parameters are recorded and nothing starts."""


def _captured_stdio_spawn(
  name: str, config: dict[str, Any], environ: dict[str, str],
) -> dict[str, Any] | BaseException | None:
  """What `connect_stdio` hands one stdio server when the gateway's environment is `environ`: the
  spawn's parameters (command, args, env, cwd), or the exception that refused the start."""
  from agent_gateway.mcp_client import McpClientManager
  from agent_gateway.mcp_client_connections import connect_stdio

  captured: dict[str, Any] = {}

  def parameters(**kwargs: Any) -> dict[str, Any]:
    captured.update(kwargs)
    return kwargs

  def client(*_args: Any, **_kwargs: Any) -> Any:
    raise _Spawned(name)

  async def spawn() -> BaseException | None:
    manager = McpClientManager(config_path=None)
    runtime = replace(
      manager._connection_runtime(), environ=environ, preflight_stdio_executable=lambda *_args: None,
      stdio_server_parameters_factory=parameters, stdio_client_factory=client,
    )
    try:
      await connect_stdio(manager, name, json.loads(json.dumps(config)), runtime)
    except BaseException as exc:  # the refusal is the result
      return exc
    finally:
      await manager.shutdown()
    return None

  outcome = asyncio.run(spawn())
  return dict(captured) if captured else outcome


def _template_stdio_entries() -> list[tuple[str, str, dict[str, Any]]]:
  entries = []
  for template in sorted((_CHECKOUT / "deploy").rglob("*.json")):
    data = json.loads(template.read_text(encoding="utf-8"))
    servers = data.get("mcpServers") if isinstance(data, dict) else None
    for name, config in (servers or {}).items():
      if isinstance(config, dict) and config.get("command"):
        entries.append((str(template.relative_to(_CHECKOUT)), name, config))
  return entries


def _canary_hits(environ: Mapping[str, str], canaries: frozenset[str]) -> list[str]:
  """Each name whose value, or the file its value names, holds a canary. A JSON payload value
  (the autonomous child's server dotenv) is text too, so a canary inside it is found as well."""
  hits = []
  for name, value in environ.items():
    texts = [str(value)]
    try:
      path = Path(str(value))
      if str(value) and path.is_absolute() and path.is_file():
        texts.append(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
      pass
    hits.extend(name for text in texts if any(canary in text for canary in canaries))
  return sorted(set(hits))


@pytest.mark.parametrize(
  "child", ["placed_runtime", "stdio_mcp", "autonomous_child", "run_bash", "code_execute"],
)
def test_nothing_a_placed_child_is_handed_carries_a_router_kept_value(tmp_path: Path, child: str) -> None:
  # Judged by what reaches the child, however it was read: every router-kept name has a unique
  # value in the launcher's environment and in every dotenv the runtime can be handed (three
  # spellings) and beside a declared server cwd; none of those values may appear in what each
  # builder returns, nor in any file a returned value names.
  from agent_gateway.child_environment import (
    CODE_EXECUTE_ENVIRONMENT, ROUTER_KEPT_ENV_NAMES, RUN_BASH_ENVIRONMENT,
  )
  from agent_gateway.autonomous_child_server_dotenv import AUTONOMOUS_CHILD_SERVER_DOTENV_ENV
  from agent_gateway.autonomous_runner_start import _positive_autonomous_child_env
  from agent_gateway.mcp_client_config import declared_run_scoped_env, iter_exception_tree
  from model_authority.loader import PACKAGED_AUTHORITY_DIR

  canaries = {name: f"router-kept-canary-{index}-{name.lower()}" for index, name in enumerate(sorted(ROUTER_KEPT_ENV_NAMES))}
  canary_values = frozenset(canaries.values())
  spelled = "".join(
    f"{name}={value}\nexport {name}={value}\n{name}=\"{value}\"\n" for name, value in sorted(canaries.items())
  )
  sources = [*_runtime_code_files(), *sorted((_CHECKOUT / "deploy").rglob("*.json"))]
  path_names = {
    name for path in sources for name in _DOTENV_PATH_NAME.findall(path.read_text(encoding="utf-8"))
  } - {AUTONOMOUS_CHILD_SERVER_DOTENV_ENV} - ROUTER_KEPT_ENV_NAMES
  assert "RISK_MODULE_DOTENV" in path_names
  # Each name's launcher value carries its canary. The roster is parsed before it is popped (whether
  # the scope is an owner's), so its canary rides inside a well-formed one-row roster.
  launcher_values = dict(canaries)
  launcher_values["GATEWAY_USER_KEYS"] = json.dumps([{
    "key": canaries["GATEWAY_USER_KEYS"], "slug": canaries["GATEWAY_USER_KEYS"], "risk_user_id": 99,
    "role": "invite",
  }])
  launcher = {
    **launcher_values, "HANK_APPROVALS_EGRESS_URL": APPROVALS_EGRESS_URL, "PATH": os.environ.get("PATH", ""),
    "HANK_MODEL_AUTHORITY_DIR": str(PACKAGED_AUTHORITY_DIR),
  }
  for name in sorted(path_names):
    source = tmp_path / f"{name}.source"
    source.write_text("OWN_SETTING=kept\n" + spelled, encoding="utf-8")
    launcher[name] = str(source)
  sibling = tmp_path / "sibling"
  sibling.mkdir()
  (sibling / ".env").write_text("SIBLING_SETTING=its-own\n" + spelled, encoding="utf-8")
  sibling_template = tmp_path / "sibling-template.json"
  sibling_template.write_text(json.dumps({"mcpServers": {"sibling-mcp": {
    "command": "sibling-server", "cwd": str(sibling),
    "env": {name: f"${{{name}}}" for name in sorted(ROUTER_KEPT_ENV_NAMES)},
  }}}), encoding="utf-8")
  launcher["MCP_CONFIG_TEMPLATE"] = str(sibling_template)
  runtime = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT, placement_root=tmp_path / "placements", org_claim_key=ORG_KEY, extra_env=launcher,
  )
  user_data = tmp_path / "placements" / "17" / "user-data"
  placed = runtime._environment(user_data, "17")

  handed: list[tuple[str, Mapping[str, str]]] = []
  if child == "placed_runtime":
    handed.append(("placed runtime", placed))
  elif child == "run_bash":
    handed.append(("run_bash", filter_child_environment(placed, purpose=RUN_BASH_ENVIRONMENT)))
  elif child == "code_execute":
    handed.append(("code_execute", filter_child_environment(placed, purpose=CODE_EXECUTE_ENVIRONMENT)))
  elif child == "autonomous_child":
    autonomous = _positive_autonomous_child_env(
      placed, provider="anthropic", profile="research_producer", deliver=False,
    )
    assert "sibling-mcp" in autonomous.get(AUTONOMOUS_CHILD_SERVER_DOTENV_ENV, ""), "the sibling route was not taken"
    handed.append(("autonomous child", autonomous))
  else:
    spawned = 0
    for template, name, config in _template_stdio_entries():
      environ = dict(placed)
      for declared in declared_run_scoped_env(config):
        if declared not in environ and declared not in ROUTER_KEPT_ENV_NAMES:
          environ[declared] = str(tmp_path / "declared")
      outcome = _captured_stdio_spawn(name, config, environ)
      if isinstance(outcome, dict):
        spawned += 1
        handed.append((f"{template}:{name}", outcome["env"]))
      else:
        # A refusal hands nothing; it must be the spawn's own refusal, not a broken capture.
        assert outcome is not None and any(
          isinstance(error, ValueError) for error in iter_exception_tree(outcome)
        ), (template, name, outcome)
    assert spawned and any(label == "deploy/mcp.local.template.json:fmp-mcp" for label, _env in handed)

  for label, environ in handed:
    assert _canary_hits(environ, canary_values) == [], label

  # A fourth spelling, a router-kept value spanning lines, cannot be dropped line by line: refused.
  launcher["RISK_MODULE_DOTENV"] = str(tmp_path / "multiline.env")
  Path(launcher["RISK_MODULE_DOTENV"]).write_text(
    f'AGENT_API_USER_CLAIM_HMAC_KEY="{canaries["AGENT_API_USER_CLAIM_HMAC_KEY"]}\nsecond"\nOWN_SETTING=kept\n',
    encoding="utf-8",
  )
  with pytest.raises(RuntimeStartupError) as refused:
    LocalProcessRuntimeBackend(
      checkout=_CHECKOUT, placement_root=tmp_path / "refused", org_claim_key=ORG_KEY, extra_env=launcher,
    )._environment(tmp_path / "refused" / "17" / "user-data", "17")
  assert refused.value.reason == "risk_dotenv_unusable"


def test_a_template_server_handed_a_dotenv_spawns_only_on_its_declared_reads(tmp_path: Path) -> None:
  # By spawn, for every real template entry handed a dotenv: the file the server is given holds
  # only the names it declares, and without its declaration the server's start is refused.
  from dotenv import dotenv_values

  from agent_gateway.mcp_client_config import (
    DOTENV_READS_FIELD, ENV_REF_RE, McpDotenvRefused, iter_exception_tree,
  )

  entries = [
    (template, name, config) for template, name, config in _template_stdio_entries()
    if any(str(key).endswith("_DOTENV") for key in (config.get("env") or {}))
  ]
  assert entries, "no template entry is handed a dotenv: the search is wrong"
  for template, name, config in entries:
    reads = config[DOTENV_READS_FIELD]
    environ = {"PATH": os.environ.get("PATH", "")}
    dotenv_keys = sorted(key for key in config["env"] if str(key).endswith("_DOTENV"))
    for key in dotenv_keys:
      for ref in ENV_REF_RE.findall(str(config["env"][key])):
        source = tmp_path / f"{Path(template).stem}-{name}-{ref}.env"
        source.write_text(
          "".join(f"{read}=declared\n" for read in reads) + "UNDECLARED_SECRET=never-handed\n", encoding="utf-8",
        )
        environ[ref] = str(source)

    spawned = _captured_stdio_spawn(name, config, environ)
    assert isinstance(spawned, dict), (template, name, spawned)
    for key in dotenv_keys:
      copy = dotenv_values(spawned["env"][key])
      assert copy and set(copy) <= set(reads), (template, name, key)

    undeclared = {field: value for field, value in config.items() if field != DOTENV_READS_FIELD}
    refused = _captured_stdio_spawn(name, undeclared, environ)
    assert isinstance(refused, BaseException) and any(
      isinstance(error, McpDotenvRefused) for error in iter_exception_tree(refused)
    ), (template, name, refused)


def _risk_checkout() -> Path | None:
  """The Risk checkout beside this one, or where `RISK_MODULE_ROOT` names it (as a test box does)."""
  risk = Path(os.environ.get("RISK_MODULE_ROOT") or _CHECKOUT.parent / "risk_module")
  if not (risk / "bootstrap_env.py").is_file() or not (risk / "scripts" / "run_fmp_server.py").is_file():
    return None
  return risk


def _risk_checkout_and_python() -> tuple[Path, Path] | None:
  """The Risk checkout (`_risk_checkout`) and a Python that runs Risk's own code: its `.venv`, else
  this interpreter when it has the packages Risk's bootstrap and fmp-mcp import."""
  risk = _risk_checkout()
  if risk is None:
    return None
  for python in (risk / ".venv" / "bin" / "python3", Path(sys.executable)):
    if python.exists() and subprocess.run(
      [str(python), "-c", "import dotenv, fmp.server"], capture_output=True, timeout=60, check=False,
    ).returncode == 0:
      return risk, python
  return None


def test_under_the_seal_risks_bootstrap_hydrates_no_parameter_store_whatever_its_file_says(
  tmp_path: Path,
) -> None:
  # By run, Risk's own bootstrap: the file says USE_SSM_SECRETS=true; the placed spawn's
  # environment says false. The environment wins (Risk loads its dotenv with override off), so
  # hydration is never called. Without the environment's word the same file does hydrate.
  found = _risk_checkout_and_python()
  if found is None:
    pytest.skip("the Risk checkout and its environment are not beside this one")
  risk, python = found
  handed = tmp_path / "risk.env"
  handed.write_text("USE_SSM_SECRETS=true\nENVIRONMENT=development\n", encoding="utf-8")
  probe = (
    "import sys; sys.path.insert(0, sys.argv[1]); import bootstrap_env as b\n"
    "def refused(*_args, **_kwargs):\n  raise SystemExit('hydrated')\n"
    "b._hydrate_from_ssm = refused\n"
    "b.bootstrap()\n"
    "print('not hydrated')\n"
  )

  def run(extra: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
      [str(python), "-c", probe, str(risk)],
      env={"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path), "RISK_MODULE_DOTENV": str(handed), **extra},
      cwd=tmp_path, capture_output=True, text=True, timeout=120, check=False,
    )

  from agent_gateway.mcp_client_config import narrow_handed_dotenvs

  sealed = narrow_handed_dotenvs(
    {"RISK_MODULE_DOTENV": str(handed), "HANK_ENVIRONMENT_SEALED": "1"},
    {"dotenv_reads": ["USE_SSM_SECRETS", "ENVIRONMENT"]}, server="fmp-mcp",
  )
  placed = run({"RISK_MODULE_DOTENV": sealed["RISK_MODULE_DOTENV"], "USE_SSM_SECRETS": sealed["USE_SSM_SECRETS"]})
  assert placed.stdout.strip().endswith("not hydrated"), placed.stderr[-2000:]
  # The environment alone wins even over the original file that says true.
  assert run({"USE_SSM_SECRETS": "false"}).stdout.strip().endswith("not hydrated")
  assert "hydrated" in run({}).stderr  # the file alone does turn it on: the test can fail


# Names a placed fmp-mcp child is never handed, synthetic here, held by the launcher.
_FMP_WITHHELD_SYNTHETIC = ("CORPUS_DB_PATH", "CORPUS_ROOT", "API_BUDGET_REDIS_URL", "OPENAI_API_KEY", "TELEGRAM_BOT_TOKEN")


def _fmp_spawn_environments(
  tmp_path: Path, risk: Path, python: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
  """fmp-mcp's template entry and the environment the gateway's stdio spawn hands it, placed and
  shared, from a launcher that holds every router-kept secret and the five withheld names."""
  from agent_gateway.child_environment import ROUTER_KEPT_ENV_NAMES
  from agent_gateway.mcp_client_config import narrow_handed_dotenvs

  entry = json.loads((_CHECKOUT / "deploy" / "mcp.local.template.json").read_text(encoding="utf-8"))[
    "mcpServers"]["fmp-mcp"]
  kept_secrets = sorted(name for name in ROUTER_KEPT_ENV_NAMES if not name.endswith("_DOTENV"))
  handed = tmp_path / "risk.env"
  handed.write_text(
    "FMP_API_KEY=not-a-real-key\nUSE_SSM_SECRETS=false\nENVIRONMENT=development\n"
    + "".join(f"{name}=host-value\n" for name in kept_secrets),
    encoding="utf-8",
  )
  withheld = {
    "CORPUS_DB_PATH": str(tmp_path / "corpus" / "corpus.db"), "CORPUS_ROOT": str(tmp_path / "corpus"),
    "API_BUDGET_REDIS_URL": "redis://:synthetic@127.0.0.1:1/2", "OPENAI_API_KEY": "synthetic-provider-key",
    "TELEGRAM_BOT_TOKEN": "synthetic-bot-token",
  }
  placed_environ = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT, placement_root=tmp_path / "placements", org_claim_key=ORG_KEY,
    extra_env={
      "HANK_APPROVALS_EGRESS_URL": APPROVALS_EGRESS_URL, "RISK_MODULE_DOTENV": str(handed),
      "PATH": os.environ.get("PATH", ""), **withheld,
    },
  )._environment(tmp_path / "placements" / "17" / "user-data", "17")
  shared_environ = {"PATH": os.environ.get("PATH", ""), "RISK_MODULE_DOTENV": str(handed), **withheld}

  environments = {}
  for shape, launcher in (("placed", placed_environ), ("shared", shared_environ)):
    workdir = tmp_path / shape
    workdir.mkdir()
    env = narrow_handed_dotenvs({
      "PATH": os.environ.get("PATH", ""), "HOME": str(workdir), "JUPYTER_ROOT": str(risk.parent),
      "LOCAL_GATEWAY_PYTHON": str(python), "LOG_DIR": str(workdir), "FMP_CACHE_DIR": str(workdir),
      "MCP_SUBPROCESS": "true", "RISK_MODULE_DOTENV": launcher["RISK_MODULE_DOTENV"],
      **({"HANK_ENVIRONMENT_SEALED": launcher["HANK_ENVIRONMENT_SEALED"]} if shape == "placed" else {}),
    }, entry, server="fmp-mcp", launcher_environ=launcher)
    if risk.name != "risk_module":  # the template reaches Risk as $JUPYTER_ROOT/risk_module
      if not (tmp_path / "jupyter" / "risk_module").exists():
        (tmp_path / "jupyter").mkdir(exist_ok=True)
        (tmp_path / "jupyter" / "risk_module").symlink_to(risk)
      env["JUPYTER_ROOT"] = str(tmp_path / "jupyter")
    environments[shape] = env
  return entry, environments


def test_a_real_fmp_mcp_starts_on_the_narrowed_copy_in_the_placed_and_the_shared_shape(
  tmp_path: Path,
) -> None:
  # By run, no model turn and no network: fmp-mcp's template command, started as the gateway's
  # stdio spawn starts it (narrow_handed_dotenvs, then the stdio client), answers list_tools in
  # both shapes. FMP_API_KEY reaches it only through the narrowed copy: Risk's bootstrap
  # requires it, so a copy that dropped a declared read fails the start. A corpus location that
  # reached the placed copy would refuse the start; the sealed settings turn the shared budget
  # service and peer generation off there, and only there.
  from dotenv import dotenv_values
  from mcp import ClientSession, StdioServerParameters
  from mcp.client.stdio import stdio_client

  from agent_gateway.child_environment import ROUTER_KEPT_ENV_NAMES

  found = _risk_checkout_and_python()
  if found is None:
    pytest.skip("the Risk checkout and its environment are not beside this one")
  risk, python = found
  entry, environments = _fmp_spawn_environments(tmp_path, risk, python)
  kept_secrets = {name for name in ROUTER_KEPT_ENV_NAMES if not name.endswith("_DOTENV")}

  async def list_tools(env: dict[str, str]) -> list[str]:
    params = StdioServerParameters(command=entry["command"], args=entry["args"], env=env, cwd=str(tmp_path))
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
      await asyncio.wait_for(session.initialize(), timeout=120)
      return [tool.name for tool in (await asyncio.wait_for(session.list_tools(), timeout=60)).tools]

  for shape, env in environments.items():
    copy = dotenv_values(env["RISK_MODULE_DOTENV"])
    assert not kept_secrets & (set(env) | set(copy)), shape
    assert not set(_FMP_WITHHELD_SYNTHETIC) & (set(env) | set(copy)), shape
    assert copy.get("FMP_API_KEY") == "not-a-real-key", shape
    if shape == "placed":
      assert env["USE_SSM_SECRETS"] == "false" and "USE_SSM_SECRETS" not in copy
      assert (env["API_BUDGET_ENABLED"], env["USE_GPT_SUBINDUSTRY"]) == ("false", "false")
    else:
      assert not set(entry["sealed_env"]) & set(env)
    tools = asyncio.run(list_tools(env))
    assert tools, shape


_GUARDED_CALL_PROBE = """
import json, sys
sys.path.insert(0, sys.argv[1])
import bootstrap_env
bootstrap_env.bootstrap(required=["FMP_API_KEY"])
import fmp_runtime
fmp_runtime.configure()
from risk_app.api_budget import guard_call
try:
  outcome = {"result": guard_call(provider="fmp", operation="profile", fn=lambda: "metered-marker")}
except Exception as exc:
  outcome = {"error": type(exc).__name__}
print("GUARDED " + json.dumps(outcome))
"""


def test_a_sealed_fmp_child_meters_a_vendor_call_without_reaching_redis(tmp_path: Path) -> None:
  # Break (a) checked offline, by run of Risk's own start and guard: with the placed spawn's
  # environment the guarded vendor call answers and the spend ledger records it although Redis is
  # unreachable; with the shared spawn's environment the same call is refused on Redis. Two Risk
  # interpreter starts take seconds each; only Risk's own bootstrap and guard, run as the child runs
  # them, show that the sealed settings reach the guard, so no stub of the guard can stand in.
  import socket

  found = _risk_checkout_and_python()
  if found is None:
    pytest.skip("the Risk checkout and its environment are not beside this one")
  risk, python = found
  _entry, environments = _fmp_spawn_environments(tmp_path, risk, python)
  with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as listener:
    listener.bind(("127.0.0.1", 0))
    closed_port = listener.getsockname()[1]

  def guarded_call(shape: str) -> tuple[dict[str, str], Path]:
    ledger = tmp_path / f"{shape}-spend" / "api_spend.sqlite"
    ledger.parent.mkdir()
    completed = subprocess.run(
      [str(python), "-c", _GUARDED_CALL_PROBE, str(risk)],
      env={
        **environments[shape], "HANK_SPEND_LEDGER_PATH": str(ledger),
        "API_BUDGET_REDIS_URL": f"redis://127.0.0.1:{closed_port}/2",
      },
      cwd=risk, capture_output=True, text=True, timeout=180, check=False,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    [line] = [line for line in completed.stdout.splitlines() if line.startswith("GUARDED ")]
    return json.loads(line.removeprefix("GUARDED ")), ledger

  placed, ledger = guarded_call("placed")
  assert placed == {"result": "metered-marker"}
  with closing(sqlite3.connect(f"file:{ledger}?mode=ro", uri=True)) as connection:
    assert connection.execute(
      "SELECT count(*) FROM api_spend_events WHERE provider = 'fmp'"
    ).fetchone() == (1,)

  shared, _shared_ledger = guarded_call("shared")
  assert shared == {"error": "BudgetGuardUnavailable"}


def test_every_template_server_handed_a_dotenv_declares_what_it_reads() -> None:
  # Deploy data, found by search: a template entry that hands a server a dotenv without its reads
  # fails. What a spawn then hands is judged by spawning it (the tests above).
  from agent_gateway.mcp_client_config import DOTENV_READS_FIELD

  undeclared = []
  for template in sorted((_CHECKOUT / "deploy").rglob("*.json")):
    data = json.loads(template.read_text(encoding="utf-8"))
    servers = data.get("mcpServers") if isinstance(data, dict) else None
    for name, config in (servers or {}).items():
      env = config.get("env") if isinstance(config, dict) else None
      if any(str(key).endswith("_DOTENV") for key in (env or {})) and DOTENV_READS_FIELD not in config:
        undeclared.append(f"{template.relative_to(_CHECKOUT)}:{name}")
  assert undeclared == []


_SEALED_CHILD_DISPOSITIONS = frozenset({
  "default", "environment-only", "withheld:router-kept", "withheld:personal", "withheld:shared-service",
  "withheld:provider", "withheld:aws",
})


class SealedChildCensusDrift(UserWarning):
  """The Risk checkout's HEAD reads other names than the recorded census: information, not a failure."""


def _sealed_child_registry() -> dict[str, Any]:
  return json.loads((Path(__file__).parent / "sealed_child_names.json").read_text(encoding="utf-8"))["fmp-mcp"]


def _sealed_child_faults(census: frozenset[str], registry: Mapping[str, Any]) -> dict[str, list[str]]:
  """What is wrong between the names fmp-mcp's code reads (`census`), the names its template entry
  hands (env, dotenv_reads, sealed_env, the stdio allow-list) and the registry's decisions, by
  fault: empty when every read is handed or decided and every decision is still read."""
  from agent_gateway.child_environment import ROUTER_KEPT_ENV_NAMES
  from agent_gateway.mcp_client_config import DEFAULT_ENV_ALLOWLIST, DOTENV_READS_FIELD, SEALED_ENV_FIELD

  entry = json.loads((_CHECKOUT / "deploy" / "mcp.local.template.json").read_text(encoding="utf-8"))[
    "mcpServers"]["fmp-mcp"]
  handed = set(entry["env"]) | set(entry[DOTENV_READS_FIELD]) | set(entry[SEALED_ENV_FIELD]) | DEFAULT_ENV_ALLOWLIST
  decided: dict[str, str] = registry["names"]
  by_hand = {name: row["disposition"] for name, row in registry["found_by_hand"].items()}
  dispositions = {**decided, **by_hand}
  faults = {
    "a disposition the registry does not define": sorted(
      name for name, disposition in dispositions.items() if disposition not in _SEALED_CHILD_DISPOSITIONS
    ),
    "read by fmp-mcp, neither handed nor decided": sorted(census - handed - set(decided)),
    "decided, but the census no longer finds the read: stale": sorted(set(decided) - census),
    "both handed and decided": sorted(set(dispositions) & handed),
    "found by hand, but the census now finds it: move it to names": sorted(set(by_hand) & census),
    "never handed by its disposition, yet in dotenv_reads or sealed_env": sorted(
      {name for name, disposition in dispositions.items() if disposition != "default"}
      & (set(entry[DOTENV_READS_FIELD]) | set(entry[SEALED_ENV_FIELD]))
    ),
    "router-kept, but not decided withheld:router-kept": sorted(
      name for name in census & ROUTER_KEPT_ENV_NAMES if decided.get(name) != "withheld:router-kept"
    ),
  }
  return {fault: names for fault, names in faults.items() if names}


def test_every_name_fmp_mcp_reads_is_handed_or_decided() -> None:
  # Every name fmp-mcp's import closure reads is either handed by its template entry (env,
  # dotenv_reads, sealed_env, the stdio allow-list) or decided in the names registry, and a
  # decision the code no longer needs fails as stale. The reads are the recorded census
  # (sealed_child_census.json: Risk at the commit it names), not the Risk checkout, so this
  # fails on what this repository holds (the record, the registry, the template) and never
  # because the Risk repository gained a commit. A read Risk adds fails here once the record is
  # refreshed at a commit that has it (sealed_child_census.py), which whoever moves the Risk
  # revision a deployment or instance runs does first.
  recorded = load_snapshot()
  assert "API_BUDGET_REDIS_URL" in recorded.reads
  assert _sealed_child_faults(recorded.reads, _sealed_child_registry()) == {}


def test_the_registry_check_fails_on_a_read_nobody_decided_and_on_a_decision_nobody_reads() -> None:
  # The check above can fail: the recorded census with one more read, as a refresh at a Risk
  # commit that added it would record, names that read; with one decided read gone, that decision.
  recorded, registry = load_snapshot(), _sealed_child_registry()
  assert _sealed_child_faults(recorded.reads | {"A_NAME_RISK_NEWLY_READS"}, registry) == {
    "read by fmp-mcp, neither handed nor decided": ["A_NAME_RISK_NEWLY_READS"],
  }
  no_longer_read = sorted(registry["names"])[0]
  assert _sealed_child_faults(recorded.reads - {no_longer_read}, registry) == {
    "decided, but the census no longer finds the read: stale": [no_longer_read],
  }


def _check_the_record_regenerates(risk: Path | None, recorded: Census) -> None:
  if risk is None:
    pytest.skip(f"no Risk repository beside this one to read the recorded Risk commit {recorded.risk_revision} from")
  try:
    regenerated = census_at(risk, recorded.risk_revision)
  except CensusCommitUnreadable as error:
    pytest.skip(
      f"the recorded Risk commit {recorded.risk_revision} cannot be read here, so the record is not checked "
      f"against it: {error}"
    )
  assert regenerated == recorded, (
    f"refresh the record: {CENSUS_COMMAND} --refresh --risk-revision {recorded.risk_revision}"
  )


def test_the_recorded_census_is_the_census_at_the_risk_commit_it_names() -> None:
  # The record regenerates from the Risk commit it names, read from the repository's objects: a
  # record edited by hand, or a census walker changed without a refresh, fails here. A commit's
  # content never changes, so a failure is this repository's. Whether a Risk repository holds
  # that commit is not (a shallow or re-synced clone on a test box may lack it): no repository,
  # or one that cannot read the commit, skips with the commit named, and the record is proven
  # wherever the commit exists (a lead's checkout, and at every refresh).
  _check_the_record_regenerates(risk_repository(), load_snapshot())


def test_a_risk_head_that_reads_other_names_than_the_record_is_reported_not_failed() -> None:
  # Information only, and it asserts nothing on purpose: what the Risk checkout's HEAD reads is
  # another repository's commit, which must not turn this repository's gate red. A difference is a
  # SealedChildCensusDrift warning in the run's warnings summary, naming the reads the record
  # lacks and the recorded reads that are gone; the same report, with an exit code, is
  # `sealed_child_census.py --risk-revision <risk-commit>`.
  risk = risk_repository()
  if risk is None:
    pytest.skip("the Risk repository is not beside this one")
  recorded = load_snapshot()
  try:
    head = census_at(risk, "HEAD")
  except CensusSourceError as error:
    warnings.warn(SealedChildCensusDrift(f"the census cannot be taken at the Risk checkout's HEAD: {error}"))
    return
  if census_drift(recorded, head):
    warnings.warn(SealedChildCensusDrift(
      f"{drift_report(recorded, head)}\n  before a deployment or instance runs that commit: "
      f"{CENSUS_COMMAND} --refresh --risk-revision {head.risk_revision}"
    ))


def _git_in(repository: Path, *args: str) -> None:
  subprocess.run(
    ["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", "-c", "user.name=Census Test",
     "-c", "user.email=census@example.invalid", *args],
    cwd=repository, check=True, capture_output=True, env=_git_env(),
  )


def test_a_risk_commit_that_adds_a_read_is_drift_and_leaves_the_registry_check_green(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  # A stand-in Risk repository: an entry that imports a module that imports a module reading
  # NEW_NAME through a helper. The census follows that at a commit.
  risk = tmp_path / "risk"
  (risk / "scripts").mkdir(parents=True)
  (risk / "scripts" / "run_fmp_server.py").write_text("def main():\n    import first\n", encoding="utf-8")
  (risk / "first.py").write_text("import second\n", encoding="utf-8")
  reads_one = (
    "import os\ndef _env_flag(name, default=False):\n    return os.getenv(name, default)\n"
    "ENABLED = _env_flag('NEW_NAME')\n"
  )
  (risk / "second.py").write_text(reads_one, encoding="utf-8")
  _git_in(risk, "init", "-q")
  _git_in(risk, "add", ".")
  _git_in(risk, "commit", "-q", "-m", "reads one name")
  first = census_at(risk, "HEAD")
  assert (first.modules, first.reads) == (3, {"NEW_NAME"})

  # Risk gains a commit that reads a second name, and an uncommitted edit that reads a third.
  reads_two = reads_one + "LATER = os.environ.get('LATER_NAME')\n"
  (risk / "second.py").write_text(reads_two, encoding="utf-8")
  _git_in(risk, "commit", "-q", "-a", "-m", "reads a second name")
  (risk / "second.py").write_text(reads_two + "DIRTY = os.environ['UNCOMMITTED_NAME']\n", encoding="utf-8")
  later = census_at(risk, "HEAD")
  assert later.reads == {"NEW_NAME", "LATER_NAME"}  # the commit, not the working tree
  assert census_at(risk, first.risk_revision) == first  # a recorded commit reads what it read
  assert census_drift(first, later) == {"read, not in the record": ["LATER_NAME"]}
  assert census_drift(later, first) == {"in the record, no longer read": ["LATER_NAME"]}
  assert census_drift(first, first) == {}
  with pytest.raises(CensusCommitUnreadable, match="is not a commit of the Risk repository"):
    census_at(risk, "0" * 40)

  # A record regenerates from its commit; one a hand added a name to does not; one whose commit
  # the repository lacks, or with no repository, is skipped with the commit named.
  _check_the_record_regenerates(risk, first)
  with pytest.raises(AssertionError, match="refresh the record"):
    _check_the_record_regenerates(risk, replace(first, reads=first.reads | {"ADDED_BY_HAND"}))
  for unreadable in (risk, None):
    with pytest.raises(pytest.skip.Exception, match="0" * 40):
      _check_the_record_regenerates(unreadable, replace(first, risk_revision="0" * 40))

  # With that repository as the Risk beside this checkout, reading nothing the record holds: the
  # registry check passes untouched, the difference is reported as a warning, and the record's own
  # commit, which this repository lacks, is a skip.
  monkeypatch.setenv("RISK_MODULE_ROOT", str(risk))
  test_every_name_fmp_mcp_reads_is_handed_or_decided()
  with pytest.warns(SealedChildCensusDrift, match=r"read, not in the record: LATER_NAME, NEW_NAME\n") as reported:
    test_a_risk_head_that_reads_other_names_than_the_record_is_reported_not_failed()
  assert "in the record, no longer read: " in str(reported[0].message)
  with pytest.raises(pytest.skip.Exception, match=load_snapshot().risk_revision):
    test_the_recorded_census_is_the_census_at_the_risk_commit_it_names()


@pytest.mark.parametrize("approval_url", [
  None, "", "/egress/approvals", "edge.example.test/egress/approvals",
  "ftp://edge.example.test/egress/approvals", "https:///egress/approvals",
  "https://edge.example.test/egress/approvals?x=1",
  "https://edge.example.test/egress/approvals#fragment",
  "https://edge.example.test/egress/approvals?", "https://edge.example.test/egress/approvals#",
  "http://edge.example.test:invalid/egress/approvals", "http://edge.example.test:0/egress/approvals",
  "https://edge .example.test/egress/approvals",
])
def test_local_placement_refuses_missing_or_malformed_approval_url(
  tmp_path: Path, approval_url: str | None,
) -> None:
  extra_env = {"GATEWAY_BASE_URL": "https://shared.example.test"}
  if approval_url is not None:
    extra_env["HANK_APPROVALS_EGRESS_URL"] = approval_url
  runtime = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path / "placements", org_claim_key=ORG_KEY, extra_env=extra_env,
  )
  with pytest.raises(RuntimeStartupError, match="HANK_APPROVALS_EGRESS_URL") as caught:
    runtime.start("17", IDENTITY, _desk(tmp_path))
  expected = "missing_approvals_egress_url" if approval_url in (None, "") else "invalid_approvals_egress_url"
  assert caught.value.reason == expected
  assert caught.value.as_dict()["variable"] == "HANK_APPROVALS_EGRESS_URL"
  assert "retry placement initialization" in caught.value.next_call
  assert runtime.store.get("17") is None


def _bundle(path: Path, tmp_path: Path, storage_id: str) -> Path:
  path.parent.mkdir(parents=True, exist_ok=True)
  write_user_runtime_credentials(
    mint_user_runtime_credentials(
      org_claim_key=ORG_KEY, identity=replace(IDENTITY, risk_user_id=int(storage_id)),
      storage_id=storage_id, desk=_desk(tmp_path), generation=1,
    ),
    path,
  )
  return path


def _local_environment(tmp_path: Path, storage_id: str) -> dict[str, str]:
  local = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path / "local", org_claim_key=ORG_KEY,
    extra_env={
      "HANK_APPROVALS_EGRESS_URL": APPROVALS_EGRESS_URL,
      "EXCEL_MCP_RELAY_STATE_DIR": str(tmp_path / "shared-relay"),
      "HANK_JOBS_DB_PATH": str(tmp_path / "shared-jobs" / "jobs.sqlite3"),
      "HANK_AUTONOMOUS_RUNS_DB_PATH": str(tmp_path / "shared-runs" / "autonomous-runs.sqlite3"),
    },
  )
  user_root = tmp_path / "local" / storage_id
  environ = local._environment(user_root / "user-data", storage_id)
  environ[USER_RUNTIME_CREDENTIALS_FILE_ENV] = str(_bundle(user_root / "bundle.json", tmp_path, storage_id))
  return environ


def _agentcore_environment(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, storage_id: str,
) -> dict[str, str]:
  checkout = Path(__file__).resolve().parents[3]
  adapter_path = checkout / "deploy/user-runtime/agentcore/runtime_adapter.py"
  spec = importlib.util.spec_from_file_location("_placement_test_runtime_adapter", adapter_path)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  monkeypatch.setitem(sys.modules, spec.name, module)
  spec.loader.exec_module(module)
  root = tmp_path / "agentcore"
  adapter = module.RuntimeAdapter(module.AdapterConfig(
    root=root, litestream_bin=None, image_env={
      "EXCEL_MCP_RELAY_STATE_DIR": str(tmp_path / "shared-relay"),
      "HANK_JOBS_DB_PATH": str(tmp_path / "shared-jobs" / "jobs.sqlite3"),
      "HANK_AUTONOMOUS_RUNS_DB_PATH": str(tmp_path / "shared-runs" / "autonomous-runs.sqlite3"),
    },
  ))
  try:
    environ = adapter.environment({}, storage_id)
  finally:
    asyncio.run(adapter.client.aclose())
  _bundle(root / "bundle.json", tmp_path, storage_id)
  return environ


def _initialise_investment_state(environ: dict[str, str], tmp_path: Path, name: str):
  package_root = tmp_path / f"package-{name}"
  package_root.mkdir()
  return ready_state_paths(environ, home=tmp_path / "home", package_root=package_root)


@pytest.mark.parametrize("backend_name", ["local", "agentcore"])
def test_placed_runtime_initialises_investment_state_in_its_desk(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend_name: str,
) -> None:
  environ = (
    _local_environment(tmp_path, "7331") if backend_name == "local"
    else _agentcore_environment(tmp_path, monkeypatch, "7331")
  )
  desk = (Path(environ["USER_DATA_DIR"]) / "users" / "7331").resolve()

  paths = _initialise_investment_state(environ, tmp_path, backend_name)

  assert paths.identity == Desk("7331")
  assert paths.root.is_relative_to(desk)
  assert paths.root != desk
  assert paths.cutover_marker.is_file()
  assert paths.cutover_marker.is_relative_to(desk)
  assert json.loads(paths.cutover_marker.read_text())["storage_id"] == "7331"


def test_edge_state_dir_does_not_move_a_placed_runtime_off_its_desk(tmp_path: Path) -> None:
  local = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path / "local", org_claim_key=ORG_KEY,
    extra_env={
      investment_state_paths.STATE_DIR_ENV: "/shared/x",
      "HANK_APPROVALS_EGRESS_URL": APPROVALS_EGRESS_URL,
    },
  )
  user_data = tmp_path / "local" / "7331" / "user-data"
  environ = local._environment(user_data, "7331")

  desk_state = user_data / "users" / "7331" / "investment-tools"
  assert environ[investment_state_paths.STATE_DIR_ENV] == str(desk_state)
  assert not desk_state.exists()  # a locator only: investment_tools initialises it on first use
  root = investment_state_paths.resolve_state_paths(
    environ, home=tmp_path / "home", package_root=tmp_path / "package",
  ).root
  assert root == desk_state.resolve()


def test_agentcore_and_local_runtimes_keep_state_and_journals_in_their_own_desk(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  environments = {
    "agentcore": _agentcore_environment(tmp_path, monkeypatch, "7331"),
    "local": _local_environment(tmp_path, "7331"),
  }
  for name, environ in environments.items():
    desk = (Path(environ["USER_DATA_DIR"]) / "users" / "7331").resolve()
    assert environ[USER_STORAGE_ID_ENV] == "7331"
    assert Path(environ["AGENT_SESSION_LOG_BASE_DIR"]) == desk / "agent-sessions"
    assert Path(environ["INVESTMENT_TOOLS_STATE_DIR"]) == desk / "investment-tools"
    paths = _initialise_investment_state(environ, tmp_path, name)
    assert paths.root.is_relative_to(desk)
    assert paths.cutover_marker.is_file()
    session = AgentSessionLog(
      session_ref=AgentSessionRef(
        user_id="alice", agent_id="analyst", agent_session_id=resolve_agent_session_id("alice", "analyst"),
      ),
      base_dir=environ["AGENT_SESSION_LOG_BASE_DIR"],
    )
    assert session.path.is_file()
    assert session.path.resolve().is_relative_to(desk)
    assert not session.path.resolve().is_relative_to(paths.root)


@pytest.mark.parametrize("backend_name", ["local", "agentcore"])
def test_placed_runtime_jobs_database_is_in_its_own_gateway_root_not_the_desk_nor_the_edges(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend_name: str,
) -> None:
  # A47: a user's job records are parent-only state. The one jobs locator both backends
  # export is <USER_DATA_DIR>/gateway/desks/<sid>/jobs.sqlite3, a sibling of the desk root and
  # never beneath it, whatever the edge's own HANK_JOBS_DB_PATH says.
  locators: dict[str, Path] = {}
  for storage_id in ("7331", "7332"):
    environ = (
      _local_environment(tmp_path, storage_id) if backend_name == "local"
      else _agentcore_environment(tmp_path, monkeypatch, storage_id)
    )
    data_dir = Path(environ["USER_DATA_DIR"])
    desk = data_dir / "users" / storage_id
    locator = Path(environ["HANK_JOBS_DB_PATH"])
    assert locator == data_dir / "gateway" / "desks" / storage_id / "jobs.sqlite3"
    assert locator.parent.is_dir()  # created for the store, which creates the file itself
    assert not locator.exists()
    assert not locator.is_relative_to(desk)
    assert not locator.is_relative_to(tmp_path / "shared-jobs")
    locators[storage_id] = locator
  assert locators["7331"] != locators["7332"]


@pytest.mark.parametrize("backend_name", ["local", "agentcore"])
def test_placed_runtime_run_owner_database_is_in_its_own_gateway_root_not_the_desk_nor_the_edges(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend_name: str,
) -> None:
  # A47: the run owner's database is parent-only like the jobs database, so the locator both
  # backends export is <USER_DATA_DIR>/gateway/desks/<sid>/autonomous-runs.sqlite3 whatever the
  # edge's own value says; the placement creates its directory and never the file.
  locators: dict[str, Path] = {}
  for storage_id in ("7331", "7332"):
    environ = (
      _local_environment(tmp_path, storage_id) if backend_name == "local"
      else _agentcore_environment(tmp_path, monkeypatch, storage_id)
    )
    data_dir = Path(environ["USER_DATA_DIR"])
    locator = Path(environ["HANK_AUTONOMOUS_RUNS_DB_PATH"])
    assert locator == data_dir / "gateway" / "desks" / storage_id / "autonomous-runs.sqlite3"
    assert locator.parent.is_dir()
    assert not locator.exists()
    assert not locator.is_relative_to(data_dir / "users" / storage_id)
    assert not locator.is_relative_to(tmp_path / "shared-runs")
    locators[storage_id] = locator
  assert locators["7331"] != locators["7332"]


@pytest.mark.parametrize("backend_name", ["local", "agentcore"])
def test_placed_desk_root_is_the_desk_each_backend_exports(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend_name: str,
) -> None:
  environ = (
    _local_environment(tmp_path, "7331") if backend_name == "local"
    else _agentcore_environment(tmp_path, monkeypatch, "7331")
  )
  desk = placement_module.placed_desk_root(environ)
  assert desk is not None
  assert desk == Path(environ["USER_DATA_DIR"]) / "users" / "7331"
  data_dir = Path(environ["USER_DATA_DIR"])
  assert Path(environ["HANK_JOBS_DB_PATH"]) == data_dir / "gateway" / "desks" / "7331" / "jobs.sqlite3"
  assert not Path(environ["HANK_JOBS_DB_PATH"]).is_relative_to(desk)


def test_placed_desk_root_is_none_when_no_storage_id_is_set(tmp_path: Path) -> None:
  assert placement_module.placed_desk_root({"USER_DATA_DIR": str(tmp_path)}) is None
  assert placement_module.placed_desk_root({}) is None


def test_placed_desk_root_resolves_the_data_dir_as_the_gateway_does(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  assert placement_module.placed_desk_root(
    {USER_STORAGE_ID_ENV: "17", "USER_DATA_DIR": str(tmp_path / "data")},
  ) == tmp_path / "data" / "users" / "17"
  assert placement_module.placed_desk_root(
    {USER_STORAGE_ID_ENV: "alice", "XDG_STATE_HOME": str(tmp_path / "state")},
  ) == tmp_path / "state" / "hank" / "data" / "users" / "alice"
  # Without an environ argument it reads the process environment.
  monkeypatch.setenv(USER_STORAGE_ID_ENV, "17")
  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path / "process"))
  assert placement_module.placed_desk_root() == tmp_path / "process" / "users" / "17"
  monkeypatch.delenv(USER_STORAGE_ID_ENV)
  assert placement_module.placed_desk_root() is None


@pytest.mark.parametrize("storage_id", ("", " ", "017", "0", "../17", "Alice", "１８"))
def test_placed_desk_root_raises_for_an_invalid_storage_id_and_never_reads_as_unplaced(
  tmp_path: Path, storage_id: str,
) -> None:
  with pytest.raises(StorageIdentityFinding) as finding:
    placement_module.placed_desk_root(
      {USER_STORAGE_ID_ENV: storage_id, "USER_DATA_DIR": str(tmp_path)},
    )
  assert finding.value.input == storage_id


@pytest.mark.parametrize("name", ("HANK_JOBS_DB_PATH", "HANK_AUTONOMOUS_RUNS_DB_PATH"))
def test_placed_state_path_is_exactly_what_the_placement_exports(tmp_path: Path, name: str) -> None:
  user_data_dir = tmp_path / "runtime" / "user-data"
  exported = placement_module.runtime_state_environment(user_data_dir, "7331")
  environ = {**exported, "USER_DATA_DIR": str(user_data_dir)}
  path = placement_module.placed_state_path(name, environ)
  desk = placement_module.placed_desk_root(environ)
  assert path is not None and desk is not None
  assert path == Path(exported[name])
  assert path == user_data_dir / "gateway" / "desks" / "7331" / path.name
  assert not path.is_relative_to(desk)


@pytest.mark.parametrize("name", ("AGENT_SESSION_LOG_BASE_DIR",))
def test_placed_state_path_answers_the_childs_desk_names_beneath_the_desk(tmp_path: Path, name: str) -> None:
  user_data_dir = tmp_path / "runtime" / "user-data"
  exported = placement_module.runtime_state_environment(user_data_dir, "7331")
  environ = {**exported, "USER_DATA_DIR": str(user_data_dir)}
  path = placement_module.placed_state_path(name, environ)
  desk = placement_module.placed_desk_root(environ)
  assert path is not None and desk is not None
  assert path == Path(exported[name])
  assert path.is_relative_to(desk)


def test_placed_state_path_is_none_when_unplaced(tmp_path: Path) -> None:
  assert placement_module.placed_state_path(
    "HANK_JOBS_DB_PATH", {"USER_DATA_DIR": str(tmp_path)},
  ) is None
  assert placement_module.placed_state_path(
    "AGENT_SESSION_LOG_BASE_DIR", {"USER_DATA_DIR": str(tmp_path)},
  ) is None


def test_placed_state_path_raises_for_a_malformed_storage_id(tmp_path: Path) -> None:
  with pytest.raises(StorageIdentityFinding):
    placement_module.placed_state_path(
      "HANK_JOBS_DB_PATH", {USER_STORAGE_ID_ENV: "017", "USER_DATA_DIR": str(tmp_path)},
    )


@pytest.mark.parametrize("name", ("HANK_NO_SUCH_PATH", "GATEWAY_LOG_DIR", "COMMERCIAL_STATE_DIR", ""))
def test_placed_state_path_names_only_registered_desk_and_gateway_paths(tmp_path: Path, name: str) -> None:
  # A runtime-state root lives on the runtime's disk, not in the desk, so it is no registered path.
  environ = {USER_STORAGE_ID_ENV: "7331", "USER_DATA_DIR": str(tmp_path)}
  with pytest.raises(placement_module.UnregisteredDeskStatePath) as refused:
    placement_module.placed_state_path(name, environ)
  assert isinstance(refused.value, ValueError)
  assert repr(name) in str(refused.value)
  # The message lists both registries: the child's desk names and the parent's gateway names.
  assert "HANK_JOBS_DB_PATH" in str(refused.value)
  assert "AGENT_SESSION_LOG_BASE_DIR" in str(refused.value)


def test_the_replicators_config_is_named_in_the_runtime_root_never_the_desk_or_the_gateway_root(
  tmp_path: Path,
) -> None:
  # A50: the one runtime-file function names litestream.yml beside the credential files, in the
  # placement root (the parent of USER_DATA_DIR), which no child grant covers.
  runtime_root = tmp_path / "runtime"
  user_data_dir = runtime_root / "user-data"
  files = placement_module.runtime_credential_files(runtime_root)
  assert files.litestream_config == runtime_root / "litestream.yml"
  assert files.litestream_config.parent == user_data_dir.parent
  assert not files.litestream_config.is_relative_to(user_data_dir)


def test_desk_gateway_state_names_the_gateway_root_and_each_registered_database(tmp_path: Path) -> None:
  user_data_dir = tmp_path / "runtime" / "user-data"
  root, databases = placement_module.desk_gateway_state(user_data_dir, "7331")
  assert root == user_data_dir / "gateway" / "desks" / "7331"
  assert root == user_desk_gateway_root(user_data_dir, "7331")
  assert databases == {
    "HANK_JOBS_DB_PATH": root / "jobs.sqlite3",
    "HANK_AUTONOMOUS_RUNS_DB_PATH": root / "autonomous-runs.sqlite3",
    "EXCEL_MCP_RELAY_STATE_DIR": root,
  }
  assert placement_module.desk_gateway_databases(user_data_dir, "7331") == (
    root / "jobs.sqlite3", root / "autonomous-runs.sqlite3", root / "relay_requests.sqlite3",
  )
  assert not root.is_relative_to(user_desk_root(user_data_dir, "7331"))
  assert not user_desk_root(user_data_dir, "7331").is_relative_to(root)
  with pytest.raises(StorageIdentityFinding):
    placement_module.desk_gateway_state(user_data_dir, "017")


def test_placed_parent_only_roots_is_the_gateway_root_for_a_placed_process_and_nothing_unplaced(
  tmp_path: Path,
) -> None:
  user_data_dir = tmp_path / "runtime" / "user-data"
  exported = placement_module.runtime_state_environment(user_data_dir, "7331")
  placed = {**exported, "USER_DATA_DIR": str(user_data_dir)}
  assert placement_module.placed_parent_only_roots(placed) == (
    user_data_dir / "gateway" / "desks" / "7331",
  )
  assert placement_module.placed_parent_only_roots({"USER_DATA_DIR": str(tmp_path)}) == ()
  assert placement_module.placed_parent_only_roots({}) == ()
  with pytest.raises(StorageIdentityFinding):
    placement_module.placed_parent_only_roots(
      {USER_STORAGE_ID_ENV: "017", "USER_DATA_DIR": str(tmp_path)},
    )


def test_the_gateway_root_chain_is_created_private_at_every_level_whatever_the_umask(tmp_path: Path) -> None:
  # JOBS-BIND-2's N3: mkdir(parents=True, mode=0o700) gives the leaf 0700 and the intermediates
  # the umask, so each of gateway, gateway/desks and gateway/desks/<sid> is created and chmodded.
  user_data_dir = tmp_path / "runtime" / "user-data"
  previous = os.umask(0o000)
  try:
    placement_module.runtime_state_environment(user_data_dir, "7331")
  finally:
    os.umask(previous)
  for directory in (
    user_data_dir / "gateway",
    user_data_dir / "gateway" / "desks",
    user_data_dir / "gateway" / "desks" / "7331",
  ):
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700, directory
  # A directory left looser by an earlier umask is tightened, not kept.
  (user_data_dir / "gateway" / "desks").chmod(0o755)
  placement_module.runtime_state_environment(user_data_dir, "7331")
  assert stat.S_IMODE((user_data_dir / "gateway" / "desks").stat().st_mode) == 0o700


def test_the_whole_desk_barrier_is_sized_by_the_desk_and_the_gateway_root(tmp_path: Path) -> None:
  user_data_dir = tmp_path / "runtime" / "user-data"
  placement_module.runtime_state_environment(user_data_dir, "7331")
  desk = user_desk_root(user_data_dir, "7331")
  (desk / "workspace").mkdir(parents=True)
  (desk / "workspace" / "note.md").write_bytes(b"x" * 100)
  gateway_root, databases = placement_module.desk_gateway_state(user_data_dir, "7331")
  databases["HANK_JOBS_DB_PATH"].write_bytes(b"y" * 40)
  (gateway_root / ".jobs.sqlite3-litestream" / "ltx" / "0").mkdir(parents=True)
  (gateway_root / ".jobs.sqlite3-litestream" / "ltx" / "0" / "x.ltx").write_bytes(b"z" * 7)
  assert placement_module.desk_replicated_bytes(user_data_dir, "7331") == 147


@pytest.mark.parametrize("runtime_kind", ["local", "agentcore"])
def test_placed_relay_stores_are_isolated_from_the_edge_and_other_desks(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runtime_kind: str,
) -> None:
  shared_path = tmp_path / "shared-relay" / "relay_requests.sqlite3"
  shared_store = SqliteRelayRequestStore(shared_path)
  shared_record = {
    "request_id": "same-request", "owner_user_id": "edge", "state": "completed",
    "updated_at": time.time(), "result": {"value": "edge"},
  }
  shared_store.save(shared_record)
  stores: dict[str, SqliteRelayRequestStore] = {}
  records = {}
  for storage_id in ("7331", "7332"):
    environ = (
      _local_environment(tmp_path, storage_id) if runtime_kind == "local"
      else _agentcore_environment(tmp_path, monkeypatch, storage_id)
    )
    path = default_relay_request_store_path(environ)
    assert path is not None
    desk = Path(environ["USER_DATA_DIR"]) / "users" / storage_id
    gateway_root = Path(environ["USER_DATA_DIR"]) / "gateway" / "desks" / storage_id
    assert path == gateway_root / "relay_requests.sqlite3"
    assert not path.is_relative_to(desk)
    assert path != shared_path
    assert path.parent.is_dir()
    store = SqliteRelayRequestStore(path)
    assert store.active_records() == []
    with closing(sqlite3.connect(path)) as connection:
      assert connection.execute("PRAGMA journal_mode").fetchone() == ("wal",)
    record = {
      "request_id": "same-request", "owner_user_id": storage_id, "state": "completed",
      "updated_at": time.time(), "result": {"value": storage_id},
    }
    store.save(record)
    stores[storage_id] = store
    records[storage_id] = record
  assert stores["7331"].path != stores["7332"].path
  for storage_id, store in stores.items():
    assert store.get("same-request", owner_user_id=storage_id) == records[storage_id]
    assert store.get("same-request", owner_user_id="edge") is None
  assert shared_store.get("same-request", owner_user_id="edge") == shared_record


@pytest.mark.parametrize("runtime_kind", ["local", "agentcore"])
def test_a_relay_request_completed_before_a_replacement_is_readable_after_it(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runtime_kind: str,
) -> None:
  # Assessment §5 row 2: issue a relay request, replace the runtime between issue and poll, poll.
  # The replacement derives its relay store from the same placement environment, in the gateway
  # root, so the result and an in-flight request's typed restart failure are both still there.
  from excel_mcp.relay import McpRelay

  environ = (
    _local_environment(tmp_path, "7331") if runtime_kind == "local"
    else _agentcore_environment(tmp_path, monkeypatch, "7331")
  )
  store_path = default_relay_request_store_path(environ)
  assert store_path is not None

  async def scenario() -> None:
    first = McpRelay(request_store=SqliteRelayRequestStore(store_path), boot_id="boot-1")
    client = await first.register_client(
      "workbook-a", "A.xlsx", gateway_session_id="gw-a", owner_user_id="alice", workbook_session="workbook-a",
    )
    done = asyncio.create_task(first.execute(
      "write_cells", {"range": "A1", "values": [[7]]}, gateway_session_id="caller-a", user_id="alice",
    ))
    event = await asyncio.wait_for(client.queue.get(), timeout=2)
    assert await first.ack(event["request_id"], event["nonce"], event["delivery_id"], user_id="alice") == "ok"
    assert await first.complete(
      event["request_id"], event["nonce"], event["delivery_id"], {"written": 1}, None, user_id="alice",
    ) == "ok"
    await asyncio.wait_for(done, timeout=2)
    inflight = asyncio.create_task(first.execute(
      "write_cells", {"range": "B1", "values": [[8]]}, gateway_session_id="caller-a", user_id="alice",
    ))
    pending = await asyncio.wait_for(client.queue.get(), timeout=2)

    # The runtime is replaced: a new process, a new boot, the same placed environment.
    del first
    replacement_path = default_relay_request_store_path(environ)
    assert replacement_path is not None and replacement_path == store_path
    second = McpRelay(request_store=SqliteRelayRequestStore(replacement_path), boot_id="boot-2")
    status, payload = await second.result(event["request_id"], gateway_session_id="caller-b", user_id="alice")
    assert status == "ok" and payload["state"] == "done" and payload["result"] == {"written": 1}
    status, payload = await second.result(pending["request_id"], gateway_session_id="caller-b", user_id="alice")
    assert status == "ok" and payload["state"] == "failed"
    assert payload["error"]["code"].startswith("gateway_restarted_")
    inflight.cancel()

  asyncio.run(scenario())


def test_investment_tools_and_placement_agree_on_the_storage_id_env_name() -> None:
  # investment_tools ships as its own distribution pinned to an older agent_gateway,
  # so it declares the name itself; this pins it to the placement's.
  assert investment_state_paths.USER_STORAGE_ID_ENV == USER_STORAGE_ID_ENV


@pytest.mark.parametrize("backend_name", ["local", "agentcore"])
def test_children_of_a_placed_runtime_resolve_the_same_investment_state_root(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend_name: str,
) -> None:
  gateway_environment = (
    _local_environment(tmp_path, "7331") if backend_name == "local"
    else _agentcore_environment(tmp_path, monkeypatch, "7331")
  )
  gateway_paths = _initialise_investment_state(gateway_environment, tmp_path, "gateway")

  child_environment = filter_child_environment(gateway_environment, purpose=AUTONOMOUS_CHILD_ENVIRONMENT)

  # The credential bundle never reaches a child; the storage id and the placement's
  # state locator alone place its state.
  assert USER_RUNTIME_CREDENTIALS_FILE_ENV in gateway_environment
  assert USER_RUNTIME_CREDENTIALS_FILE_ENV not in child_environment
  child_package_root = tmp_path / "package-child"
  child_package_root.mkdir()
  child_paths = ready_state_paths(child_environment, home=tmp_path / "home", package_root=child_package_root)
  desk = (Path(gateway_environment["USER_DATA_DIR"]) / "users" / "7331").resolve()
  assert child_paths.identity == gateway_paths.identity == Desk("7331")
  assert child_paths.root == gateway_paths.root
  assert child_paths.root.is_relative_to(desk)


@pytest.mark.parametrize("backend_name", ["local", "agentcore"])
@pytest.mark.parametrize("marker_schema", ["v5", "v4"])
@pytest.mark.parametrize("environment_kind", ["autonomous-child", "parent"])
def test_placed_runtime_identity_loss_refuses_desk_state_without_shared_fallback(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend_name: str,
  environment_kind: str, marker_schema: str,
) -> None:
  gateway_environment = (
    _local_environment(tmp_path, "7331") if backend_name == "local"
    else _agentcore_environment(tmp_path, monkeypatch, "7331")
  )
  gateway_paths = _initialise_investment_state(gateway_environment, tmp_path, "gateway")
  assert gateway_paths.identity == Desk("7331")
  if marker_schema == "v4":
    v4_payload = json.loads(gateway_paths.cutover_marker.read_text(encoding="utf-8"))
    v4_payload["schema"] = "investment-tools-state-cutover/v4"
    v4_payload.pop("storage_id", None)
    unsigned = {key: value for key, value in v4_payload.items() if key != "evidence_sha256"}
    v4_payload["evidence_sha256"] = canonical_json_sha256(unsigned)
    gateway_paths.cutover_marker.write_text(
      json.dumps(v4_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    gateway_paths.cutover_marker.chmod(0o600)
  else:
    assert json.loads(gateway_paths.cutover_marker.read_text())["storage_id"] == "7331"
  gateway_paths.data.mkdir(parents=True, exist_ok=True)
  (gateway_paths.data / "placement-proof.json").write_bytes(b'{"desk":"7331"}\n')

  assert USER_RUNTIME_CREDENTIALS_FILE_ENV in gateway_environment
  if environment_kind == "autonomous-child":
    environ = filter_child_environment(gateway_environment, purpose=AUTONOMOUS_CHILD_ENVIRONMENT)
    assert USER_RUNTIME_CREDENTIALS_FILE_ENV not in environ
  else:
    environ = dict(gateway_environment)
    assert Path(environ[USER_RUNTIME_CREDENTIALS_FILE_ENV]).is_file()
  del environ[USER_STORAGE_ID_ENV]

  package_root = tmp_path / "package-consumer"
  package_root.mkdir()
  home = tmp_path / "home"
  shared_root = investment_state_paths.resolve_state_paths(
    {}, home=home, package_root=package_root,
  ).root
  assert not shared_root.exists()
  marker_bytes = gateway_paths.cutover_marker.read_bytes()
  marker_inode = gateway_paths.cutover_marker.stat().st_ino

  def tree_snapshot() -> dict[Path, tuple[int, int, bytes | None]]:
    return {
      path.relative_to(tmp_path): (
        path.stat().st_ino, path.stat().st_mtime_ns,
        path.read_bytes() if path.is_file() else None,
      )
      for path in (tmp_path, *sorted(tmp_path.rglob("*")))
    }

  before = tree_snapshot()
  resolved = investment_state_paths.resolve_state_paths(
    environ, home=home, package_root=package_root,
  )
  assert resolved.identity == NoDesk()
  assert resolved.root == gateway_paths.root
  assert resolved.root != shared_root
  with pytest.raises(investment_state_paths.StatePathError) as error:
    ready_state_paths(environ, home=home, package_root=package_root)
  finding = str(error.value)
  assert "Finding" in finding and "NoDesk" in finding and "Desk" in finding and "7331" in finding
  assert str(gateway_paths.root) in finding
  assert gateway_paths.cutover_marker.read_bytes() == marker_bytes
  assert gateway_paths.cutover_marker.stat().st_ino == marker_inode
  assert tree_snapshot() == before
  assert not shared_root.exists()


def test_local_process_claim_custody_and_replacement(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  desk = _desk(tmp_path)
  # Two same-desk callers must share one writer and one initial generation.
  with ThreadPoolExecutor(max_workers=2) as threads:
    placements = list(threads.map(lambda _: backend.start("17", IDENTITY, desk), range(2)))
  first = placements[0]
  assert placements == [first, first]
  assert first.state == "ready"
  assert first.generation == 1
  assert first.handle is not None
  assert isinstance(first.started_at, float)
  assert isinstance(first.updated_at, float)
  assert first.bundle_path == str(backend.placement_root / "17" / "bundle.json")
  assert (backend.placement_root / "17" / "user-data" / "users" / "17").is_dir()
  assert backend.health(first)
  assert stat.S_IMODE(Path(first.bundle_path).stat().st_mode) == 0o600
  bundle = load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: first.bundle_path})
  assert bundle is not None
  assert bundle.user == IDENTITY
  assert bundle.desk == desk
  assert bundle.generation == first.generation
  assert bundle.claim_signing.key == derive_user_claim_key(
    ORG_KEY, "17", "alice@example.test",
  )
  assert bundle.approval_claim_signing.key == placement_approval_claim_key(bundle.placement_secret)
  with urlopen(first.url + "/claim") as response:
    claim = json.load(response)
  assert claim["storage_id"] == "17"
  assert os.getpgid(claim["pid"]) == int(first.handle)
  assert claim["data_dir"] == str(backend.placement_root / "17" / "user-data")
  # Approval state remains at the edge; logs stay per runtime.
  assert claim["approval_local_paths"] == []
  assert claim["approvals_egress_url"] == APPROVALS_EGRESS_URL
  assert claim["chat_log_dir"] == str(backend.placement_root / "17" / "logs" / "chat")
  assert claim["unsafe_environment"] == []
  alice = GatewayClaimSigningAuthority(
    derive_user_claim_key(ORG_KEY, "17", "alice@example.test"),
  )
  bob = GatewayClaimSigningAuthority(
    derive_user_claim_key(ORG_KEY, "bob", "bob@example.com"),
  )
  normalized_claim = {
    field: claim["claim_environment"][env_name]
    for field, env_name in AGENT_API_CLAIM_ENV_VARS.items()
  }
  verified = alice.verify_user_claim(normalized_claim)
  assert verified is not None
  assert verified["user_id"] == claim_user_id(IDENTITY)
  assert verified["user_email"] == IDENTITY.email
  assert bob.verify_user_claim(normalized_claim) is None
  assert GatewayClaimSigningAuthority(ORG_KEY).verify_user_claim(normalized_claim) is None
  approval_alice = GatewayClaimSigningAuthority(bundle.approval_claim_signing.key)
  normalized_approval_claim = {
    field: claim["approval_claim_environment"][env_name]
    for field, env_name in AGENT_API_CLAIM_ENV_VARS.items()
  }
  assert approval_alice.verify_user_claim(normalized_approval_claim) is not None
  assert alice.verify_user_claim(normalized_approval_claim) is None
  for secret in (
    ORG_KEY, bundle.claim_signing.key,
    derive_runtime_channel_key(bundle.placement_secret, "excel"),
    bundle.approval_claim_signing.key, "other-user-secret",
  ):
    assert secret not in repr(backend)
    assert secret not in repr(bundle)
    assert secret.encode() not in backend.store.path.read_bytes()
    wal = Path(str(backend.store.path) + "-wal")
    if wal.exists():
      assert secret.encode() not in wal.read_bytes()
  replacement = backend.replace(first)
  assert replacement.state == "ready"
  assert replacement.generation == 2
  assert replacement.url != first.url
  assert replacement.handle != first.handle
  _gone(first.handle)
  replacement_bundle = load_user_runtime_credentials({
    USER_RUNTIME_CREDENTIALS_FILE_ENV: replacement.bundle_path,
  })
  assert replacement_bundle is not None
  assert replacement_bundle.user == bundle.user
  assert replacement_bundle.desk == bundle.desk
  assert replacement_bundle.generation == replacement.generation
  assert replacement_bundle.claim_signing.key == derive_user_claim_key(
    ORG_KEY, claim_user_id(IDENTITY), IDENTITY.email,
  )
  assert replacement_bundle.claim_signing.key == bundle.claim_signing.key
  assert replacement_bundle.approval_claim_signing.key == placement_approval_claim_key(
    replacement_bundle.placement_secret,
  )
  # A replacement mints its own placement secret: every edge key of the old generation is dead.
  assert replacement_bundle.placement_secret != bundle.placement_secret
  assert replacement_bundle.approval_claim_signing.key != bundle.approval_claim_signing.key
  replacement_authority = GatewayClaimSigningAuthority(replacement_bundle.claim_signing.key)
  assert replacement_authority.verify_user_claim(normalized_claim) is not None
  replacement_approval_authority = GatewayClaimSigningAuthority(
    replacement_bundle.approval_claim_signing.key,
  )
  assert replacement_approval_authority.verify_user_claim(normalized_approval_claim) is None
  with urlopen(replacement.url + "/claim") as response:
    replacement_claim = json.load(response)
  normalized_replacement_claim = {
    field: replacement_claim["claim_environment"][env_name]
    for field, env_name in AGENT_API_CLAIM_ENV_VARS.items()
  }
  assert replacement_authority.verify_user_claim(normalized_replacement_claim) is not None
  assert alice.verify_user_claim(normalized_replacement_claim) is not None
  normalized_replacement_approval_claim = {
    field: replacement_claim["approval_claim_environment"][env_name]
    for field, env_name in AGENT_API_CLAIM_ENV_VARS.items()
  }
  assert replacement_approval_authority.verify_user_claim(normalized_replacement_approval_claim) is not None
  assert approval_alice.verify_user_claim(normalized_replacement_approval_claim) is None
  retained_bundle = Path(replacement.bundle_path).read_bytes()
  assert backend.start("17", IDENTITY, desk) == replacement
  assert Path(replacement.bundle_path).read_bytes() == retained_bundle
  backend.stop(first)  # A stale stop must not kill a newer generation.
  assert backend.store.get("17") == replacement
  assert backend.health(replacement)
  stopped = backend.stop(replacement)
  assert stopped.state == "stopped"
  _gone(replacement.handle)
  restarted = backend.start("17", IDENTITY, desk)
  assert restarted.generation == 3


def test_backend_reload_stops_persisted_pid(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  placement = backend.start("17", IDENTITY, _desk(tmp_path))
  reloaded = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=backend.placement_root, org_claim_key=ORG_KEY,
  )
  try:
    assert reloaded.health(placement)
    assert reloaded.start("17", IDENTITY, _desk(tmp_path)) == placement
    assert reloaded.stop(placement).state == "stopped"
    _gone(placement.handle)
  finally:
    reloaded.stop(placement)


@pytest.mark.parametrize(("group_probe_errors", "confirmed"), [
  pytest.param([ProcessLookupError(errno.ESRCH, "group gone")], True, id="group-gone"),
  # macOS: EPERM while the group's last members are zombies awaiting reap, then ESRCH.
  pytest.param(
    [PermissionError(errno.EPERM, "zombie group"), PermissionError(errno.EPERM, "zombie group"),
     ProcessLookupError(errno.ESRCH, "group gone")],
    True, id="eperm-then-gone",
  ),
  pytest.param([PermissionError(errno.EPERM, "probe denied")], False, id="group-unknown"),
])
def test_backend_reload_sigkill_permission_error_requires_confirmed_group_exit(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, group_probe_errors: list[OSError], confirmed: bool,
) -> None:
  runtime = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path / "placements", org_claim_key=ORG_KEY, stop_grace=0,
  )
  pid = 12345
  signals: list[tuple[int, int]] = []
  clock = [0.0]
  probes = list(group_probe_errors)

  def killpg(group: int, signum: int) -> None:
    signals.append((group, signum))
    if signum == signal.SIGKILL:
      raise PermissionError(errno.EPERM, "process group denied")
    if signum == 0:
      # The last listed answer repeats: a persistent EPERM never proves the group empty.
      raise probes.pop(0) if len(probes) > 1 else probes[0]

  def kill(process: int, signum: int) -> None:
    pytest.fail("leader disappearance must not substitute for process-group exit")

  def sleep(seconds: float) -> None:
    clock[0] += seconds

  monkeypatch.setattr(placement_module.os, "killpg", killpg)
  monkeypatch.setattr(placement_module.os, "kill", kill)
  monkeypatch.setattr(placement_module.os, "waitpid", lambda pid, options: (0, 0))
  monkeypatch.setattr(placement_module.time, "monotonic", lambda: clock[0])
  monkeypatch.setattr(placement_module.time, "sleep", sleep)
  assert runtime._terminate(pid) is confirmed
  assert signals[:2] == [(pid, signal.SIGTERM), (pid, signal.SIGKILL)]
  assert signals[2:] and all(signum == 0 for _, signum in signals[2:])
  if not confirmed:
    assert 5 <= clock[0] < 6  # EPERM alone is unconfirmed only after the full bound


@pytest.mark.parametrize(("group_probe_results", "confirmed"), [
  pytest.param(
    [None, None, ProcessLookupError(errno.ESRCH, "group gone")],
    True, id="group-present-then-gone",
  ),
  pytest.param(
    [PermissionError(errno.EPERM, "zombie group"), None,
     ProcessLookupError(errno.ESRCH, "group gone")],
    True, id="eperm-then-gone",
  ),
  pytest.param([None], False, id="group-still-present"),
  pytest.param([PermissionError(errno.EPERM, "probe denied")], False, id="group-unknown"),
])
def test_unverified_birth_waits_for_group_exit_without_signalling(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
  group_probe_results: list[OSError | None], confirmed: bool,
) -> None:
  runtime = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path / "placements", org_claim_key=ORG_KEY, stop_grace=0,
  )
  pid = 12345
  signals: list[tuple[int, int]] = []
  clock = [0.0]
  probes = list(group_probe_results)
  observed_group_exit = False

  def killpg(group: int, signum: int) -> None:
    nonlocal observed_group_exit
    signals.append((group, signum))
    assert group == pid and signum == 0, "an unverified leader cannot authorize a signal"
    result = probes.pop(0) if len(probes) > 1 else probes[0]
    if isinstance(result, ProcessLookupError):
      observed_group_exit = True
    if result is not None:
      raise result

  def kill(process: int, signum: int) -> None:
    pytest.fail("leader disappearance must not substitute for process-group exit")

  def no_child(pid: int, options: int) -> tuple[int, int]:
    raise ChildProcessError

  def sleep(seconds: float) -> None:
    clock[0] += seconds

  monkeypatch.setattr(placement_module, "pid_birth_token", lambda pid: "")
  monkeypatch.setattr(placement_module.os, "killpg", killpg)
  monkeypatch.setattr(placement_module.os, "kill", kill)
  monkeypatch.setattr(placement_module.os, "waitpid", no_child)
  monkeypatch.setattr(placement_module.time, "monotonic", lambda: clock[0])
  monkeypatch.setattr(placement_module.time, "sleep", sleep)
  assert runtime._terminate(pid, expected_birth="persisted-birth") is confirmed
  assert observed_group_exit is confirmed
  assert signals and all(group == pid and signum == 0 for group, signum in signals)
  if confirmed:
    assert len(signals) == len(group_probe_results)
    assert clock[0] > 0
  else:
    assert 5 <= clock[0] < 6


def test_termination_without_group_exit_is_unconfirmed_after_the_bound(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  runtime = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path / "placements", org_claim_key=ORG_KEY, stop_grace=0,
  )
  pid = 12345
  clock = [0.0]
  signals: list[tuple[int, int]] = []

  def no_child(pid: int, options: int) -> tuple[int, int]:
    raise ChildProcessError

  def sleep(seconds: float) -> None:
    clock[0] += seconds

  monkeypatch.setattr(placement_module.os, "killpg", lambda pid, signum: signals.append((pid, signum)))
  monkeypatch.setattr(placement_module.os, "waitpid", no_child)
  monkeypatch.setattr(placement_module.time, "monotonic", lambda: clock[0])
  monkeypatch.setattr(placement_module.time, "sleep", sleep)
  assert runtime._terminate(pid) is False
  assert signals[:2] == [(pid, signal.SIGTERM), (pid, signal.SIGKILL)]
  assert signals[2:] and all(signum == 0 for _, signum in signals[2:])
  assert 5 <= clock[0] < 6


def _is_running(pid: int) -> bool:
  try:
    return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
  except psutil.NoSuchProcess:
    return False


def _just_started() -> float:
  """A placement start comfortably before the processes a test spawns."""
  return time.time() - 60


def _epoch_process(token: str, *, session: bool = True) -> subprocess.Popen[bytes]:
  """A stand-in for a run's sentinel: its own session, carrying the epoch token."""
  process = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(600)"],
    env={**os.environ, PLACEMENT_EPOCH_TOKEN_ENV: token},
    start_new_session=session, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
  )
  deadline = time.monotonic() + 10
  while psutil.Process(process.pid).environ().get(PLACEMENT_EPOCH_TOKEN_ENV) != token:
    # Between fork and exec the child still shows the parent's environment.
    assert time.monotonic() < deadline
    time.sleep(0.02)
  return process


def _reap_quietly(process: subprocess.Popen[bytes]) -> None:
  if process.poll() is None:
    process.kill()
  process.wait(timeout=10)


def test_confirmed_stop_covers_a_run_process_in_its_own_session(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  placement = backend.start("17", IDENTITY, _desk(tmp_path))
  with urlopen(f"{placement.url}/detach", timeout=10) as response:
    detached = json.loads(response.read())["pid"]
  try:
    leader = int(placement.handle or "0")
    # The group-empty proof cannot see it: another session, not a member of the placement's group.
    assert os.getsid(detached) != os.getsid(leader)
    assert os.getpgid(detached) != leader
    assert _is_running(detached)
    backend.stop(placement)
    assert not _is_running(detached)
    assert _confirmed_stops(backend) == {"17": placement.generation}
  finally:
    if _is_running(detached):
      os.kill(detached, signal.SIGKILL)


def test_stop_never_confirms_with_a_scrubbed_descendant_of_the_epoch_alive(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  placement = backend.start("17", IDENTITY, _desk(tmp_path))
  with urlopen(f"{placement.url}/scrubbed_child", timeout=30) as response:
    pids = json.loads(response.read())
  run, child = pids["run"], pids["child"]
  try:
    # The child's environment is readable and holds no token: only its parent links it.
    assert psutil.Process(child).environ().get(PLACEMENT_EPOCH_TOKEN_ENV) is None
    assert psutil.Process(child).ppid() == run
    assert _is_running(run) and _is_running(child)
    backend.stop(placement)
    assert not _is_running(run) and not _is_running(child)
    assert _confirmed_stops(backend) == {"17": placement.generation}
  finally:
    for pid in (run, child):
      if _is_running(pid):
        os.kill(pid, signal.SIGKILL)


def test_stop_never_confirms_with_a_scrubbed_setsid_child_of_the_placement_group_alive(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  placement = backend.start("17", IDENTITY, _desk(tmp_path))
  with urlopen(f"{placement.url}/setsid_child", timeout=30) as response:
    child = json.loads(response.read())["child"]
  try:
    leader = int(placement.handle or "0")
    deadline = time.monotonic() + 10
    while os.getsid(child) != child:  # the child's own setsid
      assert time.monotonic() < deadline
      time.sleep(0.05)
    # Another session and group, a readable environment without the token: only its parent
    # (a member of the placement's group) links it, and stopping the group would orphan it.
    assert os.getsid(child) != os.getsid(leader) and os.getpgid(child) != leader
    assert psutil.Process(child).environ().get(PLACEMENT_EPOCH_TOKEN_ENV) is None
    assert _is_running(child)
    backend.stop(placement)
    assert not _is_running(child)
    assert _confirmed_stops(backend) == {"17": placement.generation}
  finally:
    if _is_running(child):
      os.kill(child, signal.SIGKILL)


def test_a_census_error_after_the_freeze_still_resumes_every_member(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
  token = backend._epoch_token("17", 1)
  member = _epoch_process(token)
  scans = []
  real_scan = placement_module._EpochCensus.scan

  def scan(self: Any) -> Any:
    scans.append(1)
    if len(scans) == 2:
      # The second census, after the first froze the member.
      assert psutil.Process(member.pid).status() == psutil.STATUS_STOPPED
      raise RuntimeError("census failed")
    return real_scan(self)

  monkeypatch.setattr(placement_module._EpochCensus, "scan", scan)
  try:
    with pytest.raises(RuntimeError, match="census failed"):
      backend._snapshot_epoch(token, _just_started(), None)
    deadline = time.monotonic() + 5
    while psutil.Process(member.pid).status() == psutil.STATUS_STOPPED:
      assert time.monotonic() < deadline, "the member was left stopped"
      time.sleep(0.05)
  finally:
    _reap_quietly(member)


def test_a_member_whose_stop_never_lands_refuses_the_freeze_and_is_resumed(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
  token = backend._epoch_token("17", 1)
  member = _epoch_process(token)
  real_status = psutil.Process.status

  def status(self: psutil.Process) -> str:
    # SIGSTOP was sent, but the process reads as running for as long as the bound.
    return psutil.STATUS_RUNNING if self.pid == member.pid else real_status(self)

  monkeypatch.setattr(placement_module, "EPOCH_FREEZE_CONFIRM_SECONDS", 0.3)
  try:
    with monkeypatch.context() as unlanded:
      unlanded.setattr(psutil.Process, "status", status)
      with pytest.raises(placement_module.EpochFreezeRefused) as refused:
        backend._snapshot_epoch(token, _just_started(), None)
    assert refused.value.pids == (member.pid,)
    deadline = time.monotonic() + 5
    while psutil.Process(member.pid).status() == psutil.STATUS_STOPPED:
      assert time.monotonic() < deadline, "the member was left stopped"
      time.sleep(0.05)
  finally:
    _reap_quietly(member)


def test_a_sweep_holder_whose_stop_never_lands_is_killed_but_the_sweep_is_unconfirmed(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
  token = backend._epoch_token("17", 1)
  holder = _epoch_process(token)
  real_status = psutil.Process.status

  def status(self: psutil.Process) -> str:
    return psutil.STATUS_RUNNING if self.pid == holder.pid else real_status(self)

  monkeypatch.setattr(placement_module, "EPOCH_FREEZE_CONFIRM_SECONDS", 0.3)
  try:
    with monkeypatch.context() as unlanded:
      unlanded.setattr(psutil.Process, "status", status)
      assert backend._kill_epoch_processes(token, _just_started()) is False
    assert holder.wait(timeout=10) == -signal.SIGKILL
  finally:
    _reap_quietly(holder)


def test_a_refused_freeze_leaves_the_stop_unconfirmed_but_still_ends_the_epoch(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
  placement = backend.start("17", IDENTITY, _desk(tmp_path))
  assert placement.handle is not None

  def refuse(*args: Any, **kwargs: Any) -> Any:
    raise placement_module.EpochFreezeRefused([int(placement.handle or "0")])

  token = backend._epoch_token("17", placement.generation)
  # A run's sentinel: token carrier in its own session, outside the group the stop terminates.
  sentinel = _epoch_process(token)
  monkeypatch.setattr(backend, "_snapshot_epoch", refuse)
  try:
    backend.stop(placement)
    assert not _is_running(int(placement.handle))
    # The sweep still ends the rest of the epoch; only the confirmation is refused.
    assert sentinel.wait(timeout=10) == -signal.SIGKILL
    assert _confirmed_stops(backend) == {}
  finally:
    _reap_quietly(sentinel)


def test_a_snapshot_member_is_killed_by_its_identity_and_a_reused_pid_is_not(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  # Started after the placement, same user, no token, its parent (this process) not the epoch's:
  # the census alone never judges it the epoch's, so only a snapshot can name it.
  stranger = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(600)"],
    env={"PATH": os.environ["PATH"]}, stdin=subprocess.DEVNULL,
  )
  try:
    token = backend._epoch_token("17", 1)
    started = _just_started()
    recorded = psutil.Process(stranger.pid)
    # The same pid under another create time: what a pid reused since the snapshot looks like.
    reused = psutil.Process(stranger.pid)
    reused._ident = (stranger.pid, recorded.create_time() - 1000)  # type: ignore[attr-defined]
    assert reused != recorded
    assert backend._kill_epoch_processes(token, started, [reused]) is True
    assert stranger.poll() is None
    assert backend._kill_epoch_processes(token, started, [recorded]) is True
    assert stranger.wait(timeout=10) == -signal.SIGKILL
  finally:
    _reap_quietly(stranger)


def test_an_unrelated_untokened_process_neither_dies_nor_blocks_the_confirmation(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  placement = backend.start("17", IDENTITY, _desk(tmp_path))
  # Started after the placement, same user, no token, its parent (this process) not the epoch's.
  stranger = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(600)"],
    env={"PATH": os.environ["PATH"]}, stdin=subprocess.DEVNULL,
  )
  try:
    backend.stop(placement)
    assert _confirmed_stops(backend) == {"17": placement.generation}
    assert stranger.poll() is None
    assert psutil.Process(stranger.pid).status() != psutil.STATUS_STOPPED
  finally:
    stranger.kill()
    stranger.wait(timeout=5)


def test_stop_is_unconfirmed_while_a_run_bash_descendant_that_left_its_session_lives(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
  placement = backend.start("17", IDENTITY, _desk(tmp_path))
  with urlopen(f"{placement.url}/run_bash_detach", timeout=30) as response:
    detached = json.loads(response.read())["pid"]
  try:
    leader = int(placement.handle or "0")
    # Neither the placement's group nor the tool call's lifeline group holds it.
    assert os.getsid(detached) != os.getsid(leader)
    assert os.getpgid(detached) != leader
    assert _is_running(detached)
    token = backend._epoch_token("17", placement.generation)
    assert psutil.Process(detached).environ().get(PLACEMENT_EPOCH_TOKEN_ENV) == token
    monkeypatch.setattr(placement_module, "EPOCH_PROCESS_SWEEP_SECONDS", 2.0)
    with monkeypatch.context() as survives:
      survives.setattr(psutil.Process, "kill", lambda self: None)
      backend.stop(placement)
    assert _is_running(detached)
    assert _confirmed_stops(backend) == {}
    assert backend._kill_epoch_processes(token, placement.started_at) is True
    assert not _is_running(detached)
  finally:
    if _is_running(detached):
      os.kill(detached, signal.SIGKILL)


@pytest.mark.skipif(sys.platform != "linux", reason="PR_SET_DUMPABLE and the /proc ptrace gate are Linux's")
def test_stop_confirms_once_a_non_dumpable_descendant_of_a_run_is_killed(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  # The contained autonomous child is non-dumpable, so a same-user reader gets `AccessDenied`
  # on its environment: the token cannot name it, its parent (the sentinel) does.
  placement = backend.start("17", IDENTITY, _desk(tmp_path))
  with urlopen(f"{placement.url}/nondumpable_detach", timeout=30) as response:
    pids = json.loads(response.read())
  sentinel, child = pids["sentinel"], pids["child"]
  try:
    leader = int(placement.handle or "0")
    assert os.getsid(child) not in (os.getsid(leader), os.getsid(sentinel))
    try:
      psutil.Process(child).environ()
    except psutil.AccessDenied:
      pass
    else:
      pytest.skip("this user may read a non-dumpable process's environment (root): nothing to prove")
    assert psutil.Process(child).ppid() == sentinel
    assert _is_running(sentinel) and _is_running(child)
    backend.stop(placement)
    assert _confirmed_stops(backend) == {"17": placement.generation}
    assert not _is_running(sentinel) and not _is_running(child)
  finally:
    for pid in (sentinel, child):
      if _is_running(pid):
        os.kill(pid, signal.SIGKILL)


def test_stop_is_unconfirmed_while_an_epoch_process_survives_sigkill_then_confirmed(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  runtime = LocalProcessRuntimeBackend(checkout=_CHECKOUT, placement_root=tmp_path / "placements", org_claim_key=ORG_KEY)
  token = runtime._epoch_token("17", 3)
  sentinel = _epoch_process(token)
  try:
    monkeypatch.setattr(placement_module, "EPOCH_PROCESS_SWEEP_SECONDS", 2.0)
    with monkeypatch.context() as survives:
      survives.setattr(psutil.Process, "kill", lambda self: None)
      assert runtime._kill_epoch_processes(token, _just_started()) is False
    assert sentinel.poll() is None
    assert runtime._kill_epoch_processes(token, _just_started()) is True
    assert sentinel.wait(timeout=10) == -signal.SIGKILL
  finally:
    _reap_quietly(sentinel)


def test_epoch_token_is_scoped_to_one_root_storage_id_and_generation(tmp_path: Path) -> None:
  first = LocalProcessRuntimeBackend(checkout=_CHECKOUT, placement_root=tmp_path / "a", org_claim_key=ORG_KEY)
  other_root = LocalProcessRuntimeBackend(checkout=_CHECKOUT, placement_root=tmp_path / "b", org_claim_key=ORG_KEY)
  token = first._epoch_token("17", 3)
  assert token == first._epoch_token("17", 3)
  assert len({token, first._epoch_token("17", 4), first._epoch_token("18", 3), other_root._epoch_token("17", 3)}) == 4
  bystander = _epoch_process(first._epoch_token("17", 4))
  try:
    assert first._kill_epoch_processes(token, _just_started()) is True
    assert bystander.poll() is None, "another epoch's process is not this stop's to end"
  finally:
    _reap_quietly(bystander)


def _unreadable_environ(monkeypatch: pytest.MonkeyPatch, *pids: int) -> None:
  """What Linux answers for a non-dumpable process of the same user: `AccessDenied` on its environment."""
  real_environ = psutil.Process.environ

  def environ(self: psutil.Process) -> dict[str, str]:
    if self.pid in pids:
      raise psutil.AccessDenied(self.pid)
    return real_environ(self)

  monkeypatch.setattr(psutil.Process, "environ", environ)


def _orphaned_from_init(monkeypatch: pytest.MonkeyPatch, *pids: int) -> None:
  real_ppid = psutil.Process.ppid
  monkeypatch.setattr(psutil.Process, "ppid", lambda self: 1 if self.pid in pids else real_ppid(self))


def test_an_orphan_of_unknown_origin_with_an_unreadable_environment_leaves_the_stop_unproven(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  runtime = LocalProcessRuntimeBackend(checkout=_CHECKOUT, placement_root=tmp_path / "placements", org_claim_key=ORG_KEY)
  token = runtime._epoch_token("17", 3)
  orphan = _epoch_process(token)
  try:
    monkeypatch.setattr(placement_module, "EPOCH_PROCESS_SWEEP_SECONDS", 2.0)
    with monkeypatch.context() as unreadable:
      _unreadable_environ(unreadable, orphan.pid)
      _orphaned_from_init(unreadable, orphan.pid)
      assert runtime._kill_epoch_processes(token, _just_started()) is False
      assert orphan.poll() is None, "an undecided process is unproven, not signalled"
    # Readable again, it carries the token and is killed.
    assert runtime._kill_epoch_processes(token, _just_started()) is True
    assert orphan.wait(timeout=10) == -signal.SIGKILL
  finally:
    _reap_quietly(orphan)


def test_an_unreadable_process_that_predates_the_placement_is_not_the_epochs(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  # `systemd --user`, `(sd-pam)` and the `sshd: user@notty` session of the box a gate runs on.
  runtime = LocalProcessRuntimeBackend(checkout=_CHECKOUT, placement_root=tmp_path / "placements", org_claim_key=ORG_KEY)
  token = runtime._epoch_token("17", 3)
  elder = _epoch_process(token)
  try:
    _unreadable_environ(monkeypatch, elder.pid)
    _orphaned_from_init(monkeypatch, elder.pid)
    started_after_it = time.time() + 60
    assert runtime._kill_epoch_processes(token, started_after_it) is True
    assert elder.poll() is None
  finally:
    _reap_quietly(elder)


def test_an_unreadable_child_of_a_process_that_is_not_the_epochs_is_not_the_epochs(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  # Another placement's contained child under the same user: its parent is this test process
  # (readable, no token of this epoch), whatever the child's own environment answers.
  runtime = LocalProcessRuntimeBackend(checkout=_CHECKOUT, placement_root=tmp_path / "placements", org_claim_key=ORG_KEY)
  token = runtime._epoch_token("17", 3)
  neighbour = _epoch_process(runtime._epoch_token("18", 1), session=True)
  try:
    _unreadable_environ(monkeypatch, neighbour.pid)
    assert runtime._kill_epoch_processes(token, _just_started()) is True
    assert neighbour.poll() is None
  finally:
    _reap_quietly(neighbour)


def test_an_environment_read_that_raises_systemerror_is_unreadable_not_a_census_crash(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  # psutil's macOS `proc_environ` raises `SystemError` when the process exits mid-read; the census
  # treats it as any other unreadable environment (a fresh read decides), never a crash of the stop.
  runtime = LocalProcessRuntimeBackend(checkout=_CHECKOUT, placement_root=tmp_path / "placements", org_claim_key=ORG_KEY)
  token = runtime._epoch_token("17", 3)
  neighbour = _epoch_process(runtime._epoch_token("18", 1), session=True)
  real_environ = psutil.Process.environ

  def environ(self: psutil.Process) -> dict[str, str]:
    if self.pid == neighbour.pid:
      raise SystemError("<built-in function proc_environ> returned a result with an exception set")
    return real_environ(self)

  try:
    monkeypatch.setattr(psutil.Process, "environ", environ)
    assert runtime._kill_epoch_processes(token, _just_started()) is True
    assert neighbour.poll() is None
  finally:
    _reap_quietly(neighbour)


_PARENT_OF_AN_UNREADABLE_CHILD = """\
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
print(child.pid, flush=True)
time.sleep(600)
"""


def test_an_unreadable_child_of_an_epoch_process_is_the_epochs_and_is_killed_with_it(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  runtime = LocalProcessRuntimeBackend(checkout=_CHECKOUT, placement_root=tmp_path / "placements", org_claim_key=ORG_KEY)
  token = runtime._epoch_token("17", 3)
  sentinel = subprocess.Popen(
    [sys.executable, "-c", _PARENT_OF_AN_UNREADABLE_CHILD],
    env={**os.environ, PLACEMENT_EPOCH_TOKEN_ENV: token}, stdout=subprocess.PIPE,
    start_new_session=True,
  )
  assert sentinel.stdout is not None
  child_pid = int(sentinel.stdout.readline())
  try:
    _unreadable_environ(monkeypatch, child_pid)
    assert runtime._kill_epoch_processes(token, _just_started()) is True
    assert sentinel.wait(timeout=10) == -signal.SIGKILL
    deadline = time.monotonic() + 10
    while _is_running(child_pid):
      assert time.monotonic() < deadline
      time.sleep(0.02)
  finally:
    _reap_quietly(sentinel)
    if _is_running(child_pid):
      os.kill(child_pid, signal.SIGKILL)


def test_a_zombie_carrying_the_token_counts_as_gone(tmp_path: Path) -> None:
  runtime = LocalProcessRuntimeBackend(checkout=_CHECKOUT, placement_root=tmp_path / "placements", org_claim_key=ORG_KEY)
  token = runtime._epoch_token("17", 3)
  sentinel = _epoch_process(token)
  try:
    sentinel.kill()
    deadline = time.monotonic() + 10
    # Unreaped: the test holds the exit status, so the process stays defunct.
    while _is_running(sentinel.pid):
      assert time.monotonic() < deadline
      time.sleep(0.02)
    assert psutil.pid_exists(sentinel.pid)
    assert runtime._kill_epoch_processes(token, _just_started()) is True
  finally:
    _reap_quietly(sentinel)


def test_the_edges_lifeline_watcher_is_not_a_run_process(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  runtime = LocalProcessRuntimeBackend(checkout=_CHECKOUT, placement_root=tmp_path / "placements", org_claim_key=ORG_KEY)
  token = runtime._epoch_token("17", 3)
  # The placement's own preamble: the leader execs the command, the forked watcher stays in its own session.
  leader = subprocess.Popen(
    [sys.executable, "-I", "-c", placement_module._EDGE_LIFELINE, "30",
     sys.executable, "-c", "import time; time.sleep(600)"],
    env={**os.environ, PLACEMENT_EPOCH_TOKEN_ENV: token}, stdin=subprocess.PIPE,
    start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
  )
  try:
    deadline = time.monotonic() + 10
    watchers: list[psutil.Process] = []
    while not watchers:
      assert time.monotonic() < deadline
      watchers = [
        child for child in psutil.Process(leader.pid).children()
        if child.cmdline()[1:4] == ["-I", "-c", placement_module._EDGE_LIFELINE]
        and os.getsid(child.pid) != os.getsid(leader.pid)
      ]
      time.sleep(0.02)
    killed: list[int] = []
    real_kill = psutil.Process.kill

    def kill(self: psutil.Process) -> None:
      killed.append(self.pid)
      real_kill(self)

    monkeypatch.setattr(psutil.Process, "kill", kill)
    assert runtime._kill_epoch_processes(token, _just_started()) is True
    assert leader.pid in killed and watchers[0].pid not in killed
  finally:
    _reap_quietly(leader)


def _sigterm_ignoring_product(
  directory: Path, exit_after: float | None,
) -> tuple[subprocess.Popen[bytes], Path]:
  """A session-leader product that logs SIGTERM and ignores it (exiting `exit_after` s later, or never)."""
  directory.mkdir()
  marker = directory / "sigterm-received"
  ready = directory / "ready"
  script = directory / "stubborn_product.py"
  script.write_text(dedent(f"""
    import signal, sys, time
    def on_term(signum, frame):
      open({str(marker)!r}, "w").write(repr(time.monotonic()))
      if {exit_after!r} is not None:
        time.sleep({exit_after!r})
        sys.exit(0)
    signal.signal(signal.SIGTERM, on_term)
    open({str(ready)!r}, "w").write("1")
    while True:
      time.sleep(0.05)
  """))
  process = subprocess.Popen([sys.executable, str(script)], start_new_session=True)
  deadline = time.monotonic() + 10
  while not ready.exists():
    assert time.monotonic() < deadline and process.poll() is None
    time.sleep(0.02)
  return process, marker


def test_stop_sigkills_only_after_the_grace_has_elapsed(tmp_path: Path) -> None:
  grace = 1.5
  runtime = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path / "placements", org_claim_key=ORG_KEY, stop_grace=grace,
  )
  # A product still draining at (grace - margin) is not killed: SIGTERM only.
  draining, marker = _sigterm_ignoring_product(tmp_path / "draining", exit_after=grace - 0.7)
  runtime._terminate(draining.pid, draining)
  assert draining.returncode == 0
  assert marker.exists()

  # A product that ignores SIGTERM past the grace gets SIGKILL, and not before.
  stubborn, marker = _sigterm_ignoring_product(tmp_path / "stubborn", exit_after=None)
  started = time.monotonic()
  runtime._terminate(stubborn.pid, stubborn)
  elapsed = time.monotonic() - started
  assert stubborn.returncode == -signal.SIGKILL
  assert marker.exists()  # SIGTERM was delivered first
  assert elapsed >= grace


def _placement_under_an_edge(
  tmp_path: Path, *, grace: float, ignore_sigterm: bool,
) -> tuple[subprocess.Popen[bytes], int, int, Path]:
  """An edge process that spawned one placement; the placement runs a child in its group.

  Returns the edge, the placement's pid, its child's pid, and the placement's
  SIGTERM marker.
  """
  marker = tmp_path / "placement-sigterm"
  pids = tmp_path / "placement-pids"
  product = tmp_path / "placement_product.py"
  product.write_text(dedent(f"""
    import os, signal, subprocess, sys, time
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    def on_term(signum, frame):
      open({str(marker)!r}, "w").write("1")
      if not {ignore_sigterm!r}:
        child.terminate()
        sys.exit(0)
    signal.signal(signal.SIGTERM, on_term)
    open({str(pids)!r} + ".tmp", "w").write(f"{{os.getpid()}} {{child.pid}}")
    os.replace({str(pids)!r} + ".tmp", {str(pids)!r})
    while True:
      time.sleep(0.05)
  """))
  edge_script = tmp_path / "edge.py"
  edge_script.write_text(dedent(f"""
    import os, sys, time
    from agent_gateway.runtime_placement import LocalProcessRuntimeBackend
    backend = LocalProcessRuntimeBackend(
      checkout={str(_CHECKOUT)!r},
      placement_root={str(tmp_path / "placements")!r}, org_claim_key={ORG_KEY!r},
      stop_grace={grace!r},
    )
    backend._spawn("17", [sys.executable, {str(product)!r}], {{
      "GATEWAY_LOG_DIR": {str(tmp_path / "logs" / "gateway")!r}, "PATH": os.environ["PATH"],
    }})
    time.sleep(600)
  """))
  (tmp_path / "logs" / "gateway").mkdir(parents=True)
  edge = subprocess.Popen(
    [sys.executable, str(edge_script)],
    env={**os.environ, "PYTHONPATH": tree_pythonpath(*sys.path)},
  )
  deadline = time.monotonic() + 30
  while not pids.exists():
    assert time.monotonic() < deadline and edge.poll() is None
    time.sleep(0.02)
  leader, child = (int(value) for value in pids.read_text().split())
  return edge, leader, child, marker


def _wait_gone(pids: tuple[int, ...], timeout: float) -> float:
  started = time.monotonic()
  alive = list(pids)
  while time.monotonic() - started < timeout:
    alive = []
    for pid in pids:
      try:
        os.kill(pid, 0)
        alive.append(pid)
      except ProcessLookupError:
        pass
    if not alive:
      return time.monotonic() - started
    time.sleep(0.05)
  for pid in alive:
    try:
      os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
      pass
  raise AssertionError(f"still running {timeout}s after the edge died: {alive}")


def test_a_placement_and_its_children_stop_when_their_edge_is_killed(tmp_path: Path) -> None:
  edge, leader, child, marker = _placement_under_an_edge(
    tmp_path, grace=30.0, ignore_sigterm=False,
  )
  edge.kill()
  edge.wait()
  # SIGTERM ends a placement that honours it, well before the 30 s grace.
  _wait_gone((leader, child), timeout=10)
  assert marker.exists()


def test_a_placement_ignoring_sigterm_is_killed_after_the_grace_when_its_edge_dies(
  tmp_path: Path,
) -> None:
  grace = 1.5
  edge, leader, child, marker = _placement_under_an_edge(
    tmp_path, grace=grace, ignore_sigterm=True,
  )
  edge.kill()
  edge.wait()
  elapsed = _wait_gone((leader, child), timeout=grace + 10)
  assert marker.exists()  # SIGTERM came first
  assert elapsed >= grace - 0.2


def test_backend_reload_does_not_signal_a_reused_pid(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
  placement = backend.start("17", IDENTITY, _desk(tmp_path))
  assert placement.handle is not None and placement.handle_birth
  assert backend.store.get("17") == placement
  reloaded = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=backend.placement_root, org_claim_key=ORG_KEY,
  )
  signalled: list[int] = []
  with monkeypatch.context() as patched:
    # The persisted pid now belongs to a different process.
    patched.setattr(placement_module, "pid_birth_token", lambda pid: "recycled-birth")
    patched.setattr(placement_module.os, "killpg", lambda pid, signum: signalled.append(pid))
    stopped = reloaded.stop(placement)
  assert stopped.state == "stopped"
  assert stopped.handle is None and stopped.handle_birth is None
  assert signalled == []
  stored = reloaded.store.get("17")
  assert stored is not None and stored.handle is None and stored.handle_birth is None
  process = backend._processes.pop("17")
  backend._terminate(process.pid, process)
  _gone(placement.handle)


def test_store_migration_adds_handle_birth_leaving_preexisting_rows_unverified(tmp_path: Path) -> None:
  path = tmp_path / "host" / "runtime_host.sqlite3"
  path.parent.mkdir()
  columns = (
    "storage_id TEXT PRIMARY KEY, url TEXT NOT NULL, state TEXT NOT NULL, "
    "backend TEXT NOT NULL, handle TEXT, bundle_path TEXT NOT NULL, "
    "generation INTEGER NOT NULL, started_at REAL NOT NULL, updated_at REAL NOT NULL"
  )
  rows = (
    ("17", "ready", str(os.getpid())),
    ("18", "starting", "not-a-pid"),
    ("19", "stopped", str(os.getpid())),
    ("20", "ready", None),
    ("21", "ready", "99999999999"),
  )
  with sqlite3.connect(path) as connection:
    connection.execute(f"CREATE TABLE runtime_placements ({columns})")
    connection.executemany(
      "INSERT INTO runtime_placements VALUES (?, 'http://127.0.0.1:1', ?, 'local-process', ?, 'b', 1, 1.0, 1.0)",
      rows,
    )
  connection.close()

  store = RuntimePlacementStore(path)
  births = {placement.storage_id: placement.handle_birth for placement in store.list()}
  assert births == {"17": None, "18": None, "19": None, "20": None, "21": None}
  with sqlite3.connect(path) as inspect:
    names = [row[1] for row in inspect.execute("PRAGMA table_info(runtime_placements)")]
  inspect.close()
  assert names[-1] == "handle_birth"
  assert {placement.storage_id: placement.handle_birth for placement in RuntimePlacementStore(path).list()} == births

def test_pid_primitives_accept_only_positive_int32() -> None:
  assert parse_positive_pid(1) == 1
  assert parse_positive_pid(0x7FFFFFFF) == 0x7FFFFFFF
  for raw in (0, -1, 0x80000000, True, 1.0, float("inf"), "17", None):
    with pytest.raises(ValueError, match="positive 32-bit integer"):
      parse_positive_pid(raw)
    assert pid_birth_token(raw) == ""  # type: ignore[arg-type]


@pytest.mark.parametrize("storage_id", ("../17", "/17", "017", "0", "１８"))
def test_backend_rejects_unsafe_storage_identity(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, storage_id: str,
) -> None:
  with pytest.raises(StorageIdentityFinding) as finding:
    backend.start(storage_id, IDENTITY, _desk(tmp_path))
  assert finding.value.input == storage_id
  assert backend.store.list() == []


def test_backend_rejects_mismatched_storage_identity(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  with pytest.raises(ValueError, match="storage_id"):
    backend.start("18", IDENTITY, _desk(tmp_path))
  assert backend.store.list() == []


@pytest.mark.parametrize("storage_id", (None, 17, True, "", "../17", "017", "0", "１８"))
def test_runtime_state_environment_parses_owner_before_creating_roots(
  tmp_path: Path, storage_id: object,
) -> None:
  user_data_dir = tmp_path / "runtime" / "user-data"
  with pytest.raises(StorageIdentityFinding) as finding:
    placement_module.runtime_state_environment(user_data_dir, storage_id)  # pyright: ignore[reportArgumentType]  # negative: raw bootstrap identity is malformed
  assert finding.value.input == storage_id
  assert not user_data_dir.parent.exists()


def test_start_failure_stops_children_and_marks_stopped(
  tmp_path: Path,
) -> None:
  broken = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path / "broken", org_claim_key=ORG_KEY,
    app="missing_placement_app:app", python=sys.executable,
    extra_env={**os.environ, "HANK_APPROVALS_EGRESS_URL": APPROVALS_EGRESS_URL},
  )
  try:
    with pytest.raises(RuntimeStartupError, match="exited before readiness") as caught:
      broken.start("17", IDENTITY, _desk(tmp_path))
    assert caught.value.reason == "process_exited"
    assert caught.value.exit_code is not None
    assert caught.value.runtime_log == broken.placement_root / "17" / "logs" / "runtime.log"
    assert "retry POST /api/chat/init" in caught.value.next_call
    placement = broken.store.get("17")
    assert placement is not None
    assert placement.state == "stopped"
    assert placement.handle is None
    assert not broken.health(placement)
    assert not broken._processes
  finally:
    for placement in broken.store.list():
      broken.stop(placement)


def test_readiness_timeout_preserves_health_status_without_response_body(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  response_secret = "private-health-body-must-not-cross-the-edge"
  (tmp_path / "placement_unhealthy_app.py").write_text(dedent(f"""
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    async def health(request):
      return JSONResponse({{"error": "{response_secret}"}}, status_code=503)

    app = Starlette(routes=[Route("/api/health", health)])
  """), encoding="utf-8")
  broken = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path / "broken", org_claim_key=ORG_KEY,
    app="placement_unhealthy_app:app", python=sys.executable,
    extra_env={
      **os.environ,
      "HANK_APPROVALS_EGRESS_URL": APPROVALS_EGRESS_URL,
      "PYTHONPATH": tree_pythonpath(tmp_path),
    },
  )
  monkeypatch.setattr(placement_module, "LOCAL_RUNTIME_READY_TIMEOUT_SECONDS", 5.0)
  try:
    with pytest.raises(RuntimeStartupError) as caught:
      broken.start("17", IDENTITY, _desk(tmp_path))
    failure = caught.value
    assert failure.reason == "readiness_timeout"
    assert failure.timeout_seconds == 5.0
    assert failure.readiness is not None
    assert failure.readiness.reason == "http_status"
    assert failure.readiness.status == 503
    assert failure.readiness.endpoint.endswith("/api/health")
    assert failure.readiness.diagnostic_code == "health_http_503"
    assert failure.runtime_log == broken.placement_root / "17" / "logs" / "runtime.log"
    assert response_secret not in str(failure)
    assert response_secret not in str(failure.as_dict())
    assert "readiness endpoint" in failure.next_call
  finally:
    for placement in broken.store.list():
      broken.stop(placement)


def test_a_runtime_whose_boot_outlasts_a_minute_is_still_placed(
  backend: LocalProcessRuntimeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A carried desk's first boot (Litestream catching up, the first mirror pass, MCP connects) took
  about a minute in the A63 rehearsal: the readiness bound is the app's boot, not a minute."""
  clock = [0.0]
  real_sleep = time.sleep
  real_probe = LocalProcessRuntimeBackend._probe
  boot_seconds = 90.0

  def sleep(seconds: float) -> None:
    real_sleep(seconds)
    clock[0] += 1.0  # ten times real time, so the test spends seconds, not minutes

  def probe(url: str) -> RuntimeReadiness:
    if clock[0] < boot_seconds:
      return RuntimeReadiness(False, "unreachable", url)
    return real_probe(url)

  monkeypatch.setattr(placement_module.time, "monotonic", lambda: clock[0])
  monkeypatch.setattr(placement_module.time, "sleep", sleep)
  monkeypatch.setattr(backend, "_probe", probe)

  placement = backend.start("17", IDENTITY, _desk(tmp_path))

  assert placement.state == "ready"
  assert clock[0] >= boot_seconds


def test_health_probe_distinguishes_unreachable_from_http_status() -> None:
  import socket

  with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
  outcome = LocalProcessRuntimeBackend._probe(f"http://127.0.0.1:{port}")
  assert outcome.reason == "unreachable"
  assert outcome.status is None
  assert outcome.diagnostic_code == "health_unreachable"


def test_a_second_sign_in_reuses_a_runtime_whose_health_answers_slowly(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A busy runtime (its event loop stalled seconds by a turn) still serves its person: another
  session's sign-in reuses it and stops nothing, rather than killing every bearer and the turn."""
  desk = _desk(tmp_path)
  first = backend.start("17", IDENTITY, desk)
  real_urlopen = placement_module.urlopen
  stall_seconds = 3.0

  def busy_urlopen(endpoint: str, timeout: float) -> Any:
    # The answer arrives after `stall_seconds`: a probe that waits less sees a timeout.
    if timeout < stall_seconds:
      raise TimeoutError("timed out")
    return real_urlopen(endpoint, timeout=timeout)

  def no_stop(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("a healthy runtime serving this identity must not be stopped")

  with monkeypatch.context() as patched:
    patched.setattr(placement_module, "urlopen", busy_urlopen)
    patched.setattr(backend, "stop", no_stop)
    second = backend.start("17", IDENTITY, desk)

  assert second == first
  assert backend._processes["17"].poll() is None
  assert backend.health(first)


def test_a_live_runtime_whose_health_goes_unanswered_is_refused_busy_until_the_window_then_re_minted(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Busy is not dead: a sign-in that finds a live runtime silent stops nothing and is refused
  `RuntimeBusy`; an answer clears the silence; only probes spanning the window re-mint it."""
  desk = _desk(tmp_path)
  first = backend.start("17", IDENTITY, desk)
  clock = [0.0]
  monkeypatch.setattr(backend, "_clock", lambda: clock[0])
  # Each sign-in's wait advances the injected clock; a whole wait is one unanswered check.
  monkeypatch.setattr(backend, "_sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
  unanswered = lambda url: RuntimeReadiness(False, "unreachable", url)  # noqa: E731

  def no_stop(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("a live runtime must not be stopped before its silence spans the window")

  with monkeypatch.context() as patched:
    patched.setattr(backend, "_probe", unanswered)
    patched.setattr(backend, "stop", no_stop)
    # Three probes, but inside the window; then the window, but the silence restarted at an answer.
    for now in (0.0, 100.0, placement_module.RUNTIME_UNRESPONSIVE_WINDOW_SECONDS - 1):
      clock[0] = now
      with pytest.raises(RuntimeBusy):
        backend.start("17", IDENTITY, desk)
      assert clock[0] >= now + placement_module.RUNTIME_SIGN_IN_WAIT_SECONDS  # it waited out its bound
  assert backend.start("17", IDENTITY, desk) == first  # it answers again: reused, silence cleared
  with monkeypatch.context() as patched:
    patched.setattr(backend, "_probe", unanswered)
    patched.setattr(backend, "stop", no_stop)
    clock[0] = 1000.0
    with pytest.raises(RuntimeBusy):
      backend.start("17", IDENTITY, desk)
  assert backend._processes["17"].poll() is None
  assert backend.store.get("17") == first

  # The old runtime stays silent; the replacement answers its own readiness probe.
  real_probe = backend._probe
  with monkeypatch.context() as patched:
    patched.setattr(backend, "_probe", lambda url: unanswered(url) if url == first.url else real_probe(url))
    clock[0] = 1000.0 + placement_module.RUNTIME_UNRESPONSIVE_WINDOW_SECONDS / 2
    with pytest.raises(RuntimeBusy):
      backend.start("17", IDENTITY, desk)
    clock[0] = 1000.0 + placement_module.RUNTIME_UNRESPONSIVE_WINDOW_SECONDS
    old = backend._processes["17"]
    replaced = backend.start("17", IDENTITY, desk)
  assert replaced.generation == first.generation + 1
  assert old.poll() is not None


def test_a_sign_in_waits_within_its_bound_and_reuses_a_runtime_that_answers_on_a_later_probe(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A live runtime silent for two probes and answering on the third, inside the bound: the sign-in
  succeeds on the same placement, nothing is stopped, and the unanswered record is cleared."""
  desk = _desk(tmp_path)
  first = backend.start("17", IDENTITY, desk)
  clock = [0.0]
  sleeps: list[float] = []

  def sleep(seconds: float) -> None:
    sleeps.append(seconds)
    clock[0] += seconds

  probes: list[str] = []

  def probe(url: str) -> RuntimeReadiness:
    probes.append(url)
    return RuntimeReadiness(len(probes) >= 3, "ready" if len(probes) >= 3 else "unreachable", url)

  def no_stop(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("a live runtime that answers inside the bound must not be stopped")

  monkeypatch.setattr(backend, "_clock", lambda: clock[0])
  monkeypatch.setattr(backend, "_sleep", sleep)
  backend._unanswered["17"] = (first.generation, -100.0, 1)  # an earlier sign-in's unanswered wait
  with monkeypatch.context() as patched:
    patched.setattr(backend, "_probe", probe)
    patched.setattr(backend, "stop", no_stop)
    assert backend.start("17", IDENTITY, desk) == first
  assert probes == [first.url] * 3
  assert sleeps == [placement_module.RUNTIME_SIGN_IN_PROBE_INTERVAL_SECONDS] * 2
  assert clock[0] < placement_module.RUNTIME_SIGN_IN_WAIT_SECONDS
  assert "17" not in backend._unanswered
  assert backend._processes["17"].poll() is None


def test_a_sign_in_re_mints_a_ready_placement_whose_process_is_gone(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
  desk = _desk(tmp_path)
  first = backend.start("17", IDENTITY, desk)
  assert first.handle is not None
  os.killpg(int(first.handle), signal.SIGKILL)
  backend._processes["17"].wait(timeout=5)
  monkeypatch.setattr(backend, "_clock", lambda: 0.0)  # no window has passed: gone needs none
  second = backend.start("17", IDENTITY, desk)
  assert second.generation == first.generation + 1
  assert second.state == "ready"


def test_replace_loads_bundle_before_stopping_original(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  placement = backend.start("17", IDENTITY, _desk(tmp_path))
  path = Path(placement.bundle_path)
  original = path.read_bytes()
  try:
    path.write_text("not-json")
    with pytest.raises(ValueError, match="cannot read"):
      backend.replace(placement)
    assert backend.store.get("17") == placement
    assert backend.health(placement)
    invalid = json.loads(original)
    invalid["storage_id"] = "18"
    path.write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="storage identity"):
      backend.replace(placement)
    assert backend.store.get("17") == placement
    assert backend.health(placement)
  finally:
    path.write_bytes(original)


def test_replica_is_the_desk_across_a_wiped_replacement(tmp_path: Path) -> None:
  # ISOLATION-SHAPE-A ruling 1: the runtime runs under the desk replicator, so
  # a replacement whose local disk is gone restores the user's rows and files
  # from the replica rather than from the sleeve filesystem.
  litestream = os.environ.get("LITESTREAM_BIN") or shutil.which("litestream")
  if not litestream:
    pytest.skip("litestream binary not configured (LITESTREAM_BIN)")
  checkout = Path(__file__).resolve().parents[3]
  (tmp_path / "desk_smoke_app.py").write_text(dedent("""
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route
    from excel_mcp.relay_store import SqliteRelayRequestStore, default_relay_request_store_path

    async def health(request):
      relay_path = default_relay_request_store_path()
      assert relay_path is not None
      relay_store = SqliteRelayRequestStore(relay_path)
      return JSONResponse({
        "status": "ok",
        "relay_path": str(relay_path),
        "relay_record": relay_store.get("relay-before-replacement", owner_user_id="alice"),
      })

    app = Starlette(routes=[Route("/health", health)])
  """))
  runtime = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path / "placements", org_claim_key=ORG_KEY,
    app="desk_smoke_app:app", python=sys.executable, litestream_bin=litestream,
    extra_env={
      **os.environ,
      "HANK_APPROVALS_EGRESS_URL": APPROVALS_EGRESS_URL,
      "EXCEL_MCP_RELAY_STATE_DIR": str(tmp_path / "shared-relay"),
      "PYTHONPATH": tree_pythonpath(tmp_path, checkout),
    },
  )
  desk = _desk(tmp_path)
  try:
    first = runtime.start("17", IDENTITY, desk)
    user_root = runtime.placement_root / "17" / "user-data" / "users" / "17"
    with urlopen(first.url + "/health") as response:
      first_health = json.load(response)
    relay_path = Path(first_health["relay_path"])
    gateway_root = runtime.placement_root / "17" / "user-data" / "gateway" / "desks" / "17"
    assert relay_path == gateway_root / "relay_requests.sqlite3"
    assert not relay_path.is_relative_to(user_root)
    assert not relay_path.is_relative_to(tmp_path / "shared-relay")
    relay_record = {
      "request_id": "relay-before-replacement", "owner_user_id": "alice",
      "state": "completed", "boot_id": "first-runtime", "updated_at": time.time(),
      "result": {"range": "Sheet1!A1", "values": [[42]]},
    }
    SqliteRelayRequestStore(relay_path).save(relay_record)
    db_path = user_root / "research.db"
    from research.repository import ResearchRepository

    # A carried desk's research store is a repository at the current schema: the placement
    # migrates it before the runtime starts and refuses anything else.
    ResearchRepository(db_path).migrate()
    with sqlite3.connect(db_path) as connection:
      connection.execute("PRAGMA journal_mode=WAL")
      connection.execute("CREATE TABLE sentinel(note TEXT)")
      connection.execute("INSERT INTO sentinel VALUES ('alice-desk')")
    note = user_root / "workspace" / "notes" / "alice.md"
    note.parent.mkdir(parents=True)
    note.write_text("ALICE-FILE-SENTINEL\n")
    time.sleep(3)
    runtime.stop(first)
    manifest = json.loads((user_root / ".desk-databases.json").read_text())
    assert relay_path.name not in str(manifest)  # a gateway database: held from the registry, not the desk manifest
    # Replacement compute starts from an empty disk: databases and files alike
    # come back from the replica.
    shutil.rmtree(user_root)
    shutil.rmtree(gateway_root)
    assert not relay_path.exists()
    second = runtime.start("17", IDENTITY, desk)
    assert second.generation == first.generation + 1
    with sqlite3.connect(db_path) as connection:
      assert connection.execute("SELECT note FROM sentinel").fetchall() == [("alice-desk",)]
    assert note.read_text() == "ALICE-FILE-SENTINEL\n"
    with urlopen(second.url + "/health") as response:
      second_health = json.load(response)
    assert second_health["relay_path"] == str(relay_path)
    assert second_health["relay_record"] == relay_record
    assert not (tmp_path / "shared-relay").exists()
  finally:
    for placement in runtime.store.list():
      runtime.stop(placement)


# A placed runtime's one app: the real api/jobs store at the path the product mounts
# (`mounted_job_store_path`), writing brief, finding and link rows on request, so the
# jobs database comes into being after the runtime has started.
_JOBS_SMOKE_APP = dedent("""
  import os
  import sqlite3
  from datetime import datetime, timedelta, timezone

  from agent_workflow_contracts.artifact_identity import ArtifactKind, ArtifactRef
  from agent_workflow_contracts.ids import new_finding_id, new_job_id
  from starlette.applications import Starlette
  from starlette.requests import Request
  from starlette.responses import JSONResponse
  from starlette.routing import Route

  from api.jobs.records import (
    AcceptanceCriterion, ArtifactInput, BriefDraft, BriefLink, FindingAnchor, FindingDraft,
    FindingLink, TextInput,
  )
  from api.jobs.store import JobStore, JobStoreReadOnly, mounted_job_store_path

  TENANT = "17"
  NOW = datetime(2026, 10, 28, 12, 0, tzinfo=timezone.utc)

  def artifact(n):
    return ArtifactRef(kind=ArtifactKind.RUN_SCOPED, artifact_id="art-" + f"{n:x}".rjust(32, "0"))

  def draft(key, ticker):
    return BriefDraft(
      tenant=TENANT, admission_key=key, author="analyst:alice", authored_at=NOW,
      analyst_artifact=artifact(1), recipient="pm:desk",
      inputs=(
        ArtifactInput(kind="artifact", artifact=artifact(2)),
        TextInput(kind="text", name="ticker", value=ticker),
      ),
      scope=("FY2025 services margin",), out_of_scope=("Price target",),
      acceptance_criteria=(AcceptanceCriterion(ordinal=1, text="Every claim cites a source"),),
      authority_classes=("draft", "read_only"), due_at=NOW + timedelta(hours=2),
      expires_at=None, abandon_after=None,
    )

  def rows(path, job_ids):
    store = JobStoreReadOnly(path)
    return [
      {
        "job_id": job_id,
        "briefs": [row.model_dump_json() for row in store.briefs(TENANT, job_id)],
        "findings": [row.model_dump_json() for row in store.findings(TENANT, job_id)],
        "links": [row.model_dump_json() for row in store.links(TENANT, job_id)],
      }
      for job_id in job_ids
    ]

  async def health(request: Request):
    return JSONResponse({"status": "ok"})

  async def seed(request: Request):
    path = mounted_job_store_path()
    store = JobStore(path)
    job_ids = []
    for key, ticker in (("alice-aapl-memo", "AAPL"), ("alice-msft-memo", "MSFT")):
      brief, _, _ = store.register_brief(draft(key, ticker), job_id_factory=new_job_id)
      store.append_brief_revision(draft(key, ticker).revise(brief.job_id, 2))
      finding, _ = store.add_finding(
        TENANT,
        FindingDraft(
          job_id=brief.job_id,
          anchor=FindingAnchor(artifact=artifact(7), locator="section:margin-bridge"),
          owner_revision=2, body="The margin bridge omits the FX line.",
          raised_by="reviewer:pm", raised_at=NOW,
        ),
        finding_id_factory=new_finding_id,
      )
      store.add_link(
        TENANT, BriefLink(kind="brief", authority="job_owned", job_id=brief.job_id, revision=2),
      )
      store.add_link(
        TENANT,
        FindingLink(
          kind="finding", authority="job_owned", job_id=brief.job_id,
          finding_id=finding.finding_id,
        ),
      )
      job_ids.append(str(brief.job_id))
    return JSONResponse({
      "path": str(path), "job_ids": job_ids, "rows": rows(path, job_ids),
      "runs": seed_runs(),
    })

  def runs_path():
    return os.environ["HANK_AUTONOMOUS_RUNS_DB_PATH"]

  def seed_runs():
    # The run owner's store does not exist yet: a plain WAL database stands in for it at
    # the placed locator, created after start like the jobs database.
    connection = sqlite3.connect(runs_path())
    try:
      connection.execute("PRAGMA journal_mode=WAL")
      connection.execute("CREATE TABLE runs (run_id TEXT PRIMARY KEY, state TEXT)")
      connection.executemany(
        "INSERT INTO runs VALUES (?, ?)", [("bg_1", "running"), ("bg_2", "interrupted")],
      )
      connection.commit()
    finally:
      connection.close()
    return read_runs()

  def read_runs():
    connection = sqlite3.connect(runs_path())
    try:
      return {"path": runs_path(), "rows": connection.execute("SELECT * FROM runs ORDER BY run_id").fetchall()}
    finally:
      connection.close()

  async def jobs(request: Request):
    path = mounted_job_store_path()
    job_ids = request.query_params["ids"].split(",")
    return JSONResponse({"path": str(path), "rows": rows(path, job_ids), "runs": read_runs()})

  app = Starlette(routes=[
    Route("/health", health),
    Route("/seed", seed, methods=["POST"]),
    Route("/jobs", jobs),
  ])
""")


def test_jobs_and_run_owner_databases_created_after_start_are_replicated_and_restored_into_an_empty_runtime(
  tmp_path: Path,
) -> None:
  # PER-USER-PLACEMENT-JOBS, plan unit P-D1, with A47's layout: the real placement, the real
  # desk_sync and the real Litestream. The placed runtime's store creates its jobs database
  # in the per-desk gateway root after the runtime started; desk_sync holds the registered
  # databases from the start, Litestream replicates them to users/<sid>/gateway/<name> (the
  # file mirror never carries them and the desk manifest never lists them), and a replacement
  # runtime on an empty disk reads the same brief, finding and link rows under the same
  # canonical ids.
  litestream = os.environ.get("LITESTREAM_BIN") or shutil.which("litestream")
  if not litestream:
    pytest.skip("litestream binary not configured (LITESTREAM_BIN)")
  checkout = Path(__file__).resolve().parents[3]
  (tmp_path / "jobs_smoke_app.py").write_text(_JOBS_SMOKE_APP)
  runtime = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path / "placements", org_claim_key=ORG_KEY,
    app="jobs_smoke_app:app", python=sys.executable, litestream_bin=litestream,
    extra_env={
      **os.environ,
      "HANK_APPROVALS_EGRESS_URL": APPROVALS_EGRESS_URL,
      "HANK_JOBS_DB_PATH": str(tmp_path / "shared-jobs" / "jobs.sqlite3"),
      "PYTHONPATH": tree_pythonpath(tmp_path, checkout),
    },
  )
  desk = _desk(tmp_path)
  replica = tmp_path / "replicas" / "users" / "17"
  user_data_dir = runtime.placement_root / "17" / "user-data"
  user_root = user_data_dir / "users" / "17"
  gateway_root = user_data_dir / "gateway" / "desks" / "17"
  jobs_path = gateway_root / "jobs.sqlite3"
  runs_path = gateway_root / "autonomous-runs.sqlite3"

  def replicating() -> bool:
    return all(
      (replica / "gateway" / name).is_dir() and any((replica / "gateway" / name).rglob("*.ltx"))
      for name in ("jobs.sqlite3", "autonomous-runs.sqlite3")
    )

  try:
    first = runtime.start("17", IDENTITY, desk)
    assert not jobs_path.exists()  # the placement made the directory; the store makes the file
    with urlopen(Request(first.url + "/seed", method="POST")) as response:
      seeded = json.load(response)
    assert Path(seeded["path"]) == jobs_path
    assert not (tmp_path / "shared-jobs").exists()
    assert len(set(seeded["job_ids"])) == 2
    assert all(
      len(row["briefs"]) == 2 and len(row["findings"]) == 1 and len(row["links"]) == 2
      for row in seeded["rows"]
    )
    deadline = time.monotonic() + 30
    while not replicating():
      assert time.monotonic() < deadline, "desk_sync never replicated the jobs database"
      time.sleep(0.1)
    runtime.stop(first)
    mirrored = sorted(
      path.relative_to(replica / "files").as_posix()
      for path in (replica / "files").rglob("*") if path.is_file()
    )
    assert not [name for name in mirrored if name.startswith("gateway/")]
    manifest = json.loads((replica / "files" / ".desk-databases.json").read_text())
    assert not [name for name in manifest if "jobs.sqlite3" in name or "autonomous-runs" in name]
    assert not (replica / "dbs" / "gateway").exists()
    # Replacement compute starts from an empty disk: only the replica has the jobs.
    shutil.rmtree(user_data_dir)
    second = runtime.start("17", IDENTITY, desk)
    assert second.generation == first.generation + 1
    assert jobs_path.is_file()
    with urlopen(second.url + "/jobs?ids=" + ",".join(seeded["job_ids"])) as response:
      restored = json.load(response)
    assert Path(restored["path"]) == jobs_path
    assert restored["rows"] == seeded["rows"]
    assert Path(restored["runs"]["path"]) == runs_path
    assert restored["runs"] == seeded["runs"]
    assert [row[0] for row in restored["runs"]["rows"]] == ["bg_1", "bg_2"]
    with closing(sqlite3.connect(jobs_path)) as connection:
      assert connection.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
      assert connection.execute("PRAGMA journal_mode").fetchone() == ("wal",)
      assert sorted(row[0] for row in connection.execute("SELECT job_id FROM jobs")) == sorted(
        seeded["job_ids"]
      )
  finally:
    for placement in runtime.store.list():
      runtime.stop(placement)


# The product app a placed runtime boots (the image's environment), and the Risk
# credential resolver it asks at chat init, which this test answers locally.
class _ResolverStub(BaseHTTPRequestHandler):
  def do_POST(self) -> None:
    raw = self.rfile.read(int(self.headers.get("content-length") or 0))
    payload = json.loads(raw) if raw else {}
    if isinstance(payload, dict) and payload.get("contract_version") == 2:
      status = 404
      body = json.dumps({
        "contract_version": 2,
        "error": "user_key_missing",
        "provider": payload.get("provider"),
        "risk_user_id": payload.get("risk_user_id"),
        "message": "no user key enrolled",
      }).encode()
    else:
      status = 200
      body = json.dumps({
        "auth_config": {
          "provider": "anthropic", "api_key": "hank-egress-placed-door-proof",
          "base_url": "http://127.0.0.1:9/egress/anthropic", "billing_mode": "metered",
          "entitlement_kind": "org_commercial",
        },
        "credential_principal": "service", "service_admission": "operator",
      }).encode()
    self.send_response(status)
    self.send_header("content-type", "application/json")
    self.send_header("content-length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)

  def log_message(self, format: str, *args: object) -> None:
    pass


_DOOR_DRAFT = {
  "admission_key": "placed-door-proof-1", "authored_at": "2026-10-28T12:00:00+00:00",
  "analyst_artifact": {"kind": "run_scoped", "artifact_id": "art-" + "0" * 31 + "1"},
  "recipient": "pm:desk",
  "inputs": [
    {"kind": "artifact", "artifact": {"kind": "run_scoped", "artifact_id": "art-" + "0" * 31 + "2"}},
    {"kind": "text", "name": "ticker", "value": "AAPL"},
  ],
  "scope": ["FY2025"], "out_of_scope": [],
  "acceptance_criteria": [{"ordinal": 1, "text": "Every claim cites a source"}],
  "authority_classes": ["draft", "read_only"],
  "due_at": None, "expires_at": None, "abandon_after": None,
}


class _PlacedProductBackend(LocalProcessRuntimeBackend):
  """The real local backend; `jobs_path`, when given, replaces the placement's jobs locator
  after it is exported, as a faulty placement would."""

  jobs_path: Path | None = None

  def _environment(self, user_data_dir: Path, storage_id: str) -> dict[str, str]:
    environ = super()._environment(user_data_dir, storage_id)
    if self.jobs_path is not None:
      environ["HANK_JOBS_DB_PATH"] = str(self.jobs_path)
    return environ


@pytest.fixture
def placed_product(tmp_path: Path) -> Iterator[_PlacedProductBackend]:
  server = ThreadingHTTPServer(("127.0.0.1", 0), _ResolverStub)
  threading.Thread(target=server.serve_forever, daemon=True).start()
  checkout = Path(__file__).resolve().parents[3]
  (tmp_path / "home").mkdir()
  runtime = _PlacedProductBackend(
    checkout=_CHECKOUT, placement_root=tmp_path / "placements", org_claim_key=ORG_KEY,
    extra_env={
      **os.environ,
      "HOME": str(tmp_path / "home"),
      "PYTHONPATH": tree_pythonpath(checkout, checkout / "api"),
      "PRODUCT_ID": "hank", "ENVIRONMENT": "test", "USE_SSM_SECRETS": "false",
      "CHAT_API_DISABLE_DOTENV_OVERRIDE": "1",
      "CHAT_API_SECRET": "placed-door-proof-chat-secret-0123456789",
      "RISK_API_KEY": "placed-door-proof-risk-key",
      "MCP_CONFIG_PATH": str(checkout / "deploy/user-runtime/agentcore/mcp.hosted.json"),
      "RISK_MODULE_RESOLVER_URL": f"http://127.0.0.1:{server.server_address[1]}/resolve",
      "HANK_APPROVALS_EGRESS_URL": APPROVALS_EGRESS_URL,
      "HANK_JOBS_DB_PATH": str(tmp_path / "shared-jobs" / "jobs.sqlite3"),
    },
  )
  try:
    yield runtime
  finally:
    for placement in runtime.store.list():
      runtime.stop(placement)
    server.shutdown()


_OWNER_IDENTITY = replace(IDENTITY, role="owner", capabilities=())


def test_a_placed_product_boots_on_its_desk_jobs_database_and_its_door_writes_there(
  tmp_path: Path, placed_product: _PlacedProductBackend,
) -> None:
  # The real local backend boots the real api.main:app. Composition mounts the jobs router
  # through app/factory.py, which calls mounted_job_store_path() with the placed refusal in
  # force; the placement's own HANK_JOBS_DB_PATH is its registered path, so the app comes up and the
  # jobs door writes (and replays) a job in <USER_DATA_DIR>/gateway/desks/<sid>/jobs.sqlite3,
  # never at the edge path.
  placement = placed_product.start("17", _OWNER_IDENTITY, _desk(tmp_path))
  jobs_path = placed_product.placement_root / "17" / "user-data" / "gateway" / "desks" / "17" / "jobs.sqlite3"

  def post(path: str, body: dict[str, object], bearer: str | None = None) -> dict[str, object]:
    headers = {"content-type": "application/json"}
    if bearer is not None:
      headers["authorization"] = "Bearer " + bearer
    with urlopen(Request(
      placement.url + path, data=json.dumps(body).encode(), headers=headers, method="POST",
    )) as response:
      return json.load(response)

  owner_bundle = load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: placement.bundle_path})
  assert owner_bundle is not None
  session = post("/api/chat/init", {"api_key": derive_runtime_channel_key(owner_bundle.placement_secret, "excel")})
  created = post("/api/jobs/new", {"draft": _DOOR_DRAFT}, str(session["session_token"]))
  replayed = post("/api/jobs/new", {"draft": _DOOR_DRAFT}, str(session["session_token"]))
  assert created["created"] is True and replayed["created"] is False
  job_id = created["brief"]["job_id"]  # pyright: ignore[reportIndexIssue]  # JSON body, shape asserted below
  assert replayed["brief"] == created["brief"]
  with closing(sqlite3.connect(jobs_path)) as connection:
    assert connection.execute("SELECT job_id, tenant FROM jobs").fetchall() == [(job_id, "17")]
  assert not (tmp_path / "shared-jobs").exists()


def test_one_placed_product_serves_every_key_channel_of_its_user_and_a_switch_does_not_replace_it(
  tmp_path: Path, placed_product: _PlacedProductBackend,
) -> None:
  # The real runtime admits one credential per key channel, each derived from its sealed placement secret: the
  # edge presents the one for the verified caller's channel, so a switch of channel reaches the
  # running runtime instead of re-placing it (which would kill the other channel's work).
  desk = _desk(tmp_path)
  placement = placed_product.start("17", _OWNER_IDENTITY, desk)
  bundle = load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: placement.bundle_path})
  assert bundle is not None

  def post(path: str, body: dict[str, object], bearer: str | None = None) -> dict[str, object]:
    headers = {"content-type": "application/json"}
    if bearer is not None:
      headers["authorization"] = "Bearer " + bearer
    with urlopen(Request(
      placement.url + path, data=json.dumps(body).encode(), headers=headers, method="POST",
    )) as response:
      return json.load(response)

  sessions: dict[str, dict[str, object]] = {}
  for channel in ("cli", "excel", "mcp", "telegram", "tui"):
    sessions[channel] = post("/api/chat/init", {
      "api_key": derive_runtime_channel_key(bundle.placement_secret, channel),
      "context": {"channel": channel},
    })
    assert placed_product.start("17", _OWNER_IDENTITY, desk) == placement
  assert len({str(session["session_token"]) for session in sessions.values()}) == 5
  # The first channel's session survived every later channel's init: same process, same state.
  created = post("/api/jobs/new", {"draft": _DOOR_DRAFT}, str(sessions["cli"]["session_token"]))
  assert created["created"] is True
  assert [p.generation for p in placed_product.store.list()] == [placement.generation]
  # A credential the runtime did not admit for any channel is refused.
  with pytest.raises(HTTPError) as refused:
    post("/api/chat/init", {"api_key": "a-raw-roster-key", "context": {"channel": "cli"}})
  assert refused.value.code == 401


def test_a_placed_runtime_refuses_every_channel_key_an_org_key_holder_can_compute(
  tmp_path: Path, placed_product: _PlacedProductBackend,
) -> None:
  # The real runtime (api.main:app) admits the channel keys derived from the bundle's sealed placement
  # secret. A holder of the org claim key (Risk) reaching its port directly computes keys from that
  # key or from the claim key it derives: the retired v1 derivation and the v2 label over either root.
  placement = placed_product.start("17", _OWNER_IDENTITY, _desk(tmp_path))
  bundle = load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: placement.bundle_path})
  assert bundle is not None

  def init(api_key: str) -> int:
    request = Request(
      placement.url + "/api/chat/init",
      data=json.dumps({"api_key": api_key, "context": {"channel": "cli"}}).encode(),
      headers={"content-type": "application/json"}, method="POST",
    )
    try:
      with urlopen(request) as response:
        return response.status
    except HTTPError as exc:
      return exc.code

  def hmac_hex(root: str, label: bytes) -> str:
    return hmac.new(root.encode(), label, hashlib.sha256).hexdigest()

  attacker = [
    hmac_hex(root, label + b"\ncli")
    for root in (ORG_KEY, bundle.claim_signing.key)
    for label in (b"user-runtime-channel-key.v1", b"user-runtime-channel-key.v2")
  ]
  assert all(init(key) in (401, 403) for key in attacker)
  # The genuine credential, from the same bundle, is admitted.
  assert init(derive_runtime_channel_key(bundle.placement_secret, "cli")) == 200


def test_a_placed_product_whose_jobs_database_is_outside_its_desk_refuses_to_start(
  tmp_path: Path, placed_product: _PlacedProductBackend,
) -> None:
  outside = tmp_path / "outside" / "jobs.sqlite3"
  placed_product.jobs_path = outside
  with pytest.raises(RuntimeStartupError) as refused:
    placed_product.start("17", _OWNER_IDENTITY, _desk(tmp_path))
  assert refused.value.reason == "process_exited"
  assert "PlacedStoreLocationError" in refused.value.runtime_log.read_text()  # pyright: ignore[reportOptionalMemberAccess]  # a process_exited failure carries its log
  assert not outside.parent.exists()
  assert not (tmp_path / "shared-jobs").exists()


@pytest.mark.parametrize("found", ["v1", "v2", "v3"])
@pytest.mark.parametrize("running", [True, False])
def test_a_placement_whose_bundle_has_another_schema_version_is_re_minted_in_place(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, caplog: pytest.LogCaptureFixture, running: bool, found: str,
) -> None:
  # A registry row survives a rollout carrying the bundle the old schema wrote. It is an unusable
  # placement, not a fatal error: its process is stopped by its row and the next start re-mints it.
  desk = _desk(tmp_path)
  first = backend.start("17", IDENTITY, desk)
  old_pid = first.handle
  if not running:
    first = backend.stop(first)
    assert first.state == "stopped"
  downgrade_bundle(first.bundle_path, found, ORG_KEY)

  with caplog.at_level("WARNING", logger=placement_module.__name__):
    second = backend.start("17", IDENTITY, desk)

  assert second.state == "ready" and second.generation == first.generation + 1
  assert backend.health(second)
  _gone(old_pid)
  assert f"bundle schema user-runtime-credentials.{found} -> user-runtime-credentials.v4: re-minting storage 17" in caplog.text
  bundle = load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: second.bundle_path})
  assert bundle is not None and bundle.generation == second.generation
  # The re-mint sealed a fresh placement secret: the old process's edge keys died with it.
  assert bundle.approval_claim_signing.key == placement_approval_claim_key(bundle.placement_secret)
  assert backend.start("17", IDENTITY, desk) == second


def test_rotated_org_claim_key_remints_a_running_runtime(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  # Bundles store the derived claim key; after the org key rotates, a running
  # runtime would sign every claim with a dead key until it is re-minted.
  desk = _desk(tmp_path)
  first = backend.start("17", IDENTITY, desk)
  rotated_key = "rotated-org-authority-at-least-32-bytes-long"
  backend._org_claim_key = rotated_key
  second = backend.start("17", IDENTITY, desk)
  assert second.generation == first.generation + 1
  bundle = load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: second.bundle_path})
  assert bundle is not None
  assert bundle.generation == second.generation
  assert bundle.claim_signing.key == derive_user_claim_key(
    rotated_key, claim_user_id(IDENTITY), IDENTITY.email,
  )
  # The approval key never came from the org key: its rotation changes the claim key only.
  assert bundle.approval_claim_signing.key == placement_approval_claim_key(bundle.placement_secret)
  # Unchanged identity under the same key reuses the runtime.
  assert backend.start("17", IDENTITY, desk) == second


@pytest.mark.parametrize(
  "mismatch", ("generation", "generic_key", "approval_key", "approval_key_non_ascii", "approval_key_previous_placement"),
)
def test_ready_bundle_must_match_current_placement_generation(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, mismatch: str,
) -> None:
  desk = _desk(tmp_path)
  first = backend.start("17", IDENTITY, desk)
  bundle_path = Path(first.bundle_path)
  stale_bundle = json.loads(bundle_path.read_text())
  if mismatch == "generation":
    stale_bundle["generation"] = first.generation + 1
  if mismatch == "generic_key":
    stale_bundle["claim_signing"]["key"] = derive_user_claim_key(
      "other-org-authority-at-least-32-bytes", claim_user_id(IDENTITY), IDENTITY.email,
    )
  if mismatch == "approval_key":
    # A key that does not come from the bundle's own sealed secret (here: one the org key derives).
    stale_bundle["approval_claim_signing"]["key"] = hmac.new(
      ORG_KEY.encode(), b"user-claim-approval.v2", hashlib.sha256,
    ).hexdigest()
  if mismatch == "approval_key_non_ascii":
    # A corrupted or edited bundle: re-minted, never a TypeError out of the constant-time compare.
    stale_bundle["approval_claim_signing"]["key"] = "clé-π-\u2603"
  if mismatch == "approval_key_previous_placement":
    # The sealed key of an earlier placement (another secret) is not this bundle's.
    stale_bundle["approval_claim_signing"]["key"] = placement_approval_claim_key(mint_placement_secret())
  bundle_path.write_text(json.dumps(stale_bundle))

  replacement = backend.start("17", IDENTITY, desk)

  assert replacement.generation == first.generation + 1
  assert replacement.handle != first.handle
  _gone(first.handle)
  bundle = load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: replacement.bundle_path})
  assert bundle is not None
  assert bundle.generation == replacement.generation
  assert bundle.claim_signing.key == derive_user_claim_key(
    ORG_KEY, claim_user_id(IDENTITY), IDENTITY.email,
  )
  assert bundle.approval_claim_signing.key == placement_approval_claim_key(bundle.placement_secret)
  assert backend.start("17", IDENTITY, desk) == replacement


def _seeding_backend(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra_env: dict[str, str] | None = None,
) -> tuple[LocalProcessRuntimeBackend, Path, Path]:
  """A backend whose edge store is `tmp/shared` and whose operator home is `tmp/home`."""
  shared = tmp_path / "shared"
  home = tmp_path / "home"
  (home / ".agent_gateway").mkdir(parents=True)
  shared.mkdir()
  monkeypatch.setenv("HOME", str(home))
  backend = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path / "placements", org_claim_key=ORG_KEY,
    app="missing_placement_app:app", python=sys.executable,
    extra_env={
      **os.environ, "USER_DATA_DIR": str(shared),
      "HANK_APPROVALS_EGRESS_URL": APPROVALS_EGRESS_URL, **(extra_env or {}),
    },
  )
  return backend, shared, home / ".agent_gateway"


_OWNER_17_ENV = {
  "GATEWAY_USER_KEYS": json.dumps([{"slug": "alice", "risk_user_id": 17, "role": "owner"}]),
}


def _ollama_store(base: Path, api_key: str) -> Path:
  store = base / "ollama_cloud" / "credentials.json"
  api_key_store.save_api_key_record(store, {"api_key": api_key, "source": "api_key", "identity": "seat"})
  return store


def _start_until_runtime_fails(backend: LocalProcessRuntimeBackend, tmp_path: Path) -> Path:
  try:
    with pytest.raises(RuntimeStartupError, match="exited before readiness"):
      backend.start("17", IDENTITY, _desk(tmp_path))
  finally:
    for placement in backend.store.list():
      backend.stop(placement)
  return backend.placement_root / "17" / "user-data"


def test_fresh_placement_resolves_ollama_candidates_from_its_private_org_root(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  backend, shared, operator = _seeding_backend(tmp_path, monkeypatch)
  _ollama_store(shared, "shared-edge-key")
  _ollama_store(operator, "operator-home-key")

  private = _start_until_runtime_fails(backend, tmp_path)

  candidates, _ = resolve_ollama_cloud_pool_candidates(
    environ={"USER_DATA_DIR": str(private)}, user_scope="17",
  )
  assert [candidate.record["api_key"] for candidate in candidates] == ["shared-edge-key"]
  store_path = candidates[0].store_path
  assert store_path == private / "ollama_cloud" / "credentials.json"
  assert store_path is not None
  assert stat.S_IMODE(store_path.stat().st_mode) == 0o600
  # Seeded stores sit at the org root; users/<sid> holds only the user's own enrollments.
  desk = private / "users" / "17"
  assert not [
    path for path in desk.rglob("*")
    if path.is_file() and path.name.startswith(("credentials.json", "oauth.json"))
  ]


def test_placement_seeds_from_operator_home_when_the_edge_store_lacks_a_file(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  backend, _, operator = _seeding_backend(tmp_path, monkeypatch)
  _ollama_store(operator, "operator-home-key")

  private = _start_until_runtime_fails(backend, tmp_path)

  candidates, _ = resolve_ollama_cloud_pool_candidates(environ={"USER_DATA_DIR": str(private)})
  assert [candidate.record["api_key"] for candidate in candidates] == ["operator-home-key"]


def test_placement_seeding_never_overwrites_an_existing_target(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  backend, shared, _ = _seeding_backend(tmp_path, monkeypatch)
  _ollama_store(shared, "shared-edge-key")
  rotating = AnthropicOAuthRecord(
    identity="rotating@example.test", access_token="rotating-access-marker",
    refresh_token="rotating-refresh-marker", expires_at=9_999_999_999.0,
    created_at=1000.0, updated_at=1000.0,
  )
  upsert_anthropic_oauth_record(shared / "anthropic" / "oauth.json", rotating)
  setup = replace(rotating, identity="source-setup@example.test", refresh_token="")
  upsert_anthropic_oauth_record(shared / "anthropic" / "oauth.json", setup)
  private = backend.placement_root / "17" / "user-data"
  kept_ollama = _ollama_store(private, "already-here-key")
  kept_anthropic = private / "anthropic" / "oauth.json"
  upsert_anthropic_oauth_record(kept_anthropic, replace(rotating, identity="kept@example.test"))
  before = (kept_ollama.read_bytes(), kept_anthropic.read_bytes())

  assert _start_until_runtime_fails(backend, tmp_path) == private

  assert (kept_ollama.read_bytes(), kept_anthropic.read_bytes()) == before


def test_placement_anthropic_seed_excludes_rotating_grants(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  backend, shared, _ = _seeding_backend(tmp_path, monkeypatch, _OWNER_17_ENV)
  rotating = AnthropicOAuthRecord(
    identity="rotating@example.test", access_token="rotating-access-marker",
    refresh_token="rotating-refresh-marker", expires_at=9_999_999_999.0,
    created_at=1000.0, updated_at=1000.0,
  )
  setup = replace(
    rotating, identity="setup@example.test", access_token="setup-access-marker",
    refresh_token="", credential_kind="auth_token",
  )
  for record in (rotating, setup):
    upsert_anthropic_oauth_record(shared / "anthropic" / "oauth.json", record)

  private = _start_until_runtime_fails(backend, tmp_path)

  seeded = private / "anthropic" / "oauth.json"
  assert [record.identity for record in load_anthropic_oauth_store(seeded)] == ["setup@example.test"]
  text = seeded.read_text(encoding="utf-8")
  assert "rotating-refresh-marker" not in text and "rotating-access-marker" not in text
  assert not (private / "users" / "17" / "anthropic").exists()


def test_placement_binds_kimi_and_xai_oauth_in_place_without_copying(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  backend, shared, operator = _seeding_backend(tmp_path, monkeypatch, _OWNER_17_ENV)
  for family in ("kimi_code", "xai"):
    (shared / family).mkdir()
    (shared / family / "oauth.json").write_text('{"marker": "rotating-grant"}', encoding="utf-8")
  (operator / "xai").mkdir()
  (operator / "xai" / "oauth.json").write_text('{"marker": "operator"}', encoding="utf-8")
  private = backend.placement_root / "17" / "user-data"
  environ = backend._environment(private, "17")
  environ.pop("KIMI_CODE_AUTH_STORE_PATH", None)
  environ.pop("KIMI_AUTH_STORE_PATH", None)
  environ.pop("XAI_AUTH_STORE_PATH", None)

  backend._seed_org_credentials(private, environ, "17")

  assert environ["KIMI_CODE_AUTH_STORE_PATH"] == str(shared / "kimi_code" / "oauth.json")
  assert environ["XAI_AUTH_STORE_PATH"] == str(shared / "xai" / "oauth.json")
  assert not (private / "kimi_code" / "oauth.json").exists()
  assert not (private / "xai" / "oauth.json").exists()


def test_non_owner_placement_gets_no_personal_seat_or_live_binding(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  backend, shared, operator = _seeding_backend(
    tmp_path, monkeypatch,
    {
      "GATEWAY_USER_KEYS": json.dumps([{"slug": "henry", "risk_user_id": 1, "role": "owner"}]),
      "KIMI_CODE_AUTH_STORE_PATH": "/inherited/kimi/oauth.json",
      "XAI_AUTH_STORE_PATH": "/inherited/xai/oauth.json",
    },
  )
  _ollama_store(shared, "shared-edge-key")
  (shared / "xai").mkdir()
  (shared / "xai" / "credentials.json").write_text(
    json.dumps({"api_key": "xai-org-key"}), encoding="utf-8",
  )
  (shared / "google").mkdir()
  (shared / "google" / "oauth.json").write_text(
    json.dumps({"access_token": "personal-google-access"}), encoding="utf-8",
  )
  for base in (shared, operator):
    for family in ("kimi_code", "xai"):
      (base / family).mkdir(exist_ok=True)
      (base / family / "oauth.json").write_text('{"marker": "rotating-grant"}', encoding="utf-8")
  rotating = AnthropicOAuthRecord(
    identity="rotating@example.test", access_token="rotating-access-marker",
    refresh_token="rotating-refresh-marker", expires_at=9_999_999_999.0,
    created_at=1000.0, updated_at=1000.0,
  )
  setup = replace(
    rotating, identity="setup@example.test", access_token="personal-setup-marker",
    refresh_token="", credential_kind="auth_token",
  )
  api_key = replace(
    rotating, identity="api-key-org", access_token="sk-ant-api03-org-marker",
    refresh_token="", credential_kind="api_key", scope="",
  )
  for record in (rotating, setup, api_key):
    upsert_anthropic_oauth_record(shared / "anthropic" / "oauth.json", record)
  private = backend.placement_root / "17" / "user-data"
  environ = backend._environment(private, "17")

  backend._seed_org_credentials(private, environ, "17")

  candidates, _ = resolve_ollama_cloud_pool_candidates(
    environ={"USER_DATA_DIR": str(private)}, user_scope="17",
  )
  assert [candidate.record["api_key"] for candidate in candidates] == ["shared-edge-key"]
  xai_store = private / "xai" / "credentials.json"
  assert json.loads(xai_store.read_text(encoding="utf-8"))["api_key"] == "xai-org-key"
  assert not (private / "google").exists()
  seeded = private / "anthropic" / "oauth.json"
  assert [entry["access_token"] for entry in json.loads(seeded.read_text(encoding="utf-8"))["static_credentials"]] == [
    "sk-ant-api03-org-marker",
  ]
  assert json.loads(seeded.read_text(encoding="utf-8"))["accounts"] == []
  for path in private.rglob("*.json"):
    text = path.read_text(encoding="utf-8")
    assert "personal" not in text and "rotating-" not in text
  assert "KIMI_CODE_AUTH_STORE_PATH" not in environ
  assert "KIMI_AUTH_STORE_PATH" not in environ
  assert "XAI_AUTH_STORE_PATH" not in environ
  assert not (private / "kimi_code" / "oauth.json").exists()
  assert not (private / "xai" / "oauth.json").exists()


def test_non_owner_environment_carries_no_personal_credential_material(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  owner_env_names = sorted(
    (ANTHROPIC_CREDENTIAL_POOL_ENV_NAMES - {ANTHROPIC_STORE_BASE_ENV})
    | XAI_PERSONAL_OAUTH_ENV_NAMES
    | KIMI_CODE_PERSONAL_OAUTH_ENV_NAMES
    | GOOGLE_ANTIGRAVITY_PERSONAL_OAUTH_ENV_NAMES
    | GOOGLE_PERSONAL_OAUTH_ENV_NAMES
    | COPILOT_PERSONAL_OAUTH_ENV_NAMES
    | MUSE_PERSONAL_OAUTH_ENV_NAMES
    | OPENAI_PERSONAL_OAUTH_ENV_NAMES
    | CODEX_PERSONAL_OAUTH_ENV_NAMES
    # Literal wire names, independent of the product's own sets: a rename or a
    # dropped member of a provider set must still fail this regression.
    | {"OPENAI_AUTH_TOKEN", "CODEX_AUTH_TOKEN", "CODEX_AUTH_JSON"}
  )
  assert {
    "ANTHROPIC_AUTH_TOKEN", "XAI_REFRESH_TOKEN", "MUSE_AUTH_STORE_PATH",
    "OPENAI_AUTH_TOKEN", "CODEX_AUTH_TOKEN", "CODEX_AUTH_JSON",
  } <= set(owner_env_names)
  backend, _, _ = _seeding_backend(tmp_path, monkeypatch, {
    **{name: f"personal-{name}" for name in owner_env_names},
    "ANTHROPIC_API_KEY": "org-api-key",
  })
  private = backend.placement_root / "17" / "user-data"

  environ = backend._environment(private, "17")

  assert [name for name in owner_env_names if name in environ] == []
  assert environ["ANTHROPIC_API_KEY"] == "org-api-key"


def test_placement_keeps_an_oauth_store_the_child_environment_already_names(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  backend, shared, _ = _seeding_backend(tmp_path, monkeypatch, _OWNER_17_ENV)
  for family in ("kimi_code", "xai"):
    (shared / family).mkdir()
    (shared / family / "oauth.json").write_text('{"marker": "rotating-grant"}', encoding="utf-8")
  private = backend.placement_root / "17" / "user-data"
  environ = backend._environment(private, "17")
  environ["KIMI_CODE_AUTH_STORE_PATH"] = "/explicit/kimi/oauth.json"
  environ["XAI_AUTH_STORE_PATH"] = "/explicit/xai/oauth.json"

  backend._seed_org_credentials(private, environ, "17")

  assert environ["KIMI_CODE_AUTH_STORE_PATH"] == "/explicit/kimi/oauth.json"
  assert environ["XAI_AUTH_STORE_PATH"] == "/explicit/xai/oauth.json"


def test_agentcore_runtime_gets_no_seeded_org_credentials_or_oauth_binding(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  from agent_gateway import runtime_placement_agentcore

  monkeypatch.setenv("HOME", str(tmp_path / "home"))
  _ollama_store(tmp_path / "home" / ".agent_gateway", "operator-home-key")
  backend = object.__new__(runtime_placement_agentcore.AgentCoreRuntimeBackend)
  backend._extra_env = {
    "KIMI_CODE_AUTH_STORE_PATH": str(tmp_path / "shared/kimi/oauth.json"),
    "XAI_AUTH_STORE_PATH": str(tmp_path / "shared/xai/oauth.json"),
  }

  projected = backend._environment()
  assert "KIMI_CODE_AUTH_STORE_PATH" not in projected
  assert "XAI_AUTH_STORE_PATH" not in projected
  environ = _agentcore_environment(tmp_path, monkeypatch, "7331")

  root = Path(environ["USER_DATA_DIR"])
  assert not (root / "ollama_cloud").exists()
  assert not (root / "anthropic").exists()
  assert "KIMI_CODE_AUTH_STORE_PATH" not in environ
  assert "XAI_AUTH_STORE_PATH" not in environ


def _legacy_approval_request():
  from datetime import datetime, timedelta, timezone
  from agent_gateway.approval_policy import ApprovalRequest

  now = datetime.now(timezone.utc)
  return ApprovalRequest(
    approval_id="approval-before-placement-cutover",
    tool_call_id="tool-before-placement-cutover",
    parent_approval_id=None, approval_chain_id="chain-before-placement-cutover",
    request_id="request-before-placement-cutover", session_id="session-before-placement-cutover",
    run_id="run-before-placement-cutover", user_id="17", profile="analyst", channel="tui",
    tool_name="memory_write", tool_class="state_write", tool_args_redacted={},
    args_hash="migration-args-hash", reason="review before migration",
    blast_radius_summary="state_write:memory_write", state="pending_user",
    requested_at=now, expires_at=now + timedelta(days=1), approval_constraint="standard",
  )


def test_explicit_approval_migration_preserves_pending_ids_for_edge_decision(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, caplog: pytest.LogCaptureFixture,
) -> None:
  from datetime import datetime, timezone
  from agent_gateway.approval_policy import ApprovalVote
  from agent_gateway.approval_remote import ApprovalRemoteMigrationIncomplete
  from agent_gateway.approval_store import SQLiteApprovalStore
  from api.runtime_approval_service import RuntimeApprovalService, storage_ledger_path

  first = backend.start("17", IDENTITY, _desk(tmp_path))
  source = backend.placement_root / "17" / "user-data" / "gateway" / "approvals.sqlite3"
  source.parent.mkdir(parents=True, exist_ok=True, mode=0o700)  # the placement creates USER_DATA_DIR/gateway (A47)
  legacy = SQLiteApprovalStore(source)
  request = _legacy_approval_request()
  asyncio.run(legacy.create(request))
  leftover = source.parent / "autonomous-approval-decisions.jsonl"
  leftover.write_text("legacy decision journal remains untouched\n")
  unplaced = tmp_path / "shared" / "gateway" / "approvals.sqlite3"
  unplaced.parent.mkdir(parents=True)
  unplaced.write_bytes(b"shared unplaced ledger remains untouched")
  services_root = tmp_path / "approval-services"
  destination = storage_ledger_path(services_root, "17")
  events = []

  with RuntimeApprovalService(
    services_root=services_root, audit_hmac_secret=b"migration-test-audit-secret",
    audit_hmac_key_id="migration-test",
  ) as service:
    previous = service.bind("17", first.generation)

    def begin(storage_id):
      service.begin_migration(storage_id)
      events.append("begin")
      assert backend.health(first)
      with pytest.raises(ApprovalRemoteMigrationIncomplete):
        previous.call("request.get", {"approval_id": request.approval_id})

    def complete(storage_id):
      assert not source.exists()
      assert not backend.health(first)
      assert any("pending_count=1" in record.message for record in caplog.records)
      service.complete_migration(storage_id)
      events.append("complete")

    with caplog.at_level("INFO", logger=placement_module.__name__):
      result = backend.migrate_approvals(
        "17", destination=destination, begin_migration=begin, complete_migration=complete,
        note_placement_stopped=service.note_placement_stopped,
      )

    assert events == ["begin", "complete"]
    assert result.source == source
    assert result.destination == destination
    assert result.pending_count == 1
    assert result.placement.generation == first.generation + 1
    assert result.placement.state == "ready"
    assert not source.exists()
    assert leftover.read_text() == "legacy decision journal remains untouched\n"
    assert unplaced.read_bytes() == b"shared unplaced ledger remains untouched"
    assert stat.S_IMODE(destination.stat().st_mode) == 0o600
    current = service.bind("17", result.placement.generation)
    restored = current.call("request.get", {"approval_id": request.approval_id})
    assert restored == request
    decided = current.call("request.vote", {
      "approval_id": request.approval_id,
      "vote": ApprovalVote(
        vote_id="vote-after-placement-cutover", approval_id=request.approval_id,
        decider_id="17", decider_role="owner", decision="approved",
        decision_reason="reviewed after migration", decided_at=datetime.now(timezone.utc),
      ),
    })
    assert decided.state == "approved"
    assert decided.approval_id == request.approval_id
    assert decided.tool_call_id == request.tool_call_id


@pytest.mark.parametrize("failure", ["existing_destination", "checkpoint", "partial_copy"])
def test_failed_approval_migration_keeps_generation_stopped_and_edge_fenced(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, monkeypatch: pytest.MonkeyPatch,
  failure: str,
) -> None:
  from agent_gateway.approval_remote import ApprovalRemoteMigrationIncomplete
  from agent_gateway.approval_store import SQLiteApprovalStore
  from api.runtime_approval_service import RuntimeApprovalService, storage_ledger_path

  first = backend.start("17", IDENTITY, _desk(tmp_path))
  source = backend.placement_root / "17" / "user-data" / "gateway" / "approvals.sqlite3"
  source.parent.mkdir(parents=True, exist_ok=True, mode=0o700)  # the placement creates USER_DATA_DIR/gateway (A47)
  legacy = SQLiteApprovalStore(source)
  request = _legacy_approval_request()
  asyncio.run(legacy.create(request))
  services_root = tmp_path / "approval-services"
  destination = storage_ledger_path(services_root, "17")
  with RuntimeApprovalService(
    services_root=services_root, audit_hmac_secret=b"migration-test-audit-secret",
    audit_hmac_key_id="migration-test",
  ) as service:
    closure = service.bind("17", first.generation)
    if failure == "existing_destination":
      destination.parent.mkdir(parents=True, mode=0o700)
      destination.write_bytes(b"do not overwrite existing edge ledger")
      expected_error = FileExistsError
    elif failure == "checkpoint":
      def blocked_checkpoint(self):
        raise RuntimeError("checkpoint remains busy")

      monkeypatch.setattr(SQLiteApprovalStore, "checkpoint_for_migration", blocked_checkpoint)
      expected_error = RuntimeError
    else:
      def interrupted_copy(old, relocated):
        relocated.write(old.read(128))
        raise RuntimeError("copy interrupted")

      monkeypatch.setattr(placement_module.shutil, "copyfileobj", interrupted_copy)
      expected_error = RuntimeError

    with pytest.raises(expected_error):
      backend.migrate_approvals(
        "17", destination=destination,
        begin_migration=service.begin_migration, complete_migration=service.complete_migration,
        note_placement_stopped=service.note_placement_stopped,
      )
    stopped = backend.store.get("17")
    assert stopped is not None
    assert stopped.state == "stopped"
    assert not backend.health(first)
    assert source.exists()
    assert asyncio.run(legacy.get(request.approval_id)) == request
    if failure == "existing_destination":
      assert destination.read_bytes() == b"do not overwrite existing edge ledger"
    else:
      assert not destination.exists()
    with pytest.raises(ApprovalRemoteMigrationIncomplete):
      closure.call("request.get", {"approval_id": request.approval_id})


def test_runtime_state_environment_leaves_commercial_state_off_runtime_disk(
  tmp_path: Path,
) -> None:
  user_data_dir = tmp_path / "runtime" / "user-data"

  environ = placement_module.runtime_state_environment(user_data_dir, "7331")

  assert "COMMERCIAL_STATE_DIR" not in environ
  assert not (user_data_dir / "commercial").exists()


@pytest.mark.parametrize("storage_id", ["17", "18"])
def test_shared_commercial_state_dir_is_scoped_to_storage_identity(
  tmp_path: Path, storage_id: str,
) -> None:
  services_root = tmp_path / "services"

  path = placement_module.shared_commercial_state_dir(services_root, storage_id)

  assert path == services_root / "commercial" / storage_id
  assert not services_root.exists()


@pytest.mark.parametrize("storage_id", ["", "017", "../17"])
def test_shared_commercial_state_dir_rejects_malformed_storage_identity(
  tmp_path: Path, storage_id: str,
) -> None:
  services_root = tmp_path / "services"

  with pytest.raises(StorageIdentityFinding):
    placement_module.shared_commercial_state_dir(services_root, storage_id)

  assert not services_root.exists()


@pytest.mark.parametrize("root_name", ["services", "placements"])
def test_runtime_placement_db_path_is_a_pure_canonical_locator(
  tmp_path: Path, root_name: str,
) -> None:
  root = tmp_path.resolve() / root_name
  assert placement_module.runtime_placement_db_path(root) == root / "runtime_host.sqlite3"
  assert not root.exists()


def test_local_environment_binds_shared_commercial_state_without_creating_it(
  tmp_path: Path,
) -> None:
  services_root = tmp_path / "services"
  edge_commercial = tmp_path / "edge-commercial"
  runtime = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path / "placements", org_claim_key=ORG_KEY,
    services_root=services_root,
    extra_env={
      "HANK_APPROVALS_EGRESS_URL": APPROVALS_EGRESS_URL,
      "COMMERCIAL_STATE_DIR": str(edge_commercial),
    },
  )

  environ = runtime._environment(
    runtime.placement_root / "17" / "user-data", "17",
  )

  assert runtime.services_root == services_root
  assert environ["COMMERCIAL_STATE_DIR"] == str(services_root / "commercial" / "17")
  assert not services_root.exists()
  assert not edge_commercial.exists()


def test_local_environment_scopes_inherited_commercial_root_per_placement(
  tmp_path: Path,
) -> None:
  shared = tmp_path / "shared-commercial"
  runtime = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path / "placements", org_claim_key=ORG_KEY,
    extra_env={
      "HANK_APPROVALS_EGRESS_URL": APPROVALS_EGRESS_URL,
      "COMMERCIAL_STATE_DIR": str(shared),
    },
  )

  for storage_id in ("17", "18"):
    environ = runtime._environment(
      runtime.placement_root / storage_id / "user-data", storage_id,
    )
    assert environ["COMMERCIAL_STATE_DIR"] == str(shared / "placements" / storage_id)

  assert runtime.services_root is None
  assert not shared.exists()


def test_local_environment_omits_unconfigured_commercial_state(tmp_path: Path) -> None:
  runtime = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path / "placements", org_claim_key=ORG_KEY,
    extra_env={"HANK_APPROVALS_EGRESS_URL": APPROVALS_EGRESS_URL},
  )
  user_data_dir = runtime.placement_root / "17" / "user-data"

  environ = runtime._environment(user_data_dir, "17")

  assert "COMMERCIAL_STATE_DIR" not in environ
  assert not (user_data_dir / "commercial").exists()


def test_an_instance_row_recorded_before_the_clock_error_hands_none(tmp_path: Path) -> None:
  path = tmp_path / "host" / "runtime_host.sqlite3"
  path.parent.mkdir()
  with closing(sqlite3.connect(path)) as connection, connection:
    connection.execute("""
      CREATE TABLE runtime_instances (
        storage_id TEXT NOT NULL, generation INTEGER NOT NULL,
        instance_seen_at REAL NOT NULL, max_lifetime_s INTEGER,
        PRIMARY KEY (storage_id, generation)
      )
    """)
    connection.execute("INSERT INTO runtime_instances VALUES ('17', 2, 50.0, 60)")
  store = RuntimePlacementStore(path)
  assert store.instance("17", 2) == PredecessorInstance(2, 50.0, 60, None)
  assert store.latest_instance_before("17", 3) == PredecessorInstance(2, 50.0, 60, None)


def test_local_backend_requires_its_callers_checkout(tmp_path: Path) -> None:
  with pytest.raises(TypeError, match="checkout"):
    LocalProcessRuntimeBackend(placement_root=tmp_path, org_claim_key=ORG_KEY)  # type: ignore[call-arg]


def test_local_backend_runs_desk_sync_from_the_given_checkout(tmp_path: Path) -> None:
  checkout = tmp_path / "other-checkout"
  scripts = checkout / "deploy" / "user-runtime"
  scripts.mkdir(parents=True)
  marker = tmp_path / "desk-sync-argv.json"
  (scripts / "desk_sync.py").write_text(dedent(f"""\
    import json, sys
    from pathlib import Path
    Path({str(marker)!r}).write_text(json.dumps(sys.argv))
    sys.exit(1)
  """))
  runtime = LocalProcessRuntimeBackend(
    checkout=checkout, placement_root=tmp_path / "placements", org_claim_key=ORG_KEY,
    extra_env={**os.environ, "HANK_APPROVALS_EGRESS_URL": APPROVALS_EGRESS_URL},
  )
  with pytest.raises(subprocess.CalledProcessError):
    runtime.start("17", IDENTITY, _desk(tmp_path))
  argv = json.loads(marker.read_text())
  assert argv[0] == str(scripts.resolve() / "desk_sync.py") and argv[1] == "restore"


def test_replica_root_is_the_resolved_placement_roots_replicas(tmp_path: Path) -> None:
  link = tmp_path / "link"
  link.symlink_to(tmp_path, target_is_directory=True)
  assert placement_module.replica_root(link) == tmp_path.resolve() / "replicas"


def _stage_research_store(backend: LocalProcessRuntimeBackend, version: int) -> Path:
  from research.repository import ResearchRepository

  db_path = backend.placement_root / "17" / "user-data" / "users" / "17" / "research.db"
  db_path.parent.mkdir(parents=True)
  repository = ResearchRepository(db_path)
  with sqlite3.connect(db_path) as conn:
    conn.row_factory = sqlite3.Row
    repository._maybe_migrate(conn, target_schema_version=version)
  return db_path


def _research_marker(db_path: Path) -> int:
  with sqlite3.connect(db_path) as conn:
    return int(conn.execute("SELECT version FROM schema_version").fetchone()[0])


def test_a_carried_desk_at_an_old_research_schema_is_migrated_before_the_runtime_places(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  from research.repository import CURRENT_SCHEMA_VERSION

  db_path = _stage_research_store(backend, CURRENT_SCHEMA_VERSION - 1)
  assert _research_marker(db_path) == CURRENT_SCHEMA_VERSION - 1
  placement = backend.start("17", IDENTITY, _desk(tmp_path))
  assert placement.state == "ready"
  assert _research_marker(db_path) == CURRENT_SCHEMA_VERSION


def test_a_failed_research_migration_fails_the_placement_with_its_reason(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  from research.repository import CURRENT_SCHEMA_VERSION

  db_path = _stage_research_store(backend, CURRENT_SCHEMA_VERSION)
  with sqlite3.connect(db_path) as conn:
    conn.execute("UPDATE schema_version SET version=?", (CURRENT_SCHEMA_VERSION + 1,))
  with pytest.raises(RuntimeStartupError) as failed:
    backend.start("17", IDENTITY, _desk(tmp_path))
  assert failed.value.reason == "research_schema_migration_failed"
  assert failed.value.exit_code not in (None, 0)
  assert backend.store.get("17") is None


def test_shutdown_asks_each_desk_to_be_durable_and_stops_every_runtime_when_one_is_not(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
  from agent_gateway.desk_durability import DeskNotDurable

  placement = backend.start("17", IDENTITY, _desk(tmp_path))
  asked: list[str] = []

  def barrier(asked_of: RuntimePlacement) -> None:
    asked.append(asked_of.storage_id)
    raise DeskNotDurable("injected: the desk is not durable")

  monkeypatch.setattr(backend, "_await_desk_durable", barrier)
  with pytest.raises(DeskNotDurable):
    backend.shutdown()
  assert asked == ["17"]
  stored = backend.store.get("17")
  assert stored is not None and stored.state == "stopped" and stored.handle is None
  _gone(placement.handle)


def test_a_clean_shutdown_stops_the_runtime_after_asking_for_durability(
  tmp_path: Path, backend: LocalProcessRuntimeBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
  placement = backend.start("17", IDENTITY, _desk(tmp_path))
  asked: list[str] = []
  monkeypatch.setattr(backend, "_await_desk_durable", lambda asked_of: asked.append(asked_of.storage_id))
  backend.shutdown()
  assert asked == ["17"]
  _gone(placement.handle)


def test_the_placement_census_names_a_live_epoch_until_it_is_stopped(
  tmp_path: Path, backend: LocalProcessRuntimeBackend,
) -> None:
  assert placement_module.live_placement_epoch_members(backend.placement_root) == ()
  placement = backend.start("17", IDENTITY, _desk(tmp_path))
  live = placement_module.live_placement_epoch_members(backend.placement_root)
  assert live and {(member.storage_id, member.generation) for member in live} == {("17", placement.generation)}
  assert placement.handle is not None and int(placement.handle) in {member.pid for member in live}
  backend.stop(placement)
  assert placement_module.live_placement_epoch_members(backend.placement_root) == ()
