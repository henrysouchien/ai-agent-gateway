from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import replace
import fcntl
import hashlib
import importlib.util
import json
import logging
import os
import signal
import stat
import subprocess
import sys
import threading
import time
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import pytest

from .control_plane.manifest_helpers import (
  read_run_manifest, run_manifest_exists, run_store, store_run_manifest, write_v6_manifest,
)
from gateway_test_support.control_plane_identity import (
  fake_identity_resolver, fake_mcp_user_key_lookup, fake_user_identity,
)

_CHECKOUT = Path(__file__).resolve().parents[3]

if TYPE_CHECKING:
  from model_authority.binding import RunMode
  from agent_gateway.approval_policy import ApprovalPolicyMode
  from agent_gateway.autonomous_runner import AutonomousRegistry
  from agent_gateway.completion_reads import HandedEpochFacts
  from agent_gateway.skill_limits import AutonomousSkillAdmissionPolicyResolver

# Resolve by path because importlib collection binds `tests` to this package.
_signal_fence_spec = importlib.util.spec_from_file_location(
  "_test_signal_fence",
  Path(__file__).resolve().parents[3] / "tests" / "scripts" / "signal_fence.py",
)
assert _signal_fence_spec is not None and _signal_fence_spec.loader is not None
_signal_fence_module = importlib.util.module_from_spec(_signal_fence_spec)
_signal_fence_spec.loader.exec_module(_signal_fence_module)
_signal_fence = _signal_fence_module.signal_fence_fixture()

HMAC_KEY = "test-hmac-key-at-least-32-bytes-long"
USER_ID = "1"
USER_EMAIL = "hc@henrychien.com"
TENANT_ID = "autonomous-runner-tests"
API_DIR = Path(__file__).resolve().parents[1]
CLAIM_ENV_KEYS = {
  "AGENT_API_CLAIM_AUDIENCE",
  "AGENT_API_CLAIM_ISSUED_AT",
  "AGENT_API_CLAIM_EXPIRY",
  "AGENT_API_CLAIM_USER_ID",
  "AGENT_API_CLAIM_USER_EMAIL",
  "AGENT_API_CLAIM_NONCE",
  "AGENT_API_CLAIM_SIGNATURE",
}


def _test_capability_bind(run_mode: RunMode):
  from model_authority.bind import CapabilityBind
  from model_authority.current import INITIAL_MODEL_REGISTRY, INITIAL_MODEL_SELECTION_POLICY

  entry = INITIAL_MODEL_REGISTRY.require("anthropic.claude-opus-5")
  handle = _test_service_credential_handle()

  return CapabilityBind(
    schema_version="1.0",
    capability_id="session.driver",
    model_key=entry.key,
    provider=entry.provider,
    upstream_model=entry.upstream_model,
    adapter=entry.adapter,
    protocol_profile=entry.protocol_profile,
    route=entry.route,
    effort="high",
    credential_principal="service",
    credential_ref=handle.handle_id,
    run_mode=run_mode,
    registry_revision=INITIAL_MODEL_REGISTRY.revision,
    policy_revision=INITIAL_MODEL_SELECTION_POLICY.revision,
    selection_source="capability_default",
  )


def _test_service_credential_handle():
  from model_authority.binding import CredentialHandle

  return CredentialHandle(
    handle_id="service:autonomous-runner-tests:anthropic",
    provider="anthropic",
    principal="service",
    tenant_id=TENANT_ID,
    actor_id=None,
  )


def _test_autonomous_capability_binding(request):
  from agent_gateway.autonomous_capability_handoff import (
    AutonomousCapabilityBinding,
  )
  from hank_model_transport.capability_execution import (
    MaterializedCredential,
  )

  bind = request.required_bind or _test_capability_bind(request.run_mode)
  handle = _test_service_credential_handle()
  return AutonomousCapabilityBinding(
    bind=bind,
    materialized_credential=MaterializedCredential(
      handle=handle,
      auth_config={
        "provider": handle.provider,
        "auth_mode": "api",
        "api_key": "test-service-secret",
      },
    ),
  )


_FAKE_PROCESS_PIDS = count(90_000)
_FAKE_PROCESSES: dict[int, "_FakeProcessIdentity"] = {}
_LAST_FAKE_EVENT_CHANNEL = None


class _FakeStdin:
  def __init__(self) -> None:
    self.buffer = bytearray()
    self.closed = False

  def write(self, payload: bytes) -> None:
    self.buffer.extend(payload)

  async def drain(self) -> None:
    return None

  def close(self) -> None:
    self.closed = True

  async def wait_closed(self) -> None:
    return None


class _FakeProcessIdentity:
  def __init__(self) -> None:
    self.pid = next(_FAKE_PROCESS_PIDS)
    self._returncode: int | None = None
    self.stdin = _FakeStdin()
    _FAKE_PROCESSES[self.pid] = self
    if _LAST_FAKE_EVENT_CHANNEL is not None:
      _LAST_FAKE_EVENT_CHANNEL.attach_process(self)

  @property
  def returncode(self) -> int | None:
    return self._returncode

  @returncode.setter
  def returncode(self, value: int | None) -> None:
    self._returncode = value
    if _LAST_FAKE_EVENT_CHANNEL is not None:
      _LAST_FAKE_EVENT_CHANNEL.notify_process_exit(self, value)

  def terminate(self) -> None:
    self.returncode = -15

  def kill(self) -> None:
    self.returncode = -9


class FakeProcess(_FakeProcessIdentity):

  async def wait(self) -> int:
    self.returncode = 0
    return 0


class SlowFakeProcess(_FakeProcessIdentity):

  async def wait(self) -> int:
    while self.returncode is None:
      await asyncio.sleep(0.01)
    return self.returncode


class FailingFakeProcess(_FakeProcessIdentity):

  async def wait(self) -> int:
    self.returncode = 1
    return 1


class RaisingFakeProcess(_FakeProcessIdentity):

  async def wait(self) -> int:
    raise RuntimeError("reap boom")


class _FakeEventChannelChild:
  def __init__(self) -> None:
    self._read_fd, self._write_fd = os.pipe()

  def fileno(self) -> int:
    return self._write_fd

  def close(self) -> None:
    if self._write_fd < 0:
      return
    os.close(self._write_fd)
    self._write_fd = -1

  def close_all(self) -> None:
    self.close()
    if self._read_fd >= 0:
      os.close(self._read_fd)
      self._read_fd = -1


class _FakeEventChannelParent:
  channel_id = "a" * 64

  def __init__(self, child: _FakeEventChannelChild) -> None:
    self._child = child
    self._process: _FakeProcessIdentity | None = None
    self._exited = threading.Event()
    self._closed = threading.Event()
    self._record = None
    self._stream = None
    self._delivered_record = False
    self._terminal_event: dict[str, object] | None = None

  def attach_process(self, process: _FakeProcessIdentity) -> None:
    self._process = process

  def notify_process_exit(
    self,
    process: _FakeProcessIdentity,
    returncode: int | None,
  ) -> None:
    if process is self._process and returncode is not None:
      self._exited.set()

  def receive_next(
    self,
    *,
    timeout_seconds: float | None = None,
    unbounded_stream: bool | None = None,
  ):
    from agent_gateway.autonomous_event_channel import (
      AutonomousEventRecord,
      ReceivedAutonomousEventStream,
    )

    _ = timeout_seconds, unbounded_stream
    while not self._exited.wait(0.01):
      if self._closed.is_set():
        raise RuntimeError("fake autonomous event channel closed")
    if not self._delivered_record:
      assert self._process is not None
      if self._terminal_event is not None:
        event = dict(self._terminal_event)
      elif self._process.returncode == 0:
        event = {
          "type": "stream_complete",
          "terminal_disposition": "completed",
        }
      else:
        event = {
          "type": "error",
          "error": f"Process exited with code {self._process.returncode}",
        }
      line = (
        json.dumps(event, sort_keys=True, separators=(",", ":")).encode("utf-8")
        + b"\n"
      )
      self._record = AutonomousEventRecord(
        seq=0,
        frame_bytes=b"fake-frame",
        event_line_bytes=line,
      )
      self._stream = ReceivedAutonomousEventStream(
        channel_id=self.channel_id,
        records=(self._record,),
        event_count=1,
        event_digest=hashlib.sha256(b"fake-frame").hexdigest(),
        exact_event_frame_bytes=len(b"fake-frame"),
      )
      self._delivered_record = True
      return self._record
    return self._stream

  def acknowledge(self, stream, *, timeout_seconds: float | None = None):
    from agent_gateway.autonomous_event_channel import (
      AutonomousEventAcknowledgement,
    )

    _ = timeout_seconds
    assert stream is self._stream
    return AutonomousEventAcknowledgement(
      channel_id=stream.channel_id,
      event_count=stream.event_count,
      event_digest=stream.event_digest,
    )

  def close(self) -> None:
    self._closed.set()
    self._child.close_all()

  def interrupt(self) -> None:
    self.close()


class _FakeEventChannelPair:
  def __init__(self) -> None:
    self.child = _FakeEventChannelChild()
    self.parent = _FakeEventChannelParent(self.child)


@pytest.fixture(autouse=True)
def _fake_subprocess_ownership_and_event_channel(monkeypatch):
  from agent_gateway import autonomous_runner
  from agent_gateway import autonomous_runner_start

  global _LAST_FAKE_EVENT_CHANNEL
  _LAST_FAKE_EVENT_CHANNEL = None

  def fake_channel_factory(**_kwargs):
    global _LAST_FAKE_EVENT_CHANNEL
    pair = _FakeEventChannelPair()
    _LAST_FAKE_EVENT_CHANNEL = pair.parent
    return pair

  def fake_getpgid(pid: int) -> int:
    if pid in _FAKE_PROCESSES:
      if _LAST_FAKE_EVENT_CHANNEL is not None:
        _LAST_FAKE_EVENT_CHANNEL.attach_process(_FAKE_PROCESSES[pid])
      return pid
    return os.getpgid(pid)

  def fake_killpg(pid: int, signal_number: int) -> None:
    process = _FAKE_PROCESSES.get(pid)
    if process is None:
      os.killpg(pid, signal_number)
      return
    if process.returncode is not None:
      return
    if signal_number == signal.SIGKILL:
      process.kill()
    else:
      process.terminate()

  monkeypatch.setattr(
    autonomous_runner_start,
    "create_autonomous_event_channel",
    fake_channel_factory,
  )
  monkeypatch.setattr(autonomous_runner, "_get_process_group_id", fake_getpgid)
  monkeypatch.setattr(autonomous_runner, "_signal_process_group", fake_killpg)
  yield
  _LAST_FAKE_EVENT_CHANNEL = None


class RecordingEventBus:
  def __init__(self) -> None:
    self.calls: list[tuple[str, dict]] = []

  async def seed_replay_buffer(
    self,
    user_id: str,
    control_run_id: str,
    events: list[dict],
    *,
    terminated: bool = False,
  ) -> int:
    self.calls.append(
      (
        "seed",
        {
          "user_id": user_id,
          "control_run_id": control_run_id,
          "events": list(events),
          "terminated": terminated,
        },
      )
    )
    return len(events)

  async def publish(self, user_id: str, control_run_id: str, event: dict) -> None:
    self.calls.append(
      (
        "publish",
        {
          "user_id": user_id,
          "control_run_id": control_run_id,
          "event": dict(event),
        },
      )
    )

  def finalize(
    self,
    user_id: str,
    control_run_id: str,
    *,
    incarnation: int | None = None,
  ) -> None:
    _ = incarnation
    self.calls.append((
      "cleanup",
      {
        "user_id": user_id,
        "control_run_id": control_run_id,
      },
    ))


class ManifestObservingEventBus(RecordingEventBus):
  def __init__(self, manifest_path: Path) -> None:
    super().__init__()
    self.log_dir = manifest_path
    self.terminal_manifest_states: list[str | None] = []
    self.cleanup_manifest_states: list[str | None] = []

  def _visible_manifest_state(self) -> str | None:
    try:
      payload = read_run_manifest(self.log_dir)
    except KeyError:
      return None
    return (
      payload.get("state")
      if isinstance(payload, dict)
      and isinstance(payload.get("state"), str)
      else None
    )

  async def publish(
    self,
    user_id: str,
    control_run_id: str,
    event: dict,
  ) -> None:
    if (
      event.get("type") == "run_state_changed"
      and event.get("state") in {"completed", "failed", "cancelled"}
    ):
      self.terminal_manifest_states.append(
        self._visible_manifest_state()
      )
    await super().publish(user_id, control_run_id, event)

  def finalize(
    self,
    user_id: str,
    control_run_id: str,
    *,
    incarnation: int | None = None,
  ) -> None:
    _ = incarnation
    self.cleanup_manifest_states.append(
      self._visible_manifest_state()
    )
    self.calls.append((
      "cleanup",
      {
        "user_id": user_id,
        "control_run_id": control_run_id,
      },
    ))


def _registry(
  tmp_path: Path,
  *,
  skill_resume_allowed_resolver: Callable[[str], bool] = lambda _skill: False,
  autonomous_skill_admission_policy_resolver: (
    AutonomousSkillAdmissionPolicyResolver | None
  ) = None,
  identity_resolver=fake_identity_resolver,
  mcp_user_key_lookup=fake_mcp_user_key_lookup,
  ttl_resolver: Callable[[str, str], int | None] | None = None,
  handed_epoch: HandedEpochFacts | None = None,
  approval_policy: ApprovalPolicyMode = "approve_all",
) -> AutonomousRegistry:
  from agent_gateway.autonomous_runner import AutonomousRegistry
  from agent_gateway.claim_signing_authority import (
    GatewayClaimSigningAuthority,
  )
  from agent_gateway.skill_limits import (
    AutonomousSkillAdmissionPolicy,
    SkillExecutionLimits,
  )

  if autonomous_skill_admission_policy_resolver is None:
    def admission_policy(skill_name: str) -> AutonomousSkillAdmissionPolicy:
      return AutonomousSkillAdmissionPolicy(
        skill_resume_allowed=skill_resume_allowed_resolver(skill_name),
        execution_limits=SkillExecutionLimits(),
      )
  else:
    admission_policy = autonomous_skill_admission_policy_resolver

  return _launching_under(
    AutonomousRegistry(
      api_dir=API_DIR,
      tenant_id=TENANT_ID,
      python_executable="python3",
      log_dir=tmp_path,
      max_running=1,
      service_provider_handles={
        "anthropic": _test_service_credential_handle(),
      },
      autonomous_capability_binding_resolver=_test_autonomous_capability_binding,
      autonomous_skill_admission_policy_resolver=admission_policy,
      identity_resolver=identity_resolver,
      mcp_user_key_lookup=mcp_user_key_lookup,
      ttl_resolver=ttl_resolver,
      claim_signing_authority=GatewayClaimSigningAuthority(HMAC_KEY),
      handed_epoch=handed_epoch,
    ),
    approval_policy,
  )


def _launching_under(
  registry: AutonomousRegistry, approval_policy: ApprovalPolicyMode = "approve_all",
) -> AutonomousRegistry:
  """Make `registry.start` run under the entry a launch always has in the product.

  The control door binds the owner's row before `start`; these tests call `start`
  directly, so each launch runs under the policy the test names.
  """
  from gateway_test_support.approval_policy_test_support import launching_under

  entry_start = registry.start

  async def start(**kwargs):
    with launching_under(approval_policy):
      return await entry_start(**kwargs)

  registry.start = start
  return registry


@pytest.mark.parametrize("configured", [False, True], ids=["defaults", "overrides"])
def test_product_launch_holds_parent_only_stores_before_they_exist(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configured: bool,
) -> None:
  from api.app.factory import create_app
  from agent_gateway import autonomous_runner, autonomous_runner_start
  from agent_gateway.autonomous_event_channel import create_autonomous_event_channel, AUTONOMOUS_EVENT_CHANNEL_FD_ENV
  from agent_gateway.autonomous_claim_broker import AUTONOMOUS_CLAIM_BROKER_FD_ENV
  from agent_gateway.autonomous_approval_channel import AUTONOMOUS_APPROVAL_CHANNEL_FD_ENV
  from agent_gateway.agent_session_log_layout import SESSION_LOG_ROOT_FD_ENV, SESSION_LOG_ACTIVE_FD_ENV, SESSION_LOG_META_FD_ENV
  from agent_gateway.autonomous_launch_envelope import AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV, verify_autonomous_launch_envelope
  from agent_gateway.artifact_paths import autonomous_registry_dir, autonomous_run_store_path
  from agent_gateway.claim_signing_authority import GatewayClaimSigningAuthority
  from agent_gateway.containment_settings import ContainmentSettings
  from agent_gateway.server import GatewayServerConfig
  from model_authority.current import INITIAL_MODEL_REGISTRY, INITIAL_MODEL_SELECTION_POLICY
  from api.agent.autonomous.child_authentication import authenticate_autonomous_child
  from api.agent.autonomous import child_containment
  from api.jobs.store import mounted_job_store_path

  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path / "data"))
  monkeypatch.setenv("PRODUCT_ID", "hank")
  (tmp_path / "data" / "gateway").mkdir(parents=True, mode=0o700)
  monkeypatch.setenv("AGENT_SESSION_LOG_LAYOUT", "v2")
  monkeypatch.setenv("AGENT_SESSION_LOG_BASE_DIR", str(tmp_path / "session-logs"))
  (tmp_path / "session-logs").mkdir(mode=0o700)
  monkeypatch.setenv("HOME", str(tmp_path / "home"))
  monkeypatch.setenv("GATEWAY_AUDIT_HMAC_SECRET", HMAC_KEY)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  for key in ("HANK_USER_STORAGE_ID", "HANK_JOBS_DB_PATH", "AGENT_GATEWAY_AUTONOMOUS_LOG_DIR"):
    monkeypatch.delenv(key, raising=False)
  if configured:
    monkeypatch.setenv("HANK_JOBS_DB_PATH", str(tmp_path / "custom-jobs" / "jobs.sqlite3"))
    monkeypatch.setenv("AGENT_GATEWAY_AUTONOMOUS_LOG_DIR", str(tmp_path / "custom-runs"))
  jobs_db = mounted_job_store_path().resolve()
  run_db = autonomous_run_store_path(autonomous_registry_dir()).resolve()
  # Exercise real persistence in a separate backing file so the authority's
  # advertised paths remain absent throughout admission and grant validation.
  store_type = autonomous_runner.AutonomousRunStore
  monkeypatch.setattr(autonomous_runner, "AutonomousRunStore", lambda _path: store_type(tmp_path / "backing.sqlite3"))
  monkeypatch.setattr(autonomous_runner_start, "create_autonomous_event_channel", create_autonomous_event_channel)
  repository = tmp_path / "repository"
  repository.mkdir()
  monkeypatch.setattr(child_containment, "_runtime_repo_root", lambda: repository)

  async def no_model(*args, **kwargs):
    raise AssertionError("launch must not call a model")

  class CapturedLaunch(Exception):
    pass

  captured = []

  async def capture_spawn(*args, **kwargs):
    env = dict(kwargs["env"])
    envelope = verify_autonomous_launch_envelope(
      HMAC_KEY, Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(),
    )
    assert envelope.control_authority.parent_only_store_paths == (str(jobs_db), str(run_db))
    def duplicate(key):
      return os.dup(int(env[key])) if key in env else None
    admission = authenticate_autonomous_child(
      os.dup(int(env[AUTONOMOUS_EVENT_CHANNEL_FD_ENV])),
      os.dup(int(env[AUTONOMOUS_CLAIM_BROKER_FD_ENV])),
      duplicate(AUTONOMOUS_APPROVAL_CHANNEL_FD_ENV),
      inherited_session_log_root_fd=duplicate(SESSION_LOG_ROOT_FD_ENV),
      inherited_session_log_active_fd=duplicate(SESSION_LOG_ACTIVE_FD_ENV),
      inherited_session_log_meta_fd=duplicate(SESSION_LOG_META_FD_ENV),
      environ=env,
    )
    try:
      assert not jobs_db.exists() and not run_db.exists()
      policy = child_containment.build_autonomous_child_containment_policy(
        admission, environ=env,
        parent_only_store_paths=admission.envelope.control_authority.parent_only_store_paths,
      )
      assert set(policy.path_authorities) == {jobs_db, run_db}
      for path in (jobs_db, run_db):
        with pytest.raises(ValueError, match="path is unavailable"):
          replace(policy, rules=(replace(policy.rules[0], path=path),))
      for path in (jobs_db.parent, run_db.parent):
        path.mkdir(parents=True, exist_ok=True)
        with pytest.raises(ValueError, match="path-held"):
          replace(policy, rules=(child_containment.AutonomousChildPathRule(
            path, child_containment._LANDLOCK_ACCESS_FS_READ_DIR,
          ),))
      assert not jobs_db.exists() and not run_db.exists()
      captured.append(envelope)
    finally:
      admission.event_channel.close()
      if admission.approval_channel is not None:
        admission.approval_channel.close()
      admission.claim_signer.close()
      admission.verified_session_log.close()
    raise CapturedLaunch()

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", capture_spawn)
  config = GatewayServerConfig(
    tenant_id=TENANT_ID,
    model_registry=INITIAL_MODEL_REGISTRY,
    model_selection_policy=INITIAL_MODEL_SELECTION_POLICY,
    build_chat_runtime=no_model,
    autonomous_api_dir=API_DIR,
    service_provider_handles={"anthropic": _test_service_credential_handle()},
    autonomous_capability_binding_resolver=_test_autonomous_capability_binding,
    claim_signing_authority=GatewayClaimSigningAuthority(HMAC_KEY),
  )
  with fake_user_identity():
    app = create_app(config, containment=ContainmentSettings(), log=logging.getLogger(__name__))

    async def launch():
      with pytest.raises(CapturedLaunch):
        await _launching_under(app.state.subprocess_registry).start(
          role="owner", profile="analyst", mode="task", task="summarize",
          user_id=USER_ID, user_email=USER_EMAIL,
        )

    asyncio.run(launch())
  assert len(captured) == 1


@pytest.mark.parametrize("layout", ("unplaced", "placed-local"))
def test_product_launch_holds_commercial_store_in_signed_envelope(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str,
) -> None:
  from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
  from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
  from api.app.factory import create_app
  from api.agent.autonomous.child_authentication import authenticate_autonomous_child
  from api.agent.autonomous import child_containment
  from api.jobs.store import mounted_job_store_path
  from commercial_runtime import build_commercial_gateway_runtime
  from agent_gateway import autonomous_runner, autonomous_runner_start
  from agent_gateway.autonomous_event_channel import create_autonomous_event_channel, AUTONOMOUS_EVENT_CHANNEL_FD_ENV
  from agent_gateway.autonomous_claim_broker import AUTONOMOUS_CLAIM_BROKER_FD_ENV
  from agent_gateway.autonomous_approval_channel import AUTONOMOUS_APPROVAL_CHANNEL_FD_ENV
  from agent_gateway.agent_session_log_layout import SESSION_LOG_ROOT_FD_ENV, SESSION_LOG_ACTIVE_FD_ENV, SESSION_LOG_META_FD_ENV
  from agent_gateway.autonomous_launch_envelope import AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV, verify_autonomous_launch_envelope
  from agent_gateway.artifact_paths import autonomous_registry_dir, autonomous_run_store_path
  from agent_gateway.claim_signing_authority import GatewayClaimSigningAuthority
  from agent_gateway.containment_settings import ContainmentSettings
  from agent_gateway.runtime_placement import LocalProcessRuntimeBackend, placed_desk_root
  from agent_gateway.server import GatewayServerConfig
  from model_authority.current import INITIAL_MODEL_REGISTRY, INITIAL_MODEL_SELECTION_POLICY

  key = Ed25519PrivateKey.generate().public_key().public_bytes(
    Encoding.PEM, PublicFormat.SubjectPublicKeyInfo,
  ).decode()
  trust_path = tmp_path / "commercial-trust.json"
  trust_path.write_text(json.dumps({
    "schema_version": 1,
    "environment": "dev",
    "claim_public_keys": {"claim-key-1": key},
    "work_authorization_public_keys": {"work-key-1": key},
    "work_authorization_retired_at": {"work-key-1": None},
    "manifest_versions": ["manifest-v1"],
    "payer_policy_versions": ["payer-v1"],
    "budget_policy_versions": ["budget-v1"],
    "shadow_rate_versions": ["rates-v1"],
    "work_manifest_version": "manifest-v1",
    "capability_required_scopes": {"portfolio.review": ["portfolio.read"]},
    "capability_allowed_operations": {"portfolio.review": ["messages.create"]},
    "primary_provider": "anthropic",
    "primary_operation": "messages.create",
    "primary_capability_id": "portfolio.review",
    "primary_profile": "analyst",
    "allowed_channels": ["cli"],
    "commercial_mcp_servers": ["portfolio-trades-mcp"],
  }), encoding="utf-8")
  trust_path.chmod(0o600)
  env = {
    "COMMERCIAL_GATEWAY_ENABLED": "true",
    "COMMERCIAL_ENVIRONMENT": "dev",
    "COMMERCIAL_GATEWAY_TRUST_CONFIG_PATH": str(trust_path),
    "COMMERCIAL_GATEWAY_SERVICE_HMAC_SECRET": "s" * 32,
    "COMMERCIAL_GATEWAY_SERVICE_KEY_ID": "gateway-test-1",
    "COMMERCIAL_RISK_BASE_URL": "https://risk.internal.example",
    "COMMERCIAL_STATE_DIR": str(tmp_path / "commercial"),
    "USER_DATA_DIR": str(tmp_path / "data"),
  }
  state_root = tmp_path / "commercial"
  for name in ("HANK_USER_STORAGE_ID", "HANK_JOBS_DB_PATH", "AGENT_GATEWAY_AUTONOMOUS_LOG_DIR"):
    monkeypatch.delenv(name, raising=False)
  if layout == "placed-local":
    placement_root = tmp_path / "placements"
    backend = LocalProcessRuntimeBackend(
      checkout=_CHECKOUT,
      placement_root=placement_root, services_root=placement_root,
      org_claim_key="org", app="main:app",
      extra_env={
        **env,
        "HANK_APPROVALS_EGRESS_URL": "https://edge.example.test/egress/approvals",
      },
    )
    env = backend._environment(placement_root / "17" / "user-data", "17")
    state_root = placement_root / "commercial" / "17"
    assert env["COMMERCIAL_STATE_DIR"] == str(state_root)
    assert env["HANK_USER_STORAGE_ID"] == "17"
    runtime_root = Path(env["USER_DATA_DIR"]).parent
    desk_root = placed_desk_root(env)
    assert desk_root is not None
    assert not state_root.is_relative_to(runtime_root)
    assert not state_root.is_relative_to(desk_root)
  for name, value in env.items():
    monkeypatch.setenv(name, value)
  commercial_runtime = build_commercial_gateway_runtime(env)
  assert commercial_runtime is not None and commercial_runtime.consumption_store is not None
  commercial_store = (state_root / "commercial-work-authorizations.sqlite3").resolve(strict=False)
  assert commercial_runtime.consumption_store.path.resolve(strict=False) == commercial_store
  assert commercial_store.is_file()

  (Path(env["USER_DATA_DIR"]) / "gateway").mkdir(parents=True, exist_ok=True, mode=0o700)
  monkeypatch.setenv("PRODUCT_ID", "hank")
  monkeypatch.setenv("AGENT_SESSION_LOG_LAYOUT", "v2")
  monkeypatch.setenv("AGENT_SESSION_LOG_BASE_DIR", str(tmp_path / "session-logs"))
  (tmp_path / "session-logs").mkdir(mode=0o700)
  monkeypatch.setenv("HOME", str(tmp_path / "home"))
  monkeypatch.setenv("GATEWAY_AUDIT_HMAC_SECRET", HMAC_KEY)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  jobs_db = mounted_job_store_path().resolve()
  run_db = autonomous_run_store_path(autonomous_registry_dir()).resolve()
  store_type = autonomous_runner.AutonomousRunStore
  monkeypatch.setattr(autonomous_runner, "AutonomousRunStore", lambda _path: store_type(tmp_path / "backing.sqlite3"))
  monkeypatch.setattr(autonomous_runner_start, "create_autonomous_event_channel", create_autonomous_event_channel)
  repository = tmp_path / "repository"
  repository.mkdir()
  monkeypatch.setattr(child_containment, "_runtime_repo_root", lambda: repository)

  async def no_model(*args, **kwargs):
    raise AssertionError("launch must not call a model")

  class CapturedLaunch(Exception):
    pass

  captured = []

  async def capture_spawn(*args, **kwargs):
    spawned_env = dict(kwargs["env"])
    envelope = verify_autonomous_launch_envelope(
      HMAC_KEY, Path(spawned_env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(),
    )
    assert envelope.control_authority.parent_only_store_paths == (
      str(jobs_db), str(run_db), str(commercial_store),
    )
    assert "COMMERCIAL_STATE_DIR" not in spawned_env
    assert str(commercial_store) not in spawned_env.values()

    def duplicate(key):
      return os.dup(int(spawned_env[key])) if key in spawned_env else None

    admission = authenticate_autonomous_child(
      os.dup(int(spawned_env[AUTONOMOUS_EVENT_CHANNEL_FD_ENV])),
      os.dup(int(spawned_env[AUTONOMOUS_CLAIM_BROKER_FD_ENV])),
      duplicate(AUTONOMOUS_APPROVAL_CHANNEL_FD_ENV),
      inherited_session_log_root_fd=duplicate(SESSION_LOG_ROOT_FD_ENV),
      inherited_session_log_active_fd=duplicate(SESSION_LOG_ACTIVE_FD_ENV),
      inherited_session_log_meta_fd=duplicate(SESSION_LOG_META_FD_ENV),
      environ=spawned_env,
    )
    try:
      assert commercial_store.is_file()
      policy = child_containment.build_autonomous_child_containment_policy(
        admission, environ=spawned_env,
        parent_only_store_paths=envelope.control_authority.parent_only_store_paths,
      )
      assert commercial_store in policy.path_authorities
      assert commercial_store.parent in policy.path_authorities
      assert policy.placed is (layout == "placed-local")
      with pytest.raises(ValueError, match="overlaps parent-only authority"):
        replace(policy, rules=(child_containment.AutonomousChildPathRule(
          commercial_store, child_containment._LANDLOCK_ACCESS_FS_READ_FILE,
        ),))
      with pytest.raises(ValueError, match="overlaps parent-only authority"):
        replace(policy, rules=(child_containment.AutonomousChildPathRule(
          commercial_store.parent, child_containment._LANDLOCK_ACCESS_FS_READ_DIR,
        ),))
      assert commercial_store.is_file()
      captured.append(envelope)
    finally:
      admission.event_channel.close()
      if admission.approval_channel is not None:
        admission.approval_channel.close()
      admission.claim_signer.close()
      admission.verified_session_log.close()
    raise CapturedLaunch()

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", capture_spawn)
  config = GatewayServerConfig(
    tenant_id=TENANT_ID,
    model_registry=INITIAL_MODEL_REGISTRY,
    model_selection_policy=INITIAL_MODEL_SELECTION_POLICY,
    build_chat_runtime=no_model,
    autonomous_api_dir=API_DIR,
    service_provider_handles={"anthropic": _test_service_credential_handle()},
    autonomous_capability_binding_resolver=_test_autonomous_capability_binding,
    claim_signing_authority=GatewayClaimSigningAuthority(HMAC_KEY),
  )
  with fake_user_identity():
    app = create_app(
      config, containment=ContainmentSettings(), log=logging.getLogger(__name__),
      commercial_runtime=commercial_runtime,
    )

    async def launch():
      with pytest.raises(CapturedLaunch):
        await _launching_under(app.state.subprocess_registry).start(
          role="owner", profile="analyst", mode="task", task="summarize",
          user_id=USER_ID, user_email=USER_EMAIL,
        )

    asyncio.run(launch())
  assert len(captured) == 1



def test_owner_capacity_counts_only_live_processes_for_exact_owner(
  tmp_path: Path,
) -> None:
  from agent_gateway.autonomous_runner import (
    resolve_autonomous_owner_run_limit,
  )

  _write_manifest(tmp_path)

  registry = _registry(tmp_path)
  base_record = registry._tasks["bg_0"]
  alice_live_1 = SlowFakeProcess()
  alice_live_2 = SlowFakeProcess()
  alice_finished = SlowFakeProcess()
  alice_finished.returncode = 0
  bob_live = SlowFakeProcess()
  unowned_live = SlowFakeProcess()
  registry._tasks = {
    "alice-live-1": replace(
      base_record,
      owner_user_id="alice",
      user_id="alice-raw",
      proc=alice_live_1,
    ),
    "alice-live-2": replace(
      base_record,
      owner_user_id="alice",
      user_id="alice-raw",
      proc=alice_live_2,
    ),
    "alice-finished": replace(
      base_record,
      owner_user_id="alice",
      user_id="alice-raw",
      proc=alice_finished,
    ),
    "bob-live": replace(
      base_record,
      owner_user_id="bob",
      user_id="bob-raw",
      proc=bob_live,
    ),
    "unowned-live": replace(
      base_record,
      owner_user_id=None,
      user_id="alice",
      proc=unowned_live,
    ),
  }
  registry._tasks["unowned-live"].owner_user_id = None
  resolver_calls: list[tuple[str, int]] = []
  registry._owner_run_limit_resolver = (
    lambda owner, count: resolver_calls.append((owner, count)) or None
  )

  assert registry.live_process_count_for_owner("alice") == 2
  assert registry.live_process_count_for_owner("bob") == 1
  assert registry.owner_capacity(" alice ") == {
    "owner_user_id": "alice",
    "in_flight_count": 2,
    "limit": None,
  }
  assert resolver_calls == [("alice", 2)]
  assert resolve_autonomous_owner_run_limit("alice", 2) is None
  with pytest.raises(ValueError, match="owner_user_id is required"):
    registry.live_process_count_for_owner("")


def test_owner_run_limit_is_measured_and_emitted_not_refused(
  monkeypatch,
  tmp_path: Path,
) -> None:
  """Reading B (rule 8, later than U-D1): the entitlement figure is a measurement.

  A resolver returning 1 for alice emits that figure on both of alice's
  launch records, and alice's second launch still starts. Bob's launch
  starts. Nothing refuses.
  """
  async def _case() -> None:
    from agent_gateway import autonomous_runner
    from agent_gateway import autonomous_runner_start

    channels = [_FakeEventChannelPair() for _ in range(3)]
    procs = [SlowFakeProcess() for _ in range(3)]

    def channel_factory(**_kwargs):
      return channels.pop(0) if channels else _FakeEventChannelPair()

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return procs.pop(0) if procs else SlowFakeProcess()

    monkeypatch.setattr(
      autonomous_runner_start,
      "create_autonomous_event_channel",
      channel_factory,
    )
    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)

    roster: dict[str, dict[str, str]] = {
      "alice": {"role": "owner", "channel": "mcp", "key": "key-alice"},
      "bob": {"role": "owner", "channel": "mcp", "key": "key-bob"},
    }
    def user_key_lookup(user_id: str, email: str | None = None) -> dict[str, str] | None:
      del email
      return roster.get(user_id)

    registry = _registry(tmp_path, mcp_user_key_lookup=user_key_lookup)
    registry._owner_run_limit_resolver = lambda owner, count: 1 if owner == "alice" else None

    payload_alice_1 = await registry.start(
      user_id="alice",
      user_email="alice@example.com",
      **_START_KWARGS,
    )
    payload_alice_2 = await registry.start(
      user_id="alice",
      user_email="alice@example.com",
      **_START_KWARGS,
    )
    payload_bob = await registry.start(
      user_id="bob",
      user_email="bob@example.com",
      **_START_KWARGS,
    )

    assert payload_alice_1["owner_run_limit"] == 1
    assert payload_alice_2["owner_run_limit"] == 1
    assert payload_bob["owner_run_limit"] is None
    assert registry._tasks[payload_alice_2["task_id"]].owner_run_limit == 1
    assert registry.owner_capacity("alice")["limit"] == 1

    await registry.shutdown(grace_sec=0.1)

  asyncio.run(_case())


def test_live_task_ids_names_only_runs_whose_process_is_running(
  tmp_path: Path,
) -> None:
  _write_manifest(tmp_path)
  registry = _registry(tmp_path)
  base_record = registry._tasks["bg_0"]
  finished = SlowFakeProcess()
  finished.returncode = 143
  registry._tasks = {}
  for task_id, proc in (
    ("bg_3", SlowFakeProcess()),
    ("bg_2", finished),
    ("bg_1", SlowFakeProcess()),
    ("bg_4", None),
  ):
    record = replace(base_record, proc=proc)
    record.task_id = task_id
    registry._tasks[task_id] = record

  assert registry.live_task_ids() == ["bg_1", "bg_3"]


def test_start_restart_lease_refuses_before_reservation_and_counts_unspawned_run(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  from agent_gateway.autonomous_runner import AutonomousAdmissionClosed

  lock_path = tmp_path / "restart.lock"
  lock_path.touch()
  registry = _registry(tmp_path)

  @contextmanager
  def admission_lease():
    with lock_path.open("rb") as shared:
      try:
        fcntl.flock(shared, fcntl.LOCK_SH | fcntl.LOCK_NB)
      except BlockingIOError as exc:
        raise AutonomousAdmissionClosed() from exc
      try:
        yield
      finally:
        fcntl.flock(shared, fcntl.LOCK_UN)

  registry.set_admission_lease(admission_lease)
  sequence_before = registry._seq

  def unexpected_task_id() -> str:
    raise RuntimeError("restart admitted a run")

  monkeypatch.setattr(registry, "_next_task_id", unexpected_task_id)

  async def case() -> None:
    with lock_path.open("rb") as exclusive:
      fcntl.flock(exclusive, fcntl.LOCK_EX | fcntl.LOCK_NB)
      with pytest.raises(AutonomousAdmissionClosed):
        await registry.start(
          profile="analyst", mode="once", task="test",
          user_id=USER_ID, user_email=USER_EMAIL, role="owner",
        )
      assert registry.admitted_count() == 0
      assert registry._seq == sequence_before
      assert registry.live_task_ids() == []

    def observe_before_task_id() -> str:
      assert registry.admitted_count() == 1
      assert registry.live_task_ids() == []
      # The lease covers reservation only, not identity or process creation.
      with lock_path.open("rb") as exclusive:
        fcntl.flock(exclusive, fcntl.LOCK_EX | fcntl.LOCK_NB)
      raise RuntimeError("observed reserved run before process creation")

    monkeypatch.setattr(registry, "_next_task_id", observe_before_task_id)
    try:
      with pytest.raises(RuntimeError, match="observed reserved run"):
        await registry.start(
          profile="analyst", mode="once", task="test",
          user_id=USER_ID, user_email=USER_EMAIL, role="owner",
        )
    finally:
      await registry._release_slot()
    assert registry.admitted_count() == 0

  asyncio.run(case())


def test_autonomous_approval_relay_is_exact_and_idempotent(
  tmp_path: Path,
) -> None:
  async def case() -> None:
    from agent_gateway.autonomous_approval_channel import (
      AutonomousApprovalChannelAuthority,
      create_autonomous_approval_channel,
    )

    _write_manifest(
      tmp_path,
      state="completed",
      control_run_id="run-approval-relay",
      channel="tui",
    )
    registry = _registry(tmp_path)
    record = registry._tasks["bg_0"]
    record.state = "running"
    record.proc = SlowFakeProcess()
    record.launch_nonce = "a" * 32
    pair = create_autonomous_approval_channel(
      authority=AutonomousApprovalChannelAuthority(
        launch_nonce=record.launch_nonce,
        task_id=record.task_id,
        control_run_id=record.control_run_id,
        session_id=record.session_id,
        channel_id=record.channel_id,
      ),
    )
    record.approval_channel = pair.parent
    try:
      first = await registry.send_approval_decision(
        "run-approval-relay",
        user_id=USER_ID,
        channel="tui",
        approval_id="approval-irreversible",
        tool_call_id="tool-irreversible",
        nonce="nonce-irreversible",
        approved=True,
        decided_at_ns=1_784_980_800_000_000_000,
        delivery_sequence=1,
        publication_transaction=lambda: nullcontext(),
        sent_reconciliation=lambda: nullcontext(),
      )
      received = pair.child.receive(timeout_seconds=0.1)
      duplicate = await registry.send_approval_decision(
        "run-approval-relay",
        user_id=USER_ID,
        channel="tui",
        approval_id="approval-irreversible",
        tool_call_id="tool-irreversible",
        nonce="nonce-irreversible",
        approved=True,
        decided_at_ns=1_784_980_800_000_000_000,
        delivery_sequence=1,
        publication_transaction=lambda: nullcontext(),
        sent_reconciliation=lambda: nullcontext(),
      )
      replay = pair.child.receive(timeout_seconds=0.1)

      assert received.duplicate is False
      assert replay.duplicate is True
      assert replay.decision == received.decision
      assert first["delivery_status"] == "delivered"
      assert duplicate["delivery_status"] == "duplicate"
      assert record.event_lines is not None
      relayed_events = [
        event
        for event in record.event_lines
        if event.get("type") == "approval_decision_sent"
      ]
      assert relayed_events[-1]["allow_tool_type"] is False
    finally:
      pair.close()

  asyncio.run(case())


def test_child_recap_carries_the_counts_the_parent_holds(tmp_path: Path) -> None:
  async def case() -> None:
    from contextlib import contextmanager

    from agent_gateway.autonomous_approval_channel import (
      AutonomousApprovalChannelAuthority,
      create_autonomous_approval_channel,
    )
    from agent_gateway.autonomous_runner import _recap_with_parent_measurements

    _write_manifest(
      tmp_path,
      state="completed",
      control_run_id="run-recap-counts",
      channel="tui",
    )
    registry = _registry(tmp_path)
    record = registry._tasks["bg_0"]
    record.autonomous_in_flight_at_start = 2
    record.credential_handoff_bytes = 640
    record.event_lines = [
      {"type": "approval_decision_sent", "decisions_sent": 1, "frame_bytes": 410},
      {"type": "approval_decision_sent", "decisions_sent": 2, "frame_bytes": 388},
    ]
    child_recap = {
      "type": "session_recap",
      "tool_calls_summary": {
        "total_calls": 1,
        "successes": 1,
        "errors": 0,
        "by_tool_name": {"get_quote": 1},
        "by_server": {"local": 1},
        "measurements": {"structured_reads": 1},
      },
    }

    recap = await _recap_with_parent_measurements(record, child_recap)

    assert recap["tool_calls_summary"]["measurements"] == {
      "structured_reads": 1,
      "decisions_sent": 2,
      "frame_bytes": 410,
      "autonomous_in_flight_at_start": 2,
      "credential_handoff_bytes": 640,
    }
    assert recap["tool_calls_summary"]["by_tool_name"] == {"get_quote": 1}
    assert child_recap["tool_calls_summary"]["measurements"] == {"structured_reads": 1}

    # The race: the child's recap is drained after the decision reached the
    # wire but before the parent recorded it. The recap still counts it.
    record.event_lines = []
    record.state = "running"
    record.proc = SlowFakeProcess()
    record.launch_nonce = "a" * 32
    pair = create_autonomous_approval_channel(
      authority=AutonomousApprovalChannelAuthority(
        launch_nonce=record.launch_nonce,
        task_id=record.task_id,
        control_run_id=record.control_run_id,
        session_id=record.session_id,
        channel_id=record.channel_id,
      ),
    )
    record.approval_channel = pair.parent
    published = threading.Event()
    release = threading.Event()

    @contextmanager
    def held_after_publish():
      yield
      published.set()
      release.wait(timeout=5)

    try:
      send_task = asyncio.create_task(registry.send_approval_decision(
        "run-recap-counts",
        user_id=USER_ID,
        channel="tui",
        approval_id="approval-recap",
        tool_call_id="tool-recap",
        nonce="nonce-recap",
        approved=True,
        decided_at_ns=1_784_980_800_000_000_000,
        delivery_sequence=1,
        publication_transaction=held_after_publish,
        sent_reconciliation=lambda: nullcontext(),
      ))
      assert await asyncio.to_thread(published.wait, 5)
      pair.child.receive(timeout_seconds=0.1)
      recap_task = asyncio.create_task(
        _recap_with_parent_measurements(record, child_recap)
      )
      await asyncio.sleep(0.05)
      assert not recap_task.done()
      release.set()
      await send_task
      raced = await recap_task
    finally:
      release.set()
      pair.close()

    assert raced["tool_calls_summary"]["measurements"] == {
      "structured_reads": 1,
      "decisions_sent": 1,
      "frame_bytes": pair.parent.sent_frame_bytes(1),
      "autonomous_in_flight_at_start": 2,
      "credential_handoff_bytes": 640,
    }

  asyncio.run(case())


def test_autonomous_runner_state_helper_preserves_parent_aliases() -> None:
  from agent_gateway import autonomous_runner
  from agent_gateway import autonomous_runner_claims
  from agent_gateway import autonomous_runner_start
  from agent_gateway import autonomous_runner_state

  assert autonomous_runner.AutonomousTask is autonomous_runner_state.AutonomousTask
  assert autonomous_runner._ManifestTrackedList is autonomous_runner_state._ManifestTrackedList
  assert autonomous_runner.sign_user_claim is autonomous_runner_claims.sign_user_claim
  assert (
    autonomous_runner.get_agent_api_claim_ttl_seconds
    is autonomous_runner_claims.get_agent_api_claim_ttl_seconds
  )
  assert (
    autonomous_runner.AutonomousRegistry._task_from_manifest
    is autonomous_runner_state.AutonomousRegistryStateMixin._task_from_manifest
  )
  assert (
    autonomous_runner.AutonomousRegistry._write_task_manifest
    is autonomous_runner_state.AutonomousRegistryStateMixin._write_task_manifest
  )
  assert (
    autonomous_runner.AutonomousRegistry.rehydrate
    is autonomous_runner_state.AutonomousRegistryStateMixin.rehydrate
  )
  assert (
    autonomous_runner.AutonomousRegistry.start
    is autonomous_runner_start.AutonomousRegistryStartMixin.start
  )


def _run_real_owned_sentinel_output_canary(
  tmp_path: Path,
  *,
  oversized: bool,
) -> tuple[dict, bytes]:
  from agent_gateway.autonomous_credential_handoff import (
    AUTONOMOUS_CREDENTIAL_HANDOFF_ENV,
    AUTONOMOUS_CREDENTIAL_HANDOFF_STDIN,
    encode_autonomous_credential_handoff,
  )
  from agent_gateway.autonomous_runner_start import (
    _CHILD_OUTPUT_LINE_MAX_BYTES,
    _OWNED_PROCESS_SENTINEL_SOURCE,
  )
  from model_authority.binding import CredentialHandle
  from hank_model_transport.capability_execution import MaterializedCredential

  secret = "CUSTOM-ACTIVE-CREDENTIAL-autonomous-output-8f21d7"
  handle = CredentialHandle(
    handle_id="service:tenant-1:anthropic",
    provider="anthropic",
    principal="service",
    tenant_id="tenant-1",
    actor_id=None,
  )
  handoff = encode_autonomous_credential_handoff(MaterializedCredential(
    handle=handle,
    auth_config={
      "provider": "anthropic",
      "billing_mode": "byok",
      "api_key": secret,
    },
  ))
  target_source = """
import sys
from agent_gateway.autonomous_credential_handoff import read_autonomous_credential_handoff
material = read_autonomous_credential_handoff(
    expected_handle_id="service:tenant-1:anthropic",
    expected_provider="anthropic",
    expected_principal="service",
    expected_tenant_id="tenant-1",
    expected_actor_id=None,
)
secret = material.auth_config["api_key"]
if sys.argv[1] == "oversized":
    sys.stdout.write("x" * 131073 + secret)
else:
    sys.stdout.write("ordinary stdout " + secret + "\\n")
    sys.stderr.write("ordinary stderr " + secret + "\\n")
sys.stdout.flush()
sys.stderr.flush()
"""
  event_read, event_write = os.pipe()
  claim_read, claim_write = os.pipe()
  status_read, status_write = os.pipe()
  owner_read, owner_write = os.pipe()
  lease_path = tmp_path / ("oversized.lease" if oversized else "normal.lease")
  lease_fd = os.open(lease_path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
  log_path = tmp_path / ("oversized.log" if oversized else "normal.log")
  log_fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
  env = dict(os.environ)
  env[AUTONOMOUS_CREDENTIAL_HANDOFF_ENV] = AUTONOMOUS_CREDENTIAL_HANDOFF_STDIN
  env["AGENT_AUTONOMOUS_EVENT_CHANNEL_FD"] = str(event_write)
  env["AGENT_AUTONOMOUS_CLAIM_BROKER_FD"] = str(claim_write)
  package_dir = Path(__file__).resolve().parents[1]
  env["PYTHONPATH"] = os.pathsep.join(
    [str(package_dir), env.get("PYTHONPATH", "")]
  ).rstrip(os.pathsep)
  proc = None
  try:
    with os.fdopen(log_fd, "wb") as log_handle:
      proc = subprocess.Popen(
        [
          sys.executable,
          "-c",
          _OWNED_PROCESS_SENTINEL_SOURCE,
          str(_CHILD_OUTPUT_LINE_MAX_BYTES),
          str(owner_read),
          str(lease_fd),
          "0.01",
          str(status_write),
          sys.executable,
          "-c",
          target_source,
          "oversized" if oversized else "normal",
        ],
        stdin=subprocess.PIPE,
        stdout=log_handle,
        stderr=log_handle,
        env=env,
        pass_fds=(event_write, claim_write, owner_read, lease_fd, status_write),
        start_new_session=True,
      )
      os.close(status_write)
      status_write = -1
      assert proc.stdin is not None
      proc.stdin.write(handoff)
      proc.stdin.close()
      with os.fdopen(status_read, "rb") as status_pipe:
        status_read = -1
        status = json.loads(status_pipe.readline())
  finally:
    os.close(owner_write)
    if proc is not None:
      try:
        proc.wait(timeout=5)
      except subprocess.TimeoutExpired:
        try:
          os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
          pass
        proc.wait()
    for fd in (
      event_read,
      event_write,
      claim_read,
      claim_write,
      owner_read,
      lease_fd,
      status_read,
      status_write,
    ):
      if fd < 0:
        continue
      try:
        os.close(fd)
      except OSError:
        pass
  return status, log_path.read_bytes()


def test_real_owned_sentinel_redacts_child_stdout_and_stderr_from_run_log(
  tmp_path: Path,
) -> None:
  status, persisted = _run_real_owned_sentinel_output_canary(
    tmp_path,
    oversized=False,
  )

  assert status == {"kind": "exited", "returncode": 0, "version": 1}
  assert b"CUSTOM-ACTIVE-CREDENTIAL-autonomous-output-8f21d7" not in persisted
  assert persisted.count(b"<redacted-secret>") == 2
  assert b"ordinary stdout" in persisted
  assert b"ordinary stderr" in persisted


def test_real_owned_sentinel_output_projection_failure_is_value_free(
  tmp_path: Path,
) -> None:
  from agent_gateway.ui_blocks_metrics import snapshot as metrics_snapshot

  status, persisted = _run_real_owned_sentinel_output_canary(
    tmp_path,
    oversized=True,
  )

  # Overlong child stdout lines are truncated value-free without failing the run
  # or leaking any secret bytes from the oversized line.
  assert status == {"kind": "exited", "returncode": 0, "version": 1}
  assert b"<child-output-line-truncated>\n" in persisted
  assert b"x" * 131073 not in persisted
  assert b"CUSTOM-ACTIVE-CREDENTIAL-autonomous-output-8f21d7" not in persisted

  class AsyncStatus:
    async def readline(self) -> bytes:
      return json.dumps({
        "error": "child_output_projection_failed",
        "kind": "error",
        "version": 1,
      }).encode("utf-8") + b"\n"

  class StatusFakeProcess(SlowFakeProcess):
    def __init__(self) -> None:
      super().__init__()
      self.stderr = AsyncStatus()

  before = metrics_snapshot().get("secret_boundary_sanitization_failed", 0)
  _write_manifest(tmp_path, state="interrupted")
  registry = _registry(tmp_path)
  record = registry._tasks["bg_0"]
  record.proc = StatusFakeProcess()
  with pytest.raises(RuntimeError, match="child_output_projection_failed"):
    asyncio.run(registry._read_owned_process_sentinel_status(record))
  assert metrics_snapshot()["secret_boundary_sanitization_failed"] == before + 1


def test_launch_prewarm_neither_delays_nor_fails_the_launch(tmp_path) -> None:
  """The product's launch prewarm (the parent's SEC cache refresh) runs while
  the launch proceeds: a slow one does not hold it and a failing one does not
  fail it."""
  from agent_gateway.autonomous_runner import AutonomousRegistry

  release = threading.Event()
  seen: list[str | None] = []

  def slow_prewarm(ticker: str | None) -> None:
    seen.append(ticker)
    release.wait(10)

  registry = AutonomousRegistry(
    api_dir=tmp_path, log_dir=tmp_path, autonomous_launch_prewarm=slow_prewarm,
  )
  started = time.monotonic()
  registry._start_launch_prewarm("MSFT")
  assert time.monotonic() - started < 1
  deadline = time.monotonic() + 5
  while not seen and time.monotonic() < deadline:
    time.sleep(0.01)
  assert seen == ["MSFT"]
  release.set()

  def failing_prewarm(_ticker: str | None) -> None:
    raise RuntimeError("SEC unreachable")

  failing = AutonomousRegistry(
    api_dir=tmp_path, log_dir=tmp_path, autonomous_launch_prewarm=failing_prewarm,
  )
  failing._start_launch_prewarm(None)



def test_autonomous_runner_event_helper_preserves_parent_override_seams(tmp_path) -> None:
  from agent_gateway.autonomous_runner import AutonomousRegistry

  _write_manifest(tmp_path, "bg_0", control_run_id="run-0")
  registry = AutonomousRegistry(api_dir=tmp_path, log_dir=tmp_path)
  record = registry._tasks["bg_0"]
  record.event_lines = [{"type": "custom", "marker": "same"}]

  def duplicate_key(event: dict) -> tuple[str, str] | None:
    marker = event.get("marker")
    if not marker:
      return None
    return ("custom", str(marker))

  registry._event_duplicate_key = duplicate_key
  assert registry._event_already_recorded(record, {"type": "other", "marker": "same"})

  registry._operator_inbox_record_for_message_id = (  # type: ignore[method-assign]
      lambda _record, _message_id: {
        "text": "from inbox",
        "sent_at_ns": 123_000_000_000,
      }
  )
  registry._event_for_record = (  # type: ignore[method-assign]
    lambda _record, event: {**event, "run_id": "patched-run", "control_run_id": "patched-run"}
  )

  parent_event = registry._parent_message_event(
    record,
    message_id="msg-1",
    text="fallback",
    user_id=USER_ID,
    sent_at=123.0,
  )

  assert parent_event["message"] == "from inbox"
  assert parent_event["sent_at"] == 123.0
  assert parent_event["sender"] == {"user_id": USER_ID}
  assert parent_event["run_id"] == "patched-run"


def test_autonomous_event_identity_overwrites_payload_claims(
  tmp_path: Path,
) -> None:
  from agent_gateway import autonomous_runner_events

  _write_manifest(tmp_path, "bg_0", control_run_id="run-canonical")
  record = _registry(tmp_path)._tasks["bg_0"]
  source = {
    "type": "text_delta",
    "text": "producer output",
    "run_id": "run-forged",
    "control_run_id": "run-forged",
  }

  projected = autonomous_runner_events.event_for_record(record, source)

  assert projected == {
    "type": "text_delta",
    "text": "producer output",
    "run_id": "run-canonical",
    "control_run_id": "run-canonical",
  }
  assert source["run_id"] == "run-forged"
  assert source["control_run_id"] == "run-forged"


def test_autonomous_runner_status_tail_lines_counts_and_tails(tmp_path) -> None:
  from agent_gateway import autonomous_runner_status

  log_path = tmp_path / "run.log"
  log_path.write_text("one\ntwo\nthree\n", encoding="utf-8")

  assert autonomous_runner_status.tail_lines(log_path, 2) == (["two", "three"], 3)
  assert autonomous_runner_status.tail_lines(log_path, 0) == ([], 3)
  assert autonomous_runner_status.tail_lines(tmp_path / "missing.log", 10) == ([], 0)

  spill_dir = (tmp_path / "bg_0.tool_result_spill").resolve()
  _write_manifest(tmp_path, tool_result_spill_dir=str(spill_dir))
  record = _registry(tmp_path)._tasks["bg_0"]
  payload = autonomous_runner_status.status_payload(
    record,
    status_tail_lines=2,
  )
  assert payload["record_paths"] == {

    "log": str(record.log_path),
    "events": str(record.events_path),
    "tool_result_spill": str(record.tool_result_spill_dir),
  }


def test_autonomous_runner_command_helper_preserves_profile_normalization_seam(monkeypatch, tmp_path) -> None:
  from agent_gateway import autonomous_runner
  from agent_gateway import autonomous_runner_commands
  from agent_gateway.autonomous_runner import AutonomousRegistry

  assert autonomous_runner._AUTONOMOUS_PROFILE_NAME_RE is autonomous_runner_commands._AUTONOMOUS_PROFILE_NAME_RE
  assert autonomous_runner.normalize_autonomous_profile.__module__ == autonomous_runner.__name__
  assert (
    autonomous_runner_commands.normalize_autonomous_profile.__module__
    == autonomous_runner_commands.__name__
  )

  checks: list[str] = []

  def normalize_profile(profile: str) -> str:
    checks.append(f"profile:{profile}")
    return "patched_profile"

  monkeypatch.setattr(autonomous_runner, "normalize_autonomous_profile", normalize_profile)

  registry = AutonomousRegistry(api_dir=tmp_path, python_executable="py", log_dir=tmp_path)
  cmd = registry._build_cmd(
    profile="Analyst",
    mode="skill",
    task=None,
    skill="patched-skill",
    ticker="msft",
  )

  assert cmd == [
    "py",
    "-m",
    "agent.autonomous",
    "--profile",
    "patched_profile",
    "--skill",
    "patched-skill",
    "--ticker",
    "MSFT",
  ]
  assert checks == ["profile:Analyst"]


def test_autonomous_runner_claim_helper_uses_parent_aliases(monkeypatch) -> None:
  from agent_gateway import autonomous_runner

  class _Clock:
    @staticmethod
    def time() -> float:
      return 1000.0

  patched_env_vars = {
    "audience": "PATCHED_AUDIENCE",
    "issued_at": "PATCHED_ISSUED_AT",
    "expiry": "PATCHED_EXPIRY",
    "user_id": "PATCHED_USER_ID",
    "user_email": "PATCHED_USER_EMAIL",
    "nonce": "PATCHED_NONCE",
    "signature": "PATCHED_SIGNATURE",
  }
  monkeypatch.delenv("AGENT_API_CLAIM_TTL_SECONDS", raising=False)
  monkeypatch.setattr(autonomous_runner, "_AGENT_API_CLAIM_TTL_SECONDS_DEFAULT", 123)
  monkeypatch.setattr(autonomous_runner, "_AGENT_API_CLAIM_AUDIENCE", "patched_audience")
  monkeypatch.setattr(autonomous_runner, "_AGENT_API_CLAIM_ENV_VARS", patched_env_vars)
  monkeypatch.setattr(autonomous_runner, "time", _Clock)

  claim = autonomous_runner.sign_user_claim(
    HMAC_KEY,
    user_id=USER_ID,
    user_email=None,
    ttl_seconds=5,
  )

  assert autonomous_runner.get_agent_api_claim_ttl_seconds() == 123
  assert claim["PATCHED_AUDIENCE"] == "patched_audience"
  assert claim["PATCHED_ISSUED_AT"] == "1000"
  assert claim["PATCHED_EXPIRY"] == "1005"
  assert claim["PATCHED_USER_ID"] == USER_ID
  assert claim["PATCHED_USER_EMAIL"] == ""
  assert claim["PATCHED_NONCE"]
  assert claim["PATCHED_SIGNATURE"]


def _read_manifest(tmp_path: Path, task_id: str = "bg_0") -> dict:
  return read_run_manifest(tmp_path, task_id)


def _write_manifest(tmp_path: Path, task_id: str = "bg_0", **overrides) -> dict:
  manifest_overrides = {
    "user_id": USER_ID,
    "user_email": USER_EMAIL,
    "context": "Review current packet",
    "ticker": "AAPL",
    "capability_bind": _test_capability_bind("autonomous").to_json(),
    "launch_approval_settings": {
      "approval_policy": "approve_all",
    },
  }
  manifest_overrides.update(overrides)
  return write_v6_manifest(tmp_path, task_id, **manifest_overrides)


def _replace_manifest_payload(
  tmp_path: Path,
  manifest: dict,
  task_id: str = "bg_0",
) -> dict:
  store_run_manifest(tmp_path, manifest)
  return manifest.copy()


def _write_run_files(tmp_path: Path, task_id: str) -> None:
  for suffix in (".log", ".events.jsonl", ".operator-messages.jsonl", ".approval-decisions.jsonl"):
    (tmp_path / f"{task_id}{suffix}").write_text(f"{task_id}{suffix}\n", encoding="utf-8")


def _run_files_exist(tmp_path: Path, task_id: str) -> bool:
  return any(tmp_path.glob(f"{task_id}.*"))


async def _start_and_capture_env(
  monkeypatch,
  tmp_path: Path,
  *,
  user_id: str = USER_ID,
  user_email: str = USER_EMAIL,
  owner_user_id: str | None = None,
  user_slug: str | None = None,
  risk_user_id: int | None = None,
  ttl_seconds: int | None = None,
  dispatch_scope: dict | None = None,
  start_overrides: dict | None = None,
  identity_resolver=fake_identity_resolver,
  mcp_user_key_lookup=fake_mcp_user_key_lookup,
  ttl_resolver: Callable[[str, str], int | None] | None = None,
  approval_policy: ApprovalPolicyMode = "approve_all",
) -> dict[str, str]:
  from agent_gateway import autonomous_runner

  captured: dict[str, str] = {}

  async def fake_exec(*args, **kwargs):
    captured.update(dict(kwargs["env"]))
    return FakeProcess()

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  if ttl_seconds is None:
    monkeypatch.delenv("AGENT_API_CLAIM_TTL_SECONDS", raising=False)
  else:
    monkeypatch.setenv("AGENT_API_CLAIM_TTL_SECONDS", str(ttl_seconds))

  registry = _registry(
    tmp_path,
    identity_resolver=identity_resolver,
    mcp_user_key_lookup=mcp_user_key_lookup,
    ttl_resolver=ttl_resolver,
    approval_policy=approval_policy,
  )
  start_kwargs = {
    "role": "owner",
    "profile": "analyst",
    "mode": "task",
    "task": "summarize",
    "user_id": user_id,
    "user_email": user_email,
    "owner_user_id": owner_user_id,
    "user_slug": user_slug,
    "risk_user_id": risk_user_id,
    "dispatch_scope": dispatch_scope,
  }
  if start_overrides is not None:
    start_kwargs.update(start_overrides)
  payload = await registry.start(**start_kwargs)
  await registry.wait(payload["task_id"], timeout_sec=1)
  return captured


def test_autonomous_large_context_uses_private_file_not_argv(monkeypatch, tmp_path) -> None:
  from agent_gateway.autonomous_launch_envelope import AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV

  context = "résumé context\n" * 150_000
  assert len(context.encode("utf-8")) > 2_000_000
  context = context.strip()
  env = asyncio.run(_start_and_capture_env(
    monkeypatch,
    tmp_path,
    start_overrides={
      "mode": "skill",
      "task": None,
      "skill": "risk.scan",
      "context": context,
    },
  ))

  manifest = _read_manifest(tmp_path)
  cmd = manifest["cmd"]
  assert "--context" not in cmd
  assert "--context-file" not in cmd
  assert sum(len(argument.encode("utf-8")) + 1 for argument in cmd) < 4096
  assert sum(len(key.encode("utf-8")) + len(value.encode("utf-8")) for key, value in env.items()) < 65536
  envelope_path = Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV])
  assert envelope_path == tmp_path / "bg_0.launch-envelope.json"
  assert stat.S_IMODE(envelope_path.stat().st_mode) == 0o600
  envelope = json.loads(envelope_path.read_text(encoding="utf-8"))
  assert envelope["workload"]["context"] == context


def test_autonomous_manifest_fixture_omits_unconfigured_approval_bridge(
  tmp_path: Path,
) -> None:
  manifest = _write_manifest(tmp_path)

  assert manifest["approval_decisions_path"] is None
  assert not (tmp_path / "bg_0.approval-decisions.jsonl").exists()


def test_autonomous_start_uses_private_claim_broker(monkeypatch, tmp_path) -> None:
  from agent_gateway.autonomous_claim_broker import (
    AUTONOMOUS_CLAIM_BROKER_FD_ENV,
  )

  env = asyncio.run(_start_and_capture_env(monkeypatch, tmp_path))

  assert CLAIM_ENV_KEYS.isdisjoint(env)
  assert env[AUTONOMOUS_CLAIM_BROKER_FD_ENV].isdigit()


def test_autonomous_start_never_forwards_global_hmac_key(monkeypatch, tmp_path) -> None:
  env = asyncio.run(_start_and_capture_env(monkeypatch, tmp_path))

  assert "AGENT_API_USER_CLAIM_HMAC_KEY" not in env
  assert CLAIM_ENV_KEYS.isdisjoint(env)


def test_autonomous_start_injects_event_channel_fd_only(monkeypatch, tmp_path) -> None:
  monkeypatch.setenv("AGENT_AUTONOMOUS_EVENTS_PATH", "/tmp/retired.events.jsonl")
  env = asyncio.run(_start_and_capture_env(monkeypatch, tmp_path))

  assert env["AGENT_AUTONOMOUS_EVENT_CHANNEL_FD"].isdigit()
  assert "AGENT_AUTONOMOUS_EVENTS_PATH" not in env


def test_autonomous_start_signs_operator_inbox_without_env_fallback(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway.autonomous_launch_envelope import (
    AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
    verify_autonomous_launch_envelope,
  )

  env = asyncio.run(_start_and_capture_env(monkeypatch, tmp_path))

  assert "AGENT_AUTONOMOUS_OPERATOR_INBOX_PATH" not in env
  authority = verify_autonomous_launch_envelope(
    HMAC_KEY,
    Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
  ).control_authority
  assert authority.operator_inbox_path is not None
  assert authority.operator_inbox_path.endswith(
    ".operator-messages.jsonl"
  )
  assert Path(authority.operator_inbox_path).exists()


def test_autonomous_start_omits_unconfigured_approval_bridge(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway.autonomous_launch_envelope import (
    AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
    verify_autonomous_launch_envelope,
  )

  env = asyncio.run(_start_and_capture_env(monkeypatch, tmp_path))

  assert "AGENT_AUTONOMOUS_APPROVAL_DECISIONS_PATH" not in env
  assert "AGENT_AUTONOMOUS_APPROVALS_DB_PATH" not in env
  assert "AGENT_AUTONOMOUS_CONTROL_RUN_ID" not in env
  verify_autonomous_launch_envelope(
    HMAC_KEY,
    Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
  ).control_authority


def test_autonomous_start_keeps_approval_store_parent_only_and_inherits_channel(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner
  from agent_gateway.approval_store import SQLiteApprovalStore
  from agent_gateway.autonomous_approval_channel import (
    AUTONOMOUS_APPROVAL_CHANNEL_FD_ENV,
  )
  from agent_gateway.autonomous_launch_envelope import (
    AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
    verify_autonomous_launch_envelope,
  )
  from agent_gateway.autonomous_runner import AutonomousRegistry

  captured: dict[str, object] = {}

  async def fake_exec(*args, **kwargs):
    _ = args
    captured["env"] = dict(kwargs["env"])
    captured["pass_fds"] = tuple(kwargs["pass_fds"])
    return FakeProcess()

  server_dir = tmp_path / "server"
  server_dir.mkdir()
  monkeypatch.chdir(server_dir)
  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  approval_store_path = (server_dir / "approvals.sqlite3").resolve()
  approval_store_path.parent.chmod(0o700)
  approval_store = SQLiteApprovalStore(approval_store_path)
  from agent_gateway.claim_signing_authority import (
    GatewayClaimSigningAuthority,
  )

  registry = _launching_under(AutonomousRegistry(
    api_dir=API_DIR,
    tenant_id=TENANT_ID,
    python_executable="python3",
    log_dir=tmp_path / "logs",
    max_running=1,
    approval_store=approval_store,
    service_provider_handles={
      "anthropic": _test_service_credential_handle(),
    },
    autonomous_capability_binding_resolver=_test_autonomous_capability_binding,
    identity_resolver=fake_identity_resolver,
    mcp_user_key_lookup=fake_mcp_user_key_lookup,
    claim_signing_authority=GatewayClaimSigningAuthority(HMAC_KEY),
  ))

  async def start_and_wait() -> None:
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )
    await registry.wait(payload["task_id"], timeout_sec=1)

  asyncio.run(start_and_wait())

  env = captured["env"]
  assert isinstance(env, dict)
  assert "AGENT_AUTONOMOUS_APPROVALS_DB_PATH" not in env
  assert "AGENT_AUTONOMOUS_APPROVAL_DECISIONS_PATH" not in env
  approval_channel_fd = int(env[AUTONOMOUS_APPROVAL_CHANNEL_FD_ENV])
  pass_fds = captured["pass_fds"]
  assert isinstance(pass_fds, tuple)
  assert approval_channel_fd in pass_fds
  verify_autonomous_launch_envelope(
    HMAC_KEY,
    Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
  ).control_authority
  assert str(approval_store_path) not in json.dumps(env, sort_keys=True)


_APPROVED_CONTINUATION = {
  "approval_id": "approval-1", "job_id": "bg_7", "tool_call_id": "call-original",
  "nonce": "nonce-1", "tenant_storage_id": USER_ID, "tool_name": "native_write",
  "decision": "approved", "decision_state_version": 1,
  "claim_token_sha256": hashlib.sha256(b"claim-1").hexdigest(),
}


@pytest.mark.parametrize("failure", ["claim_refused", "spawn_failed"])
def test_autonomous_start_failure_before_credentials_never_commits_the_claim(
  monkeypatch,
  tmp_path,
  failure: str,
) -> None:
  from agent_gateway import autonomous_runner
  from agent_gateway.approval_store import ApprovalExecutableBindingError
  from agent_gateway.control_plane import autonomous_approval_delivery

  processes: list[SlowFakeProcess] = []
  claims: list[dict[str, object]] = []

  async def fake_exec(*args, **kwargs):
    _ = args, kwargs
    if failure == "spawn_failed":
      raise OSError("boom")
    processes.append(SlowFakeProcess())
    return processes[0]

  async def claim(*, store, continuation, claim_token):
    _ = store
    claims.append(dict(continuation))
    raise ApprovalExecutableBindingError("execution_outcome_unknown")

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setattr(
    autonomous_approval_delivery, "claim_continued_executable_attempt", claim,
  )
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  _write_manifest(
    tmp_path, control_run_id="run-source", state="interrupted",
    launch_tool_answer=_TOOL_ANSWER,
  )
  registry = _registry(tmp_path)

  async def attempt() -> None:
    await registry.start(
      role="owner", profile="analyst", mode="task", task="resume",
      user_id=USER_ID, user_email=USER_EMAIL,
      resumed_from="run-source", approval_continuation=dict(_APPROVED_CONTINUATION),
      approval_claim_token="claim-1",
    )

  expected = (
    ApprovalExecutableBindingError if failure == "claim_refused" else RuntimeError
  )
  with pytest.raises(expected):
    asyncio.run(attempt())
  # The approved call's one attempt is committed only where the spawned child
  # could next run it, after which no start failure may hand it back.
  if failure == "spawn_failed":
    assert claims == []
  else:
    assert len(claims) == 1
    assert bytes(processes[0].stdin.buffer) == b""
  assert set(registry._tasks) == {"bg_0"}


def test_autonomous_start_commits_the_claim_before_the_child_holds_credentials(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner
  from agent_gateway.control_plane import autonomous_approval_delivery

  processes: list[SlowFakeProcess] = []
  credentials_at_claim: list[bytes] = []
  envs: list[dict[str, str]] = []

  async def fake_exec(*args, **kwargs):
    _ = args
    envs.append(dict(kwargs["env"]))
    processes.append(SlowFakeProcess())
    return processes[0]

  async def claim(*, store, continuation, claim_token):
    _ = store
    assert continuation["claim_token_sha256"] == hashlib.sha256(b"claim-1").hexdigest()
    assert claim_token == "claim-1"
    credentials_at_claim.append(bytes(processes[0].stdin.buffer))

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setattr(
    autonomous_approval_delivery, "claim_continued_executable_attempt", claim,
  )
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  _write_manifest(
    tmp_path, control_run_id="run-source", state="interrupted",
    launch_tool_answer=_TOOL_ANSWER,
  )
  registry = _registry(tmp_path)

  async def launch() -> None:
    payload = await registry.start(
      role="owner", profile="analyst", mode="task", task="resume",
      user_id=USER_ID, user_email=USER_EMAIL,
      resumed_from="run-source", approval_continuation=dict(_APPROVED_CONTINUATION),
      approval_claim_token="claim-1",
    )
    try:
      assert credentials_at_claim == [b""]
      pipe = bytes(processes[0].stdin.buffer)
      assert pipe != b""
      # The claim reaches the child on its credential pipe, after it committed...
      assert json.loads(pipe)["approval_claim_token"] == "claim-1"
      # ...and nowhere in the signed launch file, which holds only its digest.
      launch_file = Path(envs[0]["AGENT_AUTONOMOUS_CAPABILITY_ENVELOPE_FILE"])
      workload = _launched_workload(envs[0])
      assert "claim-1" not in launch_file.read_text(encoding="utf-8")
      assert workload.approval_continuation == _APPROVED_CONTINUATION
    finally:
      await registry.cancel(payload["task_id"])
      await registry.shutdown(grace_sec=0.1)

  asyncio.run(launch())


def test_a_continuation_on_a_replacement_root_names_its_source_journal_in_its_own_stream_root(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner
  from agent_gateway.control_plane import autonomous_approval_delivery

  processes: list[SlowFakeProcess] = []
  envs: list[dict[str, str]] = []
  bogus = Path(".session-log-v2") / "s-0123456789abcdef" / "agentsess_s-0123456789abcdef_owner.jsonl"
  base_a = tmp_path / "root_a" / "agent-sessions"
  base_b = tmp_path / "root_b" / "agent-sessions"

  async def fake_exec(*args, **kwargs):
    _ = args
    envs.append(dict(kwargs["env"]))
    processes.append(SlowFakeProcess())
    return processes[0]

  async def claim(*, store, continuation, claim_token):
    _ = store, continuation, claim_token

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setattr(
    autonomous_approval_delivery, "claim_continued_executable_attempt", claim,
  )
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  monkeypatch.setenv("AGENT_SESSION_LOG_LAYOUT", "v2")
  monkeypatch.setenv("AGENT_SESSION_LOG_BASE_DIR", str(base_b))
  base_b.mkdir(parents=True, mode=0o700)
  _write_manifest(
    tmp_path, control_run_id="run-source", state="interrupted",
    launch_tool_answer=_TOOL_ANSWER,
  )
  registry = _registry(tmp_path)

  async def launch() -> None:
    from agent_gateway.approval_store import ApprovalExecutableBindingError

    # A journal outside the successor's own stream root is refused by name, not rebased.
    with pytest.raises(ApprovalExecutableBindingError):
      await registry.start(
        role="owner", profile="analyst", mode="task", task="resume",
        user_id=USER_ID, user_email=USER_EMAIL,
        resumed_from="run-source",
        approval_continuation={
          **_APPROVED_CONTINUATION, "session_log_path": str(base_a / bogus),
        },
        approval_claim_token="claim-1",
      )
    assert processes == []
    # The refused launch prepared the successor's stream; its journal is the one to name.
    [own_root] = (base_b / ".session-log-v2").iterdir()
    stream = Path(".session-log-v2") / own_root.name / next(own_root.glob("*.jsonl")).name
    payload = await registry.start(
      role="owner", profile="analyst", mode="task", task="resume",
      user_id=USER_ID, user_email=USER_EMAIL,
      resumed_from="run-source",
      approval_continuation={
        **_APPROVED_CONTINUATION, "session_log_path": str(base_a / stream),
      },
      approval_claim_token="claim-1",
    )
    try:
      workload = _launched_workload(envs[0])
      continuation = workload.approval_continuation
      assert continuation is not None
      assert Path(continuation["session_log_path"]) == base_b / stream
      authority = workload.session_log_authority
      assert authority is not None and authority.base_path == str(base_b)
      assert {
        key: value for key, value in continuation.items() if key != "session_log_path"
      } == _APPROVED_CONTINUATION
    finally:
      await registry.cancel(payload["task_id"])
      await registry.shutdown(grace_sec=0.1)

  asyncio.run(launch())


def test_a_parked_runs_journal_is_held_on_the_desk_replica_before_its_park_commits(
  monkeypatch,
  tmp_path,
  caplog,
) -> None:
  from agent_gateway import autonomous_runner
  from agent_gateway.desk_durability import DeskNotDurable

  journal = tmp_path / "agentsess_s-1_owner.jsonl"
  journal.write_bytes(b'{"type":"stream_complete"}\n')
  segments = tmp_path / "agentsess_s-1_owner.segments"
  segments.mkdir()
  (segments / "segment-1.jsonl").write_bytes(b"old\n")
  sidecar = tmp_path / "agentsess_s-1_owner.meta.json"
  sidecar.write_bytes(b"{}\n")
  asked: list[list[tuple[str, str | None]]] = []
  refusal: list[DeskNotDurable] = []

  def require(*, files):
    asked.append([(os.fspath(entry.path), entry.sha256) for entry in files])
    if refusal:
      raise refusal[0]

  monkeypatch.setattr(autonomous_runner, "require_desk_durable", require)
  monkeypatch.setattr(autonomous_runner, "desk_replica_expected", lambda: True)
  parked = {"session_log_path": str(journal)}
  hold = autonomous_runner._hold_parked_journal_on_replica
  asyncio.run(hold("run-parked", parked))
  assert asked == [[
    (str(journal), hashlib.sha256(journal.read_bytes()).hexdigest()),
    (str(sidecar), hashlib.sha256(b"{}\n").hexdigest()),
    (str(segments / "segment-1.jsonl"), hashlib.sha256(b"old\n").hexdigest()),
  ]]
  # A replica that does not confirm leaves the park standing and says so.
  refusal.append(DeskNotDurable("no reply from the desk replica"))
  with caplog.at_level(logging.ERROR, logger=autonomous_runner._LOGGER.name):
    asyncio.run(hold("run-parked", parked))
  assert "run-parked" in caplog.text
  # No journal named, or no replica expected (an unplaced process): nothing is asked.
  asked.clear()
  asyncio.run(hold("run-open", None))
  monkeypatch.setattr(autonomous_runner, "desk_replica_expected", lambda: False)
  asyncio.run(hold("run-parked", parked))
  assert asked == []


_APPROVAL_FLIPS = [("ask_all", "approve_all"), ("approve_all", "ask_all")]



def _launched_workload(env: dict[str, str]):
  from agent_gateway.autonomous_launch_envelope import (
    AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
    verify_autonomous_launch_envelope,
  )

  return verify_autonomous_launch_envelope(
    HMAC_KEY,
    Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
  ).workload


def _resume_for_approval(
  monkeypatch,
  tmp_path: Path,
  *,
  continuation: dict | None,
  approval_policy: ApprovalPolicyMode = "approve_all",
):
  """Run the real start() as the successor of `run-source`; return what it spawned."""
  from agent_gateway import autonomous_runner
  from agent_gateway.control_plane import autonomous_approval_delivery

  spawned: list[dict[str, str]] = []

  async def fake_exec(*args, **kwargs):
    _ = args
    spawned.append(dict(kwargs["env"]))
    return FakeProcess()

  async def claim(*, store, continuation, claim_token):
    _ = store, continuation

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setattr(
    autonomous_approval_delivery, "claim_continued_executable_attempt", claim,
  )
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  registry = _registry(tmp_path, approval_policy=approval_policy)

  async def launch() -> None:
    payload = await registry.start(
      role="owner", profile="analyst", mode="task", task="resume",
      user_id=USER_ID, user_email=USER_EMAIL,
      resumed_from="run-source", approval_continuation=continuation,
    )
    await registry.wait(payload["task_id"], timeout_sec=1)

  return registry, spawned, launch


@pytest.mark.parametrize("launch_value", ["ask_all", "approve_all"])
def test_first_launch_signs_and_persists_the_policy_it_launched_under(
  monkeypatch,
  tmp_path,
  launch_value: str,
) -> None:
  """The launch snapshots the policy bound at its entry and signs and persists that."""
  env = asyncio.run(_start_and_capture_env(
    monkeypatch, tmp_path, approval_policy=launch_value,  # type: ignore[arg-type]
  ))

  record = {"approval_policy": launch_value}
  assert _launched_workload(env).approval_settings == record
  manifest = _read_manifest(tmp_path)
  assert manifest["launch_approval_settings"] == record


@pytest.mark.parametrize(("pinned", "flipped"), _APPROVAL_FLIPS)
def test_approval_successor_runs_on_the_source_launch_snapshot(
  monkeypatch,
  tmp_path,
  pinned: str,
  flipped: ApprovalPolicyMode,
) -> None:
  """A policy change between park and approve leaves the successor on the launch snapshot."""
  # The successor launches under `flipped`; the source's pin is what it runs on.
  record = {"approval_policy": pinned}
  _write_manifest(
    tmp_path, control_run_id="run-source", state="interrupted",
    launch_approval_settings=record,
    launch_tool_answer=_TOOL_ANSWER,
  )
  registry, spawned, launch = _resume_for_approval(
    monkeypatch, tmp_path, continuation=dict(_APPROVED_CONTINUATION),
    approval_policy=flipped,
  )
  asyncio.run(launch())

  assert len(spawned) == 1
  assert _launched_workload(spawned[0]).approval_settings == record
  successor = registry._tasks["bg_1"]
  assert successor.launch_approval_settings == record


def test_approval_successor_never_reads_a_mode_the_source_child_reported(
  monkeypatch,
  tmp_path,
) -> None:
  """No widening: a continuation naming approve_all cannot move a source pinned to ask_all."""
  # The successor launches under approve_all; the source's pin stays ask_all.
  pinned = {"approval_policy": "ask_all"}
  _write_manifest(
    tmp_path, control_run_id="run-source", state="interrupted",
    launch_approval_settings=pinned,
    launch_tool_answer=_TOOL_ANSWER,
    approval_continuation={
      **_APPROVED_CONTINUATION,
      "approval_settings": {"approval_policy": "approve_all"},
    },
  )
  reported = {
    **_APPROVED_CONTINUATION,
    "approval_settings": {"approval_policy": "approve_all"},
  }
  _, spawned, launch = _resume_for_approval(
    monkeypatch, tmp_path, continuation=reported, approval_policy="approve_all",
  )
  asyncio.run(launch())

  assert _launched_workload(spawned[0]).approval_settings == pinned


def test_a_launch_snapshot_altered_after_signing_fails_the_envelope_verification(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway.autonomous_launch_envelope import (
    AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
    verify_autonomous_launch_envelope,
  )

  env = asyncio.run(_start_and_capture_env(monkeypatch, tmp_path, approval_policy="ask_all"))
  raw = Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8")
  verify_autonomous_launch_envelope(HMAC_KEY, raw)

  for forged in (
    {"approval_policy": "approve_all"},
    {"approval_policy": "ask_all", "extra": True},
    None,
  ):
    payload = json.loads(raw)
    payload["workload"]["approval_settings"] = forged
    with pytest.raises(ValueError, match="signature is invalid"):
      verify_autonomous_launch_envelope(
        HMAC_KEY, json.dumps(payload, separators=(",", ":"), sort_keys=True),
      )


def test_resume_of_a_run_that_predates_the_pin_is_refused_by_name(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway.single_user_policy import ApprovalSettingsPinError

  _write_manifest(
    tmp_path, control_run_id="run-source", state="interrupted",
    launch_approval_settings=None,
  )
  registry, spawned, launch = _resume_for_approval(
    monkeypatch, tmp_path, continuation=dict(_APPROVED_CONTINUATION),
  )
  with pytest.raises(
    ApprovalSettingsPinError,
    match=r"run-source.*predates the approval-settings pin.*Re-run it from the start",
  ):
    asyncio.run(launch())
  assert spawned == []
  assert set(registry._tasks) == {"bg_0"}


def test_plain_resume_of_a_pre_pin_run_is_a_new_launch_with_a_fresh_snapshot(
  monkeypatch,
  tmp_path,
) -> None:
  # No pinned snapshot on the source: the successor launches under the entry's policy.
  _write_manifest(
    tmp_path, control_run_id="run-source", state="interrupted",
    launch_approval_settings=None,
  )
  registry, spawned, launch = _resume_for_approval(
    monkeypatch, tmp_path, continuation=None, approval_policy="ask_all",
  )
  asyncio.run(launch())

  assert _launched_workload(spawned[0]).approval_settings == {
    "approval_policy": "ask_all",
  }
  assert registry._tasks["bg_1"].launch_approval_settings is not None


def test_resume_with_an_invalid_persisted_snapshot_is_refused_by_name(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway.single_user_policy import ApprovalSettingsPinError

  _write_manifest(
    tmp_path, control_run_id="run-source", state="interrupted",
    launch_approval_settings={"approval_policy": "live_orders_only"},
  )
  registry, spawned, launch = _resume_for_approval(
    monkeypatch, tmp_path, continuation=dict(_APPROVED_CONTINUATION),
  )
  with pytest.raises(ApprovalSettingsPinError, match="run-source.*invalid approval settings"):
    asyncio.run(launch())
  assert spawned == []


@pytest.mark.parametrize("stored_switch", [True, False])
def test_a_run_stored_with_the_deleted_live_order_key_resumes_on_its_policy_and_asks(
  monkeypatch,
  tmp_path,
  stored_switch: bool,
) -> None:
  """The store drops the key when the registry opens it; the exact reader then
  reads the run's pinned policy, under which a live order needs a human."""
  from agent_gateway.single_user_policy import ApprovalSettings, approval_requires_human

  # The source's pinned policy wins over the policy the resume launches under.
  _write_manifest(
    tmp_path, control_run_id="run-source", state="interrupted",
    launch_approval_settings={
      "approval_policy": "approve_all", "approve_live_orders": stored_switch,
    },
    launch_tool_answer=_TOOL_ANSWER,
  )
  registry, spawned, launch = _resume_for_approval(
    monkeypatch, tmp_path, continuation=dict(_APPROVED_CONTINUATION),
    approval_policy="ask_all",
  )
  asyncio.run(launch())

  assert len(spawned) == 1
  record = _launched_workload(spawned[0]).approval_settings
  assert record is not None
  assert record == {"approval_policy": "approve_all"}
  assert registry._tasks["bg_1"].launch_approval_settings == record
  assert approval_requires_human(
    "irreversible", "standard", ApprovalSettings.from_record(record),
  ) is True


_JOB_ID = "job_" + "0123456789abcdef" * 2


def _launched_envelope(env: dict[str, str]):
  from agent_gateway.autonomous_launch_envelope import (
    AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
    verify_autonomous_launch_envelope,
  )

  return verify_autonomous_launch_envelope(
    HMAC_KEY,
    Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
  )


def test_a_job_launch_signs_persists_and_reads_back_its_job_identity(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_workflow_contracts.ids import parse_job_id

  env = asyncio.run(_start_and_capture_env(
    monkeypatch, tmp_path, start_overrides={"job_id": parse_job_id(_JOB_ID)},
  ))

  envelope = _launched_envelope(env)
  assert envelope.job_id == _JOB_ID
  assert envelope.run_job_id == _JOB_ID
  assert _read_manifest(tmp_path)["job_id"] == _JOB_ID

  restarted = _registry(tmp_path)
  record = restarted._tasks["bg_0"]
  owner = record.owner_user_id
  assert owner is not None
  assert record.job_id == _JOB_ID
  assert restarted.runs_for_job(_JOB_ID, owner) == [record]
  # Tenant-checked: another owner's read of the same job id finds nothing.
  assert restarted.runs_for_job(_JOB_ID, owner + "-other") == []
  assert restarted.runs_for_job("job_" + "f" * 32, owner) == []


def test_a_launch_without_a_job_carries_none_and_executes_as_its_task(
  monkeypatch,
  tmp_path,
) -> None:
  env = asyncio.run(_start_and_capture_env(monkeypatch, tmp_path))

  envelope = _launched_envelope(env)
  assert envelope.job_id is None
  assert envelope.run_job_id == envelope.task_id == "bg_0"
  assert _read_manifest(tmp_path)["job_id"] is None
  assert _registry(tmp_path)._tasks["bg_0"].job_id is None


def test_a_resumed_successor_inherits_its_predecessors_job_identity(
  monkeypatch,
  tmp_path,
) -> None:
  _write_manifest(
    tmp_path, control_run_id="run-source", state="interrupted", job_id=_JOB_ID,
  )
  registry, spawned, launch = _resume_for_approval(
    monkeypatch, tmp_path, continuation=None,
  )
  asyncio.run(launch())

  predecessor, successor = registry._tasks["bg_0"], registry._tasks["bg_1"]
  assert predecessor.job_id == successor.job_id == _JOB_ID
  assert _launched_envelope(spawned[0]).run_job_id == _JOB_ID
  assert _read_manifest(tmp_path, "bg_1")["job_id"] == _JOB_ID
  owner = successor.owner_user_id
  assert owner is not None
  assert registry.runs_for_job(_JOB_ID, owner) == [successor, predecessor]


@pytest.mark.parametrize("job_id", ["bg_9", "job_" + "A" * 32, ""])
def test_a_manifest_with_a_job_id_off_the_grammar_is_not_rehydrated(
  tmp_path,
  job_id: str,
) -> None:
  _write_manifest(tmp_path, job_id=job_id)
  assert "bg_0" not in _registry(tmp_path)._tasks


_OBJECTIVE = "Job job_1, brief revision 1, for the analyst.\nScope: build the model."


def test_a_skill_launch_signs_persists_and_reads_back_its_objective(
  monkeypatch,
  tmp_path,
) -> None:
  env = asyncio.run(_start_and_capture_env(
    monkeypatch, tmp_path, start_overrides={
      "mode": "skill", "task": None, "skill": "risk.scan",
      "context": "Ticker: MSFT", "objective": _OBJECTIVE,
    },
  ))

  assert _launched_workload(env).objective == _OBJECTIVE
  manifest = _read_manifest(tmp_path)
  assert manifest["objective"] == _OBJECTIVE
  # The direct path repeats signed text on argv, objective after context.
  cmd = manifest["cmd"]
  assert cmd[cmd.index("--context"):] == [
    "--context", "Ticker: MSFT", "--objective", _OBJECTIVE,
  ]
  assert _registry(tmp_path)._tasks["bg_0"].objective == _OBJECTIVE


def test_a_launch_without_an_objective_persists_none(
  monkeypatch,
  tmp_path,
) -> None:
  env = asyncio.run(_start_and_capture_env(
    monkeypatch, tmp_path, start_overrides={
      "mode": "skill", "task": None, "skill": "risk.scan",
    },
  ))

  assert _launched_workload(env).objective is None
  manifest = _read_manifest(tmp_path)
  assert manifest["objective"] is None
  assert "--objective" not in manifest["cmd"]
  assert _registry(tmp_path)._tasks["bg_0"].objective is None


def test_a_successor_inherits_its_predecessors_objective(
  monkeypatch,
  tmp_path,
) -> None:
  _write_manifest(
    tmp_path, control_run_id="run-source", state="interrupted",
    mode="skill", task=None, skill="risk.scan", objective=_OBJECTIVE,
  )
  registry, spawned, _launch = _resume_for_approval(
    monkeypatch, tmp_path, continuation=None,
  )

  async def launch() -> None:
    # Both successor paths (an approval vote and an owner resume) start the
    # successor with resumed_from and no objective of their own.
    payload = await registry.start(
      role="owner", profile="analyst", mode="skill", skill="risk.scan",
      user_id=USER_ID, user_email=USER_EMAIL, resumed_from="run-source",
    )
    await registry.wait(payload["task_id"], timeout_sec=1)

  asyncio.run(launch())

  predecessor, successor = registry._tasks["bg_0"], registry._tasks["bg_1"]
  assert predecessor.objective == successor.objective == _OBJECTIVE
  assert _launched_workload(spawned[0]).objective == _OBJECTIVE
  assert _read_manifest(tmp_path, "bg_1")["objective"] == _OBJECTIVE


_TOOL_RULES = {
  "version": 1,
  "rules": [{"when": {"run_kind": "skill_run"}, "groups": {"fred-mcp": "off"}}],
}


def _tool_rules_document(raw: object = _TOOL_RULES):
  from agent_gateway.tool_availability import parse_tool_rules_document

  return parse_tool_rules_document(raw, source="test")


def test_a_launch_persists_its_tool_rules_outside_the_signed_envelope_and_reads_them_back(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway.autonomous_launch_envelope import AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV

  env = asyncio.run(_start_and_capture_env(
    monkeypatch, tmp_path, start_overrides={
      "mode": "skill", "task": None, "skill": "risk.scan", "tool_rules": _tool_rules_document(),
    },
  ))

  assert _read_manifest(tmp_path)["launch_tool_rules"] == _TOOL_RULES
  # Nothing the child reads carries the rules: the signed bytes are a no-rules launch's.
  assert "fred-mcp" not in Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8")
  # A restart reads the stored document back as an equal typed value.
  assert _registry(tmp_path)._tasks["bg_0"].launch_tool_rules == _tool_rules_document()


def test_a_stored_document_written_in_any_key_order_reads_back_as_an_equal_value(tmp_path) -> None:
  written = {
    "version": 1,
    "rules": [
      {"groups": {"fred-mcp": "on_demand", "edgar": "shown"}},
      {"when": {"skill": "risk.scan", "agent_type": "analyst"}, "groups": {"fred-mcp": "off"}},
    ],
  }
  _write_manifest(tmp_path, mode="skill", task=None, skill="risk.scan", launch_tool_rules=written)

  rehydrated = _registry(tmp_path)._tasks["bg_0"].launch_tool_rules

  assert rehydrated is not None
  assert rehydrated == _tool_rules_document(written) == _tool_rules_document(rehydrated.to_json())


@pytest.mark.parametrize(
  "stored",
  [
    {"version": 2, "rules": []},
    {"version": 1, "rules": [{"groups": {}}]},
    {"version": 1, "rules": [{"groups": {"fred-mcp": "hidden"}}]},
    ["not", "a", "document"],
  ],
)
def test_a_manifest_whose_tool_rules_do_not_parse_is_not_rehydrated(
  tmp_path,
  stored: object,
) -> None:
  _write_manifest(tmp_path, mode="skill", task=None, skill="risk.scan", launch_tool_rules=stored)
  assert "bg_0" not in _registry(tmp_path)._tasks


def test_a_successor_carries_its_sources_tool_rules_and_refuses_its_own(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway.tool_availability import ToolRulesDocument

  _write_manifest(
    tmp_path, control_run_id="run-source", state="interrupted",
    mode="skill", task=None, skill="risk.scan", launch_tool_rules=_TOOL_RULES,
  )
  registry, _spawned, _launch = _resume_for_approval(
    monkeypatch, tmp_path, continuation=None,
  )

  async def start_successor(
    tool_rules: ToolRulesDocument | None = None,
  ) -> dict[str, object]:
    return await registry.start(
      role="owner", profile="analyst", mode="skill", skill="risk.scan",
      user_id=USER_ID, user_email=USER_EMAIL, resumed_from="run-source",
      tool_rules=tool_rules,
    )

  async def launch() -> str:
    with pytest.raises(ValueError):
      await start_successor(tool_rules=ToolRulesDocument())
    payload = await start_successor()
    await registry.wait(str(payload["task_id"]), timeout_sec=1)
    return str(payload["task_id"])

  successor_id = asyncio.run(launch())

  assert registry._tasks[successor_id].launch_tool_rules == _tool_rules_document()
  assert _read_manifest(tmp_path, successor_id)["launch_tool_rules"] == _TOOL_RULES


_TOOL_ANSWER = {
  "available": ["docs_fetch", "late_tool"],
  "shown": ["docs_fetch"],
  "on_demand": {"late-pack": ["late_tool"]},
  "not_here": [],
  "connect": [],
  "overrides": [],
  "defaults_version": 1,
  "defaults_hash": "h",
  "situation": {
    "agent_type": "analyst", "surface": "web", "run_kind": "chat_turn",
    "model_route": None, "tenant": None, "skills": [],
  },
}


def test_a_successor_carries_its_sources_tool_answer_and_its_manifest_keeps_it(
  monkeypatch,
  tmp_path,
) -> None:
  _write_manifest(
    tmp_path, control_run_id="run-source", state="interrupted",
    mode="skill", task=None, skill="risk.scan", launch_tool_answer=_TOOL_ANSWER,
  )
  registry, _spawned, _launch = _resume_for_approval(
    monkeypatch, tmp_path, continuation=None,
  )

  async def launch() -> str:
    payload = await registry.start(
      role="owner", profile="analyst", mode="skill", skill="risk.scan",
      user_id=USER_ID, user_email=USER_EMAIL, resumed_from="run-source",
    )
    await registry.wait(str(payload["task_id"]), timeout_sec=1)
    return str(payload["task_id"])

  successor_id = asyncio.run(launch())

  from agent_gateway.tool_availability import ToolAnswer, parse_tool_answer_record

  # Read back as a typed answer, and written again as the record it was read from.
  carried = registry._tasks[successor_id].launch_tool_answer
  assert isinstance(carried, ToolAnswer)
  assert carried == parse_tool_answer_record(_TOOL_ANSWER, source="test")
  assert carried.shown == ("docs_fetch",)
  assert carried.on_demand == {"late-pack": ("late_tool",)}
  assert _read_manifest(tmp_path, successor_id)["launch_tool_answer"] == _TOOL_ANSWER


@pytest.mark.asyncio
async def test_an_answerless_unadmitted_approval_continuation_fails_and_publishes_its_source(
  monkeypatch, tmp_path,
) -> None:
  from agent_gateway.approval_policy import (
    ApprovalVote, RunContext, build_approval_request, new_approval_id, utc_now,
  )
  from agent_gateway.approval_store import SQLiteApprovalStore
  from agent_gateway.registry_scope import NoRegistryScope
  from agent_gateway.tool_policy_registry import PreparedToolCall

  _write_manifest(
    tmp_path, control_run_id="run-source", state="awaiting_approval",
    mode="task", task="resume", skill=None,
  )
  registry = _registry(tmp_path)
  source = registry._tasks["bg_0"]
  assert source.admitted_context is None and source.launch_tool_answer is None
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  registry._approval_store = store
  bus = ManifestObservingEventBus(tmp_path)
  registry.set_user_event_bus(bus)
  request = await store.create(build_approval_request(
    tool_call_id="call-original", tool_name="native_write", tool_class="state_write",
    tool_args_redacted={}, args_hash="args-hash", state="pending_user",
    run_context=RunContext(
      user_id=USER_ID, request_id=source.control_run_id,
      session_id=source.task_id, run_id=source.control_run_id, channel="cli",
      registry_scope=NoRegistryScope(),
    ),
  ))
  await store.record_executable_binding(
    approval_id=request.approval_id, job_id=source.task_id,
    tool_call_id=request.tool_call_id, nonce="nonce-1", tenant_storage_id=USER_ID,
    tool_name=request.tool_name, prepared_call=PreparedToolCall({}),
    dispatch_context={"call_index": 0, "registry_scope": {"scope_type": "none"}},
    credential_generation_ref=None,
  )
  await store.record_vote(request.approval_id, ApprovalVote(
    vote_id=new_approval_id(), approval_id=request.approval_id,
    decider_id=USER_ID, decider_role="owner", decision="approved",
    decision_reason="Reviewed", decided_at=utc_now(),
    caller_kind="human", decider_signed_in=True,
  ))
  source.approval_continuation = {
    "approval_id": request.approval_id,
    "session_log_path": str(tmp_path / "session.jsonl"), "pack_cursor": None,
  }

  outcome = await registry.continue_approval(
    approval_id=request.approval_id, tenant_storage_id=USER_ID,
  )

  assert outcome is not None and outcome.status == "not_restorable"
  assert outcome.refusal is not None
  assert outcome.refusal.reason_code == "tool_answer_unpinned"
  located = await store.locate_request(
    approval_id=request.approval_id, tenant_storage_id=USER_ID,
  )
  assert located is not None
  assert located.continuation_refusal == {
    "reason_code": "tool_answer_unpinned",
    "message": outcome.refusal.message,
    "resolvable_by_retry": False,
  }
  assert source.state == "failed"
  assert source.error is not None and "tool_answer_unpinned" in source.error
  assert source.completed_at is not None
  manifest = _read_manifest(tmp_path)
  assert manifest["state"] == "failed" and manifest["error"] == source.error
  assert bus.terminal_manifest_states == ["failed"]
  assert bus.cleanup_manifest_states == ["failed"]
  assert len(registry._tasks) == 1 and source.resumed_as == []


@pytest.mark.parametrize(
  "stored",
  [
    ["not", "a", "record"],
    {**_TOOL_ANSWER, "shown": "docs_fetch"},
    {**_TOOL_ANSWER, "available": ["docs_fetch", 7]},
    {**_TOOL_ANSWER, "on_demand": {"late-pack": "late_tool"}},
    {**_TOOL_ANSWER, "defaults_version": "1"},
    {**_TOOL_ANSWER, "defaults_version": True},
    {**_TOOL_ANSWER, "extra": 1},
    {key: value for key, value in _TOOL_ANSWER.items() if key != "defaults_hash"},
    {**_TOOL_ANSWER, "not_here": [{"tool": "t", "reason": "bored", "detail": "", "layer": None, "essential": False}]},
    {**_TOOL_ANSWER, "overrides": [{"group": "g", "state": "hidden", "layer": "user"}]},
  ],
)
def test_a_manifest_whose_tool_answer_does_not_parse_is_not_rehydrated(
  tmp_path,
  stored: object,
) -> None:
  _write_manifest(tmp_path, mode="skill", task=None, skill="risk.scan", launch_tool_answer=stored)
  assert "bg_0" not in _registry(tmp_path)._tasks


def test_a_stored_tool_answer_reads_back_as_the_answer_it_was_written_from() -> None:
  from agent_gateway.tool_availability import (
    GroupOverride,
    NotHere,
    ToolAnswer,
    ToolAnswerSituation,
    parse_tool_answer_record,
    tool_answer_record,
  )

  answer = ToolAnswer(
    available=frozenset({"a", "b"}),
    shown=("a",),
    on_demand={"pack": ("b",)},
    not_here=(NotHere(tool="c", reason="setting", detail="off", layer="user", essential=True),),
    connect=("srv",),
    overrides=(GroupOverride(group="pack", state="on_demand", layer="launch"),),
    defaults_version=3,
    defaults_hash="h",
    situation=ToolAnswerSituation(agent_type="analyst", surface="web", run_kind="chat_turn"),
  )
  assert parse_tool_answer_record(tool_answer_record(answer), source="test") == answer


@pytest.mark.parametrize("objective", ["", " padded ", "a\x00b", 7])
def test_a_manifest_with_a_malformed_objective_is_not_rehydrated(
  tmp_path,
  objective: object,
) -> None:
  _write_manifest(tmp_path, mode="skill", task=None, skill="risk.scan", objective=objective)
  assert "bg_0" not in _registry(tmp_path)._tasks


def _control_session():
  from agent_gateway.session import GatewaySession

  return GatewaySession(
    session_id="control-session",
    api_key_hash="test",
    created_at=1,
    expires_at=2,
    user_id=USER_ID,
    owner_user_id=USER_ID,
    role="owner",
    tenant_id=TENANT_ID,
    channel="cli",
    kind="control",
  )


def _dispatch(registry, *, job_id: str | None, tmp_path: Path):
  from types import SimpleNamespace

  from agent_gateway.approval_store import SQLiteApprovalStore
  from agent_gateway.control_plane.runs_helpers import (
    AutonomousDispatchRequest,
    dispatch_autonomous_run,
  )

  ledger = tmp_path / "ledger"
  ledger.mkdir(mode=0o700, exist_ok=True)
  os.chmod(ledger, 0o700)
  app_state = SimpleNamespace(
    user_event_bus=None,
    gateway_approval_store=SQLiteApprovalStore(ledger / "approvals.db"),
  )

  return dispatch_autonomous_run(
    registry,
    _control_session(),
    app_state,
    AutonomousDispatchRequest.model_validate({
      "kind": "autonomous", "profile": "analyst", "mode": "task", "task": "summarize",
    }),
    channel=None,
    job_id=job_id,
  )


class _StartObserved(Exception):
  pass


def test_dispatch_launches_the_run_for_its_job_and_roots_it_at_that_job(
  monkeypatch,
  tmp_path,
) -> None:
  registry = _registry(tmp_path)
  started: list[dict] = []

  async def observe_start(**kwargs):
    started.append(kwargs)
    raise _StartObserved()

  monkeypatch.setattr(registry, "start", observe_start)
  for job_id in (_JOB_ID, None):
    with pytest.raises(_StartObserved):
      asyncio.run(_dispatch(registry, job_id=job_id, tmp_path=tmp_path))

  job_launch, plain_launch = started
  assert job_launch["job_id"] == _JOB_ID
  assert job_launch["parent"].job_id == _JOB_ID
  # No job: the dispatch root stays the launching session's own, as before.
  assert plain_launch["job_id"] is None
  assert plain_launch["parent"].job_id == "control-session"


@pytest.mark.parametrize("job_id", ["bg_7", "job_" + "A" * 32, "job_", ""])
def test_dispatch_refuses_a_job_id_off_the_grammar_before_anything_starts(
  monkeypatch,
  tmp_path,
  job_id: str,
) -> None:
  from agent_gateway import autonomous_runner
  from agent_gateway.control_plane.runs_helpers import InvalidJobId

  spawned: list[object] = []

  async def fake_exec(*args, **kwargs):
    spawned.append(args)
    return FakeProcess()

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  registry = _registry(tmp_path)

  with pytest.raises(InvalidJobId) as raised:
    asyncio.run(_dispatch(registry, job_id=job_id, tmp_path=tmp_path))

  assert raised.value.code == "invalid_job_id"
  assert raised.value.http_status == 422
  assert spawned == []
  assert registry._tasks == {}
  assert not any(tmp_path.glob("bg_*"))


def test_autonomous_start_signs_exact_session_authority_only(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway.autonomous_launch_envelope import (
    AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
    verify_autonomous_launch_envelope,
  )

  from agent_gateway.ttl_policy import AUTONOMOUS_SESSION_AUTHORITY_TTL

  resolver_calls: list[tuple[str, str]] = []

  def ttl_resolver(subject: str, ttl_name: str) -> int:
    resolver_calls.append((subject, ttl_name))
    return 7200

  monkeypatch.setenv(
    "AGENT_AUTONOMOUS_GATEWAY_SESSION_ID",
    "ambient-session",
  )
  monkeypatch.setenv(
    "AGENT_AUTONOMOUS_DISPATCH_SCOPE_JSON",
    '{"kind":"portfolio"}',
  )
  env = asyncio.run(
    _start_and_capture_env(monkeypatch, tmp_path, ttl_resolver=ttl_resolver)
  )

  assert "AGENT_AUTONOMOUS_GATEWAY_SESSION_ID" not in env
  assert "AGENT_AUTONOMOUS_DISPATCH_SCOPE_JSON" not in env
  envelope = verify_autonomous_launch_envelope(
    HMAC_KEY,
    Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
  )
  authority = envelope.session_authority.ordinary_authority
  assert authority is not None
  assert authority.session_id == "bg_0"
  assert authority.tenant_id == TENANT_ID
  assert authority.user_id == USER_ID
  assert authority.owner_user_id == USER_ID
  assert authority.channel == "cli"
  assert authority.expires_at - authority.created_at == 7200
  assert resolver_calls == [(USER_ID, AUTONOMOUS_SESSION_AUTHORITY_TTL)]
  assert authority.credential_handle == _test_service_credential_handle()


@pytest.mark.parametrize(
  ("capabilities", "sealed"),
  [
    (["team_workspace_write", "enrolled_idea_workbench_write"], ("enrolled_idea_workbench_write", "team_workspace_write")),
    (None, ()),
  ],
)
def test_autonomous_start_seals_the_launching_sessions_capabilities(
  monkeypatch,
  tmp_path,
  capabilities,
  sealed,
) -> None:
  """The capabilities parent admission read at start() reach the child's sealed session:
  an enrolled invite admitted into a child holds, there, what admission checked."""
  from agent_gateway.autonomous_launch_envelope import (
    AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
    verify_autonomous_launch_envelope,
  )

  env = asyncio.run(_start_and_capture_env(
    monkeypatch, tmp_path, start_overrides={"capabilities": capabilities},
  ))
  authority = verify_autonomous_launch_envelope(
    HMAC_KEY,
    Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
  ).session_authority
  assert authority.ordinary_authority.capabilities == sealed
  assert authority.to_gateway_session().capabilities == frozenset(sealed)


def test_autonomous_approval_continuation_seals_the_capabilities_it_is_started_with(
  monkeypatch,
  tmp_path,
) -> None:
  """A resumed launch is sealed with the capabilities its caller names, in the
  successor's record and its signed envelope alike."""
  from agent_gateway.autonomous_launch_envelope import (
    AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
    verify_autonomous_launch_envelope,
  )
  from agent_gateway.control_plane import autonomous_approval_delivery

  async def claim(*, store, continuation, claim_token):
    _ = store, continuation

  monkeypatch.setattr(
    autonomous_approval_delivery, "claim_continued_executable_attempt", claim,
  )
  _write_manifest(
    tmp_path, control_run_id="run-source", state="interrupted",
    launch_tool_answer=_TOOL_ANSWER,
  )
  env = asyncio.run(_start_and_capture_env(
    monkeypatch, tmp_path,
    start_overrides={
      "resumed_from": "run-source",
      "approval_continuation": dict(_APPROVED_CONTINUATION),
      "capabilities": frozenset({"enrolled_idea_workbench_write"}),
    },
  ))
  authority = verify_autonomous_launch_envelope(
    HMAC_KEY,
    Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
  ).session_authority
  assert authority.ordinary_authority.capabilities == ("enrolled_idea_workbench_write",)
  assert authority.to_gateway_session().capabilities == frozenset(
    {"enrolled_idea_workbench_write"}
  )


def test_autonomous_session_authority_ttl_observes_each_owner(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway.autonomous_launch_envelope import (
    AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
    verify_autonomous_launch_envelope,
  )
  from agent_gateway.ttl_policy import AUTONOMOUS_SESSION_AUTHORITY_TTL

  resolver_calls: list[tuple[str, str]] = []
  entitlements = {"alice": 1800, "bob": 3600}

  def ttl_resolver(subject: str, ttl_name: str) -> int | None:
    resolver_calls.append((subject, ttl_name))
    return entitlements.get(subject)

  for owner, expected_ttl in entitlements.items():
    env = asyncio.run(
      _start_and_capture_env(
        monkeypatch,
        tmp_path / owner,
        user_id=f"{owner}-raw",
        owner_user_id=owner,
        identity_resolver=None,
        mcp_user_key_lookup=fake_mcp_user_key_lookup,
        ttl_resolver=ttl_resolver,
      )
    )
    authority = verify_autonomous_launch_envelope(
      HMAC_KEY,
      Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
    ).session_authority.ordinary_authority
    assert authority is not None
    assert authority.user_id == owner
    assert authority.owner_user_id == owner
    assert authority.raw_user_id == f"{owner}-raw"
    assert authority.expires_at - authority.created_at == expected_ttl

  assert resolver_calls == [
    ("alice", AUTONOMOUS_SESSION_AUTHORITY_TTL),
    ("bob", AUTONOMOUS_SESSION_AUTHORITY_TTL),
  ]


@pytest.mark.parametrize("configured_resolver", [False, True])
def test_autonomous_session_authority_ttl_none_keeps_default(
  monkeypatch,
  tmp_path,
  configured_resolver,
) -> None:
  from agent_gateway.autonomous_launch_envelope import (
    AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
    verify_autonomous_launch_envelope,
  )
  from agent_gateway.ttl_policy import AUTONOMOUS_SESSION_AUTHORITY_TTL

  resolver_calls: list[tuple[str, str]] = []

  def ttl_resolver(subject: str, ttl_name: str) -> None:
    resolver_calls.append((subject, ttl_name))
    return None

  env = asyncio.run(
    _start_and_capture_env(
      monkeypatch,
      tmp_path,
      ttl_resolver=ttl_resolver if configured_resolver else None,
    )
  )
  authority = verify_autonomous_launch_envelope(
    HMAC_KEY,
    Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
  ).session_authority.ordinary_authority
  assert authority is not None
  assert authority.user_id == USER_ID
  assert authority.owner_user_id == USER_ID
  assert authority.expires_at - authority.created_at == 86400
  assert resolver_calls == (
    [(USER_ID, AUTONOMOUS_SESSION_AUTHORITY_TTL)]
    if configured_resolver
    else []
  )


@pytest.mark.parametrize(
  ("start_overrides", "expected_workload"),
  [
    (
      {"mode": "once", "task": None},
      {
        "profile": "analyst",
        "mode": "run_once",
        "task": None,
        "skill": None,
        "pack": None,
        "context": None,
        "ticker": None,
        "research_file_id": None,
        "dev_mode": False,
        "deliver": True,
      },
    ),
    (
      {"mode": "task", "task": "  investigate variance  "},
      {
        "profile": "analyst",
        "mode": "task",
        "task": "investigate variance",
        "skill": None,
        "pack": None,
        "context": None,
        "ticker": None,
        "research_file_id": None,
        "dev_mode": False,
        "deliver": True,
      },
    ),
    (
      {"mode": "pack", "task": None, "pack": "  daily-risk  "},
      {
        "profile": "analyst",
        "mode": "pack",
        "task": None,
        "skill": None,
        "pack": "daily-risk",
        "context": None,
        "ticker": None,
        "research_file_id": None,
        "dev_mode": False,
        "deliver": True,
      },
    ),
    (
      {
        "mode": "skill",
        "task": None,
        "skill": "  earnings-review  ",
        "context": "  compare guidance  ",
        "ticker": " msft ",
        "deliver": False,
      },
      {
        "profile": "analyst",
        "mode": "skill",
        "task": None,
        "skill": "earnings-review",
        "pack": None,
        "context": "compare guidance",
        "ticker": "MSFT",
        "research_file_id": None,
        "dev_mode": False,
        "deliver": False,
      },
    ),
  ],
)
def test_autonomous_start_signs_exact_executable_workload(
  monkeypatch,
  tmp_path,
  start_overrides,
  expected_workload,
) -> None:
  from agent_gateway.autonomous_launch_envelope import (
    AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
    verify_autonomous_launch_envelope,
  )

  env = asyncio.run(
    _start_and_capture_env(
      monkeypatch,
      tmp_path,
      start_overrides=start_overrides,
    )
  )
  envelope = verify_autonomous_launch_envelope(
    HMAC_KEY,
    Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
  )

  workload_receipt = envelope.workload.receipt()
  session_log_authority = workload_receipt.pop(
    "session_log_authority"
  )
  admitted_limits = workload_receipt.pop(
    "admitted_skill_execution_limits"
  )
  assert workload_receipt.pop("approval_continuation") is None
  assert workload_receipt.pop("input_continuation") is None
  assert workload_receipt.pop("approval_settings") == {
    "approval_policy": "approve_all",
  }
  assert workload_receipt == expected_workload
  assert admitted_limits == (
    {}
    if expected_workload["mode"] == "skill"
    else None
  )
  assert session_log_authority["layout"] == "v1"
  assert session_log_authority["base_path"] == env[
    "AGENT_SESSION_LOG_BASE_DIR"
  ]


def test_autonomous_start_signs_dispatch_scope_without_unsigned_copy(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway.autonomous_launch_envelope import (
    AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
    verify_autonomous_launch_envelope,
  )

  dispatch_scope = {
    "kind": "portfolio",
    "source": "user_selected",
    "portfolio_name": "Core",
    "portfolio_id": "portfolio-1",
    "display_name": "Core Portfolio",
  }
  env = asyncio.run(
    _start_and_capture_env(
      monkeypatch,
      tmp_path,
      dispatch_scope=dispatch_scope,
    )
  )

  assert "AGENT_AUTONOMOUS_DISPATCH_SCOPE_JSON" not in env
  envelope = verify_autonomous_launch_envelope(
    HMAC_KEY,
    Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
  )
  assert envelope.session_authority.dispatch_scope is not None
  assert envelope.session_authority.dispatch_scope.receipt() == dispatch_scope


@pytest.mark.parametrize(
  (
    "tenant_id",
    "service_provider_handles",
    "binding_resolver",
    "expected_error",
  ),
  [
    (
      None,
      {"anthropic": _test_service_credential_handle()},
      _test_autonomous_capability_binding,
      "tenant_id is required",
    ),
    (
      TENANT_ID,
      {},
      None,
      "capability binding resolver is required",
    ),
  ],
)
def test_autonomous_start_refuses_missing_session_authority_source(
  monkeypatch,
  tmp_path,
  tenant_id,
  service_provider_handles,
  binding_resolver,
  expected_error,
) -> None:
  from agent_gateway import autonomous_runner
  from agent_gateway.autonomous_runner import AutonomousRegistry
  from agent_gateway.claim_signing_authority import (
    GatewayClaimSigningAuthority,
  )

  async def fake_exec(*_args, **_kwargs):
    raise AssertionError("authority validation must precede spawn")

  monkeypatch.setattr(
    autonomous_runner.asyncio,
    "create_subprocess_exec",
    fake_exec,
  )
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  registry = _launching_under(AutonomousRegistry(
    api_dir=tmp_path,
    tenant_id=tenant_id,
    python_executable="python3",
    log_dir=tmp_path,
    max_running=1,
    service_provider_handles=service_provider_handles,
    autonomous_capability_binding_resolver=binding_resolver,
    identity_resolver=fake_identity_resolver,
    mcp_user_key_lookup=fake_mcp_user_key_lookup,
    claim_signing_authority=GatewayClaimSigningAuthority(HMAC_KEY),
  ))

  with pytest.raises(RuntimeError, match=expected_error):
    asyncio.run(
      registry.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="summarize",
        user_id=USER_ID,
        user_email=USER_EMAIL,
      )
    )

  assert registry._tasks == {}
  assert registry._reserved_slots == 0
  assert not run_manifest_exists(tmp_path)


def test_autonomous_start_does_not_clobber_existing_run_files_after_restart(monkeypatch, tmp_path) -> None:
  from agent_gateway import autonomous_runner

  async def fake_exec(*args, **kwargs):
    _ = args, kwargs
    return FakeProcess()

  (tmp_path / "bg_0.log").write_text("stale log\n", encoding="utf-8")
  (tmp_path / "bg_0.events.jsonl").write_text('{"type":"stale"}\n', encoding="utf-8")
  (tmp_path / "bg_0.operator-messages.jsonl").write_text(
    '{"message_id":"stale","message":"old"}\n',
    encoding="utf-8",
  )
  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  registry = _registry(tmp_path)

  payload = asyncio.run(
    registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )
  )

  assert payload["task_id"] == "bg_1"
  assert (tmp_path / "bg_0.log").read_text(encoding="utf-8") == "stale log\n"
  assert (tmp_path / "bg_0.events.jsonl").read_text(encoding="utf-8") == '{"type":"stale"}\n'
  assert (tmp_path / "bg_0.operator-messages.jsonl").read_text(encoding="utf-8") == (
    '{"message_id":"stale","message":"old"}\n'
  )
  record = registry._tasks[payload["task_id"]]
  assert record.log_path.read_bytes() == b""
  assert record.events_path == tmp_path / f"{payload['task_id']}.events.jsonl"
  assert record.events_path is not None
  assert record.events_path.exists()
  assert stat.S_IMODE(record.events_path.stat().st_mode) == 0o600
  assert record.operator_inbox_path is not None
  assert record.operator_inbox_path.read_text(encoding="utf-8") == ""


def test_autonomous_seq_continues_past_legacy_run_files(monkeypatch, tmp_path) -> None:
  from agent_gateway import autonomous_runner

  async def fake_exec(*args, **kwargs):
    _ = args, kwargs
    return FakeProcess()

  (tmp_path / "bg_2.log").write_text("legacy log\n", encoding="utf-8")
  (tmp_path / "bg_7.events.jsonl").write_text("", encoding="utf-8")
  (tmp_path / "bg_9.operator-messages.jsonl").write_text("", encoding="utf-8")
  _write_manifest(tmp_path, "bg_11", manifest_version=1)
  (tmp_path / "bg_nope.log").write_text("", encoding="utf-8")
  (tmp_path / "not-bg_99.log").write_text("", encoding="utf-8")
  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  registry = _registry(tmp_path)

  payload = asyncio.run(
    registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )
  )

  assert payload["task_id"] == "bg_12"
  assert (tmp_path / "bg_9.operator-messages.jsonl").read_text(encoding="utf-8") == ""


def test_autonomous_registry_rehydrates_manifest_without_event_file_compatibility(
  tmp_path,
) -> None:
  _write_manifest(
    tmp_path,
    "bg_3",
    control_run_id="run-3",
    resumed_from="run-2",
    resumed_as=["run-4"],
    max_budget_usd=4.5,
    error="stale process error",
  )
  (tmp_path / "bg_3.events.jsonl").write_text(
    "\n".join(
      [
        '{"type":"text_delta","text":"hello","ts":101}',
        "not-json",
        '{"type":"skill_result_captured","skill_run_id":"skill-1","skill":"earnings-review","verdict_echo":{"verdict_token":"watch","confidence":"medium","one_line_summary":"Hold course"},"ts":102}',
        '{"type":"stream_complete","terminal_disposition":"completed","ts":103}',
      ]
    )
    + "\n",
    encoding="utf-8",
  )

  registry = _registry(tmp_path)

  assert registry._seq == 4
  record = registry._tasks["bg_3"]
  assert record.control_run_id == "run-3"
  assert record.user_id == USER_ID
  assert record.user_email == USER_EMAIL
  assert record.role == "owner"
  assert record.profile == "analyst"
  assert record.skill == "earnings-review"
  assert record.pack is None
  assert record.deliver is True
  assert record.ticker == "AAPL"
  assert record.channel == "tui"
  assert record.state == "completed"
  assert record.exit_code == 0
  assert record.error is None
  assert record.completed_at == 125.0
  assert not hasattr(record, "max_budget_usd")
  assert record.proc is None
  assert record.reaper_task is None
  assert record.event_channel is None
  assert record.event_channel_task is None
  assert record.log_handle is None
  assert record.event_lines == [
    {"type": "text_delta", "text": "hello", "ts": 101},
    {
      "type": "skill_result_captured",
      "skill_run_id": "skill-1",
      "skill": "earnings-review",
      "verdict_echo": {
        "verdict_token": "watch",
        "confidence": "medium",
        "one_line_summary": "Hold course",
      },
      "ts": 102,
    },
    {"type": "stream_complete", "terminal_disposition": "completed", "ts": 103},
  ]
  assert record.events_evidence_status == "partial_malformed"
  assert record.event_channel_records == []
  assert record.event_channel_stream is None
  assert record.events_path == tmp_path / "bg_3.events.jsonl"
  assert record.resumed_from == "run-2"
  assert list(record.resumed_as) == ["run-4"]

  record.resumed_as.append("run-5")
  rehydrated_manifest = _read_manifest(tmp_path, "bg_3")
  assert rehydrated_manifest["error"] is None
  assert rehydrated_manifest["resumed_as"] == ["run-4", "run-5"]
  assert rehydrated_manifest["events_path"] == str(tmp_path / "bg_3.events.jsonl")


@pytest.mark.parametrize(
  (
    "platform_name",
    "expected_backend",
    "expected_degraded",
  ),
  (
    ("linux", "landlock", False),
    ("darwin", "darwin-degraded", True),
  ),
)
def test_autonomous_manifest_names_platform_containment_expectation(
  monkeypatch,
  tmp_path,
  platform_name,
  expected_backend,
  expected_degraded,
) -> None:
  from agent_gateway import autonomous_runner_state

  _write_manifest(tmp_path)
  registry = _registry(tmp_path)
  record = registry._tasks["bg_0"]
  monkeypatch.setattr(
    autonomous_runner_state.sys,
    "platform",
    platform_name,
  )

  manifest = registry._manifest_payload(record)

  assert manifest["containment_expectation"] == {
    "platform": platform_name,
    "expected_backend": expected_backend,
    "expected_degraded": expected_degraded,
  }
  assert manifest["manifest_version"] == 8


def test_autonomous_v7_manifest_without_containment_expectation_loads(
  tmp_path,
) -> None:
  manifest = _write_manifest(tmp_path)
  assert "containment_expectation" not in manifest

  registry = _registry(tmp_path)

  assert registry._tasks["bg_0"].manifest_version == 8


@pytest.mark.parametrize("missing", ["skill_resume_allowed", "admitted_skill_execution_limits", "both"])
def test_missing_admission_facts_are_skipped_without_resolving_or_rewriting(tmp_path, missing) -> None:
  manifest = _write_manifest(tmp_path, skill="legacy-skill")
  for field in ("skill_resume_allowed", "admitted_skill_execution_limits"):
    if missing in {field, "both"}:
      manifest.pop(field)
  _replace_manifest_payload(tmp_path, manifest)
  calls = []
  registry = _registry(tmp_path, skill_resume_allowed_resolver=lambda skill: calls.append(skill) or True)
  assert registry._tasks == {}
  assert calls == []
  assert _read_manifest(tmp_path) == manifest
  assert _registry(tmp_path)._tasks == {}


@pytest.mark.parametrize(
  "value",
  [
    None,
    {"extra": 1},
  ],
)
def test_present_v7_skill_limits_are_strict_and_never_rederived(
  tmp_path,
  value,
) -> None:
  _write_manifest(
    tmp_path,
    admitted_skill_execution_limits=value,
  )

  registry = _registry(
    tmp_path,
    autonomous_skill_admission_policy_resolver=lambda skill_name: (
      _ for _ in ()
    ).throw(AssertionError("malformed present limits must not be rederived")),
  )

  assert registry._tasks == {}


@pytest.mark.parametrize(
  "value",
  [
    {},
    {"max_turns": None, "max_tokens": None},
    {"max_tokens": True},
    {"max_tokens": 0},
    {"max_tokens": None, "max_budget_usd": None},
  ],
)
def test_retired_skill_limit_keys_are_dropped_and_not_rederived(
  tmp_path,
  value,
) -> None:
  from agent_gateway.skill_limits import SkillExecutionLimits

  _write_manifest(
    tmp_path,
    admitted_skill_execution_limits=value,
  )

  registry = _registry(
    tmp_path,
    autonomous_skill_admission_policy_resolver=lambda skill_name: (
      _ for _ in ()
    ).throw(AssertionError("dropped limit keys must not be rederived")),
  )

  assert registry._tasks["bg_0"].admitted_skill_execution_limits == (
    SkillExecutionLimits()
  )


def test_a_non_skill_row_without_skill_execution_limits_is_skipped_and_left_unchanged(
  tmp_path,
) -> None:
  manifest = _write_manifest(
    tmp_path,
    mode="task",
    task="summarize",
    skill=None,
  )
  manifest.pop("admitted_skill_execution_limits")
  _replace_manifest_payload(tmp_path, manifest)

  registry = _registry(
    tmp_path,
    autonomous_skill_admission_policy_resolver=lambda skill_name: (
      _ for _ in ()
    ).throw(AssertionError("non-skill migration must not resolve source")),
  )

  assert registry._tasks == {}
  assert _read_manifest(tmp_path) == manifest




def test_a_non_skill_row_without_the_skill_resume_fact_is_skipped_and_left_unchanged(
  tmp_path,
) -> None:
  manifest = _write_manifest(
    tmp_path,
    mode="task",
    task="summarize",
    skill=None,
  )
  manifest.pop("skill_resume_allowed")
  _replace_manifest_payload(tmp_path, manifest)

  registry = _registry(
    tmp_path,
    skill_resume_allowed_resolver=lambda _skill: (_ for _ in ()).throw(
      AssertionError("non-skill migration must not resolve source")
    ),
  )

  assert registry._tasks == {}
  assert _read_manifest(tmp_path) == manifest


@pytest.mark.parametrize("value", [None, 0, 1, "true", [], {}])
def test_present_v7_skill_resume_fact_requires_exact_bool(
  tmp_path,
  value,
) -> None:
  _write_manifest(tmp_path, skill_resume_allowed=value)

  registry = _registry(
    tmp_path,
    skill_resume_allowed_resolver=lambda _skill: (_ for _ in ()).throw(
      AssertionError("present malformed fact must not be rederived")
    ),
  )

  assert registry._tasks == {}


def test_present_v7_non_skill_true_resume_fact_is_rejected(tmp_path) -> None:
  _write_manifest(
    tmp_path,
    mode="task",
    task="summarize",
    skill=None,
    skill_resume_allowed=True,
  )

  assert _registry(tmp_path)._tasks == {}




@pytest.mark.parametrize("state", ["completed", "running"])
def test_a_skill_row_without_its_admission_facts_is_skipped_unresolved_and_left_unchanged_whatever_its_lease(
  tmp_path,
  state,
) -> None:
  manifest = _write_manifest(
    tmp_path,
    skill="legacy-skill",
    state=state,
    exit_code=None if state == "running" else 0,
    completed_at=None if state == "running" else 125.0,
  )
  manifest.pop("skill_resume_allowed")
  manifest.pop("admitted_skill_execution_limits")
  old_bytes = _replace_manifest_payload(tmp_path, manifest)
  lease_fd = os.open(manifest["owner_lease_path"], os.O_RDONLY)
  fcntl.flock(lease_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
  calls: list[str] = []
  try:
    registry = _registry(
      tmp_path,
      skill_resume_allowed_resolver=lambda skill: calls.append(skill) or True,
    )
    assert registry._tasks == {}
  finally:
    os.close(lease_fd)

  assert calls == []
  assert _read_manifest(tmp_path) == old_bytes


def test_gateway_generic_admission_resolver_preserves_source_semantics(
  tmp_path,
) -> None:
  from agent_gateway.autonomous_capability_handoff import (
    AutonomousLaunchAdmissionRefused,
  )
  from agent_gateway.server import _generic_skill_admission_policy_resolver
  from agent_gateway.skill_limits import SkillExecutionLimits

  skills_dir = tmp_path / "skills"
  skills_dir.mkdir()
  (skills_dir / "read-only.md").write_text(
    """---
name: read-only
execution_class: node.implement
description: Read-only resumable work
resumable: true
mutation_mode: read_only
catalog: false
---
Resume the read-only work.
""",
    encoding="utf-8",
  )
  (skills_dir / "writer.md").write_text(
    """---
name: writer
execution_class: node.mutate
description: Writer work
resumable: true
mutation_mode: model_writer
---
Do writer work.
""",
    encoding="utf-8",
  )
  (skills_dir / "malformed.md").write_text(
    "---\nname: malformed\nexecution_class: node.implement\nresumable: []\n---\nMalformed policy.\n",
    encoding="utf-8",
  )
  resolver = _generic_skill_admission_policy_resolver(skills_dir)

  assert resolver("read-only").skill_resume_allowed is True
  assert resolver("read-only").execution_limits == (
    SkillExecutionLimits()
  )
  assert resolver("writer").skill_resume_allowed is False
  with pytest.raises(AutonomousLaunchAdmissionRefused) as missing:
    resolver("missing")
  assert missing.value.http_status == 422
  assert missing.value.payload()["code"] == "operation_unavailable"
  assert "Skill 'missing' not found" in missing.value.payload()["detail"]
  assert isinstance(missing.value.__cause__, FileNotFoundError)
  with pytest.raises(ValueError):
    resolver("malformed")


def test_effective_resume_projection_preserves_dynamic_narrowing_order(
  tmp_path,
) -> None:
  from agent_gateway.control_plane.runs_helpers import (
    _autonomous_task_resumable,
  )

  _write_manifest(
    tmp_path,
    state="interrupted",
    skill="frozen-skill",
    skill_resume_allowed=True,
  )
  record = _registry(tmp_path)._tasks["bg_0"]
  capability_bind = record.capability_bind
  assert _autonomous_task_resumable(record) is True

  record.capability_bind = None
  assert _autonomous_task_resumable(record) is False
  record.capability_bind = capability_bind
  record.mode = "task"
  assert _autonomous_task_resumable(record) is False
  record.mode = "skill"
  record.state = "running"
  assert _autonomous_task_resumable(record) is False
  record.state = "interrupted"
  record.skill_resume_allowed = False
  assert _autonomous_task_resumable(record) is False


@pytest.mark.parametrize(
  ("internal_state", "public_state", "resumable"),
  [
    ("blocked", "failed", True),
    ("failed", "failed", True),
    ("interrupted", "interrupted", True),
    ("budget_limited", "interrupted", True),
    ("killed", "cancelled", True),
    ("cancelled", "cancelled", True),
    ("paused", "paused", True),
    ("finished", "completed", False),
    ("completed", "completed", False),
    ("continued", "completed", False),
    ("awaiting_approval", "approval_pending", False),
    ("remediating", "running", False),
    ("running", "running", False),
  ],
)
def test_resume_eligibility_is_the_public_state_classification(
  tmp_path,
  internal_state,
  public_state,
  resumable,
) -> None:
  from agent_gateway.control_plane.runs_helpers import (
    _autonomous_run_from_task,
    _autonomous_task_resumable,
  )

  _write_manifest(
    tmp_path,
    state="interrupted",
    skill="frozen-skill",
    skill_resume_allowed=True,
  )
  registry = _registry(tmp_path)
  record = registry._tasks["bg_0"]
  record.state = internal_state

  run = _autonomous_run_from_task(record, registry=registry, pending_approval_refs=[])

  assert run.state == public_state
  assert _autonomous_task_resumable(record) is resumable
  assert run.resumable is resumable


def _pause_owner_session(owner_user_id: str = USER_ID):
  from agent_gateway.session import GatewaySession

  return GatewaySession(
    session_id="pause-control-session",
    api_key_hash="test",
    created_at=1,
    expires_at=2,
    user_id=owner_user_id,
    owner_user_id=owner_user_id,
    role="owner",
    tenant_id=TENANT_ID,
    channel="cli",
    kind="control",
  )


def _live_skill_run(tmp_path: Path, *, skill_resume_allowed: bool = True):
  """A rehydrated skill run put back to running on a live (fake) child."""
  _write_manifest(
    tmp_path,
    state="interrupted",
    skill="frozen-skill",
    skill_resume_allowed=skill_resume_allowed,
  )
  registry = _registry(tmp_path)
  record = registry._tasks["bg_0"]
  record.state = "running"
  record.proc = SlowFakeProcess()
  assert record.operator_inbox_path is not None
  assert record.operator_inbox_path.read_bytes() == b""
  return registry, record


def _inbox_lines(record) -> list[dict]:
  return [
    json.loads(line)
    for line in record.operator_inbox_path.read_text(encoding="utf-8").splitlines()
  ]


def test_pausable_is_the_owner_resume_capability_on_a_live_child(tmp_path) -> None:
  from agent_gateway.control_plane.runs_helpers import (
    _autonomous_run_from_task,
    autonomous_run_resumable,
  )

  registry, record = _live_skill_run(tmp_path)
  run = _autonomous_run_from_task(record, registry=registry, pending_approval_refs=[])
  assert run.state == "running"
  assert autonomous_run_resumable(record) is True
  assert run.pausable is True
  assert run.resumable is False

  record.skill_resume_allowed = False
  assert autonomous_run_resumable(record) is False
  assert _autonomous_run_from_task(record, registry=registry, pending_approval_refs=[]).pausable is False

  record.skill_resume_allowed = True
  record.state = "paused"
  paused = _autonomous_run_from_task(record, registry=registry, pending_approval_refs=[])
  assert paused.state == "paused"
  assert paused.pausable is False
  assert paused.resumable is True


def test_pause_appends_one_typed_inbox_record_beside_operator_messages(
  tmp_path,
) -> None:
  from types import SimpleNamespace

  from agent_gateway.autonomous_control_contract import (
    AUTONOMOUS_OPERATOR_PAUSE_RECORD_FIELDS,
  )
  from agent_gateway.control_plane.runs_helpers import pause_autonomous_run

  async def _case() -> None:
    registry, record = _live_skill_run(tmp_path)
    session = _pause_owner_session()
    first = await pause_autonomous_run(
      registry, session, SimpleNamespace(), record.control_run_id,
    )
    second = await pause_autonomous_run(
      registry, session, SimpleNamespace(), record.control_run_id,
    )
    assert first.state == second.state == "running"
    (pause,) = _inbox_lines(record)
    assert set(pause) == AUTONOMOUS_OPERATOR_PAUSE_RECORD_FIELDS
    assert pause["kind"] == "operator_pause"
    assert (
      pause["task_id"], pause["control_run_id"], pause["session_id"], pause["channel_id"],
    ) == (
      record.task_id, record.control_run_id, record.session_id, record.channel_id,
    )

    # A steer still lands beside the pause record, and the message lookup
    # that projects it reads past the pause line.
    delivery = await registry.send_operator_message(
      record.control_run_id,
      user_id=USER_ID,
      channel=record.channel,
      message="keep going",
      message_id="message-1",
    )
    assert delivery["delivery_status"] == "delivered"
    assert [line["kind"] for line in _inbox_lines(record)] == [
      "operator_pause",
      "operator_message",
    ]
    assert await registry.pause(record.task_id) == "duplicate"
    assert len(_inbox_lines(record)) == 2

  asyncio.run(_case())


def test_pause_refuses_a_run_the_owner_cannot_resume_and_sends_nothing(
  tmp_path,
) -> None:
  from types import SimpleNamespace

  from agent_gateway.control_plane.runs_helpers import (
    RunNotPausable,
    pause_autonomous_run,
  )

  async def _case() -> None:
    registry, record = _live_skill_run(tmp_path, skill_resume_allowed=False)
    with pytest.raises(RunNotPausable) as refused:
      await pause_autonomous_run(
        registry, _pause_owner_session(), SimpleNamespace(), record.control_run_id,
      )
    assert refused.value.code == "autonomous_run_not_resumable"
    assert refused.value.alternatives == ("cancel", "steer")
    assert refused.value.http_status == 409
    assert refused.value.to_detail()["alternatives"] == ["cancel", "steer"]
    assert record.operator_inbox_path is not None
    assert record.operator_inbox_path.read_bytes() == b""

  asyncio.run(_case())


@pytest.mark.parametrize(
  ("internal_state", "code", "alternatives"),
  [
    ("paused", None, None),
    ("interrupted", "autonomous_run_settled", ("resume",)),
    ("finished", "autonomous_run_settled", ()),
    ("awaiting_approval", "autonomous_run_not_running", ("cancel",)),
  ],
)
def test_pause_answers_what_is_true_of_a_run_that_is_not_running(
  tmp_path,
  internal_state: str,
  code: str | None,
  alternatives: tuple[str, ...] | None,
) -> None:
  from types import SimpleNamespace

  from agent_gateway.control_plane.runs_helpers import (
    RunNotPausable,
    pause_autonomous_run,
  )

  async def _case() -> None:
    registry, record = _live_skill_run(tmp_path)
    record.state = internal_state
    if code is None:
      run = await pause_autonomous_run(
        registry, _pause_owner_session(), SimpleNamespace(), record.control_run_id,
      )
      assert run.state == "paused"
    else:
      with pytest.raises(RunNotPausable) as refused:
        await pause_autonomous_run(
          registry, _pause_owner_session(), SimpleNamespace(), record.control_run_id,
        )
      assert refused.value.code == code
      assert refused.value.alternatives == alternatives
    assert record.operator_inbox_path is not None
    assert record.operator_inbox_path.read_bytes() == b""

  asyncio.run(_case())


def test_pause_of_another_owners_run_is_not_found(tmp_path) -> None:
  from types import SimpleNamespace

  from agent_gateway.control_plane.runs_helpers import (
    AutonomousRunNotFound,
    pause_autonomous_run,
  )

  async def _case() -> None:
    registry, record = _live_skill_run(tmp_path)
    with pytest.raises(AutonomousRunNotFound):
      await pause_autonomous_run(
        registry,
        _pause_owner_session(owner_user_id="someone-else"),
        SimpleNamespace(),
        record.control_run_id,
      )
    assert record.operator_inbox_path is not None
    assert record.operator_inbox_path.read_bytes() == b""

  asyncio.run(_case())

_OPERATOR_PAUSE_TERMINAL = {
  "type": "stream_complete",
  "terminal_disposition": "interrupted",
  "reason": "operator_pause",
}


def test_operator_pause_terminal_without_owner_pause_settles_interrupted(
  tmp_path,
) -> None:
  registry, record = _live_skill_run(tmp_path)
  assert record.pause_requested_at_ns is None
  record.event_channel_projected_events = [_OPERATOR_PAUSE_TERMINAL]
  record.state = "completed"
  record.exit_code = 0
  registry._apply_terminal_event_state(record)
  assert record.state == "interrupted"
  assert record.error == "operator_pause"
  assert record.terminal_reason is None


def test_operator_pause_terminal_after_pause_settles_paused(tmp_path) -> None:
  async def _case() -> None:
    registry, record = _live_skill_run(tmp_path)
    assert await registry.pause(record.task_id) == "requested"
    record.event_channel_projected_events = [_OPERATOR_PAUSE_TERMINAL]
    record.state = "completed"
    record.exit_code = 0
    registry._apply_terminal_event_state(record)
    assert record.state == "paused"
    assert record.error is None

  asyncio.run(_case())


def test_second_pause_after_child_terminal_is_duplicate_and_appends_nothing(
  tmp_path,
) -> None:
  async def _case() -> None:
    registry, record = _live_skill_run(tmp_path)
    assert await registry.pause(record.task_id) == "requested"
    record.event_lines = [_OPERATOR_PAUSE_TERMINAL]
    proc = record.proc
    assert isinstance(proc, SlowFakeProcess)
    proc.returncode = 0
    inbox_path = record.operator_inbox_path
    assert inbox_path is not None
    before = inbox_path.read_bytes()
    assert await registry.pause(record.task_id) == "duplicate"
    assert inbox_path.read_bytes() == before

  asyncio.run(_case())


def test_a_pause_whose_inbox_append_failed_records_no_intent_and_a_retry_appends(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner
  from agent_gateway.autonomous_control_files import AutonomousControlAppendError

  real_append = autonomous_runner._append_control_record
  failures = [AutonomousControlAppendError("disk full", stream_recovered=True)]

  def append_once_failing(record, *, endpoint, payload):
    if failures:
      raise failures.pop()
    real_append(record, endpoint=endpoint, payload=payload)

  monkeypatch.setattr(autonomous_runner, "_append_control_record", append_once_failing)

  async def _case() -> None:
    registry, record = _live_skill_run(tmp_path)
    with pytest.raises(AutonomousControlAppendError):
      await registry.pause(record.task_id)
    assert record.pause_requested_at_ns is None
    assert record.cancellation_requested is False
    assert await registry.pause(record.task_id) == "requested"
    assert record.pause_requested_at_ns is not None
    assert [line["kind"] for line in _inbox_lines(record)] == ["operator_pause"]

  asyncio.run(_case())


def test_pause_requested_at_ns_round_trips_and_a_malformed_value_skips_the_manifest(
  tmp_path,
) -> None:
  async def _case() -> int:
    registry, record = _live_skill_run(tmp_path)
    assert record.pause_requested_at_ns is None
    assert await registry.pause(record.task_id) == "requested"
    requested_at_ns = record.pause_requested_at_ns
    assert requested_at_ns is not None
    return requested_at_ns

  requested_at_ns = asyncio.run(_case())
  manifest = _read_manifest(tmp_path)
  assert manifest["pause_requested_at_ns"] == requested_at_ns
  assert type(requested_at_ns) is int and requested_at_ns > 0
  rehydrated = _registry(tmp_path)._tasks["bg_0"]
  assert rehydrated.pause_requested_at_ns == requested_at_ns

  stored = _read_manifest(tmp_path)
  stored["pause_requested_at_ns"] = True
  store_run_manifest(tmp_path, stored)
  assert _registry(tmp_path)._tasks == {}



@pytest.mark.parametrize("schedule_id", [None, "schedule-1"])
def test_initial_direct_and_scheduled_skill_starts_freeze_resolver_fact(
  monkeypatch,
  tmp_path,
  schedule_id,
) -> None:
  from agent_gateway import autonomous_runner
  from agent_gateway.skill_limits import (
    AutonomousSkillAdmissionPolicy,
    SkillExecutionLimits,
  )

  async def fake_exec(*_args, **_kwargs):
    return FakeProcess()

  calls: list[str] = []
  expected_limits = SkillExecutionLimits()
  monkeypatch.setattr(
    autonomous_runner.asyncio,
    "create_subprocess_exec",
    fake_exec,
  )
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  registry = _registry(
    tmp_path,
    autonomous_skill_admission_policy_resolver=lambda skill_name: (
      calls.append(skill_name)
      or AutonomousSkillAdmissionPolicy(True, expected_limits)
    ),
  )

  async def run_case() -> None:
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="skill",
      skill="frozen-skill",
      user_id=USER_ID,
      user_email=USER_EMAIL,
      schedule_id=schedule_id,
    )
    try:
      record = registry._tasks[payload["task_id"]]
      assert record.skill_resume_allowed is True
      assert record.admitted_skill_execution_limits == expected_limits
      assert _read_manifest(tmp_path, record.task_id)[
        "skill_resume_allowed"
      ] is True
      assert _read_manifest(tmp_path, record.task_id)[
        "admitted_skill_execution_limits"
      ] == {}
      assert record.capability_bind is not None
      assert record.capability_bind.run_mode == (
        "cron" if schedule_id is not None else "autonomous"
      )
    finally:
      await registry.cancel(payload["task_id"])
      await registry.shutdown(grace_sec=0.1)

  asyncio.run(run_case())
  assert calls == ["frozen-skill"]


def test_invalid_skill_launch_shape_fails_before_resume_policy_resolution(
  tmp_path,
) -> None:
  calls: list[str] = []
  registry = _registry(
    tmp_path,
    skill_resume_allowed_resolver=lambda skill: calls.append(skill) or True,
  )

  with pytest.raises(ValueError, match="mode='skill' does not accept task"):
    asyncio.run(
      registry.start(
        role="owner",
        profile="analyst",
        mode="skill",
        skill="frozen-skill",
        task="invalid extra task",
        user_id=USER_ID,
        user_email=USER_EMAIL,
      )
    )

  assert calls == []


def test_resumed_start_inherits_frozen_resume_fact_without_source_resolution(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner
  from agent_gateway.skill_limits import SkillExecutionLimits

  async def fake_exec(*_args, **_kwargs):
    return FakeProcess()

  _write_manifest(
    tmp_path,
    control_run_id="original-run",
    state="interrupted",
    skill="frozen-skill",
    skill_resume_allowed=True,
    admitted_skill_execution_limits={
      "max_turns": 20,
      "max_tokens": 32_000,
      "max_budget_usd": 20.0,
    },
  )
  monkeypatch.setattr(
    autonomous_runner.asyncio,
    "create_subprocess_exec",
    fake_exec,
  )
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  registry = _registry(
    tmp_path,
    skill_resume_allowed_resolver=lambda _skill: (_ for _ in ()).throw(
      AssertionError("resume must inherit rather than resolve current source")
    ),
  )

  async def run_case() -> None:
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="skill",
      skill="frozen-skill",
      user_id=USER_ID,
      user_email=USER_EMAIL,
      resumed_from="original-run",
    )
    try:
      resumed = registry._tasks[payload["task_id"]]
      assert resumed.skill_resume_allowed is True
      assert resumed.admitted_skill_execution_limits == (
        SkillExecutionLimits()
      )
      assert _read_manifest(tmp_path, resumed.task_id)[
        "skill_resume_allowed"
      ] is True
      assert _read_manifest(tmp_path, resumed.task_id)[
        "admitted_skill_execution_limits"
      ] == {}
    finally:
      await registry.cancel(payload["task_id"])
      await registry.shutdown(grace_sec=0.1)

  asyncio.run(run_case())


def test_autonomous_v7_manifest_round_trips_invite_role(tmp_path) -> None:
  _write_manifest(tmp_path, role="invite")

  registry = _registry(tmp_path)
  record = registry._tasks["bg_0"]

  assert record.role == "invite"
  assert registry._manifest_payload(record)["role"] == "invite"


@pytest.mark.parametrize("role", ["Owner", " owner ", "", None, True])
def test_autonomous_v7_manifest_rejects_malformed_role(tmp_path, role) -> None:
  _write_manifest(tmp_path, role=role)
  assert "bg_0" not in _registry(tmp_path)._tasks


def test_autonomous_v7_manifest_rejects_missing_role(tmp_path) -> None:
  manifest = _write_manifest(tmp_path)
  del manifest["role"]
  store_run_manifest(tmp_path, manifest)

  assert "bg_0" not in _registry(tmp_path)._tasks


@pytest.mark.parametrize(
  ("present", "claims_served", "expected"),
  [
    (True, 7, 7),
    (True, None, None),
    (False, None, None),
  ],
  ids=["count", "null", "absent"],
)
def test_rehydrated_manifest_carries_claims_served(
  tmp_path,
  present,
  claims_served,
  expected,
) -> None:
  if present:
    written = _write_manifest(tmp_path, claims_served=claims_served)
    assert written["claims_served"] == claims_served
  else:
    written = _write_manifest(tmp_path)
    assert "claims_served" not in written

  record = _registry(tmp_path)._tasks["bg_0"]
  assert record.claims_served == expected


def test_a_stored_manifest_still_carrying_session_log_authority_rehydrates(tmp_path) -> None:
  _write_manifest(
    tmp_path,
    session_log_authority={"layout": "v1", "base_path": str(tmp_path / "sessions")},
  )

  assert "bg_0" in _registry(tmp_path)._tasks


@pytest.mark.parametrize(
  "claims_served",
  ["many", True, -5, {"x": 1}, 1.5],
  ids=["string", "bool", "negative", "object", "float"],
)
def test_rehydration_skips_a_manifest_whose_claims_served_is_not_a_count(
  tmp_path,
  claims_served,
) -> None:
  _write_manifest(tmp_path, claims_served=claims_served)

  assert "bg_0" not in _registry(tmp_path)._tasks


@pytest.mark.parametrize(
  ("field_name", "field_value"),
  [
    ("pack", "unexpected-pack"),
    ("deliver", "true"),
  ],
)
def test_autonomous_registry_rejects_corrupt_v5_pack_deliver_contract(
  tmp_path,
  field_name,
  field_value,
) -> None:
  _write_manifest(tmp_path, **{field_name: field_value})

  registry = _registry(tmp_path)

  assert "bg_0" not in registry._tasks


@pytest.mark.parametrize("missing_field", ["pack", "deliver"])
def test_autonomous_registry_rejects_v5_manifest_missing_exact_launch_field(
  tmp_path,
  missing_field,
) -> None:
  manifest = _write_manifest(tmp_path)
  del manifest[missing_field]
  store_run_manifest(tmp_path, manifest)

  registry = _registry(tmp_path)

  assert "bg_0" not in registry._tasks


def test_autonomous_registry_rejects_v4_manifest_without_pack_deliver_contract(
  tmp_path,
) -> None:
  _write_manifest(tmp_path, manifest_version=4)

  registry = _registry(tmp_path)

  assert "bg_0" not in registry._tasks


def test_autonomous_registry_rejects_v1_slug_manifest(
  tmp_path,
) -> None:
  _write_manifest(
    tmp_path,
    "bg_4",
    control_run_id="run-4",
    user_id="henry",
    user_email="henry@example.com",
    manifest_version=1,
  )

  registry = _registry(tmp_path)

  assert "bg_4" not in registry._tasks
  assert _read_manifest(tmp_path, "bg_4")["manifest_version"] == 1


def test_autonomous_registry_rehydrates_blocked_as_terminal(tmp_path) -> None:
  _write_manifest(
    tmp_path,
    "bg_8",
    control_run_id="run-blocked",
    state="blocked",
    exit_code=0,
    error="same blocker exhausted",
    completed_at=200.0,
  )

  registry = _registry(tmp_path)

  record = registry._tasks["bg_8"]
  assert record.state == "blocked"
  assert record.error == "same blocker exhausted"
  assert record.completed_at == 200.0
  assert registry._terminal_state_for_record(record) == "blocked"


def test_manifest_records_tool_surface_the_child_declared_and_rehydrates_it(tmp_path) -> None:
  _write_manifest(tmp_path, "bg_8", state="blocked", exit_code=0, error="x", completed_at=200.0)
  registry = _registry(tmp_path)
  record = registry._tasks["bg_8"]
  assert record.tool_surface is None
  declared = {
    "type": "tool_surface_declared",
    "active_servers": ["portfolio-reads-mcp"],
    "allowed_mcp_tools_by_server": {"portfolio-reads-mcp": ["get_positions"]},
    "allowed_tools": ["get_positions", "web_search"],
    "visible_tool_count": 7,
  }

  registry._record_tool_surface(record, declared)
  registry._record_tool_surface(
    record,
    {**declared, "active_servers": [], "visible_tool_count": 1},
  )

  manifest = _read_manifest(tmp_path, "bg_8")
  assert manifest["active_servers"] == ["portfolio-reads-mcp"]
  assert manifest["allowed_mcp_tools_by_server"] == {
    "portfolio-reads-mcp": ["get_positions"]
  }
  assert manifest["allowed_tools"] == ["get_positions", "web_search"]
  assert manifest["visible_tool_count"] == 7
  assert "type" not in manifest

  rehydrated = _registry(tmp_path)._tasks["bg_8"]
  assert rehydrated.tool_surface == {
    key: declared[key]
    for key in (
      "active_servers",
      "allowed_mcp_tools_by_server",
      "allowed_tools",
      "visible_tool_count",
    )
  }


def test_manifest_records_union_of_pack_skill_tool_surfaces(tmp_path) -> None:
  _write_manifest(tmp_path, "bg_8", state="blocked", exit_code=0, error="x", completed_at=200.0)
  registry = _registry(tmp_path)
  record = registry._tasks["bg_8"]
  skill_a = {
    "type": "tool_surface_declared",
    "active_servers": ["s1"],
    "allowed_mcp_tools_by_server": {"s1": ["t1"]},
    "allowed_tools": ["t1"],
    "visible_tool_names": ["a", "b", "c"],
    "visible_tool_count": 3,
  }
  skill_b = {
    "type": "tool_surface_declared",
    "active_servers": ["s1", "s2"],
    "allowed_mcp_tools_by_server": {"s1": ["t1"], "s2": ["t2"]},
    "allowed_tools": ["t1", "t2"],
    "visible_tool_names": ["b", "c", "d", "e"],
    "visible_tool_count": 4,
  }

  registry._record_tool_surface(record, skill_a)
  registry._record_tool_surface(record, skill_b)
  registry._record_tool_surface(record, skill_b)

  manifest = _read_manifest(tmp_path, "bg_8")
  assert "s2" in manifest["active_servers"]
  assert manifest["active_servers"] == ["s1", "s2"]
  assert manifest["allowed_mcp_tools_by_server"] == {
    "s1": ["t1"],
    "s2": ["t2"],
  }
  assert "t2" in manifest["allowed_tools"]
  assert manifest["allowed_tools"] == ["t1", "t2"]
  assert manifest["visible_tool_names"] == ["a", "b", "c", "d", "e"]
  assert manifest["visible_tool_count"] == 5
  assert "type" not in manifest


def test_manifest_unions_disjoint_visible_tool_names(tmp_path) -> None:
  _write_manifest(tmp_path, "bg_8", state="blocked", exit_code=0, error="x", completed_at=200.0)
  registry = _registry(tmp_path)
  record = registry._tasks["bg_8"]
  skill_a = {
    "type": "tool_surface_declared",
    "active_servers": ["s1"],
    "visible_tool_names": ["a"],
    "visible_tool_count": 1,
  }
  skill_b = {
    "type": "tool_surface_declared",
    "active_servers": ["s1"],
    "visible_tool_names": ["b"],
    "visible_tool_count": 1,
  }

  registry._record_tool_surface(record, skill_a)
  registry._record_tool_surface(record, skill_b)

  manifest = _read_manifest(tmp_path, "bg_8")
  assert manifest["visible_tool_names"] == ["a", "b"]
  assert manifest["visible_tool_count"] == 2


def test_manifest_lists_on_demand_tools_apart_from_the_visible_ones(tmp_path) -> None:
  _write_manifest(tmp_path, "bg_8", state="blocked", exit_code=0, error="x", completed_at=200.0)
  registry = _registry(tmp_path)
  record = registry._tasks["bg_8"]
  first = {
    "type": "tool_surface_declared",
    "allowed_tools": ["a", "late_b", "late_c"],
    "on_demand_tools": ["late_c", "late_b"],
    "visible_tool_names": ["a"],
    "visible_tool_count": 1,
  }
  later = {
    "type": "tool_surface_declared",
    "allowed_tools": ["a", "late_d"],
    "on_demand_tools": ["late_d"],
    "visible_tool_names": ["a"],
    "visible_tool_count": 1,
  }

  registry._record_tool_surface(record, first)
  assert _read_manifest(tmp_path, "bg_8")["on_demand_tools"] == ["late_c", "late_b"]
  registry._record_tool_surface(record, later)

  manifest = _read_manifest(tmp_path, "bg_8")
  assert manifest["on_demand_tools"] == ["late_b", "late_c", "late_d"]
  assert manifest["visible_tool_names"] == ["a"]
  surface = _registry(tmp_path)._tasks["bg_8"].tool_surface
  assert surface is not None
  assert surface["on_demand_tools"] == [
    "late_b", "late_c", "late_d",
  ]


@pytest.mark.parametrize("legacy_first", [False, True])
def test_manifest_discards_visible_tool_names_after_legacy_declaration(tmp_path, legacy_first) -> None:
  _write_manifest(tmp_path, "bg_8", state="blocked", exit_code=0, error="x", completed_at=200.0)
  registry = _registry(tmp_path)
  record = registry._tasks["bg_8"]
  named_a = {"visible_tool_names": ["a"], "visible_tool_count": 1}
  legacy = {"visible_tool_count": 1}
  named_c = {"visible_tool_names": ["c"], "visible_tool_count": 1}
  declarations = [legacy, named_a, named_c] if legacy_first else [named_a, legacy, named_c]

  for declaration in declarations:
    registry._record_tool_surface(record, {"type": "tool_surface_declared", **declaration})

  assert record.tool_surface == {"visible_tool_count": 1}
  manifest = _read_manifest(tmp_path, "bg_8")
  assert manifest.get("visible_tool_names") is None
  assert manifest["visible_tool_count"] == 1
  assert _registry(tmp_path)._tasks["bg_8"].tool_surface == {"visible_tool_count": 1}


def test_manifest_omits_allowed_tools_when_a_pack_skill_declares_no_ceiling(tmp_path) -> None:
  _write_manifest(tmp_path, "bg_8", state="blocked", exit_code=0, error="x", completed_at=200.0)
  registry = _registry(tmp_path)
  record = registry._tasks["bg_8"]
  skill_a = {
    "type": "tool_surface_declared",
    "active_servers": ["s1"],
    "allowed_mcp_tools_by_server": {"s1": ["t1"]},
    "visible_tool_count": 3,
  }
  skill_b = {
    "type": "tool_surface_declared",
    "active_servers": ["s1", "s2"],
    "allowed_mcp_tools_by_server": {"s1": ["t1"], "s2": ["t2"]},
    "visible_tool_count": 5,
  }

  registry._record_tool_surface(record, skill_a)
  registry._record_tool_surface(record, skill_b)

  manifest = _read_manifest(tmp_path, "bg_8")
  assert "s2" in manifest["active_servers"]
  assert manifest["active_servers"] == ["s1", "s2"]
  assert manifest.get("allowed_tools") is None
  assert manifest.get("allowed_tools") != []
  assert "allowed_tools" not in (record.tool_surface or {})
  assert manifest["visible_tool_count"] == 5

def test_manifest_without_tool_surface_fields_rehydrates_with_none(tmp_path) -> None:
  _write_manifest(tmp_path, "bg_8", state="blocked", exit_code=0, error="x", completed_at=200.0)

  record = _registry(tmp_path)._tasks["bg_8"]

  assert record.tool_surface is None


@pytest.mark.parametrize("state", ["running", "approval_pending", "queued", "waiting", "remediating"])
def test_autonomous_registry_rehydrates_active_states_as_interrupted(
  monkeypatch,
  tmp_path,
  state,
) -> None:
  from agent_gateway import autonomous_runner

  _write_manifest(
    tmp_path,
    "bg_0",
    state=state,
    exit_code=None,
    error=None,
    completed_at=None,
    host_boot_id="boot-before-restart",
  )
  monkeypatch.setattr(autonomous_runner, "host_boot_id", lambda: "boot-after-restart")
  (tmp_path / "bg_0.events.jsonl").write_text(
    '{"type":"text_delta","text":"before restart","ts":456}\n',
    encoding="utf-8",
  )
  monkeypatch.setattr(autonomous_runner.time, "time", lambda: 789.25)

  registry = _registry(tmp_path)

  record = registry._tasks["bg_0"]
  assert record.state == "interrupted"
  assert record.exit_code is None
  assert record.error == "gateway restarted while run was active"
  assert record.completed_at == 456.0
  assert record.event_lines == [
    {"type": "text_delta", "text": "before restart", "ts": 456}
  ]
  manifest = _read_manifest(tmp_path)
  assert manifest["state"] == "interrupted"
  assert manifest["completed_at"] == 456.0
  assert manifest["error"] == "gateway restarted while run was active"


def test_autonomous_registry_rehydrates_active_state_without_event_timestamp_uses_rehydrate_time(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner

  _write_manifest(
    tmp_path,
    "bg_0",
    state="running",
    exit_code=None,
    error=None,
    completed_at=None,
    host_boot_id="boot-before-restart",
  )
  monkeypatch.setattr(autonomous_runner, "host_boot_id", lambda: "boot-after-restart")
  (tmp_path / "bg_0.events.jsonl").write_text(
    "\n".join(
      [
        '{"type":"text_delta","text":"before restart"}',
        '{"type":"tool_call_start","timestamp":"not-a-number"}',
      ]
    )
    + "\n",
    encoding="utf-8",
  )
  monkeypatch.setattr(autonomous_runner.time, "time", lambda: 789.25)

  registry = _registry(tmp_path)

  record = registry._tasks["bg_0"]
  assert record.state == "interrupted"
  assert record.exit_code is None
  assert record.error == "gateway restarted while run was active"
  assert record.completed_at == 789.25
  manifest = _read_manifest(tmp_path)
  assert manifest["state"] == "interrupted"
  assert manifest["completed_at"] == 789.25
  assert manifest["error"] == "gateway restarted while run was active"


def test_restart_resume_waits_for_prior_sentinel_owner_lease(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner

  manifest = _write_manifest(
    tmp_path,
    state="running",
    exit_code=None,
    error=None,
    completed_at=None,
  )
  lease_fd = os.open(manifest["owner_lease_path"], os.O_RDWR)
  fcntl.flock(lease_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
  registry = _registry(tmp_path)
  record = registry._tasks["bg_0"]

  assert record.state == "interrupted"
  assert _read_manifest(tmp_path)["state"] == "running"

  async def case() -> None:
    async def fake_exec(*_args, **_kwargs):
      return SlowFakeProcess()

    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)

    with pytest.raises(
      RuntimeError,
      match="prior autonomous run owner cleanup is still active",
    ):
      await registry.start(
        role=record.role,
        profile=record.profile,
        mode=record.mode,
        skill=record.skill,
        context=record.context,
        ticker=record.ticker,
        channel=record.channel,
        user_id=record.raw_user_id or record.user_id,
        user_email=record.user_email,
        owner_user_id=record.owner_user_id,
        resumed_from=record.control_run_id,
      )

    fcntl.flock(lease_fd, fcntl.LOCK_UN)
    os.close(lease_fd)
    payload = await registry.start(
      role=record.role,
      profile=record.profile,
      mode=record.mode,
      skill=record.skill,
      context=record.context,
      ticker=record.ticker,
      channel=record.channel,
      user_id=record.raw_user_id or record.user_id,
      user_email=record.user_email,
      owner_user_id=record.owner_user_id,
      resumed_from=record.control_run_id,
    )
    await registry.cancel(payload["task_id"])

  try:
    asyncio.run(case())
  finally:
    try:
      os.close(lease_fd)
    except OSError:
      pass


def test_autonomous_registry_reads_conventional_event_file(tmp_path, caplog) -> None:
  _write_manifest(tmp_path, "bg_0")
  (tmp_path / "bg_0.events.jsonl").write_text(
    "".join(f'{{"type":"event","idx":{idx},"ts":{idx}}}\n' for idx in range(5)),
    encoding="utf-8",
  )

  with caplog.at_level(logging.WARNING, logger="agent_gateway.autonomous_runner"):
    registry = _registry(tmp_path)

  record = registry._tasks["bg_0"]
  assert record.event_lines == [
    {"type": "event", "idx": idx, "ts": idx}
    for idx in range(5)
  ]
  assert record.events_evidence_status == "complete"
  assert "events file" not in caplog.text.lower()


def test_autonomous_registry_skips_corrupt_unknown_and_legacy_runs(tmp_path, caplog) -> None:
  (tmp_path / "bg_0.log").write_text("legacy only\n", encoding="utf-8")
  _write_manifest(tmp_path, "bg_1", role=None)
  _write_manifest(tmp_path, "bg_2", manifest_version=999)

  with caplog.at_level(logging.WARNING, logger="agent_gateway.autonomous_runner"):
    registry = _registry(tmp_path)

  assert registry._tasks == {}
  assert registry._seq == 3
  assert "Skipping autonomous manifest with unsupported version" in caplog.text


def test_autonomous_registry_names_a_declined_row_with_its_reason_and_leaves_the_row_in_the_store(
  tmp_path,
) -> None:
  from agent_gateway.autonomous_runner_state import DeclinedRun

  _write_manifest(tmp_path, "bg_0")
  _write_manifest(tmp_path, "bg_1", manifest_version=999)
  _write_manifest(tmp_path, "bg_2", role=None)
  first = _registry(tmp_path)
  stored_before = {task_id: first._run_store.row(task_id) for task_id in ("bg_1", "bg_2")}
  assert all(row is not None for row in stored_before.values())

  registry = _registry(tmp_path)

  assert set(registry._tasks) == {"bg_0"}
  assert registry._declined_runs == {
    "bg_1": DeclinedRun(
      task_id="bg_1",
      control_run_id="bg_1",
      owner_user_id=USER_ID,
      reason="autonomous manifest with unsupported version",
    ),
    "bg_2": DeclinedRun(
      task_id="bg_2",
      control_run_id="bg_2",
      owner_user_id=USER_ID,
      reason="autonomous manifest with invalid task invariants",
    ),
  }
  assert registry.declined_run_for_owner("bg_1", USER_ID) == registry._declined_runs["bg_1"]
  assert registry.declined_run_for_owner("bg_2", USER_ID) == registry._declined_runs["bg_2"]
  # Another owner's row, a registered run and an id no row carries are not declined rows.
  assert registry.declined_run_for_owner("bg_1", "someone-else") is None
  assert registry.declined_run_for_owner("bg_0", USER_ID) is None
  assert registry.declined_run_for_owner("bg_404", USER_ID) is None
  assert {task_id: registry._run_store.row(task_id) for task_id in stored_before} == stored_before

def test_a_row_with_a_malformed_identity_is_declined_alone_and_the_registry_still_starts(
  tmp_path,
) -> None:
  _write_manifest(tmp_path, "bg_0")
  _write_manifest(tmp_path, "bg_1", owner_user_id=["not", "an", "id"])
  _write_manifest(tmp_path, "bg_2", user_slug=1.5)
  # A row whose owner_user_id is null is owned by nobody: its user_id never stands in
  # for the owner (stored_run_owner).
  _write_manifest(tmp_path, "bg_3", owner_user_id=None, user_id=42, user_slug=1.5)

  registry = _registry(tmp_path)

  # The well-formed run is registered; each malformed row is declined by name.
  assert set(registry._tasks) == {"bg_0"}
  assert set(registry._declined_runs) == {"bg_1", "bg_2", "bg_3"}
  assert "owner_user_id" in registry._declined_runs["bg_1"].reason
  assert "user_slug" in registry._declined_runs["bg_2"].reason
  # A malformed owner cannot be named, so nobody reads that row as theirs.
  assert registry._declined_runs["bg_1"].owner_user_id == ""
  assert registry.declined_run_for_owner("bg_1", USER_ID) is None
  # A malformed field other than the owner keeps the recorded owner.
  assert registry.declined_run_for_owner("bg_2", USER_ID) == registry._declined_runs["bg_2"]
  assert registry._declined_runs["bg_3"].owner_user_id == ""
  assert registry.declined_run_for_owner("bg_3", "42") is None



def test_autonomous_registry_warn_once_is_process_and_disk_scoped(tmp_path, caplog) -> None:
  from agent_gateway import autonomous_runner_state

  _write_manifest(tmp_path, "bg_1", manifest_version=999)
  skip_path = tmp_path / autonomous_runner_state._SKIP_WARNED_FILE

  with caplog.at_level(logging.WARNING, logger="agent_gateway.autonomous_runner"):
    first = _registry(tmp_path)
    second = _registry(tmp_path)

  assert first._tasks == {}
  assert second._tasks == {}
  assert caplog.text.count("Skipping autonomous manifest with unsupported version") == 1
  assert skip_path.is_file()
  persisted = json.loads(skip_path.read_text(encoding="utf-8"))
  assert any(f"{tmp_path}/bg_1 (row in " in item for item in persisted)

  saved_warned = set(autonomous_runner_state._SKIP_WARNED)
  saved_dirs = set(autonomous_runner_state._SKIP_WARNED_LOADED_DIRS)
  autonomous_runner_state._SKIP_WARNED.clear()
  autonomous_runner_state._SKIP_WARNED_LOADED_DIRS.clear()
  caplog.clear()
  try:
    with caplog.at_level(logging.WARNING, logger="agent_gateway.autonomous_runner"):
      restarted = _registry(tmp_path)

    assert restarted._tasks == {}
    assert "Skipping autonomous manifest with unsupported version" not in caplog.text

    store_run_manifest(tmp_path, _read_manifest(tmp_path, "bg_1"))
    autonomous_runner_state._SKIP_WARNED.clear()
    autonomous_runner_state._SKIP_WARNED_LOADED_DIRS.clear()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="agent_gateway.autonomous_runner"):
      rewritten = _registry(tmp_path)
    assert rewritten._tasks == {}
    assert caplog.text.count("Skipping autonomous manifest with unsupported version") == 1
  finally:
    autonomous_runner_state._SKIP_WARNED.clear()
    autonomous_runner_state._SKIP_WARNED.update(saved_warned)
    autonomous_runner_state._SKIP_WARNED_LOADED_DIRS.clear()
    autonomous_runner_state._SKIP_WARNED_LOADED_DIRS.update(saved_dirs)


def test_autonomous_registry_skips_manifest_with_invalid_task_invariants(
  tmp_path,
  caplog,
) -> None:
  _write_manifest(
    tmp_path,
    state="failed",
    exit_code=1,
    error="not a successful terminal",
    terminal_reason="writer_lease_already_held",
  )

  with caplog.at_level(logging.WARNING, logger="agent_gateway.autonomous_runner"):
    registry = _registry(tmp_path)

  assert registry._tasks == {}
  assert "invalid task invariants" in caplog.text


def test_autonomous_manifest_write_commits_row_with_private_store_mode(tmp_path) -> None:
  from agent_gateway.artifact_paths import autonomous_run_store_path

  _write_manifest(tmp_path)
  registry = _registry(tmp_path)
  record = registry._tasks["bg_0"]
  record.error = "updated"
  assert registry._write_task_manifest(record, checked=True) is True
  assert _read_manifest(tmp_path)["error"] == "updated"
  assert stat.S_IMODE(autonomous_run_store_path(tmp_path).stat().st_mode) == 0o600


def test_autonomous_manifest_delete_reports_result_and_removes_row(tmp_path) -> None:
  _write_manifest(tmp_path)
  registry = _registry(tmp_path)
  assert registry._delete_task_manifest("bg_0") is True
  assert not run_manifest_exists(tmp_path)
  assert registry._delete_task_manifest("bg_0") is True


def test_autonomous_manifest_quarantine_hides_row(tmp_path) -> None:
  _write_manifest(tmp_path)
  registry = _registry(tmp_path)
  assert registry._quarantine_task_manifest("bg_0") is True
  assert not run_manifest_exists(tmp_path)
  assert _registry(tmp_path)._tasks == {}


def test_legacy_autonomous_run_retention_env_no_longer_prunes_on_registry_boot(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner

  now = 1_000_000.0
  old = now - (8 * 86400)
  recent = now - (2 * 86400)
  monkeypatch.setenv("AGENT_AUTONOMOUS_RUN_RETENTION_DAYS", "7")
  monkeypatch.setattr(autonomous_runner.time, "time", lambda: now)

  _write_manifest(tmp_path, "bg_1", state="completed", completed_at=old)
  _write_manifest(tmp_path, "bg_2", state="completed", completed_at=recent)
  _write_manifest(tmp_path, "bg_3", state="failed", completed_at=old)
  _write_manifest(tmp_path, "bg_4", state="running", completed_at=None, started_at=old)
  _write_manifest(tmp_path, "bg_5", state="completed", completed_at=old, resumed_as=["bg_6"])
  _write_manifest(tmp_path, "bg_99", state="completed", completed_at=old)
  for task_id in ("bg_1", "bg_2", "bg_3", "bg_4", "bg_5", "bg_99"):
    _write_run_files(tmp_path, task_id)

  registry = _registry(tmp_path)

  for task_id in ("bg_1", "bg_2", "bg_3", "bg_4", "bg_5", "bg_99"):
    assert _run_files_exist(tmp_path, task_id)
  assert set(registry._tasks) == {"bg_1", "bg_2", "bg_3", "bg_4", "bg_5", "bg_99"}
  assert registry._tasks["bg_4"].state == "interrupted"
  assert registry._seq == 100
  assert not (tmp_path / ".autonomous-sequence.json").exists()


def test_starting_manifest_cleanup_removes_dead_child_spill_before_rehydrate(monkeypatch, tmp_path) -> None:
  from agent_gateway import autonomous_runner

  spill_dir = tmp_path / "bg_12.tool_result_spill"
  spill_dir.mkdir()
  (spill_dir / "partial.index.json").write_text("partial", encoding="utf-8")
  # The run's group was claimed in an earlier boot: the owner's observation
  # that it is gone, which is what lets it write the interrupted record.
  _write_manifest(
    tmp_path,
    "bg_12",
    state="starting",
    exit_code=None,
    completed_at=None,
    tool_result_spill_dir=str(spill_dir),
    host_boot_id="boot-before-restart",
  )
  monkeypatch.setattr(autonomous_runner, "host_boot_id", lambda: "boot-after-restart")

  registry = _registry(tmp_path)

  assert not spill_dir.exists()
  assert registry._tasks["bg_12"].state == "interrupted"
  assert _read_manifest(tmp_path, "bg_12")["state"] == "interrupted"


def test_starting_manifest_cleanup_skips_surviving_child_lease_then_retries(tmp_path) -> None:
  spill_dir = tmp_path / "bg_13.tool_result_spill"
  spill_dir.mkdir()
  _write_manifest(
    tmp_path,
    "bg_13",
    state="starting",
    exit_code=None,
    completed_at=None,
    tool_result_spill_dir=str(spill_dir),
  )
  lease_path = spill_dir / ".lease"
  fd = os.open(lease_path, os.O_RDWR | os.O_CREAT, 0o600)
  fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
  try:
    while_live = _registry(tmp_path)
    assert spill_dir.is_dir()
    assert "bg_13" not in while_live._tasks
    assert _read_manifest(tmp_path, "bg_13")["state"] == "starting"
  finally:
    fcntl.flock(fd, fcntl.LOCK_UN)
    os.close(fd)

  after_exit = _registry(tmp_path)
  assert not spill_dir.exists()
  assert after_exit._tasks["bg_13"].state == "interrupted"


def test_legacy_run_retention_env_leaves_registered_spill_for_central_sweeper(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner

  now = 1_000_000.0
  old = now - (8 * 86400)
  monkeypatch.setenv("AGENT_AUTONOMOUS_RUN_RETENTION_DAYS", "7")
  monkeypatch.setattr(autonomous_runner.time, "time", lambda: now)
  spill_dir = tmp_path / "bg_14.tool_result_spill"
  spill_dir.mkdir()
  (spill_dir / "committed.json").write_text("{}", encoding="utf-8")
  _write_manifest(
    tmp_path,
    "bg_14",
    state="completed",
    completed_at=old,
    tool_result_spill_dir=str(spill_dir),
  )
  _write_run_files(tmp_path, "bg_14")

  registry = _registry(tmp_path)

  assert spill_dir.exists()
  assert _run_files_exist(tmp_path, "bg_14")
  assert "bg_14" in registry._tasks


def test_run_retention_never_traverses_symlinked_registered_spill(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner

  now = 1_000_000.0
  old = now - (8 * 86400)
  monkeypatch.setenv("AGENT_AUTONOMOUS_RUN_RETENTION_DAYS", "7")
  monkeypatch.setattr(autonomous_runner.time, "time", lambda: now)
  outside = tmp_path / "outside"
  outside.mkdir()
  evidence = outside / "keep.txt"
  evidence.write_text("keep", encoding="utf-8")
  linked = tmp_path / "bg_15.tool_result_spill"
  linked.symlink_to(outside, target_is_directory=True)
  _write_manifest(
    tmp_path,
    "bg_15",
    state="completed",
    completed_at=old,
    tool_result_spill_dir=str(linked),
  )
  _write_run_files(tmp_path, "bg_15")

  _registry(tmp_path)

  assert evidence.read_text(encoding="utf-8") == "keep"
  assert linked.is_symlink()


def test_spill_cleanup_detects_directory_replacement_after_lease(
  tmp_path,
) -> None:
  registry = _registry(tmp_path)
  spill_dir = tmp_path / "bg_16.tool_result_spill"
  spill_dir.mkdir()
  outside = tmp_path / "outside-replacement"
  outside.mkdir()
  evidence = outside / "keep.txt"
  evidence.write_text("keep", encoding="utf-8")
  original_acquire = registry._acquire_tool_result_spill_cleanup_lease

  def replace_after_acquire(path: Path):
    lease = original_acquire(path)
    assert lease is not None
    path.rename(tmp_path / "moved.tool_result_spill")
    path.symlink_to(outside, target_is_directory=True)
    return lease

  registry._acquire_tool_result_spill_cleanup_lease = replace_after_acquire  # type: ignore[method-assign]

  assert registry._remove_registered_tool_result_spill_dir("bg_16", spill_dir) is False
  assert evidence.read_text(encoding="utf-8") == "keep"
  assert spill_dir.is_symlink()


def test_registry_sequence_scan_prevents_reuse_without_boot_retention(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner

  now = 1_000_000.0
  old = now - (8 * 86400)
  monkeypatch.setenv("AGENT_AUTONOMOUS_RUN_RETENTION_DAYS", "7")
  monkeypatch.setattr(autonomous_runner.time, "time", lambda: now)
  _write_manifest(tmp_path, "bg_42", state="completed", completed_at=old)
  _write_run_files(tmp_path, "bg_42")

  first = _registry(tmp_path)
  assert first._seq == 43
  assert _run_files_exist(tmp_path, "bg_42")

  second = _registry(tmp_path)
  assert second._seq == 43


def test_retired_boot_retention_does_not_attempt_sequence_cursor_persistence(
  monkeypatch,
  tmp_path,
  caplog,
) -> None:
  from agent_gateway import autonomous_runner

  now = 1_000_000.0
  old = now - (8 * 86400)
  monkeypatch.setenv("AGENT_AUTONOMOUS_RUN_RETENTION_DAYS", "7")
  monkeypatch.setattr(autonomous_runner.time, "time", lambda: now)

  def fail_replace(src, dst):
    _ = src, dst
    raise OSError("readonly-ish")

  _write_manifest(tmp_path, "bg_7", state="completed", completed_at=old)
  _write_run_files(tmp_path, "bg_7")
  monkeypatch.setattr(autonomous_runner.os, "replace", fail_replace)

  with caplog.at_level(logging.WARNING, logger="agent_gateway.autonomous_runner"):
    registry = _registry(tmp_path)

  assert _run_files_exist(tmp_path, "bg_7")
  assert set(registry._tasks) == {"bg_7"}
  assert registry._seq == 8
  assert "Failed to write autonomous run sequence cursor" not in caplog.text


def test_autonomous_run_retention_ignores_malformed_manifest_role(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner

  now = 1_000_000.0
  old = now - (8 * 86400)
  monkeypatch.setenv("AGENT_AUTONOMOUS_RUN_RETENTION_DAYS", "7")
  monkeypatch.setattr(autonomous_runner.time, "time", lambda: now)
  manifest = _write_manifest(tmp_path, "bg_8", state="completed", completed_at=old)
  manifest["role"] = None
  store_run_manifest(tmp_path, manifest)
  _write_run_files(tmp_path, "bg_8")

  registry = _registry(tmp_path)

  assert _run_files_exist(tmp_path, "bg_8")
  assert registry._tasks == {}
  assert registry._seq == 9


def test_record_and_publish_seeds_rehydrated_event_file(tmp_path) -> None:
  from agent_gateway.autonomous_runner import AutonomousRegistry

  _write_manifest(tmp_path, "bg_11", control_run_id="run-11", state="interrupted")
  (tmp_path / "bg_11.events.jsonl").write_text(
    json.dumps({"type": "text_delta", "text": "old"}) + "\n",
    encoding="utf-8",
  )
  bus = RecordingEventBus()
  registry = AutonomousRegistry(api_dir=tmp_path, log_dir=tmp_path, user_event_bus=bus)
  record = registry._tasks["bg_11"]

  asyncio.run(
    registry._record_and_publish_event(
      record,
      {"type": "run_resumed", "resumed_run_id": "run-12"},
    )
  )

  assert [name for name, _payload in bus.calls] == ["seed", "publish"]
  seed_payload = bus.calls[0][1]
  assert seed_payload["user_id"] == USER_ID
  assert seed_payload["control_run_id"] == "run-11"
  assert seed_payload["terminated"] is True
  assert seed_payload["events"] == [{
    "type": "text_delta",
    "text": "old",
    "run_id": "run-11",
    "control_run_id": "run-11",
  }]
  assert bus.calls[1][1]["event"] == {
    "type": "run_resumed",
    "resumed_run_id": "run-12",
    "run_id": "run-11",
    "control_run_id": "run-11",
  }


def test_autonomous_manifest_committed_before_spawn_with_full_field_set(monkeypatch, tmp_path) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner
    from agent_gateway.autonomous_launch_envelope import (
      AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
      verify_autonomous_launch_envelope,
    )

    async def fake_exec(*args, **kwargs):
      _ = args
      starting = _read_manifest(tmp_path)
      assert starting["state"] == "starting"
      assert starting["process_group_id"] is None
      assert starting["process_group_pid"] is None
      assert starting["host_boot_id"] is None
      assert Path(starting["tool_result_spill_dir"]).is_dir()
      assert kwargs["env"]["AGENT_AUTONOMOUS_TOOL_RESULT_SPILL_DIR"] == starting["tool_result_spill_dir"]
      envelope = verify_autonomous_launch_envelope(
        HMAC_KEY,
        Path(kwargs["env"][AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
      )
      assert envelope.control_run_id == starting["control_run_id"]
      return SlowFakeProcess()

    monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="skill",
      skill="risk.scan",
      context=" inspect current book ",
      ticker="msft",
      channel="TUI",
      control_run_id="  run-custom  ",
      user_id=USER_ID,
      user_email=None,
    )
    try:
      manifest = _read_manifest(tmp_path)
      assert set(manifest) == {
        "manifest_version",
        "task_id",
        "control_run_id",
        "session_id",
        "channel_id",
        "owner_user_id",
        "user_id",
        "raw_user_id",
        "user_slug",
        "risk_user_id",
        "user_email",
        "user_aliases",
        "identity_status",
        "role",
        "profile",
        "mode",
        "task",
        "skill",
        "pack",
          "deliver",
          "skill_resume_allowed",
          "admitted_skill_execution_limits",
        "admitted_context",
        "selection_provenance",
        "tool_authority",
        "context",
        "ticker",
        "channel",
        "dev_mode",
        "research_file_id",
        "dispatch_start_decision_id",
        "autonomous_in_flight_at_start",
        "owner_run_limit",
        "credential_handoff_bytes",
        "claims_served",
        "dispatch_scope",
        "launch_facts",
        "containment_expectation",
        "commercial_billing_mode",
        "cmd",
          "log_path",
          "events_path",
        "operator_inbox_path",
        "approval_decisions_path",
        "owner_lease_path",
        "owner_lease_device",
        "owner_lease_inode",
        "control_authority",
        "started_at",
        "state",
        "exit_code",
        "error",
        "terminal_reason",
        "completed_at",
        "child_completion",
        "shutdown_window_expiry",
        "process_reap",
        "process_group_id",
        "process_group_pid",
        "host_boot_id",
        "terminal_writer",
        "terminal_writer_epoch",
        "terminal_basis",
        "predecessor_bound",
        "edge_clock",
        "group_observation",
        "successor_placement",
        "successor_took_over",
        "predecessor_stopped_generation",
        "pause_requested_at_ns",
        "resumed_from",
        "resumed_as",
        "job_id",
        "objective",
        "approval_continuation",
        "launch_approval_settings",
        "resumed_approval_id",
        "resumed_input_decision_id",
        "launch_session_log_authority",
        "schedule_id",
        "schedule_name",
        "capability_bind",
        "tool_result_spill_dir",
        "active_servers",
        "allowed_mcp_tools_by_server",
        "allowed_tools",
        "on_demand_tools",
        "visible_tool_names",
        "visible_tool_count",
      }
      assert manifest["manifest_version"] == 8
      assert manifest["pause_requested_at_ns"] is None
      assert manifest["active_servers"] is None
      assert manifest["allowed_mcp_tools_by_server"] is None
      assert manifest["allowed_tools"] is None
      assert manifest["visible_tool_count"] is None
      assert manifest["visible_tool_names"] is None
      assert manifest["on_demand_tools"] is None
      assert manifest["autonomous_in_flight_at_start"] == 1
      assert type(manifest["credential_handoff_bytes"]) is int
      assert manifest["credential_handoff_bytes"] > 0
      assert manifest["task_id"] == payload["task_id"] == "bg_0"
      assert manifest["control_run_id"] == "run-custom"
      assert payload["run_id"] == "run-custom"
      assert manifest["session_id"] == "bg_0"
      assert len(manifest["channel_id"]) == 64
      assert manifest["owner_user_id"] == USER_ID
      assert manifest["user_id"] == USER_ID
      assert manifest["raw_user_id"] == USER_ID
      assert manifest["user_slug"] is None
      assert manifest["risk_user_id"] == 1
      assert manifest["user_email"] is None
      assert manifest["user_aliases"] == [USER_ID]
      assert manifest["identity_status"] == "numeric_user_id"
      assert manifest["role"] == "owner"
      assert manifest["profile"] == "analyst"
      assert manifest["mode"] == "skill"
      assert manifest["task"] is None
      assert manifest["skill"] == "risk.scan"
      assert manifest["pack"] is None
      assert manifest["deliver"] is True
      assert manifest["skill_resume_allowed"] is False
      assert manifest["admitted_skill_execution_limits"] == {}
      assert manifest["context"] == "inspect current book"
      assert manifest["ticker"] == "MSFT"
      assert manifest["channel"] == "tui"
      assert manifest["dev_mode"] is False
      assert manifest["dispatch_scope"] is None
      assert manifest["containment_expectation"] == {
        "platform": sys.platform,
        "expected_backend": (
          "landlock"
          if sys.platform == "linux"
          else "darwin-degraded"
        ),
        "expected_degraded": sys.platform == "darwin",
      }
      assert manifest["cmd"][:5] == ["python3", "-m", "agent.autonomous", "--profile", "analyst"]
      assert "--dev" not in manifest["cmd"]
      assert manifest["log_path"] == str(tmp_path / "bg_0.log")
      assert manifest["events_path"] == str(tmp_path / "bg_0.events.jsonl")
      assert manifest["operator_inbox_path"] == str(tmp_path / "bg_0.operator-messages.jsonl")
      assert manifest["approval_decisions_path"] is None
      assert manifest["owner_lease_path"] == str(
        tmp_path / "bg_0.owner-lease"
      )
      assert isinstance(manifest["owner_lease_device"], int)
      assert isinstance(manifest["owner_lease_inode"], int)
      assert manifest["control_authority"]["control_mode"] == "file"
      assert (
        manifest["control_authority"]["operator_inbox_path"]
        == manifest["operator_inbox_path"]
      )
      assert isinstance(manifest["started_at"], float)
      assert manifest["state"] == "running"
      assert manifest["exit_code"] is None
      assert manifest["error"] is None
      assert manifest["terminal_reason"] is None
      assert manifest["completed_at"] is None
      assert manifest["resumed_from"] is None
      assert manifest["resumed_as"] == []
      assert manifest["approval_continuation"] is None
      assert manifest["launch_approval_settings"] == {
        "approval_policy": "approve_all",
      }
      assert manifest["resumed_approval_id"] is None
      assert manifest["schedule_id"] is None
      assert manifest["schedule_name"] is None
      assert manifest["capability_bind"] == _test_capability_bind(
        "autonomous"
      ).to_json()
      assert manifest["tool_result_spill_dir"] == str(tmp_path / "bg_0.tool_result_spill")
      assert "proc" not in manifest
      assert "reaper_task" not in manifest
      assert "event_channel" not in manifest
      assert "event_channel_task" not in manifest
      assert "event_channel_records" not in manifest
      assert "event_channel_projected_events" not in manifest
      assert "log_handle" not in manifest
    finally:
      await registry.cancel(payload["task_id"])
      await registry.shutdown(grace_sec=0.1)

  asyncio.run(_case())


def test_autonomous_start_rejects_unredacted_dispatch_scope_before_spawn(monkeypatch, tmp_path) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      raise AssertionError("dispatch_scope validation must run before spawn")

    monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
    registry = _registry(tmp_path)
    with pytest.raises(ValueError, match="dispatch_scope"):
      await registry.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="Review scope.",
        user_id=USER_ID,
        user_email=None,
        dispatch_scope={
          "kind": "portfolio",
          "source": "user_selected",
          "portfolio_name": "taxable_combined",
          "account_id": "acc-1",
        },
      )

    assert registry._tasks == {}
    assert not run_manifest_exists(tmp_path)

  asyncio.run(_case())


def test_a_control_run_id_held_by_a_quarantined_row_refuses_the_start_by_name(
  monkeypatch,
  tmp_path,
) -> None:
  """A quarantined row is not loaded, but its control run id is still taken."""
  from agent_gateway import autonomous_runner
  from agent_gateway.autonomous_runner_start import DuplicateControlRunId

  async def fake_exec(*args, **kwargs):
    _ = args, kwargs
    raise AssertionError("a refused start must not spawn")

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  write_v6_manifest(tmp_path, "bg_0", control_run_id="run-quarantined")
  assert run_store(tmp_path).quarantine("bg_0")
  registry = _registry(tmp_path)
  assert registry._tasks == {}

  with pytest.raises(DuplicateControlRunId) as raised:
    asyncio.run(
      registry.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="summarize",
        user_id=USER_ID,
        user_email=USER_EMAIL,
        control_run_id="run-quarantined",
      )
    )

  assert raised.value.control_run_id == "run-quarantined"
  assert registry._tasks == {}


def test_autonomous_manifest_removed_when_spawn_fails(monkeypatch, tmp_path) -> None:
  from agent_gateway import autonomous_runner

  async def fake_exec(*args, **kwargs):
    _ = args, kwargs
    raise OSError("boom")

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  registry = _registry(tmp_path)

  with pytest.raises(RuntimeError, match="spawn failed"):
    asyncio.run(
      registry.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="summarize",
        user_id=USER_ID,
        user_email=USER_EMAIL,
      )
    )

  assert registry._tasks == {}
  assert registry._reserved_slots == 0
  assert not run_manifest_exists(tmp_path)
  assert list(tmp_path.glob("*.events.jsonl")) == []
  assert not (tmp_path / "bg_0.tool_result_spill").exists()


def test_in_flight_control_run_id_refuses_the_second_start_before_it_spawns(
  monkeypatch,
  tmp_path,
) -> None:
  """A start still awaiting spawn already holds the id."""
  from agent_gateway import autonomous_runner
  from agent_gateway.autonomous_runner_start import DuplicateControlRunId

  spawn_calls = 0
  entered_spawn = asyncio.Event()
  release_spawn = asyncio.Event()
  spawned: list[SlowFakeProcess] = []

  async def fake_exec(*args, **kwargs):
    nonlocal spawn_calls
    _ = args, kwargs
    spawn_calls += 1
    proc = SlowFakeProcess()
    spawned.append(proc)
    entered_spawn.set()
    await release_spawn.wait()
    return proc

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  registry = _registry(tmp_path)

  async def scenario() -> None:
    first = asyncio.create_task(registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
      control_run_id="run-held",
    ))
    await entered_spawn.wait()
    with pytest.raises(DuplicateControlRunId) as raised:
      await registry.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="the other brief",
        user_id=USER_ID,
        user_email=USER_EMAIL,
        control_run_id="run-held",
      )
    assert raised.value.control_run_id == "run-held"
    assert raised.value.code == "duplicate_control_run_id"
    assert spawn_calls == 1
    release_spawn.set()
    payload = await first
    assert payload["run_id"] == "run-held"
    with pytest.raises(DuplicateControlRunId):
      await registry.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="after registration",
        user_id=USER_ID,
        user_email=USER_EMAIL,
        control_run_id="run-held",
      )
    assert spawn_calls == 1
    spawned[0].returncode = 0
    await registry.wait(payload["task_id"], timeout_sec=1)

  asyncio.run(scenario())


def test_failed_start_before_registration_frees_the_control_run_id(
  monkeypatch,
  tmp_path,
) -> None:
  """A start that fails before the task is registered leaves the id usable."""
  from agent_gateway import autonomous_runner
  from agent_gateway import autonomous_runner_start
  from agent_gateway.autonomous_runner_start import DuplicateControlRunId

  spawn_calls = 0
  held = asyncio.Event()
  release = asyncio.Event()
  original_binding = autonomous_runner_start.resolve_autonomous_capability_binding

  async def fail_before_registration(resolver, request):
    _ = resolver, request
    held.set()
    await release.wait()
    raise RuntimeError("binding refused before registration")

  async def fake_exec(*args, **kwargs):
    nonlocal spawn_calls
    _ = args, kwargs
    spawn_calls += 1
    return FakeProcess()

  monkeypatch.setattr(
    autonomous_runner_start,
    "resolve_autonomous_capability_binding",
    fail_before_registration,
  )
  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  registry = _registry(tmp_path)

  async def start_freed():
    return await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
      control_run_id="run-freed",
    )

  async def failed() -> None:
    with pytest.raises(RuntimeError, match="binding refused before registration"):
      await start_freed()

  async def refused_while_in_flight() -> None:
    await held.wait()
    with pytest.raises(DuplicateControlRunId) as raised:
      await start_freed()
    assert raised.value.control_run_id == "run-freed"
    assert spawn_calls == 0
    release.set()

  async def scenario() -> None:
    await asyncio.gather(failed(), refused_while_in_flight())
    assert spawn_calls == 0
    monkeypatch.setattr(
      autonomous_runner_start,
      "resolve_autonomous_capability_binding",
      original_binding,
    )
    payload = await start_freed()
    assert payload["run_id"] == "run-freed"
    assert spawn_calls == 1
    await registry.wait(payload["task_id"], timeout_sec=1)

  asyncio.run(scenario())


def test_autonomous_initial_manifest_failure_refuses_before_spawn(
  monkeypatch,
  tmp_path,
) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    spawn_calls = 0

    async def fake_exec(*args, **kwargs):
      nonlocal spawn_calls
      _ = args, kwargs
      spawn_calls += 1
      return SlowFakeProcess()

    monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    def fail_initial_once(*_args, **_kwargs):
      raise RuntimeError("failed to persist starting autonomous task manifest")

    monkeypatch.setattr(registry._run_store, "reserve_launch", fail_initial_once)
    with pytest.raises(
      RuntimeError,
      match="failed to persist starting autonomous task manifest",
    ):
      await registry.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="summarize",
        user_id=USER_ID,
        user_email=USER_EMAIL,
      )

    assert spawn_calls == 0
    assert registry._tasks == {}
    assert registry._reserved_slots == 0
    assert not run_manifest_exists(tmp_path)
    assert not (tmp_path / "bg_0.tool_result_spill").exists()

  asyncio.run(_case())


def test_autonomous_post_spawn_manifest_failure_terminates_child_and_cleans_spill(
  monkeypatch,
  tmp_path,
) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    process = SlowFakeProcess()

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      assert (tmp_path / "bg_0.tool_result_spill").is_dir()
      assert _LAST_FAKE_EVENT_CHANNEL is not None
      _LAST_FAKE_EVENT_CHANNEL.attach_process(process)
      return process

    monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    from agent_gateway.autonomous_run_store import Lost

    original_finish = registry._run_store.finish_handoff
    failed_running_commit = False

    def fail_running_commit(launch_id, payload):
      nonlocal failed_running_commit
      if not failed_running_commit:
        failed_running_commit = True
        return Lost(current=None)
      return original_finish(launch_id, payload)

    monkeypatch.setattr(registry._run_store, "finish_handoff", fail_running_commit)
    with pytest.raises(RuntimeError, match="commit running autonomous task manifest"):
      await registry.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="summarize",
        user_id=USER_ID,
        user_email=USER_EMAIL,
      )

    if "bg_0" in registry._tasks and registry._tasks["bg_0"].reaper_task is not None:
      await registry._tasks["bg_0"].reaper_task
    assert process.returncode == -15
    assert failed_running_commit
    assert not (tmp_path / "bg_0.tool_result_spill").exists()
    launch_row = registry._run_store.launch_of(None, "bg_0")
    assert launch_row is not None and getattr(launch_row, "phase", None) == "unknown"
    assert registry._reserved_slots == 0

  asyncio.run(_case())


@pytest.mark.parametrize(
  ("process_factory", "expected_state", "expected_exit_code", "expected_error"),
  [
    (FakeProcess, "completed", 0, None),
    (FailingFakeProcess, "failed", 1, "Process exited with code 1"),
  ],
)
def test_autonomous_manifest_updates_on_terminal_reap(
  monkeypatch,
  tmp_path,
  process_factory,
  expected_state,
  expected_exit_code,
  expected_error,
) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return process_factory()

    monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )
    await registry.wait(payload["task_id"], timeout_sec=1)

    manifest = _read_manifest(tmp_path)
    assert manifest["state"] == expected_state
    assert manifest["exit_code"] == expected_exit_code
    assert manifest["error"] == expected_error
    assert isinstance(manifest["completed_at"], float)

  asyncio.run(_case())


def test_a_started_run_stores_its_process_group_and_host_boot(monkeypatch, tmp_path) -> None:
  from agent_gateway import autonomous_runner
  from agent_gateway.autonomous_runner_start import host_boot_id

  async def _case() -> None:
    started: list[FakeProcess] = []

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      started.append(FakeProcess())
      return started[-1]

    monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      role="owner", profile="analyst", mode="task", task="summarize",
      user_id=USER_ID, user_email=USER_EMAIL,
    )
    running = read_run_manifest(tmp_path, payload["task_id"])
    await registry.wait(payload["task_id"], timeout_sec=1)
    settled = read_run_manifest(tmp_path, payload["task_id"])

    [process] = started
    boot = host_boot_id()
    assert isinstance(boot, str) and boot
    for row in (running, settled):
      assert (row["process_group_id"], row["process_group_pid"], row["host_boot_id"]) == (
        process.pid, process.pid, boot,
      )

  asyncio.run(_case())


def test_autonomous_terminal_replace_failure_commits_fenced_failure_before_publish(
  monkeypatch,
  tmp_path,
) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return FakeProcess()

    manifest_path = tmp_path
    bus = ManifestObservingEventBus(manifest_path)
    failed_terminal_replace = False

    def fail_first_completed_write(record, *, checked=False):
      nonlocal failed_terminal_replace
      if not failed_terminal_replace and record.state == "completed":
        failed_terminal_replace = True
        return False
      return original_write(record, checked=checked)

    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    original_write = registry._write_task_manifest
    monkeypatch.setattr(registry, "_write_task_manifest", fail_first_completed_write)
    registry.set_user_event_bus(bus)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )

    status = await registry.wait(payload["task_id"], timeout_sec=1)
    record = registry._tasks[payload["task_id"]]
    # wait() returns as soon as the record leaves its active states, which the
    # fence does before the reaper publishes the terminal run state and drops
    # the replay buffer. Those are the reaper's own tail, so join it rather
    # than sampling the bus at whatever point wait() happened to return.
    assert record.reaper_task is not None
    await record.reaper_task
    manifest = _read_manifest(tmp_path)

    assert failed_terminal_replace is True
    assert status["state"] == "failed"
    assert record.terminal_manifest_committed is True
    assert manifest["state"] == "failed"
    assert "run fenced from completed outcome" in manifest["error"]
    assert bus.terminal_manifest_states == ["failed"]
    assert bus.cleanup_manifest_states == ["failed"]
    assert not any(
      name == "publish"
      and payload["event"].get("type") == "run_state_changed"
      and payload["event"].get("state") == "completed"
      for name, payload in bus.calls
    )

  asyncio.run(_case())


def test_autonomous_terminal_write_failure_commits_fenced_failure_before_publish(
  monkeypatch,
  tmp_path,
) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner
    from agent_gateway import autonomous_runner_state

    process = SlowFakeProcess()

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return process

    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    manifest_path = tmp_path
    bus = ManifestObservingEventBus(manifest_path)
    registry = _registry(tmp_path)
    registry.set_user_event_bus(bus)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )

    original_write = registry._write_task_manifest
    record = registry._tasks[payload["task_id"]]
    fail_once = True

    def fail_terminal_write(record, *, checked=False):
      nonlocal fail_once
      if fail_once and record.state == "completed":
        fail_once = False
        return False
      return original_write(record, checked=checked)

    monkeypatch.setattr(registry, "_write_task_manifest", fail_terminal_write)
    process.returncode = 0

    status = await registry.wait(payload["task_id"], timeout_sec=1)
    # The terminal publish and buffer cleanup are the reaper's tail, which
    # runs after the fence leaves the record's active states and therefore
    # after wait() may already have returned.
    assert record.reaper_task is not None
    await record.reaper_task
    manifest = _read_manifest(tmp_path)

    assert fail_once is False
    assert status["state"] == "failed"
    assert record.terminal_manifest_committed is True
    assert manifest["state"] == "failed"
    assert "run fenced from completed outcome" in manifest["error"]
    assert bus.terminal_manifest_states == ["failed"]
    assert bus.cleanup_manifest_states == ["failed"]

  asyncio.run(_case())


def test_autonomous_double_terminal_manifest_failure_removes_stale_manifest_without_publish(
  monkeypatch,
  tmp_path,
) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    process = SlowFakeProcess()

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return process

    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    manifest_path = tmp_path
    bus = ManifestObservingEventBus(manifest_path)
    registry = _registry(tmp_path)
    registry.set_user_event_bus(bus)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )
    record = registry._tasks[payload["task_id"]]
    def fail_terminal_write(record, *, checked=False):
      return False

    monkeypatch.setattr(registry, "_write_task_manifest", fail_terminal_write)
    process.returncode = 0

    status = await registry.wait(payload["task_id"], timeout_sec=1)
    # Join the reaper: the "no terminal publish" claim is only meaningful once
    # the reaper that would have published has finished.
    assert record.reaper_task is not None
    await record.reaper_task

    assert process.returncode == 0
    assert status["state"] == "failed"
    assert "could not be durably persisted" in (status["error"] or "")
    assert record.terminal_manifest_committed is False
    assert not run_manifest_exists(tmp_path)
    assert bus.terminal_manifest_states == []
    assert bus.cleanup_manifest_states == []
    assert not any(
      name == "publish"
      and call_payload["event"].get("type") == "run_state_changed"
      and call_payload["event"].get("state")
      in {"completed", "failed", "cancelled"}
      for name, call_payload in bus.calls
    )

    restarted = _registry(tmp_path)
    assert payload["task_id"] not in restarted._tasks

  asyncio.run(_case())


def test_process_exit_wakes_reaper_fences_group_then_settles_channel(
  monkeypatch,
  tmp_path,
) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner
    from agent_gateway import autonomous_runner_start
    from agent_gateway.autonomous_event_channel import (
      AutonomousEventRecord,
      ReceivedAutonomousEventStream,
    )

    class StatusPipe:
      def __init__(self) -> None:
        self.lines: asyncio.Queue[bytes] = asyncio.Queue()

      async def readline(self) -> bytes:
        return await self.lines.get()

    class SentinelProcess(SlowFakeProcess):
      def __init__(self) -> None:
        super().__init__()
        self.stderr = StatusPipe()

      def report_direct_exit(self, returncode: int) -> None:
        self.stderr.lines.put_nowait(json.dumps({
          "kind": "exited",
          "returncode": returncode,
          "version": 1,
        }).encode("utf-8") + b"\n")

    process = SentinelProcess()
    pair = _FakeEventChannelPair()
    fenced = threading.Event()
    delivered = False
    terminal_record = AutonomousEventRecord(
      seq=0,
      frame_bytes=b"buffered-terminal-frame",
      event_line_bytes=(
        b'{"terminal_disposition":"completed","type":"stream_complete"}\n'
      ),
    )
    terminal_stream = ReceivedAutonomousEventStream(
      channel_id=pair.parent.channel_id,
      records=(terminal_record,),
      event_count=1,
      event_digest=hashlib.sha256(b"buffered-terminal-frame").hexdigest(),
      exact_event_frame_bytes=len(b"buffered-terminal-frame"),
    )
    pair.parent._record = terminal_record
    pair.parent._stream = terminal_stream

    def held_receive_next(**kwargs):
      nonlocal delivered
      assert kwargs in ({"unbounded_stream": True}, {})
      assert fenced.wait(2)
      if not delivered:
        delivered = True
        return terminal_record
      return terminal_stream

    pair.parent.receive_next = held_receive_next

    def channel_factory(**_kwargs):
      global _LAST_FAKE_EVENT_CHANNEL
      _LAST_FAKE_EVENT_CHANNEL = pair.parent
      return pair

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return process

    signal_observations: list[tuple[int, int | None]] = []

    def tracked_group_signal(_process_group_id: int, signal_number: int) -> None:
      signal_observations.append((signal_number, process.returncode))
      fenced.set()
      process.kill()

    monkeypatch.setattr(
      autonomous_runner_start,
      "create_autonomous_event_channel",
      channel_factory,
    )
    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    monkeypatch.setattr(
      autonomous_runner,
      "_signal_process_group",
      tracked_group_signal,
    )
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )

    process.report_direct_exit(0)
    status = await registry.wait(payload["task_id"], timeout_sec=2)
    record = registry._tasks[payload["task_id"]]

    assert signal_observations == [(signal.SIGKILL, None)]
    assert status["state"] == "completed"
    assert record.exit_code == 0
    assert record.event_channel_stream is terminal_stream
    assert record.event_channel_acknowledgement is not None
    assert record.slot_reserved is False

  asyncio.run(_case())


def test_pre_ack_cancellation_requests_shutdown_and_keeps_the_acknowledged_terminal(
  monkeypatch,
  tmp_path,
) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner
    from agent_gateway import autonomous_runner_start

    process = SlowFakeProcess()
    pair = _FakeEventChannelPair()
    observations: list[str] = []
    original_interrupt = pair.parent.interrupt

    def tracked_interrupt() -> None:
      observations.append("interrupt")
      original_interrupt()

    pair.parent.interrupt = tracked_interrupt

    def channel_factory(**_kwargs):
      global _LAST_FAKE_EVENT_CHANNEL
      _LAST_FAKE_EVENT_CHANNEL = pair.parent
      return pair

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return process

    def tracked_group_signal(_process_group_id: int, signal_number: int) -> None:
      if signal_number == 0:
        # The reaper's probe of the group changes nothing; it answers "no such
        # process" once the fake's only member has exited.
        if process.returncode is not None:
          raise ProcessLookupError(_process_group_id)
        return
      observations.append(signal.Signals(signal_number).name)
      if signal_number == signal.SIGKILL:
        process.kill()
      else:
        process.terminate()

    monkeypatch.setattr(
      autonomous_runner_start,
      "create_autonomous_event_channel",
      channel_factory,
    )
    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    monkeypatch.setattr(
      autonomous_runner,
      "_signal_process_group",
      tracked_group_signal,
    )
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )

    status = await registry.cancel(payload["task_id"])
    record = registry._tasks[payload["task_id"]]

    # Shutdown is requested first; the child's terminal arrives inside the
    # window and is acknowledged, so the channel is never interrupted.
    assert record.event_channel_task is not None
    assert observations == ["SIGTERM"]
    assert status["state"] == "killed"
    assert record.event_channel_acknowledgement is not None
    assert record.shutdown_window_expiry is None
    assert record.event_channel_task.done()
    assert record.slot_reserved is False

  asyncio.run(_case())


def test_registry_local_interrupted_terminal_cannot_settle_channel_run(
  monkeypatch,
  tmp_path,
) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    process = SlowFakeProcess()

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return process

    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )
    record = registry._tasks[payload["task_id"]]
    await registry._record_and_publish_event(
      record,
      {
        "type": "stream_complete",
        "terminal_disposition": "interrupted",
        "reason": "operator_pause",
      },
    )
    process.returncode = 0

    await registry.wait(payload["task_id"], timeout_sec=1)

    assert record.exit_code == 0
    assert record.state == "completed"
    assert record.error is None
    assert registry._terminal_state_for_record(record) == "completed"
    assert any(
      event.get("type") == "run_state_changed"
      and event.get("state") == "completed"
      for event in record.event_lines or []
    )
    manifest = _read_manifest(tmp_path)
    assert manifest["state"] == "completed"
    assert manifest["error"] is None

  asyncio.run(_case())


@pytest.mark.parametrize(
  "terminal_event",
  [
    {"type": "stream_complete"},
    {
      "type": "stream_complete",
      "terminal_disposition": "future",
    },
  ],
  ids=["missing-disposition", "invalid-disposition"],
)
def test_registry_local_invalid_terminal_cannot_settle_channel_run(
  monkeypatch,
  tmp_path,
  terminal_event: dict,
) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    process = SlowFakeProcess()

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return process

    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )
    record = registry._tasks[payload["task_id"]]
    await registry._record_and_publish_event(record, terminal_event)
    process.returncode = 0

    await registry.wait(payload["task_id"], timeout_sec=1)

    assert record.exit_code == 0
    assert record.state == "completed"
    assert record.error is None
    assert registry._terminal_state_for_record(record) == "completed"
    manifest = _read_manifest(tmp_path)
    assert manifest["state"] == "completed"
    assert manifest["error"] is None

  asyncio.run(_case())


def test_writer_lease_terminal_reason_persists_and_rehydrates(
  monkeypatch,
  tmp_path,
) -> None:
  async def _case() -> str:
    from agent_gateway import autonomous_runner

    process = SlowFakeProcess()

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return process

    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )
    record = registry._tasks[payload["task_id"]]
    terminal_event = {
      "type": "stream_complete",
      "terminal_disposition": "interrupted",
      "reason": "writer_lease_already_held",
      "terminal_reason": "writer_lease_already_held",
    }
    projected = await registry._record_and_publish_event(
      record,
      terminal_event,
      strict=True,
    )
    assert projected is not None
    record.event_channel_projected_events.append(projected)
    process.returncode = 0

    await registry.wait(payload["task_id"], timeout_sec=1)

    assert record.state == "interrupted"
    assert record.exit_code == 0
    assert record.error is None
    assert record.terminal_reason == "writer_lease_already_held"
    return payload["task_id"]

  task_id = asyncio.run(_case())
  manifest = _read_manifest(tmp_path, task_id)
  assert manifest["terminal_reason"] == "writer_lease_already_held"

  rehydrated = _registry(tmp_path)
  assert (
    rehydrated._tasks[task_id].terminal_reason
    == "writer_lease_already_held"
  )


@pytest.mark.parametrize(
  ("start_kwargs", "source_manifest", "resume_allowed", "expected"),
  [
    pytest.param(
      {"mode": "task", "task": "summarize"},
      None,
      False,
      {"mode": "task", "task": "summarize", "deliver": True},
      id="task",
    ),
    pytest.param(
      {"mode": "skill", "skill": "frozen-skill"},
      None,
      True,
      {"mode": "skill", "skill": "frozen-skill", "skill_resume_allowed": True},
      id="skill-admitted-resumable",
    ),
    pytest.param(
      {"mode": "skill", "skill": "frozen-skill", "schedule_id": "schedule-1"},
      None,
      True,
      {"mode": "skill", "skill": "frozen-skill", "schedule_id": "schedule-1"},
      id="scheduled-skill",
    ),
    pytest.param(
      {"mode": "skill", "skill": "risk.scan", "tool_rules": _tool_rules_document()},
      None,
      False,
      {"mode": "skill", "skill": "risk.scan", "launch_tool_rules": _tool_rules_document()},
      id="tool-rules",
    ),
    pytest.param(
      {
        "mode": "skill",
        "skill": "risk.scan",
        "context": "Ticker: MSFT",
        "objective": _OBJECTIVE,
        "job_id": _JOB_ID,
      },
      None,
      False,
      {
        "mode": "skill",
        "skill": "risk.scan",
        "context": "Ticker: MSFT",
        "objective": _OBJECTIVE,
        "job_id": _JOB_ID,
      },
      id="job-and-objective",
    ),
    pytest.param(
      {"mode": "pack", "pack": "daily-risk"},
      None,
      False,
      {"mode": "pack", "pack": "daily-risk", "deliver": True},
      id="pack-deliver",
    ),
    pytest.param(
      {"mode": "pack", "pack": "daily-risk", "deliver": False},
      None,
      False,
      {"mode": "pack", "pack": "daily-risk", "deliver": False},
      id="pack-no-deliver",
    ),
    pytest.param(
      {
        "mode": "skill",
        "skill": "risk.scan",
        "context": " inspect current book ",
        "ticker": "msft",
        "channel": "TUI",
        "control_run_id": "  run-custom  ",
      },
      None,
      False,
      {
        "mode": "skill",
        "control_run_id": "run-custom",
        "context": "inspect current book",
        "ticker": "MSFT",
      },
      id="supplied-control-run-id",
    ),
    pytest.param(
      {"mode": "skill", "skill": "risk.scan", "resumed_from": "run-source"},
      {
        "control_run_id": "run-source",
        "state": "interrupted",
        "mode": "skill",
        "task": None,
        "skill": "risk.scan",
        "objective": _OBJECTIVE,
        "job_id": _JOB_ID,
        "launch_tool_rules": _TOOL_RULES,
      },
      False,
      {
        "mode": "skill",
        "resumed_from": "run-source",
        "objective": _OBJECTIVE,
        "job_id": _JOB_ID,
        "launch_tool_rules": _tool_rules_document(),
      },
      id="resume-successor",
    ),
  ],
)
def test_a_run_started_in_each_launch_shape_is_named_by_a_new_registry_on_the_same_directory(
  monkeypatch,
  tmp_path,
  start_kwargs: dict,
  source_manifest: dict | None,
  resume_allowed: bool,
  expected: dict,
) -> None:
  from agent_gateway import autonomous_runner

  carried = (
    "task_id",
    "control_run_id",
    "mode",
    "profile",
    "owner_user_id",
    "user_id",
    "role",
    "task",
    "skill",
    "pack",
    "deliver",
    "context",
    "ticker",
    "channel",
    "job_id",
    "objective",
    "launch_tool_rules",
    "resumed_from",
    "schedule_id",
    "skill_resume_allowed",
    "admitted_skill_execution_limits",
  )

  def named(record) -> dict:
    return {field: getattr(record, field) for field in carried}

  async def _case() -> tuple[str, dict]:
    process = SlowFakeProcess()

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return process

    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    if source_manifest is not None:
      _write_manifest(tmp_path, **source_manifest)
    registry = _registry(
      tmp_path,
      skill_resume_allowed_resolver=lambda _skill: resume_allowed,
    )
    payload = await registry.start(
      role="owner",
      profile="analyst",
      user_id=USER_ID,
      user_email=USER_EMAIL,
      **start_kwargs,
    )
    task_id = payload["task_id"]
    record = registry._tasks[task_id]
    launched = named(record)
    for field, value in expected.items():
      assert launched[field] == value

    # The run's first row, as start leaves it, while this registry still holds the run.
    first_reader = _registry(tmp_path)
    assert task_id in first_reader._tasks
    assert named(first_reader._tasks[task_id]) == launched

    await registry._record_and_publish_event(
      record,
      {
        "type": "stream_complete",
        "terminal_disposition": "completed",
      },
    )
    process.returncode = 0
    await registry.wait(task_id, timeout_sec=1)
    return task_id, launched

  task_id, launched = asyncio.run(_case())

  terminal_reader = _registry(tmp_path)
  assert task_id in terminal_reader._tasks
  assert named(terminal_reader._tasks[task_id]) == launched


@pytest.mark.parametrize("handed", [True, False], ids=["handed", "unplaced"])
def test_a_run_started_through_the_real_start_path_carries_the_handed_epoch_on_its_row(
  monkeypatch, tmp_path, handed: bool,
) -> None:
  """The start path stamps a fresh run from the facts the placement handed; a new registry reads them from the row."""
  from agent_gateway import autonomous_runner
  from agent_gateway.completion_reads import HandedEpochFacts

  facts = HandedEpochFacts(
    writer_epoch=3, took_over="termination_proven", predecessor_released=True, fence=False,
    predecessor_bound=None,
  ) if handed else None

  async def _case() -> str:
    process = SlowFakeProcess()

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return process

    monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path, handed_epoch=facts)
    payload = await registry.start(
      role="owner", profile="analyst", user_id=USER_ID, user_email=USER_EMAIL,
      mode="task", task="summarize",
    )
    task_id = payload["task_id"]
    record = registry._tasks[task_id]
    assert (record.writer_epoch, record.took_over) == ((3, "termination_proven") if handed else (None, None))
    process.returncode = 0
    await registry.wait(task_id, timeout_sec=1)
    return task_id

  task_id = asyncio.run(_case())

  reader = _registry(tmp_path)
  rehydrated = reader._tasks[task_id]
  assert (rehydrated.writer_epoch, rehydrated.took_over) == (
    (3, "termination_proven") if handed else (None, None)
  )


@pytest.mark.parametrize(
  ("terminal_event", "exit_code", "state", "error"),
  [
    (
      {
        "type": "error",
        "error": "fms_prerequisite_missing",
        "message": "run comparative-analysis for PCTY first",
        "terminal_reason": None,
      },
      1,
      "failed",
      "fms_prerequisite_missing: run comparative-analysis for PCTY first",
    ),
    (
      {
        "type": "error",
        "error": "autonomous_process_failed",
        "reason": "autonomous_process_failed",
        "message": "exit_code=17",
        "terminal_reason": None,
      },
      17,
      "failed",
      "autonomous_process_failed: exit_code=17",
    ),
    (
      {
        "type": "stream_complete",
        "terminal_disposition": "interrupted",
        "reason": "fms_prerequisite_missing",
        "message": "run thesis-pre-mortem for PCTY first",
        "terminal_reason": None,
      },
      0,
      "interrupted",
      "fms_prerequisite_missing: run thesis-pre-mortem for PCTY first",
    ),
  ],
  ids=["typed-error", "process-failure", "typed-interruption"],
)
def test_carried_terminal_cause_renders_in_run_record(
  monkeypatch,
  tmp_path,
  terminal_event: dict,
  exit_code: int,
  state: str,
  error: str,
) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    process = SlowFakeProcess()

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return process

    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )
    record = registry._tasks[payload["task_id"]]
    projected = await registry._record_and_publish_event(
      record,
      terminal_event,
      strict=True,
    )
    assert projected is not None
    record.event_channel_projected_events.append(projected)
    process.returncode = exit_code

    await registry.wait(payload["task_id"], timeout_sec=1)

    assert record.state == state
    assert record.exit_code == exit_code
    assert record.error == error
    assert record.terminal_reason is None
    manifest = _read_manifest(tmp_path)
    assert manifest["error"] == error

  asyncio.run(_case())



@pytest.mark.parametrize(
  ("channel_outcome", "expected_error"),
  [
    (
      "cleanup-cancel",
      "reaper failed: autonomous process sentinel status is malformed",
    ),
    (
      "failure",
      "autonomous event channel failed: RuntimeError: channel boom",
    ),
    (
      "self-cancel",
      "autonomous event channel failed: CancelledError: channel cancelled itself",
    ),
  ],
)
def test_sentinel_status_failure_is_not_masked_by_cleanup_channel_cancellation(
  monkeypatch,
  tmp_path,
  channel_outcome: str,
  expected_error: str,
) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    channel_started = asyncio.Event()
    channel_cancelled = asyncio.Event()

    class MalformedStatusPipe:
      async def readline(self) -> bytes:
        await channel_started.wait()
        return b"not a sentinel status\n"

    class SentinelProcess(SlowFakeProcess):
      def __init__(self) -> None:
        super().__init__()
        self.stderr = MalformedStatusPipe()

    process = SentinelProcess()

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return process

    async def held_channel(_self, _task_id):
      channel_started.set()
      if channel_outcome == "failure":
        raise RuntimeError("channel boom")
      if channel_outcome == "self-cancel":
        raise asyncio.CancelledError("channel cancelled itself")
      try:
        await asyncio.Future()
      except asyncio.CancelledError:
        channel_cancelled.set()
        raise

    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    monkeypatch.setattr(
      autonomous_runner.AutonomousRegistry,
      "_drain_event_channel",
      held_channel,
    )
    monkeypatch.setattr(autonomous_runner, "_SPAWN_CLEANUP_GRACE_SEC", 0.01)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )
    record = registry._tasks[payload["task_id"]]
    assert record.reaper_task is not None
    await record.reaper_task

    assert channel_cancelled.is_set() is (channel_outcome == "cleanup-cancel")
    assert record.state == "failed"
    assert record.exit_code is None
    assert record.error == expected_error
    manifest = _read_manifest(tmp_path)
    assert manifest["state"] == "failed"
    assert manifest["error"] == expected_error

  asyncio.run(_case())


def test_sentinel_status_failure_is_not_masked_by_real_event_channel_abort(
  monkeypatch,
  tmp_path,
) -> None:
  """The reaper's own abort of the real event channel makes the blocked reader
  raise a transport/protocol error, not a cancellation; that error is cleanup
  collateral and must not replace the sentinel status failure."""

  async def _case() -> None:
    from agent_gateway import autonomous_event_channel
    from agent_gateway import autonomous_runner
    from agent_gateway import autonomous_runner_start

    peer_fds: list[int] = []

    class MalformedStatusPipe:
      async def readline(self) -> bytes:
        # Let the real drain block in its first receive before status fails.
        await asyncio.sleep(0.2)
        return b"not a sentinel status\n"

    class SentinelProcess(SlowFakeProcess):
      def __init__(self) -> None:
        super().__init__()
        self.stderr = MalformedStatusPipe()

    process = SentinelProcess()

    async def fake_exec(*args, **kwargs):
      _ = args
      # A live child keeps its end of the socketpair open, so the real
      # drain blocks in recv instead of seeing a peer close.
      peer_fds.append(
        os.dup(int(kwargs["env"]["AGENT_AUTONOMOUS_EVENT_CHANNEL_FD"]))
      )
      return process

    monkeypatch.setattr(
      autonomous_runner_start,
      "create_autonomous_event_channel",
      autonomous_event_channel.create_autonomous_event_channel,
    )
    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    monkeypatch.setattr(autonomous_runner, "_SPAWN_CLEANUP_GRACE_SEC", 0.5)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    try:
      payload = await registry.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="summarize",
        user_id=USER_ID,
        user_email=USER_EMAIL,
      )
      record = registry._tasks[payload["task_id"]]
      assert isinstance(
        record.event_channel,
        autonomous_event_channel.AutonomousEventChannelParent,
      )
      assert record.reaper_task is not None
      await asyncio.wait_for(record.reaper_task, timeout=5)

      assert record.event_channel.fileno() == -1
      assert record.state == "failed"
      assert record.exit_code is None
      expected_error = (
        "reaper failed: autonomous process sentinel status is malformed"
      )
      assert record.error == expected_error
      assert _read_manifest(tmp_path)["error"] == expected_error
    finally:
      for peer_fd in peer_fds:
        os.close(peer_fd)

  asyncio.run(_case())


def test_autonomous_manifest_updates_on_reaper_failure(monkeypatch, tmp_path) -> None:
  from agent_gateway import autonomous_runner

  async def fake_exec(*args, **kwargs):
    _ = args, kwargs
    return RaisingFakeProcess()

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  registry = _registry(tmp_path)
  async def start_and_wait() -> None:
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )
    await registry.wait(payload["task_id"], timeout_sec=1)

  asyncio.run(start_and_wait())

  manifest = _read_manifest(tmp_path)
  assert manifest["state"] == "failed"
  assert manifest["exit_code"] is None
  assert manifest["error"] == "reaper failed: reap boom"
  assert isinstance(manifest["completed_at"], float)


@pytest.mark.parametrize("state", ["starting", "queued", "waiting"])
def test_autonomous_reaper_terminalizes_non_running_active_states(monkeypatch, tmp_path, state: str) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    processes: list[SlowFakeProcess] = []

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      process = SlowFakeProcess()
      processes.append(process)
      return process

    monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )
    record = registry._tasks[payload["task_id"]]
    record.state = state
    await registry._record_and_publish_event(
      record,
      {
        "type": "stream_complete",
        "terminal_disposition": "completed",
      },
    )
    processes[0].returncode = 0

    await registry.wait(payload["task_id"], timeout_sec=1)

    manifest = _read_manifest(tmp_path)
    assert manifest["state"] == "completed"
    assert manifest["exit_code"] == 0
    assert isinstance(manifest["completed_at"], float)

  asyncio.run(_case())


def test_autonomous_manifest_updates_on_cancel(monkeypatch, tmp_path) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return SlowFakeProcess()

    monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )

    await registry.cancel(payload["task_id"])
    manifest = _read_manifest(tmp_path)
    assert manifest["state"] == "killed"
    assert manifest["exit_code"] == -15
    assert manifest["error"] == "Process terminated by user"
    assert isinstance(manifest["completed_at"], float)
    reaper_task = registry._tasks[payload["task_id"]].reaper_task
    assert reaper_task is not None
    assert reaper_task.done()

    await registry.shutdown(grace_sec=0.1)

  asyncio.run(_case())


def test_approval_delivery_quarantine_fails_the_active_run_and_finalisation_keeps_it(
  monkeypatch,
  tmp_path,
) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    process = SlowFakeProcess()

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return process

    class RecordingApprovalChannel:
      def __init__(self) -> None:
        self.close_calls = 0

      def close(self) -> None:
        self.close_calls += 1

    monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )
    task_id = payload["task_id"]
    record = registry._tasks[task_id]
    channel = RecordingApprovalChannel()
    record.approval_channel = channel  # type: ignore[assignment]
    assert process.returncode is None

    failed = await registry.fail_autonomous_approval_delivery(
      task_id,
      error="PermanentAutonomousApprovalDeliveryError: owner is gone",
    )

    expected_error = (
      "approval_delivery_quarantined: "
      "PermanentAutonomousApprovalDeliveryError: owner is gone"
    )
    assert failed is True
    assert channel.close_calls == 1
    assert record.approval_channel is None
    assert process.returncode == -15
    assert record.state == "failed"
    assert record.approval_delivery_quarantined is True
    assert record.error == expected_error
    assert _read_manifest(tmp_path)["state"] == "failed"

    reaper_task = record.reaper_task
    assert reaper_task is not None
    await reaper_task

    assert record.state == "failed"
    assert record.approval_delivery_quarantined is True
    assert record.error == expected_error
    manifest = _read_manifest(tmp_path)
    assert manifest["state"] == "failed"
    assert manifest["error"] == expected_error

    assert await registry.fail_autonomous_approval_delivery(
      task_id,
      error="again",
    ) is False
    assert record.error == expected_error

    await registry.shutdown(grace_sec=0.1)

  asyncio.run(_case())


def test_autonomous_cancel_manifest_failure_does_not_suppress_process_kill(
  monkeypatch,
  tmp_path,
) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    process = SlowFakeProcess()

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return process

    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )
    original_write = registry._write_task_manifest
    failed_request_write = False

    def raise_on_cancellation_request(record, *, checked: bool = False):
      nonlocal failed_request_write
      if record.cancellation_requested and not failed_request_write:
        failed_request_write = True
        raise OSError("injected cancellation manifest failure")
      return original_write(record, checked=checked)

    registry._write_task_manifest = raise_on_cancellation_request

    status = await registry.cancel(payload["task_id"])

    assert failed_request_write is True
    assert process.returncode == -15
    assert status["state"] == "killed"
    assert registry._tasks[payload["task_id"]].terminal_manifest_committed
    assert _read_manifest(tmp_path)["state"] == "killed"

  asyncio.run(_case())


def test_autonomous_manifest_updates_on_shutdown(monkeypatch, tmp_path) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return SlowFakeProcess()

    monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )

    await registry.shutdown(grace_sec=0.1)

    manifest = _read_manifest(tmp_path, payload["task_id"])
    assert manifest["state"] == "killed"
    assert manifest["exit_code"] == -15
    assert manifest["error"] == "Process terminated during gateway shutdown"
    assert isinstance(manifest["completed_at"], float)

  asyncio.run(_case())


def test_autonomous_shutdown_manifest_failure_does_not_suppress_process_kill(
  monkeypatch,
  tmp_path,
) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    process = SlowFakeProcess()

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return process

    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )
    original_write = registry._write_task_manifest
    failed_request_write = False

    def raise_on_shutdown_request(record, *, checked: bool = False):
      nonlocal failed_request_write
      if record.cancellation_requested and not failed_request_write:
        failed_request_write = True
        raise OSError("injected shutdown manifest failure")
      return original_write(record, checked=checked)

    registry._write_task_manifest = raise_on_shutdown_request

    await registry.shutdown(grace_sec=0.1)

    assert failed_request_write is True
    assert process.returncode == -15
    record = registry._tasks[payload["task_id"]]
    assert record.state == "killed"
    assert record.terminal_manifest_committed
    assert _read_manifest(tmp_path)["state"] == "killed"

  asyncio.run(_case())


def test_autonomous_manifest_updates_on_resume_linkage_append(monkeypatch, tmp_path) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return SlowFakeProcess()

    monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
    )
    try:
      record = registry._tasks[payload["task_id"]]
      record.resumed_as.append("bg_1")

      manifest = _read_manifest(tmp_path)
      assert manifest["resumed_as"] == ["bg_1"]
    finally:
      await registry.cancel(payload["task_id"])
      await registry.shutdown(grace_sec=0.1)

  asyncio.run(_case())


def test_autonomous_post_spawn_manifest_commit_failure_aborts_unowned_child(
  monkeypatch,
  tmp_path,
  caplog,
) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return SlowFakeProcess()

    monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)

    from agent_gateway.autonomous_run_store import Lost

    def fail_running_commit(_launch_id, _payload):
      return Lost(current=None)

    monkeypatch.setattr(registry._run_store, "finish_handoff", fail_running_commit)

    with caplog.at_level(logging.WARNING, logger="agent_gateway.autonomous_runner"):
      with pytest.raises(RuntimeError, match="commit running autonomous task manifest"):
        await registry.start(
          role="owner",
          profile="analyst",
          mode="task",
          task="summarize",
          user_id=USER_ID,
          user_email=USER_EMAIL,
        )

    if "bg_0" in registry._tasks and registry._tasks["bg_0"].reaper_task is not None:
      await registry._tasks["bg_0"].reaper_task
    assert registry._reserved_slots == 0
    launch_row = registry._run_store.launch_of(None, "bg_0")
    assert launch_row is not None and getattr(launch_row, "phase", None) == "unknown"

  asyncio.run(_case())


def test_autonomous_operator_message_idempotency_is_concurrent_safe(monkeypatch, tmp_path) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return SlowFakeProcess()

    monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
      channel="tui",
    )
    try:
      deliveries = await asyncio.gather(
        registry.send_operator_message(
          payload["run_id"],
          user_id=USER_ID,
          channel="tui",
          message="Check AWS exposure",
          message_id="msg-1",
        ),
        registry.send_operator_message(
          payload["run_id"],
          user_id=USER_ID,
          channel="tui",
          message="Check AWS exposure",
          message_id="msg-1",
        ),
      )
      assert sorted(delivery["delivery_status"] for delivery in deliveries) == ["delivered", "duplicate"]
      record = registry._tasks[payload["task_id"]]
      assert record.event_lines is not None
      assert record.operator_inbox_path is not None
      lines = record.operator_inbox_path.read_text(encoding="utf-8").splitlines()
      assert len(lines) == 1
      assert json.loads(lines[0])["message_id"] == "msg-1"
      assert [event["type"] for event in record.event_lines].count("parent_message_sent") == 1
      record.delivered_messages.clear()
      record.event_lines = [
        event for event in record.event_lines if event.get("type") != "parent_message_sent"
      ]
      with pytest.raises(
        RuntimeError,
        match="reused with different content",
      ):
        await registry.send_operator_message(
          payload["run_id"],
          user_id=USER_ID,
          channel="tui",
          message="Different retry text should not replace the inbox payload",
          message_id="msg-1",
        )
      assert len(record.operator_inbox_path.read_text(encoding="utf-8").splitlines()) == 1
      repaired_parent_events = [
        event
        for event in record.event_lines
        if event["type"] == "parent_message_sent"
      ]
      assert repaired_parent_events == []
    finally:
      await registry.cancel(payload["task_id"])
      await registry.shutdown(grace_sec=0.1)

  asyncio.run(_case())


def test_autonomous_parent_operator_byte_quota_rejects_before_append(
  monkeypatch,
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    _write_manifest(
      tmp_path,
      state="completed",
      channel="tui",
    )
    registry = _registry(tmp_path)
    record = registry._tasks["bg_0"]
    record.state = "running"
    record.proc = SlowFakeProcess()
    monkeypatch.setattr(
      autonomous_runner,
      "AUTONOMOUS_OPERATOR_AGGREGATE_BYTES_LIMIT",
      1,
    )

    with pytest.raises(RuntimeError, match="aggregate byte quota"):
      await registry.send_operator_message(
        record.control_run_id,
        user_id=USER_ID,
        channel="tui",
        message="bounded",
        message_id="message-1",
      )

    assert record.operator_inbox_path is not None
    assert record.operator_inbox_path.read_bytes() == b""

  asyncio.run(_case())


def test_autonomous_operator_message_rejects_after_stream_complete(monkeypatch, tmp_path) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return SlowFakeProcess()

    monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
      channel="tui",
    )
    try:
      record = registry._tasks[payload["task_id"]]
      assert record.event_lines is not None
      record.event_lines.append({"type": "stream_complete"})

      with pytest.raises(RuntimeError, match="no longer accepting messages"):
        await registry.send_operator_message(
          payload["run_id"],
          user_id=USER_ID,
          channel="tui",
          message="too late",
        )
      assert record.operator_inbox_path is not None
      assert record.operator_inbox_path.read_text(encoding="utf-8") == ""
    finally:
      await registry.cancel(payload["task_id"])
      await registry.shutdown(grace_sec=0.1)

  asyncio.run(_case())


def test_autonomous_operator_message_accepts_after_child_stream_complete(
  monkeypatch,
  tmp_path,
) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return SlowFakeProcess()

    monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="task",
      task="summarize",
      user_id=USER_ID,
      user_email=USER_EMAIL,
      channel="tui",
    )
    try:
      record = registry._tasks[payload["task_id"]]
      assert record.event_lines is not None
      record.event_lines.append({
        "type": "stream_complete",
        "terminal_disposition": "completed",
        "sub_agent_id": "sub0:spawned",
      })

      response = await registry.send_operator_message(
        payload["run_id"],
        user_id=USER_ID,
        channel="tui",
        message="parent is still running",
        message_id="msg-after-child-complete",
      )

      assert response["delivery_status"] == "delivered"
      assert record.operator_inbox_path is not None
      assert "parent is still running" in record.operator_inbox_path.read_text(
        encoding="utf-8",
      )
    finally:
      await registry.cancel(payload["task_id"])
      await registry.shutdown(grace_sec=0.1)

  asyncio.run(_case())


def test_autonomous_start_does_not_mutate_parent_environ(monkeypatch, tmp_path) -> None:
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  for key in CLAIM_ENV_KEYS:
    monkeypatch.delenv(key, raising=False)

  asyncio.run(_start_and_capture_env(monkeypatch, tmp_path))

  assert os.environ.get("AGENT_API_USER_CLAIM_HMAC_KEY") == HMAC_KEY
  for key in CLAIM_ENV_KEYS:
    assert os.environ.get(key) is None


def test_autonomous_start_scrubs_key_on_spawn_failure(monkeypatch, tmp_path) -> None:
  from agent_gateway import autonomous_runner

  captured_env: dict[str, str] = {}

  async def fake_exec(*args, **kwargs):
    captured_env.update(dict(kwargs["env"]))
    raise OSError("boom")

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  registry = _registry(tmp_path)

  with pytest.raises(RuntimeError, match="spawn failed"):
    asyncio.run(
      registry.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="summarize",
        user_id=USER_ID,
        user_email=USER_EMAIL,
      )
    )

  assert "AGENT_API_USER_CLAIM_HMAC_KEY" not in captured_env
  assert CLAIM_ENV_KEYS.isdisjoint(captured_env)
  assert os.environ.get("AGENT_API_USER_CLAIM_HMAC_KEY") == HMAC_KEY
  assert registry._tasks == {}
  assert registry._reserved_slots == 0
  assert not run_manifest_exists(tmp_path)


def test_autonomous_start_signs_identity_without_unsigned_aliases(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway.autonomous_launch_envelope import (
    AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
    verify_autonomous_launch_envelope,
  )

  env = asyncio.run(_start_and_capture_env(monkeypatch, tmp_path))

  for key in (
    "AUTONOMOUS_USER_ID",
    "AUTONOMOUS_RAW_USER_ID",
    "AUTONOMOUS_USER_SLUG",
    "AUTONOMOUS_USER_EMAIL",
  ):
    assert key not in env
  authority = verify_autonomous_launch_envelope(
    HMAC_KEY,
    Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
  ).session_authority.ordinary_authority
  assert authority is not None
  assert authority.user_id == USER_ID
  assert authority.raw_user_id == USER_ID
  assert authority.user_slug is None
  assert authority.user_email == USER_EMAIL


def test_autonomous_start_resolves_slug_metadata_to_canonical_owner(monkeypatch, tmp_path) -> None:
  from agent_gateway.autonomous_launch_envelope import (
    AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
    verify_autonomous_launch_envelope,
  )

  identity = fake_identity_resolver(
    "henry",
    risk_user_id=1,
    user_email=USER_EMAIL,
  )
  entry = {
    "key": "mcp-key-for-henry",
    "channel": "mcp",
    "slug": "henry",
    "email": USER_EMAIL,
    "risk_user_id": 1,
    "role": "owner",
    "extraneous_secret": "must-not-reach-child",
  }
  env = asyncio.run(
    _start_and_capture_env(
      monkeypatch,
      tmp_path,
      user_id="henry",
      user_email=USER_EMAIL,
      identity_resolver=lambda *_args, **_kwargs: identity,
      mcp_user_key_lookup=lambda *_args: entry,
    )
  )

  authority = verify_autonomous_launch_envelope(
    HMAC_KEY,
    Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
  ).session_authority.ordinary_authority
  assert authority is not None
  assert authority.user_id == "1"
  assert authority.raw_user_id == "henry"
  assert authority.user_slug == "henry"
  assert CLAIM_ENV_KEYS.isdisjoint(env)
  assert json.loads(env["GATEWAY_USER_KEYS"]) == [{
    "key": "mcp-key-for-henry",
    "slug": "henry",
    "email": USER_EMAIL,
    "risk_user_id": 1,
    "channel": "mcp",
    "role": "owner",
  }]
  assert "must-not-reach-child" not in env["GATEWAY_USER_KEYS"]


@pytest.mark.parametrize("session_role", ["invite", "owner"])
def test_a_placed_runtime_spawn_asks_for_the_childs_key_of_the_starting_sessions_role(
  monkeypatch, tmp_path, session_role,
) -> None:
  # The spawn is the one place a child's key is chosen: in a placed runtime it asks the lookup for the
  # children row of the role the run was started under (the signed launch record), never a fixed owner.
  from agent_gateway import autonomous_runner_start

  monkeypatch.setattr(autonomous_runner_start, "load_user_runtime_credentials", lambda _environ: object())
  asked: list[tuple[str | None, frozenset[str] | None]] = []

  def lookup(user_id, user_email, *, run_role=None, run_capabilities=None):
    asked.append((run_role, run_capabilities))
    return {
      "key": f"children-key-{run_role}", "channel": "mcp", "slug": "henry", "email": USER_EMAIL,
      "risk_user_id": 1, "role": run_role,
    }

  env = asyncio.run(_start_and_capture_env(
    monkeypatch, tmp_path, mcp_user_key_lookup=lookup, start_overrides={"role": session_role},
  ))

  assert asked == [(session_role, frozenset())]
  (row,) = json.loads(env["GATEWAY_USER_KEYS"])
  assert (row["key"], row["role"]) == (f"children-key-{session_role}", session_role)


def test_autonomous_skill_start_seals_session_authority_from_admitted_identity(
  monkeypatch,
  tmp_path,
) -> None:
  from dataclasses import replace

  from agent_gateway import autonomous_runner, autonomous_runner_start
  from agent_gateway.admission import (
    AdmissionOwners,
    AdmittedChildIdentity,
    AdmittedContext,
    OperationRegistration,
    SpawnRequest,
    admit,
    root_context_from_identity,
  )
  from agent_gateway.approval_route import NO_APPROVAL_ROUTE
  from agent_gateway.autonomous_launch_envelope import (
    AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
    verify_autonomous_launch_envelope,
  )
  from agent_gateway.containment_settings import ContainmentSettings
  from agent_workflow_contracts import ResolvedAuthority
  from agent_workflow_contracts.models import (
    AdmittedResearchBinding,
    AdmittedTenant,
    ToolGrant,
  )
  from gateway_test_support.capability_execution_test_support import (
    stub_capability_execution_resolver,
  )

  def resolver_must_not_run(*_args, **_kwargs):
    raise AssertionError("an admitted launch must not resolve identity beside admit()")

  monkeypatch.setattr(autonomous_runner_start, "_start_identity_payload", resolver_must_not_run)
  captured: dict[str, str] = {}

  async def fake_exec(*args, **kwargs):
    captured.update(dict(kwargs["env"]))
    return FakeProcess()

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  parent = root_context_from_identity(
    tenant=AdmittedTenant(tenant_id=TENANT_ID, storage_id=USER_ID, role="owner"),
    job_id="launch-root",
    tool_ids=None,
    withheld_tools=frozenset(),
    research_binding=AdmittedResearchBinding(),
    approval_route=NO_APPROVAL_ROUTE,
    selection_provenance=None,
  )
  requests = []

  def admitting_binding(request):
    requests.append(request)
    binding = _test_autonomous_capability_binding(request)
    admitted = admit(
      SpawnRequest(operation="risk.scan", task=request.task or ""),
      parent,
      owners=AdmissionOwners(
        operation=OperationRegistration(
          name="risk.scan",
          execution_class=binding.bind.capability_id,
          route_ceiling=frozenset(),
          operation_routes=frozenset(),
        ),
        capability_execution_resolver=stub_capability_execution_resolver(),
        route_registered=lambda _tool_id: False,
        resolve_tool_authority=lambda _tool_ids: ResolvedAuthority(
          operation_name="risk.scan",
          grant=ToolGrant(grant_id="grant-admitted", tools=(), digest="sha256:" + "0" * 64),
        ),
        containment=ContainmentSettings(),
        env_names=request.env_names,
        frozen_bind=binding.bind,
        identity=AdmittedChildIdentity(
          user_id=request.owner_user_id,
          raw_user_id=request.raw_user_id,
          user_email=request.user_email,
          user_slug="admitted-slug",
          risk_user_id=request.risk_user_id,
          user_aliases=(*request.user_aliases, "admitted-slug"),
          identity_status="admitted",
          role="owner",
        ),
      ),
    )
    assert isinstance(admitted, AdmittedContext)
    return replace(binding, admitted=admitted)

  registry = _registry(tmp_path, identity_resolver=resolver_must_not_run)
  registry._autonomous_capability_binding_resolver = admitting_binding

  async def run():
    payload = await registry.start(
      role="owner",
      profile="analyst",
      mode="skill",
      skill="risk.scan",
      context="inspect current book",
      user_id="henry",
      user_email=USER_EMAIL,
      owner_user_id=USER_ID,
      risk_user_id=1,
      parent=parent,
    )
    await registry.wait(payload["task_id"], timeout_sec=1)
    return registry._tasks[payload["task_id"]]

  record = asyncio.run(run())

  assert requests[0].parent is parent
  assert requests[0].role == "owner"
  authority = verify_autonomous_launch_envelope(
    HMAC_KEY,
    Path(captured[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
  ).session_authority.ordinary_authority
  assert authority is not None
  assert (
    authority.user_id,
    authority.owner_user_id,
    authority.raw_user_id,
    authority.user_email,
    authority.user_slug,
    authority.risk_user_id,
    authority.identity_status,
    authority.role,
  ) == (USER_ID, USER_ID, "henry", USER_EMAIL, "admitted-slug", 1, "admitted", "owner")
  assert authority.user_aliases[-1] == "admitted-slug"
  assert (record.user_slug, record.identity_status, record.user_aliases[-1]) == (
    "admitted-slug", "admitted", "admitted-slug",
  )


def test_autonomous_start_narrows_mcp_key_by_envelope_session_slug(
  monkeypatch,
  tmp_path,
) -> None:
  lookups = []

  def lookup(user_id, user_email):
    lookups.append((user_id, user_email))
    return {
      "key": "mcp-key-for-henry",
      "channel": "mcp",
      "slug": "henry",
      "email": USER_EMAIL,
      "risk_user_id": 1,
      "role": "owner",
    }

  env = asyncio.run(
    _start_and_capture_env(
      monkeypatch,
      tmp_path,
      user_id="henry",
      user_email=USER_EMAIL,
      owner_user_id="henry",
      user_slug="henry",
      mcp_user_key_lookup=lookup,
    )
  )

  assert json.loads(env["GATEWAY_USER_KEYS"])[0]["slug"] == "henry"
  assert lookups == [("henry", USER_EMAIL)]


def test_autonomous_start_contains_mcp_lookup_system_exit(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner

  spawned = False

  async def fake_exec(*_args, **_kwargs):
    nonlocal spawned
    spawned = True
    return FakeProcess()

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  def malformed_lookup(*_args):
    raise SystemExit("sensitive lookup detail")

  registry = _registry(tmp_path, mcp_user_key_lookup=malformed_lookup)

  with pytest.raises(
    RuntimeError,
    match="autonomous spawn refused: GATEWAY_USER_KEYS is malformed",
  ):
    asyncio.run(
      registry.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="summarize",
        user_id=USER_ID,
        user_email=USER_EMAIL,
      )
    )

  assert spawned is False
  assert registry._tasks == {}
  assert registry._reserved_slots == 0
  assert not run_manifest_exists(tmp_path)


@pytest.mark.parametrize(
  ("entry", "error"),
  (
    (
      {
        "key": "",
        "slug": "henry",
        "email": USER_EMAIL,
        "risk_user_id": 1,
        "channel": "mcp",
        "role": "owner",
      },
      "entry key is empty",
    ),
    (
      {
        "key": "mcp-key-for-henry",
        "slug": "henry",
        "email": USER_EMAIL,
        "risk_user_id": 1,
        "channel": "cli",
        "role": "owner",
      },
      "a child is never a person",
    ),
    (
      None,
      "no GATEWAY_USER_KEYS channel='mcp' entry for user '1'",
    ),
  ),
)
def test_autonomous_start_refuses_unusable_mcp_entry_without_spawning(
  monkeypatch,
  tmp_path,
  entry,
  error,
) -> None:
  from agent_gateway import autonomous_runner

  async def fake_exec(*_args, **_kwargs):
    raise AssertionError("MCP key refusal must precede spawn")

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  registry = _registry(tmp_path, mcp_user_key_lookup=lambda *_args: entry)

  with pytest.raises(RuntimeError, match=error) as exc_info:
    asyncio.run(
      registry.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="summarize",
        user_id=USER_ID,
        user_email=USER_EMAIL,
      )
    )

  if entry and entry["key"]:
    assert entry["key"] not in str(exc_info.value)
  assert registry._tasks == {}
  assert registry._reserved_slots == 0


def test_autonomous_start_refuses_absent_mcp_lookup(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner

  async def fake_exec(*_args, **_kwargs):
    raise AssertionError("missing MCP lookup must precede spawn")

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  registry = _registry(tmp_path, mcp_user_key_lookup=None)

  with pytest.raises(RuntimeError, match="MCP user key lookup is not configured"):
    asyncio.run(
      registry.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="summarize",
        user_id=USER_ID,
        user_email=USER_EMAIL,
      )
    )

  assert registry._tasks == {}
  assert registry._reserved_slots == 0


def test_autonomous_start_contains_identity_resolver_system_exit(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner

  def fail_resolution(*_args, **_kwargs):
    raise SystemExit("sensitive identity detail")

  async def fake_exec(*_args, **_kwargs):
    raise AssertionError("identity resolution failure must precede spawn")

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  registry = _registry(tmp_path, identity_resolver=fail_resolution)

  with pytest.raises(RuntimeError, match="GATEWAY_USER_KEYS is malformed") as exc_info:
    asyncio.run(
      registry.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="summarize",
        user_id=USER_ID,
        user_email=USER_EMAIL,
      )
    )

  assert "sensitive identity detail" not in str(exc_info.value)
  assert registry._tasks == {}
  assert registry._reserved_slots == 0


def test_autonomous_start_scrubs_preexisting_unsigned_identity(
  monkeypatch,
  tmp_path,
) -> None:
  monkeypatch.setenv("AUTONOMOUS_USER_ID", "other")
  monkeypatch.setenv("AUTONOMOUS_USER_EMAIL", "other@example.com")

  env = asyncio.run(_start_and_capture_env(monkeypatch, tmp_path))

  assert "AUTONOMOUS_USER_ID" not in env
  assert "AUTONOMOUS_RAW_USER_ID" not in env
  assert "AUTONOMOUS_USER_SLUG" not in env
  assert "AUTONOMOUS_USER_EMAIL" not in env
  assert CLAIM_ENV_KEYS.isdisjoint(env)


def test_autonomous_start_scrubs_ambient_credential_and_profile_dev_authority(
  monkeypatch,
  tmp_path,
) -> None:
  authority_env_names = (
    "AGENT_AUTONOMOUS_USER_CREDENTIAL_HANDOFF",
    "ANALYST_DEV_MODE",
    "ADVISOR_DEV_MODE",
    "RESEARCH_PRODUCER_DEV_MODE",
  )
  dev_tuning_env_names = (
    "ANALYST_DEV_MAX_BUDGET_USD",
    "ANALYST_DEV_MAX_TURNS",
    "ANALYST_DEV_STREAM_STALL_TIMEOUT",
    "ANALYST_DEV_TIMEOUT",
  )
  for env_name in (*authority_env_names, *dev_tuning_env_names):
    monkeypatch.setenv(env_name, "hostile-ambient-value")

  non_dev_env = asyncio.run(
    _start_and_capture_env(
      monkeypatch,
      tmp_path / "non-dev",
      start_overrides={
        "mode": "skill",
        "task": None,
        "skill": "earnings-review",
      },
    )
  )
  assert all(
    env_name not in non_dev_env
    for env_name in (*authority_env_names, *dev_tuning_env_names)
  )

  task_env = asyncio.run(
    _start_and_capture_env(
      monkeypatch,
      tmp_path / "task",
      start_overrides={
        "mode": "task",
        "task": "complete a product task",
        "skill": None,
      },
    )
  )
  assert all(
    env_name not in task_env
    for env_name in (*authority_env_names, *dev_tuning_env_names)
  )

def test_autonomous_start_fails_without_installed_claim_authority(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner
  from agent_gateway.autonomous_runner import AutonomousRegistry

  called = False

  async def fake_exec(*args, **kwargs):
    nonlocal called
    called = True
    return FakeProcess()

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  registry = _launching_under(AutonomousRegistry(
    api_dir=tmp_path,
    tenant_id=TENANT_ID,
    python_executable="python3",
    log_dir=tmp_path,
    max_running=1,
    service_provider_handles={
      "anthropic": _test_service_credential_handle(),
    },
    autonomous_capability_binding_resolver=(
      _test_autonomous_capability_binding
    ),
    identity_resolver=fake_identity_resolver,
    mcp_user_key_lookup=fake_mcp_user_key_lookup,
  ))

  with pytest.raises(
    RuntimeError,
    match="requires installed claim-signing authority",
  ):
    asyncio.run(
      registry.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="summarize",
        user_id=USER_ID,
        user_email=USER_EMAIL,
      )
    )

  assert called is False
  assert registry._tasks == {}
  assert registry._reserved_slots == 0
  assert not run_manifest_exists(tmp_path)


def test_event_evidence_concurrent_callers_are_durable_before_publish(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner

  _write_manifest(tmp_path, state="interrupted")
  bus = RecordingEventBus()
  registry = _registry(tmp_path)
  registry.set_user_event_bus(bus)
  record = registry._tasks["bg_0"]
  original_append = autonomous_runner.append_open_json_record
  first_started = threading.Event()
  release_first = threading.Event()
  append_order: list[int] = []

  def ordered_append(path, *, expected_device, expected_inode, payload):
    append_order.append(payload["idx"])
    if payload["idx"] == 1:
      first_started.set()
      assert release_first.wait(timeout=2)
    original_append(
      path,
      expected_device=expected_device,
      expected_inode=expected_inode,
      payload=payload,
    )

  monkeypatch.setattr(autonomous_runner, "append_open_json_record", ordered_append)

  async def case() -> None:
    first = asyncio.create_task(
      registry._record_and_publish_event(record, {"type": "ordered", "idx": 1})
    )
    assert await asyncio.to_thread(first_started.wait, 2)
    second = asyncio.create_task(
      registry._record_and_publish_event(record, {"type": "ordered", "idx": 2})
    )
    await asyncio.sleep(0)
    assert append_order == [1]
    release_first.set()
    await asyncio.gather(first, second)

  asyncio.run(case())

  assert append_order == [1, 2]
  assert [payload["event"]["idx"] for name, payload in bus.calls if name == "publish"] == [1, 2]
  assert record.events_path is not None
  assert [json.loads(line)["idx"] for line in record.events_path.read_text().splitlines()] == [1, 2]


def test_event_evidence_burst_append_does_not_starve_event_loop(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner

  _write_manifest(tmp_path, state="interrupted")
  registry = _registry(tmp_path)
  record = registry._tasks["bg_0"]
  original_append = autonomous_runner.append_open_json_record

  def slow_append(*args, **kwargs):
    threading.Event().wait(0.01)
    return original_append(*args, **kwargs)

  monkeypatch.setattr(autonomous_runner, "append_open_json_record", slow_append)

  async def case() -> int:
    running = True
    heartbeats = 0

    async def heartbeat() -> None:
      nonlocal heartbeats
      while running:
        heartbeats += 1
        await asyncio.sleep(0)

    pulse = asyncio.create_task(heartbeat())
    await asyncio.gather(*(
      registry._record_and_publish_event(
        record,
        {"type": "burst", "idx": idx},
      )
      for idx in range(12)
    ))
    running = False
    await pulse
    return heartbeats

  assert asyncio.run(case()) > 100


def test_event_evidence_cancellation_waits_for_worker_before_unlock(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner

  _write_manifest(tmp_path, state="interrupted")
  registry = _registry(tmp_path)
  record = registry._tasks["bg_0"]
  original_append = autonomous_runner.append_open_json_record
  first_started = threading.Event()
  release_first = threading.Event()
  append_order: list[int] = []

  def blocking_append(path, *, expected_device, expected_inode, payload):
    append_order.append(payload["idx"])
    if payload["idx"] == 1:
      first_started.set()
      assert release_first.wait(timeout=2)
    original_append(
      path,
      expected_device=expected_device,
      expected_inode=expected_inode,
      payload=payload,
    )

  monkeypatch.setattr(autonomous_runner, "append_open_json_record", blocking_append)

  async def case() -> None:
    first = asyncio.create_task(
      registry._record_and_publish_event(record, {"type": "cancel", "idx": 1})
    )
    assert await asyncio.to_thread(first_started.wait, 2)
    first.cancel()
    second = asyncio.create_task(
      registry._record_and_publish_event(record, {"type": "cancel", "idx": 2})
    )
    await asyncio.sleep(0)
    assert append_order == [1]
    release_first.set()
    with pytest.raises(asyncio.CancelledError):
      await first
    await second

  asyncio.run(case())

  assert append_order == [1, 2]
  assert record.events_path is not None
  assert record.event_lines is not None
  assert [json.loads(line)["idx"] for line in record.events_path.read_text().splitlines()] == [1, 2]
  assert [event["idx"] for event in record.event_lines if event.get("type") == "cancel"] == [2]


def test_event_evidence_cancelled_worker_terminates_wait(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner

  _write_manifest(tmp_path, state="interrupted")
  registry = _registry(tmp_path)
  record = registry._tasks["bg_0"]
  append_started = threading.Event()
  release_append = threading.Event()
  original_create_task = asyncio.create_task
  worker_tasks: list[asyncio.Task] = []

  def blocking_append(_record, _event):
    append_started.set()
    assert release_append.wait(timeout=2)

  def capture_worker(coro):
    worker = original_create_task(coro)
    worker_tasks.append(worker)
    return worker

  monkeypatch.setattr(registry, "_append_event_evidence_sync", blocking_append)
  monkeypatch.setattr(autonomous_runner.asyncio, "create_task", capture_worker)

  async def case() -> None:
    caller = original_create_task(
      registry._record_and_publish_event(record, {"type": "worker-cancel"})
    )
    assert await asyncio.to_thread(append_started.wait, 2)
    assert len(worker_tasks) == 1
    worker_tasks[0].cancel()
    try:
      with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(caller, timeout=0.5)
    finally:
      release_append.set()

  asyncio.run(case())


@pytest.mark.parametrize("stream_recovered", [True, False])
def test_event_evidence_any_live_append_failure_fences_strict_false(
  monkeypatch,
  tmp_path,
  stream_recovered,
) -> None:
  from agent_gateway.autonomous_control_files import AutonomousControlAppendError

  _write_manifest(tmp_path, state="interrupted")
  registry = _registry(tmp_path)
  record = registry._tasks["bg_0"]
  record.proc = SlowFakeProcess()
  signals: list[int] = []

  def fail_append(_record, _event):
    raise AutonomousControlAppendError(
      "injected evidence failure",
      stream_recovered=stream_recovered,
    )

  monkeypatch.setattr(registry, "_append_event_evidence_sync", fail_append)
  monkeypatch.setattr(
    registry,
    "_signal_owned_process_group",
    lambda _record, sig: signals.append(sig) or True,
  )

  with pytest.raises(AutonomousControlAppendError):
    asyncio.run(
      registry._record_and_publish_event(record, {"type": "fence"})
    )

  assert record.cancellation_requested is True
  assert record.error is not None
  assert record.event_lines is not None
  assert "Autonomous event evidence append failure" in record.error
  assert signals == [signal.SIGTERM]
  assert not any(event.get("type") == "fence" for event in record.event_lines)


def test_event_evidence_processless_append_failure_degrades_without_fence(
  monkeypatch,
  tmp_path,
) -> None:
  _write_manifest(tmp_path, state="interrupted")
  registry = _registry(tmp_path)
  record = registry._tasks["bg_0"]

  def fail_append(_record, _event):
    raise OSError("injected adoption failure")

  monkeypatch.setattr(registry, "_append_event_evidence_sync", fail_append)
  result = asyncio.run(
    registry._record_and_publish_event(record, {"type": "run_resumed"})
  )

  assert result is None
  assert record.events_evidence_status == "unreadable"
  assert record.cancellation_requested is False


def test_torn_event_tail_is_repaired_on_adoption_and_next_restart_recovers_append(
  tmp_path,
) -> None:
  _write_manifest(tmp_path, state="interrupted")
  events_path = tmp_path / "bg_0.events.jsonl"
  events_path.write_bytes(b'{"type":"before","ts":1}\n{"type":"torn"')
  first_registry = _registry(tmp_path)
  first_record = first_registry._tasks["bg_0"]

  assert first_record.event_lines == [{"type": "before", "ts": 1}]
  assert first_record.events_evidence_status == "partial_malformed"
  asyncio.run(
    first_registry._record_and_publish_event(
      first_record,
      {"type": "after", "ts": 2},
    )
  )

  second_record = _registry(tmp_path)._tasks["bg_0"]
  assert second_record.event_lines is not None
  assert [event["type"] for event in second_record.event_lines] == ["before", "after"]


def test_missing_event_file_adoption_fsyncs_directory_before_append_and_rehydrates(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner

  _write_manifest(tmp_path, state="interrupted")
  registry = _registry(tmp_path)
  record = registry._tasks["bg_0"]
  operations: list[str] = []
  real_dir_fsync = autonomous_runner.fsync_owned_file_directory
  real_append = autonomous_runner.append_open_json_record

  def observed_dir_fsync(path):
    operations.append("directory_fsync")
    real_dir_fsync(path)

  def observed_append(*args, **kwargs):
    operations.append("append")
    real_append(*args, **kwargs)

  monkeypatch.setattr(autonomous_runner, "fsync_owned_file_directory", observed_dir_fsync)
  monkeypatch.setattr(autonomous_runner, "append_open_json_record", observed_append)
  asyncio.run(
    registry._record_and_publish_event(record, {"type": "adopted", "ts": 3})
  )

  assert operations == ["directory_fsync", "append"]
  assert _registry(tmp_path)._tasks["bg_0"].event_lines == [
    {
      "type": "adopted",
      "ts": 3,
      "run_id": "bg_0",
      "control_run_id": "bg_0",
    }
  ]


def test_oversized_event_evidence_tail_load_is_structured(
  monkeypatch,
  tmp_path,
  caplog,
) -> None:
  from agent_gateway import autonomous_runner_state

  assert autonomous_runner_state._REHYDRATE_EVENTS_SIZE_CAP_BYTES == 32 * 1024 * 1024
  assert autonomous_runner_state._REHYDRATE_EVENTS_TAIL_LINES == 10_000

  _write_manifest(tmp_path, state="completed")
  (tmp_path / "bg_0.events.jsonl").write_text(
    "".join(json.dumps({"type": "tail", "idx": idx}) + "\n" for idx in range(8)),
    encoding="utf-8",
  )
  monkeypatch.setattr(autonomous_runner_state, "_REHYDRATE_EVENTS_SIZE_CAP_BYTES", 1)
  monkeypatch.setattr(autonomous_runner_state, "_REHYDRATE_EVENTS_TAIL_LINES", 3)

  with caplog.at_level("WARNING", logger="agent_gateway.autonomous_runner"):
    record = _registry(tmp_path)._tasks["bg_0"]
  assert record.events_evidence_status == "tail_truncated"
  assert record.event_lines is not None
  assert [event["idx"] for event in record.event_lines] == [5, 6, 7]
  assert record.events_truncation_metadata is not None
  assert record.events_truncation_metadata["dropped_lines"] == 5
  assert record.events_truncation_metadata["retained_lines"] == 3
  assert any("tail-truncated event history" in rec.getMessage() for rec in caplog.records)

@pytest.mark.parametrize(
  ("manifest_state", "manifest_error"),
  [
    ("completed", None),
    ("failed", "recorded failure"),
    ("killed", "cancelled"),
    ("interrupted", "restart"),
    ("budget_limited", "limited"),
    ("budget_exceeded", "exceeded"),
    ("blocked", "blocked"),
  ],
)
def test_rehydrated_terminal_state_matrix_preserves_recorded_precedence(
  tmp_path,
  manifest_state,
  manifest_error,
) -> None:
  _write_manifest(
    tmp_path,
    state=manifest_state,
    error=manifest_error,
    terminal_reason=None,
  )
  (tmp_path / "bg_0.events.jsonl").write_text(
    json.dumps({"type": "stream_complete", "terminal_disposition": "interrupted", "ts": 7}) + "\n",
    encoding="utf-8",
  )

  record = _registry(tmp_path)._tasks["bg_0"]
  if manifest_state == "completed":
    assert record.state == "interrupted"
    assert record.error is None
  elif manifest_state in {"budget_limited", "budget_exceeded"}:
    # Manifests written before 61babe3020a6 read as the interrupt they were.
    assert record.state == "interrupted"
    assert record.error == manifest_error
  else:
    assert record.state == manifest_state
    assert record.error == manifest_error


def test_finished_manifest_without_terminal_event_rehydrates_interrupted(tmp_path) -> None:
  _write_manifest(tmp_path, state="finished", error=None, completed_at=None)
  (tmp_path / "bg_0.events.jsonl").write_text(
    '{"type":"text_delta","ts":8}\n',
    encoding="utf-8",
  )

  record = _registry(tmp_path)._tasks["bg_0"]
  assert record.state == "interrupted"
  assert record.error == "gateway restarted while run was active"
  assert record.completed_at == 8.0


@pytest.mark.parametrize("active_state", ["running", "approval_pending", "queued", "waiting", "remediating"])
def test_rehydrated_active_state_matrix_uses_event_timestamp(
  tmp_path,
  active_state,
) -> None:
  _write_manifest(tmp_path, state=active_state, error=None, completed_at=None)
  (tmp_path / "bg_0.events.jsonl").write_text(
    '{"type":"text_delta","ts":9}\n',
    encoding="utf-8",
  )

  record = _registry(tmp_path)._tasks["bg_0"]
  assert record.state == "interrupted"
  assert record.completed_at == 9.0


@pytest.mark.parametrize("shape", ["escape", "cross_task", "symlink", "hard_link"])
def test_event_evidence_path_and_identity_containment(tmp_path, shape) -> None:
  manifest = _write_manifest(tmp_path, state="completed")
  canonical = tmp_path / "bg_0.events.jsonl"
  outside = tmp_path / "outside.events.jsonl"
  outside.write_text('{"type":"outside"}\n', encoding="utf-8")
  if shape == "escape":
    manifest["events_path"] = str(tmp_path.parent / "escaped.events.jsonl")
  elif shape == "cross_task":
    manifest["events_path"] = str(tmp_path / "bg_1.events.jsonl")
  elif shape == "symlink":
    canonical.symlink_to(outside)
  else:
    os.link(outside, canonical)
  store_run_manifest(tmp_path, manifest)

  record = _registry(tmp_path)._tasks["bg_0"]
  assert record.event_lines == []
  assert record.events_evidence_status == (
    "path_mismatch" if shape in {"escape", "cross_task"} else "unreadable"
  )


# --- F-4 zombie-run regression pins (blocker-hunt live battery 2026-08-11) ---
#
# Live incident bg_150: the autonomous child crashed pre-admission (before
# sending any event), the parked sentinel reported the exit, and the reaper
# then died on an unhandled PermissionError from os.killpg (Darwin EPERM
# against a mid-exit process group). Nothing else flips the record, so the
# run stayed state="running" forever and cancel replayed the stored
# PermissionError as an HTTP 500. These tests pin: (1) a child that dies
# without sending events still reaches a terminal failed state carrying its
# real error, (2) killpg EPERM is absorbed as a cleanup failure, (3) even an
# unexpected reaper crash forces a terminal disposition, and (4) cancel
# survives signalling failures instead of erroring.


class _SilentEventChannelParent:
  """Event channel whose child never sends any event before dying."""

  channel_id = "b" * 64

  def __init__(self, child: _FakeEventChannelChild) -> None:
    self._child = child
    self._process: _FakeProcessIdentity | None = None
    self._exited = threading.Event()
    self._closed = threading.Event()

  def attach_process(self, process: _FakeProcessIdentity) -> None:
    self._process = process

  def notify_process_exit(
    self,
    process: _FakeProcessIdentity,
    returncode: int | None,
  ) -> None:
    if process is self._process and returncode is not None:
      self._exited.set()

  def receive_next(
    self,
    *,
    timeout_seconds: float | None = None,
    unbounded_stream: bool | None = None,
  ):
    _ = timeout_seconds, unbounded_stream
    while not self._exited.wait(0.01):
      if self._closed.is_set():
        break
    raise RuntimeError(
      "autonomous event channel peer closed before any event"
    )

  def acknowledge(self, stream, *, timeout_seconds: float | None = None):
    raise AssertionError("silent event channel has no events to acknowledge")

  def close(self) -> None:
    self._closed.set()
    self._child.close_all()

  def interrupt(self) -> None:
    self.close()


class _SilentEventChannelPair:
  def __init__(self) -> None:
    self.child = _FakeEventChannelChild()
    self.parent = _SilentEventChannelParent(self.child)


def _install_silent_event_channel(monkeypatch) -> None:
  from agent_gateway import autonomous_runner_start

  def factory(**_kwargs):
    global _LAST_FAKE_EVENT_CHANNEL
    pair = _SilentEventChannelPair()
    _LAST_FAKE_EVENT_CHANNEL = pair.parent
    return pair

  monkeypatch.setattr(
    autonomous_runner_start,
    "create_autonomous_event_channel",
    factory,
  )


class _ParkedSentinelStderr:
  """Sentinel status pipe: reports the child's exit once, then stays open."""

  def __init__(self, status_line: bytes) -> None:
    self._status_line = status_line
    self._delivered = False
    self._never = asyncio.Event()

  async def readline(self) -> bytes:
    if not self._delivered:
      self._delivered = True
      return self._status_line
    await self._never.wait()
    return b""


class ParkedSentinelFakeProcess(_FakeProcessIdentity):
  """Models the real sentinel: reports the child's exit on its stderr status
  pipe but parks forever afterwards (it ignores SIGTERM by design)."""

  def __init__(self, child_returncode: int = 1) -> None:
    super().__init__()
    self.stderr = _ParkedSentinelStderr(
      json.dumps(
        {"kind": "exited", "returncode": child_returncode, "version": 1},
        sort_keys=True,
        separators=(",", ":"),
      ).encode("utf-8")
      + b"\n"
    )

  async def wait(self) -> int:
    while self.returncode is None:
      await asyncio.sleep(0.01)
    return self.returncode


class _StartKwargs(TypedDict):
  role: str
  profile: str
  mode: str
  task: str


_START_KWARGS: _StartKwargs = {
  "role": "owner",
  "profile": "analyst",
  "mode": "task",
  "task": "summarize",
}


def test_autonomous_child_death_before_any_events_reaches_failed_terminal_state(
  monkeypatch,
  tmp_path,
) -> None:
  """A child that dies pre-admission, without sending a single event, must
  still drive the run record to a terminal failed state that carries the
  child's real error (its exit code), and cancel afterwards must reconcile
  instead of raising."""

  async def _case() -> None:
    from agent_gateway import autonomous_runner

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return FailingFakeProcess()

    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    _install_silent_event_channel(monkeypatch)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      user_id=USER_ID,
      user_email=USER_EMAIL,
      **_START_KWARGS,
    )

    status = await registry.wait(payload["task_id"], timeout_sec=2)

    record = registry._tasks[payload["task_id"]]
    assert record.reaper_task is not None
    # wait() returns as soon as the record is terminal; the reaper may still
    # be finishing its terminal publish. It must complete without raising.
    await asyncio.wait_for(asyncio.shield(record.reaper_task), timeout=5)
    assert status["state"] == "failed"
    assert record.reaper_task.done()
    assert record.reaper_task.exception() is None
    manifest = _read_manifest(tmp_path)
    assert manifest["state"] == "failed"
    assert manifest["exit_code"] == 1
    assert "Process exited with code 1" in manifest["error"]
    assert isinstance(manifest["completed_at"], float)

    cancel_status = await registry.cancel(payload["task_id"])
    assert cancel_status["state"] == "failed"

  asyncio.run(_case())


def test_autonomous_reaper_absorbs_killpg_eperm_and_fails_run(
  monkeypatch,
  tmp_path,
) -> None:
  """bg_150 pin: killpg raising EPERM (Darwin, mid-exit group) during reap
  cleanup must be recorded as a cleanup failure, not crash the reaper and
  strand the run in state="running"."""

  async def _case() -> None:
    from agent_gateway import autonomous_runner

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return ParkedSentinelFakeProcess(child_returncode=1)

    def eperm_killpg(process_group_id: int, signal_number: int) -> None:
      _ = process_group_id, signal_number
      raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    monkeypatch.setattr(autonomous_runner, "_signal_process_group", eperm_killpg)
    monkeypatch.setattr(autonomous_runner, "_POST_EXIT_SETTLE_SECONDS", 0.05)
    monkeypatch.setattr(autonomous_runner, "_SPAWN_CLEANUP_GRACE_SEC", 0.1)
    _install_silent_event_channel(monkeypatch)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      user_id=USER_ID,
      user_email=USER_EMAIL,
      **_START_KWARGS,
    )

    status = await registry.wait(payload["task_id"], timeout_sec=5)

    record = registry._tasks[payload["task_id"]]
    assert record.reaper_task is not None
    await asyncio.wait_for(asyncio.shield(record.reaper_task), timeout=5)
    assert status["state"] == "failed"
    assert record.reaper_task.done()
    assert record.reaper_task.exception() is None
    manifest = _read_manifest(tmp_path)
    assert manifest["state"] == "failed"
    assert manifest["exit_code"] == 1
    assert "Process exited with code 1" in manifest["error"]
    assert "Operation not permitted" in manifest["error"]

    cancel_status = await registry.cancel(payload["task_id"])
    assert cancel_status["state"] == "failed"

  asyncio.run(_case())


def test_autonomous_reaper_crash_still_commits_terminal_failure(
  monkeypatch,
  tmp_path,
) -> None:
  """Even an unexpected exception escaping the reap flow itself must force
  the record to a terminal failed state instead of leaving a zombie."""

  async def _case() -> None:
    from agent_gateway import autonomous_runner

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return ParkedSentinelFakeProcess(child_returncode=1)

    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    monkeypatch.setattr(autonomous_runner, "_POST_EXIT_SETTLE_SECONDS", 0.05)
    monkeypatch.setattr(autonomous_runner, "_SPAWN_CLEANUP_GRACE_SEC", 0.1)
    _install_silent_event_channel(monkeypatch)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)

    def raw_permission_error(record, signal_number):
      _ = record, signal_number
      raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(
      registry,
      "_signal_owned_process_group",
      raw_permission_error,
    )
    payload = await registry.start(
      user_id=USER_ID,
      user_email=USER_EMAIL,
      **_START_KWARGS,
    )

    status = await registry.wait(payload["task_id"], timeout_sec=5)

    record = registry._tasks[payload["task_id"]]
    assert record.reaper_task is not None
    await asyncio.wait_for(asyncio.shield(record.reaper_task), timeout=5)
    assert status["state"] == "failed"
    assert record.reaper_task.done()
    assert record.reaper_task.exception() is None
    manifest = _read_manifest(tmp_path)
    assert manifest["state"] == "failed"
    assert "reaper crashed" in manifest["error"]
    assert "PermissionError" in manifest["error"]

    cancel_status = await registry.cancel(payload["task_id"])
    assert cancel_status["state"] == "failed"

  asyncio.run(_case())


def test_autonomous_cancel_survives_process_group_signal_failure(
  monkeypatch,
  tmp_path,
) -> None:
  """Cancel must not surface a signalling failure (bg_150's HTTP 500 shape):
  a first EPERM from killpg is folded into the record error and the run
  still settles to its cancelled terminal state."""

  async def _case() -> None:
    from agent_gateway import autonomous_runner

    async def fake_exec(*args, **kwargs):
      _ = args, kwargs
      return SlowFakeProcess()

    calls = {"count": 0}

    def eperm_once_killpg(process_group_id: int, signal_number: int) -> None:
      calls["count"] += 1
      if calls["count"] == 1:
        raise PermissionError(1, "Operation not permitted")
      process = _FAKE_PROCESSES.get(process_group_id)
      if process is None:
        raise ProcessLookupError(process_group_id)
      if process.returncode is not None:
        return
      if signal_number == signal.SIGKILL:
        process.kill()
      else:
        process.terminate()

    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    monkeypatch.setattr(
      autonomous_runner,
      "_signal_process_group",
      eperm_once_killpg,
    )
    _install_silent_event_channel(monkeypatch)
    # The first SIGTERM fails, so the shutdown window closes unanswered.
    monkeypatch.setattr(autonomous_runner, "_CANCEL_SHUTDOWN_WINDOW_SECONDS", 0.05)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
    registry = _registry(tmp_path)
    payload = await registry.start(
      user_id=USER_ID,
      user_email=USER_EMAIL,
      **_START_KWARGS,
    )

    status = await registry.cancel(payload["task_id"])

    record = registry._tasks[payload["task_id"]]
    assert record.reaper_task is not None
    await asyncio.wait_for(asyncio.shield(record.reaper_task), timeout=5)
    assert status["state"] == "killed"
    assert "Process terminated by user" in (record.error or "")
    assert "process-group terminate failed" in (record.error or "")
    assert record.reaper_task.done()
    assert record.reaper_task.exception() is None
    manifest = _read_manifest(tmp_path)
    assert manifest["state"] == "killed"

    await registry.shutdown(grace_sec=0.1)

  asyncio.run(_case())


def _private_group_record(proc: subprocess.Popen):
  from types import SimpleNamespace
  from typing import Any, cast

  return cast(Any, SimpleNamespace(
    proc=proc,
    process_group_pid=proc.pid,
    process_group_id=proc.pid,
  ))


def test_signal_owned_process_group_live_leader_permission_error_stays_loud(
  monkeypatch,
  tmp_path,
) -> None:
  """EPERM while the leader is still live is a genuine signalling failure:
  the cross-check must not downgrade it to 'no live member'."""
  from agent_gateway import autonomous_runner
  from agent_gateway import autonomous_runner_start

  def eperm_killpg(process_group_id: int, signal_number: int) -> None:
    _ = process_group_id, signal_number
    raise PermissionError(1, "Operation not permitted")

  proc = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(60)"],
    start_new_session=True,
  )
  try:
    monkeypatch.setattr(
      autonomous_runner,
      "_get_process_group_id",
      autonomous_runner_start._get_process_group_id,
    )
    monkeypatch.setattr(autonomous_runner, "_signal_process_group", eperm_killpg)
    registry = _registry(tmp_path)

    with pytest.raises(RuntimeError, match="signal failed.*Operation not permitted"):
      registry._signal_owned_process_group(
        _private_group_record(proc),
        signal.SIGTERM,
      )
  finally:
    proc.kill()
    proc.wait(timeout=5)


def test_user_revocation_terminates_runs_and_disables_schedules(
  monkeypatch,
  tmp_path,
) -> None:
  async def _case() -> None:
    from agent_gateway import autonomous_runner
    from agent_gateway import autonomous_runner_start
    process_alice = SlowFakeProcess()
    process_bob = SlowFakeProcess()
    pair_alice = _FakeEventChannelPair()
    pair_bob = _FakeEventChannelPair()

    channels = [pair_alice, pair_bob]
    procs = [process_alice, process_bob]

    def channel_factory(**_kwargs):
      return channels.pop(0) if channels else _FakeEventChannelPair()

    async def fake_exec(*args, **kwargs):
      return procs.pop(0) if procs else SlowFakeProcess()

    monkeypatch.setattr(
      autonomous_runner_start,
      "create_autonomous_event_channel",
      channel_factory,
    )
    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      fake_exec,
    )
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)

    # Roster mapping: alice and bob initially admitted
    roster: dict[str, dict[str, str]] = {
      "alice": {"role": "owner", "channel": "mcp", "key": "key-alice"},
      "bob": {"role": "owner", "channel": "mcp", "key": "key-bob"},
    }
    def user_key_lookup(user_id: str, email: str | None = None) -> dict[str, str] | None:
      del email
      return roster.get(user_id)

    registry = _registry(tmp_path, mcp_user_key_lookup=user_key_lookup)
    payload_alice = await registry.start(
      user_id="alice",
      user_email="alice@example.com",
      **_START_KWARGS,
    )
    # Start run for bob
    payload_bob = await registry.start(
      user_id="bob",
      user_email="bob@example.com",
      **_START_KWARGS,
    )

    # Fake schedule store
    class FakeScheduleStore:
      def __init__(self) -> None:
        self.schedules = {
          "alice": [
            {"schedule_id": "sched_a1", "enabled": True, "dispatch_role": "owner"},
            {"schedule_id": "sched_a2", "enabled": True, "dispatch_role": "owner"},
          ],
          "bob": [
            {"schedule_id": "sched_b1", "enabled": True, "dispatch_role": "owner"},
          ],
        }
        self.disabled_calls: list[tuple[str, str, bool]] = []

      def list_for_owner(self, owner_user_id: str) -> list[dict[str, object]]:
        return self.schedules.get(owner_user_id, [])

      def set_enabled(self, owner_user_id: str, identifier: str, *, enabled: bool, **_kwargs) -> None:
        self.disabled_calls.append((owner_user_id, identifier, enabled))
        for s in self.schedules.get(owner_user_id, []):
          if s["schedule_id"] == identifier:
            s["enabled"] = enabled

    sched_store = FakeScheduleStore()

    # Simulate operator removing alice from the roster
    roster.pop("alice", None)

    # check_active_runs_roster detects alice is no longer in the roster and revokes her
    cancelled = await registry.check_active_runs_roster(schedule_store_for=lambda _uid: sched_store)
    assert payload_alice["task_id"] in cancelled
    assert set(sched_store.disabled_calls) == {("alice", "sched_a1", False), ("alice", "sched_a2", False)}
    task_alice = registry._tasks[payload_alice["task_id"]]
    assert task_alice.state == "killed"
    assert "Process terminated due to user revocation" in (task_alice.error or "")

    # Bob's task is untouched and still running
    task_bob = registry._tasks[payload_bob["task_id"]]
    assert task_bob.state == "running"
    assert task_bob.cancellation_requested is False

    # Bob's schedule is untouched and still enabled
    assert sched_store.schedules["bob"][0]["enabled"] is True
    assert ("bob", "sched_b1", False) not in sched_store.disabled_calls

    await registry.shutdown(grace_sec=0.1)

  asyncio.run(_case())


@pytest.mark.parametrize("user_id", [None, 42, True, "", " alice ", "../alice", "042", "Alice"])
def test_revocation_preserves_malformed_owner_finding(
  tmp_path: Path, user_id: object,
) -> None:
  from agent_gateway.user_identity_mapping import StorageIdentityFinding

  registry = _registry(tmp_path)
  with pytest.raises(StorageIdentityFinding) as finding:
    asyncio.run(registry.revoke_user(user_id))  # pyright: ignore[reportArgumentType]  # negative: raw revocation identity is malformed
  assert finding.value.input == user_id


def test_a_cancelled_run_reports_its_exit_code_when_the_sentinel_status_never_arrives(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  """gate aab95e429f57: registry.cancel() returned state 'killed' without exit_code.

  The cancellation kill takes the sentinel with its child, so the status pipe
  reaches EOF and no child status is harvested (the production shape, and what
  suite load produced when the status read missed the cleanup window). The
  observed process-group exit (-9) is then the run's exit code.
  """
  from agent_gateway import autonomous_runner, autonomous_runner_start

  class _StatusPipe:
    def __init__(self, killed: asyncio.Event) -> None:
      self._killed = killed

    async def readline(self) -> bytes:
      await self._killed.wait()
      return b""  # the sentinel died with its child: EOF, no status line

  class _SentinelProcess(SlowFakeProcess):
    def __init__(self) -> None:
      super().__init__()
      self._killed = asyncio.Event()
      self.stderr = _StatusPipe(self._killed)

    async def wait(self) -> int:
      await self._killed.wait()
      if self.returncode is None:
        self.returncode = -9
      return self.returncode

  async def _case() -> None:
    proc = _SentinelProcess()
    pair = _FakeEventChannelPair()
    monkeypatch.setattr(
      autonomous_runner_start, "create_autonomous_event_channel", lambda **_kw: pair,
    )
    monkeypatch.setattr(
      autonomous_runner.asyncio, "create_subprocess_exec", lambda *_a, **_kw: asyncio.sleep(0, result=proc),
    )
    monkeypatch.setattr(autonomous_runner, "_SPAWN_CLEANUP_GRACE_SEC", 0.05)
    # Only SIGKILL ends this process, so the shutdown window closes unanswered.
    monkeypatch.setattr(autonomous_runner, "_CANCEL_SHUTDOWN_WINDOW_SECONDS", 0.05)
    monkeypatch.setattr(autonomous_runner_start, "_SPAWN_CLEANUP_GRACE_SEC", 0.05)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)

    def _fake_signal_group(pgid: int, sig: int) -> None:
      _ = pgid
      if sig == signal.SIGKILL:
        proc.returncode = -9
        proc._killed.set()

    monkeypatch.setattr(autonomous_runner, "_signal_process_group", _fake_signal_group)
    monkeypatch.setattr(autonomous_runner_start, "_signal_process_group", _fake_signal_group)
    monkeypatch.setattr(autonomous_runner, "_get_process_group_id", lambda pid: pid)
    monkeypatch.setattr(autonomous_runner_start, "_get_process_group_id", lambda pid: pid)

    registry = _registry(tmp_path)
    started = await registry.start(
      user_id="alice",
      user_email="alice@example.com",
      **_START_KWARGS,
    )
    status = await registry.cancel(started["task_id"])
    assert status["state"] == "killed"
    assert status["exit_code"] == -9
    await registry.shutdown(grace_sec=0.1)

  asyncio.run(_case())


def test_cancel_waits_for_reaper_post_exit_settlement_after_sigkill_without_500(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  from agent_gateway import autonomous_runner, autonomous_runner_start

  class _SigkillOnlyProcess(SlowFakeProcess):
    def __init__(self) -> None:
      super().__init__()
      self._killed = asyncio.Event()

    async def wait(self) -> int:
      await self._killed.wait()
      if self.returncode is None:
        self.returncode = -9
      return self.returncode

  async def _case() -> None:
    proc = _SigkillOnlyProcess()
    pair = _FakeEventChannelPair()
    monkeypatch.setattr(
      autonomous_runner_start, "create_autonomous_event_channel", lambda **_kw: pair,
    )
    monkeypatch.setattr(
      autonomous_runner.asyncio, "create_subprocess_exec", lambda *_a, **_kw: asyncio.sleep(0, result=proc),
    )
    monkeypatch.setattr(autonomous_runner, "_SPAWN_CLEANUP_GRACE_SEC", 0.05)
    # Only SIGKILL ends these processes, so each shutdown window closes unanswered.
    monkeypatch.setattr(autonomous_runner, "_CANCEL_SHUTDOWN_WINDOW_SECONDS", 0.05)
    monkeypatch.setattr(autonomous_runner_start, "_SPAWN_CLEANUP_GRACE_SEC", 0.05)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)

    def _fake_signal_group(pgid: int, sig: int) -> None:
      _ = pgid
      if sig == signal.SIGKILL:
        proc.returncode = -9
        proc._killed.set()

    monkeypatch.setattr(autonomous_runner, "_signal_process_group", _fake_signal_group)
    monkeypatch.setattr(autonomous_runner_start, "_signal_process_group", _fake_signal_group)
    monkeypatch.setattr(autonomous_runner, "_get_process_group_id", lambda pid: pid)
    monkeypatch.setattr(autonomous_runner_start, "_get_process_group_id", lambda pid: pid)

    registry = _registry(tmp_path)
    orig_expire = registry._expire_autonomous_gateway_session

    async def _slow_post_exit_expire(record: autonomous_runner.AutonomousTask) -> None:
      await asyncio.sleep(0.12)
      await orig_expire(record)

    monkeypatch.setattr(registry, "_expire_autonomous_gateway_session", _slow_post_exit_expire)
    started = await registry.start(
      user_id="alice",
      user_email="alice@example.com",
      **_START_KWARGS,
    )
    status = await registry.cancel(started["task_id"])
    assert status["state"] == "killed"
    assert status["exit_code"] == -9

    # A process that stays live after SIGKILL raises a typed conflict refusal naming run_id/pid/pgid.
    class _UnkillableProcess(SlowFakeProcess):
      def __init__(self) -> None:
        super().__init__()
        self._done = asyncio.Event()

      async def wait(self) -> int:
        await self._done.wait()
        return -9
    unkillable = _UnkillableProcess()
    pair_2 = _FakeEventChannelPair()
    monkeypatch.setattr(
      autonomous_runner_start, "create_autonomous_event_channel", lambda **_kw: pair_2,
    )
    monkeypatch.setattr(
      autonomous_runner.asyncio, "create_subprocess_exec", lambda *_a, **_kw: asyncio.sleep(0, result=unkillable),
    )
    monkeypatch.setattr(autonomous_runner, "_signal_process_group", lambda _pgid, _sig: None)
    monkeypatch.setattr(autonomous_runner_start, "_signal_process_group", lambda _pgid, _sig: None)
    started_2 = await registry.start(
      user_id="alice",
      user_email="alice@example.com",
      **_START_KWARGS,
    )
    with pytest.raises(autonomous_runner.AutonomousCancelUnsettledError) as exc_info:
      await registry.cancel(started_2["task_id"])
    assert exc_info.value.code == "cancel_process_unsettled"
    assert exc_info.value.http_status == 409
    assert exc_info.value.run_id == started_2["run_id"]
    assert exc_info.value.pid == unkillable.pid
    assert exc_info.value.process_group_id == unkillable.pid
    assert exc_info.value.settlement_pending is False
    assert exc_info.value.to_detail()["next_call"] == {
      "method": "GET",
      "path": f"/control/runs/{started_2['run_id']}",
    }
    monkeypatch.setattr(autonomous_runner, "_POST_EXIT_SETTLE_SECONDS", 0.05)
    registry._tasks[started_2["task_id"]].event_channel_ack_started = True
    with pytest.raises(autonomous_runner.AutonomousCancelUnsettledError) as ack_live_exc:
      await registry.cancel(started_2["task_id"])
    assert ack_live_exc.value.code == "cancel_process_unsettled"
    assert ack_live_exc.value.settlement_pending is False
    unkillable.returncode = -9
    unkillable._done.set()
    await registry.shutdown(grace_sec=0.1)

  asyncio.run(_case())


def test_a_second_cancel_after_the_window_expires_does_not_reopen_it_or_signal(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  """The shutdown window opens once. A later cancel waits; it does not signal."""

  from agent_gateway import autonomous_runner, autonomous_runner_start

  class _HeldProcess(SlowFakeProcess):
    def __init__(self) -> None:
      super().__init__()
      self._done = asyncio.Event()

    async def wait(self) -> int:
      await self._done.wait()
      if self.returncode is None:
        self.returncode = -9
      return self.returncode

  async def _case() -> None:
    proc = _HeldProcess()
    pair = _FakeEventChannelPair()
    # Each signal with the task that sent it: the reaper may end the group on the
    # first cancel's interrupt at any moment, so only the sender tells whether the
    # second cancel signalled. The probe's signal 0 runs in a worker thread (no task).
    sent: list[tuple[int, asyncio.Task[object] | None]] = []
    monkeypatch.setattr(
      autonomous_runner_start, "create_autonomous_event_channel", lambda **_kw: pair,
    )
    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      lambda *_a, **_kw: asyncio.sleep(0, result=proc),
    )
    monkeypatch.setattr(autonomous_runner, "_CANCEL_SHUTDOWN_WINDOW_SECONDS", 0.05)
    monkeypatch.setattr(autonomous_runner, "_SPAWN_CLEANUP_GRACE_SEC", 0.2)
    monkeypatch.setattr(autonomous_runner, "_POST_EXIT_SETTLE_SECONDS", 0.5)
    monkeypatch.setattr(autonomous_runner_start, "_SPAWN_CLEANUP_GRACE_SEC", 0.2)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)

    def track(_pgid: int, sig: int) -> None:
      try:
        sender = asyncio.current_task()
      except RuntimeError:
        sender = None
      sent.append((sig, sender))

    monkeypatch.setattr(autonomous_runner, "_signal_process_group", track)
    monkeypatch.setattr(autonomous_runner_start, "_signal_process_group", track)
    monkeypatch.setattr(autonomous_runner, "_get_process_group_id", lambda pid: pid)
    monkeypatch.setattr(autonomous_runner_start, "_get_process_group_id", lambda pid: pid)

    registry = _registry(tmp_path)
    started = await registry.start(
      user_id="alice",
      user_email="alice@example.com",
      **_START_KWARGS,
    )
    record = registry._tasks[started["task_id"]]
    expiry_seen = asyncio.Event()

    async def watch_expiry() -> None:
      while record.shutdown_window_expiry is None:
        await asyncio.sleep(0)
      expiry_seen.set()

    watcher = asyncio.create_task(watch_expiry())
    first = asyncio.create_task(registry.cancel(started["task_id"]))
    await expiry_seen.wait()
    expiry = record.shutdown_window_expiry
    assert expiry is not None
    assert record.cancel_window_open is False
    assert registry._is_active_process_state(record)
    second = asyncio.create_task(registry.cancel(started["task_id"]))
    await asyncio.sleep(0)
    assert record.cancel_window_open is False
    assert record.shutdown_window_expiry is expiry
    proc.returncode = -9
    proc._done.set()
    await first
    await second
    await watcher
    assert [sig for sig, sender in sent if sender is second] == [], sent
    await registry.shutdown(grace_sec=0.1)

  asyncio.run(_case())



def test_a_held_terminal_cancel_that_overruns_does_not_claim_a_kill(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  """No signal was sent; the timeout must not say a process-group kill happened."""

  from agent_gateway import autonomous_runner, autonomous_runner_start

  async def _case() -> None:
    proc = SlowFakeProcess()
    pair = _FakeEventChannelPair()
    signals: list[int] = []
    monkeypatch.setattr(
      autonomous_runner_start, "create_autonomous_event_channel", lambda **_kw: pair,
    )
    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      lambda *_a, **_kw: asyncio.sleep(0, result=proc),
    )
    monkeypatch.setattr(autonomous_runner, "_POST_EXIT_SETTLE_SECONDS", 0.05)
    monkeypatch.setattr(autonomous_runner, "_SPAWN_CLEANUP_GRACE_SEC", 0.05)
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)

    def track(_pgid: int, sig: int) -> None:
      signals.append(sig)

    monkeypatch.setattr(autonomous_runner, "_signal_process_group", track)
    monkeypatch.setattr(autonomous_runner_start, "_signal_process_group", track)
    monkeypatch.setattr(autonomous_runner, "_get_process_group_id", lambda pid: pid)
    monkeypatch.setattr(autonomous_runner_start, "_get_process_group_id", lambda pid: pid)

    registry = _registry(tmp_path)
    started = await registry.start(
      user_id="alice",
      user_email="alice@example.com",
      **_START_KWARGS,
    )
    record = registry._tasks[started["task_id"]]
    record.event_channel_ack_started = True
    with pytest.raises(autonomous_runner.AutonomousCancelUnsettledError) as exc_info:
      await registry.cancel(started["task_id"])
    error = exc_info.value
    assert error.code == "cancel_process_unsettled"
    assert error.settlement_pending is False
    assert error.run_id == started["run_id"]
    assert error.pid == proc.pid
    assert error.process_group_id == record.process_group_id
    assert "after its terminal was received" in str(error)
    assert "after final process-group kill" not in str(error)
    assert signals == []
    assert record.cancel_window_open is False
    proc.returncode = 0
    await registry.shutdown(grace_sec=0.1)

  asyncio.run(_case())



# --- resume admission through the real start path --------------------------------------------


def _resume_through_start(
  monkeypatch,
  tmp_path: Path,
  *,
  handed: HandedEpochFacts | None,
  run_epoch: int | None,
  lease: bool,
  **manifest_overrides,
):
  """Rehydrate `run-source` (stamped `run_epoch`) and return the coroutine that resumes it through start()."""
  from agent_gateway import autonomous_runner

  async def fake_exec(*args, **kwargs):
    _ = args, kwargs
    return FakeProcess()

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  _write_manifest(tmp_path, control_run_id="run-source", state="interrupted", **manifest_overrides)
  if not lease:
    (tmp_path / "bg_0.owner-lease").unlink()
  registry = _registry(tmp_path, handed_epoch=handed)
  registry._tasks["bg_0"].writer_epoch = run_epoch

  async def resume() -> dict:
    payload = await registry.start(
      role="owner", profile="analyst", mode="task", task="resume",
      user_id=USER_ID, user_email=USER_EMAIL, resumed_from="run-source",
    )
    await registry.wait(payload["task_id"], timeout_sec=1)
    return payload

  return registry, resume


@pytest.mark.parametrize("fence", [True, False])
def test_a_run_of_an_earlier_epoch_on_a_new_root_resumes_only_when_the_fence_was_handed(
  monkeypatch, tmp_path, fence: bool,
) -> None:
  """EDGE's run 2: a continuation after a replacement, with the predecessor's lease file gone."""
  from agent_gateway.completion_reads import HandedEpochFacts

  handed = HandedEpochFacts(
    writer_epoch=2, took_over="expired", predecessor_released=False, fence=fence, predecessor_bound=None,
  )
  registry, resume = _resume_through_start(monkeypatch, tmp_path, handed=handed, run_epoch=1, lease=False)

  if fence:
    payload = asyncio.run(resume())
    assert registry._tasks[payload["task_id"]].resumed_from == "run-source"
  else:
    with pytest.raises(RuntimeError, match="owner lease"):
      asyncio.run(resume())


def test_a_current_epoch_resume_through_start_is_admitted_when_the_recorded_group_is_gone(
  monkeypatch, tmp_path,
) -> None:
  from agent_gateway import autonomous_runner

  probed: list[tuple[int, int]] = []
  original = autonomous_runner._signal_process_group

  def probe(group: int, signal_number: int) -> None:
    if group != 4242:
      original(group, signal_number)
      return
    probed.append((group, signal_number))
    raise ProcessLookupError

  monkeypatch.setattr(autonomous_runner, "_signal_process_group", probe)
  registry, resume = _resume_through_start(
    monkeypatch, tmp_path, handed=None, run_epoch=None, lease=True,
    process_group_id=4242, process_group_pid=4242,
  )

  payload = asyncio.run(resume())

  assert registry._tasks[payload["task_id"]].resumed_from == "run-source"
  assert (4242, 0) in probed


def test_run_chain_of_lists_every_run_oldest_first_loaded_or_not_and_refuses_a_cycle() -> None:
  from agent_gateway.autonomous_runner_start import run_chain_of

  links = {"run-2": "run-1", "run-1": "run-0", "run-0": None}
  assert run_chain_of("run-2", resumed_from_of=links.__getitem__) == ("run-0", "run-1", "run-2")
  assert run_chain_of("run-0", resumed_from_of=links.__getitem__) == ("run-0",)
  with pytest.raises(ValueError, match="repeats"):
    run_chain_of("run-a", resumed_from_of={"run-a": "run-b", "run-b": "run-a"}.__getitem__)


def test_two_parked_child_continuations_reverse_approve_uses_successor_running_and_wakes_drainer(
  monkeypatch, tmp_path,
) -> None:
  from types import SimpleNamespace
  from agent_gateway import autonomous_runner
  from agent_gateway.approval_policy import (
    ApprovalVote, RunContext, build_approval_request, new_approval_id, utc_now,
  )
  from agent_gateway.approval_store import SQLiteApprovalStore
  from agent_gateway.control_plane.autonomous_approval_delivery import (
    autonomous_approval_delivery_context, deliver_autonomous_approval_outbox,
  )
  from agent_gateway.control_plane.autonomous_approval_drainer import (
    AutonomousApprovalDeliveryCoordinator,
  )
  from agent_gateway.registry_scope import NoRegistryScope
  from agent_gateway.tool_availability import parse_tool_answer_record
  from agent_gateway.tool_policy_registry import PreparedToolCall
  from gateway_test_support.approval_policy_test_support import launching_under

  spawned: list[SlowFakeProcess] = []

  async def fake_exec(*_args, **_kwargs):
    proc = SlowFakeProcess()
    spawned.append(proc)
    return proc

  class _AuditEmitter:
    async def emit_audit_for_lifecycle_event(self, **_kwargs):
      return None

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)

  # Also prove pre-cutover single-slot manifest rehydration populates approval_continuations.
  _write_manifest(
    tmp_path, task_id="bg_99", control_run_id="run-legacy", state="awaiting_approval",
    mode="task", task="legacy", skill=None,
    approval_continuation={
      "approval_id": "ap-legacy", "job_id": "bg_99",
      "tool_call_id": "call-legacy", "nonce": "n-legacy",
      "tenant_storage_id": USER_ID,
      "session_log_path": str(tmp_path / "legacy.jsonl"), "pack_cursor": None,
    },
  )
  _write_manifest(
    tmp_path, task_id="bg_0", control_run_id="run-0", state="awaiting_approval",
    mode="task", task="coordinate two children", skill=None, ticker=None, context=None, channel="cli",
    launch_approval_settings={"approval_policy": "approve_all"},
  )
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3", audit_emitter=_AuditEmitter())
  registry = _registry(tmp_path)
  registry._approval_store = store
  assert "ap-legacy" in registry._tasks["bg_99"].approval_continuations

  source = registry._tasks["bg_0"]
  source.launch_tool_answer = parse_tool_answer_record(_TOOL_ANSWER, source="test")
  journal_path = tmp_path / "sessions" / "active.jsonl"
  journal_path.parent.mkdir(parents=True, exist_ok=True)
  journal_path.write_text("", encoding="utf-8")

  async def scenario() -> None:
    app_state = SimpleNamespace(
      commercial_gateway_runtime=None, commercial_resume_verifier=None,
    )
    registry.app_state = app_state
    monkeypatch.setattr(
      registry,
      "_observe_recorded_group",
      lambda rec: "observed_empty" if rec.proc is None or rec.proc.returncode is not None else None,
    )
    drainer = AutonomousApprovalDeliveryCoordinator(
      store=store, registry=registry, app_state=app_state,
    )
    app_state.autonomous_approval_delivery_coordinator = drainer

    requests = []
    for idx, child_job in enumerate(("child-1", "child-2"), start=1):
      req = await store.create(build_approval_request(
        tool_call_id=f"call-{idx}", tool_name="native_write", tool_class="state_write",
        tool_args_redacted={"idx": idx}, args_hash=f"hash-{idx}", state="pending_user",
        run_context=RunContext(
          user_id=USER_ID, request_id=source.control_run_id,
          session_id=source.task_id, run_id=source.control_run_id, channel="cli",
          registry_scope=NoRegistryScope(),
        ),
      ))
      nonce = f"nonce-{idx}"
      await store.record_executable_binding(
        approval_id=req.approval_id, job_id=child_job,
        tool_call_id=req.tool_call_id, nonce=nonce, tenant_storage_id=USER_ID,
        tool_name=req.tool_name, prepared_call=PreparedToolCall({"idx": idx}),
        dispatch_context={"call_index": idx, "registry_scope": {"scope_type": "none"}},
        credential_generation_ref=None,
      )
      source.put_approval_continuation({
        "approval_id": req.approval_id, "job_id": child_job, "owner_job_id": source.task_id,
        "tool_call_id": req.tool_call_id, "nonce": nonce, "tenant_storage_id": USER_ID,
        "session_log_path": str(journal_path), "pack_cursor": None,
      })
      requests.append((req, nonce, child_job))

    assert registry._write_task_manifest(source, checked=True)
    rehydrated = _registry(tmp_path)
    assert set(rehydrated._tasks["bg_0"].approval_continuations) == {
      requests[0][0].approval_id, requests[1][0].approval_id,
    }

    (req1, nonce1, _), (req2, nonce2, _) = requests
    for req, nonce in ((req2, nonce2), (req1, nonce1)):
      await store.record_vote_with_autonomous_delivery(
        req.approval_id,
        ApprovalVote(
          vote_id=new_approval_id(), approval_id=req.approval_id,
          decider_id=USER_ID, decider_role="owner", decision="approved",
          decision_reason="Approved", decided_at=utc_now(),
          caller_kind="human", decider_signed_in=True,
        ),
        delivery=autonomous_approval_delivery_context(
          source, tool_call_id=req.tool_call_id, nonce=nonce,
        ),
      )

    settled2 = await store.get(req2.approval_id)
    delivery2 = await store.get_autonomous_approval_delivery(
      req2.approval_id, tool_call_id=req2.tool_call_id, nonce=nonce2,
    )
    assert settled2 is not None and delivery2 is not None
    with launching_under("approve_all"):
      out2 = await deliver_autonomous_approval_outbox(
        registry=registry, store=store, record=source, request_record=settled2,
        delivery=delivery2, approval_id=req2.approval_id,
        tool_call_id=req2.tool_call_id, nonce=nonce2, approved=True,
        user_id=USER_ID, channel="cli", app_state=app_state,
      )
    assert out2 is not None and out2.status == "delivered"
    assert len(spawned) == 1
    assert source.state == "continued" and len(source.resumed_as) == 1
    bg1 = next(t for t in registry._tasks.values() if t.control_run_id == source.resumed_as[0])
    assert bg1.resumed_approval_id == req2.approval_id
    assert set(bg1.approval_continuations) == {req1.approval_id}
    assert bg1.launch_approval_continuation is not None
    assert bg1.launch_approval_continuation["job_id"] == "child-2"
    assert bg1.launch_approval_continuation["owner_job_id"] == source.task_id

    # While bg1 is still active, approving/delivering req1 returns successor_running and stays pending.
    settled1 = await store.get(req1.approval_id)
    delivery1 = await store.get_autonomous_approval_delivery(
      req1.approval_id, tool_call_id=req1.tool_call_id, nonce=nonce1,
    )
    assert settled1 is not None and delivery1 is not None
    with launching_under("approve_all"):
      running_out = await registry.continue_approval(
        approval_id=req1.approval_id, tenant_storage_id=USER_ID,
      )
      assert running_out is not None and running_out.status == "successor_running"
      with pytest.raises(RuntimeError, match="successor is still running"):
        await deliver_autonomous_approval_outbox(
          registry=registry, store=store, record=source, request_record=settled1,
          delivery=delivery1, approval_id=req1.approval_id,
          tool_call_id=req1.tool_call_id, nonce=nonce1, approved=True,
          user_id=USER_ID, channel="cli", app_state=app_state,
        )
    pending1 = await store.get_autonomous_approval_delivery(
      req1.approval_id, tool_call_id=req1.tool_call_id, nonce=nonce1,
    )
    assert pending1 is not None and pending1["state"] == "pending"

    # Start drainer; when bg1 settles into awaiting_approval, reaper wakes drainer and launches bg2!
    with launching_under("approve_all"):
      drainer.start()
      try:
        assert isinstance(bg1.event_channel, _FakeEventChannelParent)
        bg1.event_channel._terminal_event = {
          "type": "stream_complete",
          "terminal_disposition": "awaiting_approval",
          "job_id": "child-1",
          "approval_id": req1.approval_id,
          "original_tool_call_id": req1.tool_call_id,
        }
        spawned[0].returncode = 0
        if bg1.reaper_task is not None:
          await bg1.reaper_task
        check1 = None
        for _ in range(50):
          check1 = await store.get_autonomous_approval_delivery(
            req1.approval_id, tool_call_id=req1.tool_call_id, nonce=nonce1,
          )
          if check1 is not None and check1["state"] == "published":
            break
          await asyncio.sleep(0.02)
        assert check1 is not None and check1["state"] == "published"
        assert len(spawned) == 2
        assert bg1.state == "continued" and len(bg1.resumed_as) == 1
        bg2 = next(t for t in registry._tasks.values() if t.control_run_id == bg1.resumed_as[0])
        assert bg2.resumed_approval_id == req1.approval_id
        assert bg2.approval_continuations == {}

        dup2 = await registry.continue_approval(approval_id=req2.approval_id, tenant_storage_id=USER_ID)
        dup1 = await registry.continue_approval(approval_id=req1.approval_id, tenant_storage_id=USER_ID)
        assert dup2 is not None and dup2.status == "already_delivered"
        assert dup1 is not None and dup1.status == "already_delivered"
        assert len(spawned) == 2
      finally:
        await drainer.shutdown()
        spawned[1].returncode = 0
        await registry.shutdown(grace_sec=0.1)

  asyncio.run(scenario())


def test_pause_requested_while_parking_propagates_to_approval_successor_and_projects_pause_requested(
  monkeypatch, tmp_path,
) -> None:
  from agent_gateway import autonomous_runner
  from agent_gateway.approval_policy import (
    ApprovalVote, RunContext, build_approval_request, new_approval_id, utc_now,
  )
  from agent_gateway.approval_store import SQLiteApprovalStore
  from agent_gateway.autonomous_control_contract import AUTONOMOUS_OPERATOR_INBOX_RECORD_KINDS
  from agent_gateway.control_plane.runs_helpers import _autonomous_run_from_task
  from agent_gateway.registry_scope import NoRegistryScope
  from agent_gateway.tool_availability import parse_tool_answer_record
  from agent_gateway.tool_policy_registry import PreparedToolCall
  from gateway_test_support.approval_policy_test_support import launching_under

  spawned: list[SlowFakeProcess] = []

  async def fake_exec(*_args, **_kwargs):
    proc = SlowFakeProcess()
    spawned.append(proc)
    return proc

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  _write_manifest(
    tmp_path, task_id="bg_0", control_run_id="run-0", state="running",
    mode="skill", skill="build-model", task=None, skill_resume_allowed=True,
    launch_approval_settings={"approval_policy": "approve_all"},
  )
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  registry = _registry(tmp_path)
  registry._approval_store = store
  source = registry._tasks["bg_0"]
  source.state = "running"
  source.launch_tool_answer = parse_tool_answer_record(_TOOL_ANSWER, source="test")
  source.proc = SlowFakeProcess()
  journal_path = tmp_path / "sessions" / "active.jsonl"
  journal_path.parent.mkdir(parents=True, exist_ok=True)
  journal_path.write_text("", encoding="utf-8")

  async def scenario() -> None:
    pause_status = await registry.pause("bg_0")
    assert pause_status == "requested"
    assert source.pause_requested_at_ns is not None

    req = await store.create(build_approval_request(
      tool_call_id="call-park", tool_name="native_write", tool_class="state_write",
      tool_args_redacted={}, args_hash="hash-park", state="pending_user",
      run_context=RunContext(
        user_id=USER_ID, request_id=source.control_run_id,
        session_id=source.task_id, run_id=source.control_run_id, channel="cli",
        registry_scope=NoRegistryScope(),
      ),
    ))
    await store.record_executable_binding(
      approval_id=req.approval_id, job_id="child-park",
      tool_call_id="call-park", nonce="nonce-park", tenant_storage_id=USER_ID,
      tool_name="native_write", prepared_call=PreparedToolCall({}),
      dispatch_context={"call_index": 0, "registry_scope": {"scope_type": "none"}},
      credential_generation_ref=None,
    )
    source.put_approval_continuation({
      "approval_id": req.approval_id, "job_id": "child-park", "owner_job_id": source.task_id,
      "tool_call_id": "call-park", "nonce": "nonce-park", "tenant_storage_id": USER_ID,
      "session_log_path": str(journal_path), "pack_cursor": None,
    })
    source.proc = None
    source.state = "awaiting_approval"

    projected = _autonomous_run_from_task(
      source, registry=registry, pending_approval_refs=[],
    )
    assert projected.state == "approval_pending"
    assert projected.pause_requested is True

    await store.record_vote(req.approval_id, ApprovalVote(
      vote_id=new_approval_id(), approval_id=req.approval_id,
      decider_id=USER_ID, decider_role="owner", decision="approved",
      decision_reason="Approved", decided_at=utc_now(),
      caller_kind="human", decider_signed_in=True,
    ))
    with launching_under("approve_all"):
      cont = await registry.continue_approval(approval_id=req.approval_id, tenant_storage_id=USER_ID)
    assert cont is not None and cont.status == "delivered"
    bg1 = next(t for t in registry._tasks.values() if t.resumed_from == source.control_run_id)
    assert bg1.pause_requested_at_ns is not None
    assert bg1.operator_inbox_path is not None
    records, _ = autonomous_runner._control_record_snapshot(
      bg1, endpoint="operator_inbox", kinds=AUTONOMOUS_OPERATOR_INBOX_RECORD_KINDS,
    )
    assert [r["kind"] for r in records] == ["operator_pause"]
    spawned[0].returncode = 0
    await registry.shutdown(grace_sec=0.1)

  asyncio.run(scenario())


def test_approved_call_executor_consumes_signed_continuation_once_and_owner_parks_on_open_child(
  tmp_path,
) -> None:
  from types import SimpleNamespace
  from agent_gateway.agent_session_log import AgentSessionLog
  from agent_gateway.approval_route import ParentDelegatedApprovalRoute
  from agent_gateway.autonomous_approval_channel import (
    AutonomousApprovalChannelAuthority, create_autonomous_approval_channel,
  )
  from agent_gateway.runner_run_loop import RunnerRunLoopMixin
  from agent_gateway.session import GatewaySession
  from agent_gateway.sub_agent import ApprovedCallRef
  from agent_gateway.task_registry import TaskRegistry, TaskState
  from agent_gateway.tool_dispatcher_approval_lifecycle import (
    ApprovalPark, approved_call_executor,
  )

  now = int(time.time())
  session = GatewaySession(
    session_id="bg_0", api_key_hash="h", created_at=now, expires_at=now + 600,
    user_id=USER_ID, role="owner", channel="cli",
  )
  pair = create_autonomous_approval_channel(authority=AutonomousApprovalChannelAuthority(
    launch_nonce="a" * 32, task_id="bg_0", control_run_id="run-0",
    session_id="bg_0", channel_id="b" * 64,
  ))

  async def _writer(_payload):
    return None

  try:
    route = ParentDelegatedApprovalRoute(pair.child, session, private_capture_writer=_writer)
    session.approval_route = route
    signed = {
      "approval_id": "ap-1", "job_id": "child-1", "owner_job_id": "bg_0",
      "tool_call_id": "call-1", "nonce": "nonce-1",
    }
    setattr(session, "_autonomous_approval_continuation", signed)
    session.autonomous_approval_claim_token = "secret-claim"
    calls: list[tuple[dict, str | None]] = []

    class _FakeDispatcher:
      _approval_route = route

      def parent_decided_executor(self, continuation, *, claim_token=None):
        calls.append((dict(continuation), claim_token))
        return ("parent_executor", claim_token)

    disp = _FakeDispatcher()
    wrong_job = ApprovedCallRef("ap-1", "wrong-job", "call-1", "nonce-1")
    assert approved_call_executor(disp, wrong_job) is disp
    assert calls == []

    matching = ApprovedCallRef("ap-1", "child-1", "call-1", "nonce-1")
    chosen = approved_call_executor(disp, matching)
    assert chosen == ("parent_executor", "secret-claim")
    assert session.autonomous_approval_claim_token is None
    # A second consumption attempt finds the single-use continuation already spent.
    assert approved_call_executor(disp, matching) is disp
    assert len(calls) == 1

    # Also verify _open_descendant_approval_park from durable journal stream_complete.
    async def check_park() -> None:
      journal = AgentSessionLog(path=tmp_path / "park.jsonl")
      await journal.append({
        "type": "stream_complete", "role": "sub_agent", "sub_agent_id": "sub1:bg_0",
        "terminal_disposition": "awaiting_approval", "job_id": "child-1",
        "approval_id": "ap-1", "original_tool_call_id": "call-1",
      })
      reg = TaskRegistry()
      entry = reg.register("foreground", task_id="child-1", sub_agent_id="sub1:bg_0")
      entry.state = TaskState.AWAITING_APPROVAL

      class _DummyLoop(RunnerRunLoopMixin):
        def __init__(self) -> None:
          self._gateway_session = session
          self._task_registry = reg
          self._agent_session_log = journal
          self._resumed: list[str] = []

        def _resumed_task_ids_from_registry(self, task_id: str) -> list[str]:
          del task_id
          return list(self._resumed)

      dummy = _DummyLoop()
      park = await dummy._open_descendant_approval_park(TaskState)
      assert isinstance(park, ApprovalPark)
      assert (park.job_id, park.approval_id, park.original_tool_call_id) == (
        "child-1", "ap-1", "call-1",
      )
      dummy._resumed = ["child-1_r1"]
      assert await dummy._open_descendant_approval_park(TaskState) is None

    asyncio.run(check_park())
  finally:
    pair.close()


def test_malformed_approval_continuations_manifest_and_owner_job_id_fail_closed(
  tmp_path,
) -> None:
  from types import SimpleNamespace
  from agent_gateway.approval_policy import RunContext, build_approval_request
  from agent_gateway.autonomous_credential_handoff import (
    ApprovalLaunchClaim,
    continuation_owner_job_id,
  )
  from agent_gateway.control_plane.autonomous_approval_delivery import (
    decided_approval_continuation,
  )
  from agent_gateway.registry_scope import NoRegistryScope

  valid_entry = {
    "approval_id": "ap-1",
    "job_id": "child-1",
    "owner_job_id": "bg_0",
    "tool_call_id": "call-1",
    "nonce": "nonce-1",
    "tenant_storage_id": USER_ID,
    "session_log_path": str(tmp_path / "journal.jsonl"),
    "pack_cursor": None,
  }
  bad_cases: list[tuple[str, dict[str, object]]] = [
    ("bg_bad_str", {"approval_continuations": "corrupt"}),
    ("bg_bad_list", {"approval_continuations": ["corrupt"]}),
    ("bg_bad_int", {"approval_continuations": 123}),
    ("bg_bad_val", {"approval_continuations": {"ap-1": "not-an-object"}}),
    ("bg_bad_key", {"approval_continuations": {"": valid_entry}}),
    ("bg_bad_mismatch", {"approval_continuations": {"ap-other": valid_entry}}),
    ("bg_bad_owner_empty", {"approval_continuations": {"ap-1": {**valid_entry, "owner_job_id": ""}}}),
    ("bg_bad_owner_bool", {"approval_continuations": {"ap-1": {**valid_entry, "owner_job_id": False}}}),
    ("bg_bad_extra", {"approval_continuations": {"ap-1": {**valid_entry, "extra": 1}}}),
    ("bg_bad_v1_type", {"approval_continuation": "corrupt"}),
    ("bg_bad_v1_empty", {"approval_continuation": {}}),
    ("bg_bad_v1_id", {"approval_continuation": {"approval_id": ""}}),
  ]
  for idx, (_case_name, fields) in enumerate(bad_cases):
    task_id = f"bg_{idx}"
    sub_dir = tmp_path / f"case_{idx}"
    sub_dir.mkdir()
    _write_manifest(
      sub_dir,
      task_id=task_id,
      control_run_id=f"run-{task_id}",
      state="awaiting_approval",
      mode="task",
      task="check fail-closed",
      skill=None,
      ticker=None,
      context=None,
      channel="cli",
      **fields,
    )
    registry = _registry(sub_dir)
    assert task_id not in registry._tasks

  digest = hashlib.sha256(b"claim-x").hexdigest()
  for bad_owner in ("", False, None, 123, " bg_0 "):
    with pytest.raises(ValueError, match="owner_job_id"):
      ApprovalLaunchClaim.parse({
        "decision": "approved",
        "claim_token_sha256": digest,
        "job_id": "child-1",
        "owner_job_id": bad_owner,
      })
    with pytest.raises(ValueError, match="owner_job_id"):
      continuation_owner_job_id({
        "job_id": "child-1",
        "owner_job_id": bad_owner,
      })

  assert continuation_owner_job_id({"job_id": "child-1"}) == "child-1"
  assert continuation_owner_job_id({"job_id": "child-1", "owner_job_id": "bg_0"}) == "bg_0"

  decision = build_approval_request(
    tool_call_id="call-1",
    tool_name="native_write",
    tool_class="state_write",
    tool_args_redacted={},
    args_hash="h",
    state="approved",
    run_context=RunContext(
      user_id=USER_ID, request_id="run-0", session_id="bg_0", registry_scope=NoRegistryScope(),
    ),
  )
  binding = SimpleNamespace(
    approval_id=decision.approval_id,
    job_id="child-1",
    tool_call_id="call-1",
    nonce="nonce-1",
    tenant_storage_id=USER_ID,
    tool_name="native_write",
    prepared_input={},
    exact_backend=None,
    dispatch_context={"call_index": 0, "registry_scope": {"scope_type": "none"}},
    credential_generation_ref=None,
    operand_digest="d" * 64,
  )
  assert decided_approval_continuation(
    parked={**valid_entry, "owner_job_id": ""},
    binding=binding,
    decision=decision,
  ) == "not_restorable"


def test_close_abandoned_launches_keeps_uncleaned_when_file_removal_fails(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A1: if removing an aborted launch's scratch file fails with OSError,
  close_abandoned_launches must NOT mark it cleaned so a later pass retries."""
  from agent_gateway.autonomous_run_store import LaunchCause, Reserved

  registry = _registry(tmp_path)
  reserved = registry._run_store.reserve_launch(
    USER_ID,
    {"task_id": "bg_101", "control_run_id": "run_a1", "state": "starting"},
    LaunchCause(kind="direct", key=None),
  )
  assert isinstance(reserved, Reserved)
  registry._run_store.abort_launch(reserved.launch_id, reason="spawn_failed")
  scratch_file = tmp_path / "bg_101.events.jsonl"
  scratch_file.write_text('{"type":"orphan"}\n', encoding="utf-8")

  real_unlink = Path.unlink
  fail_once = {"flag": True}

  def flaky_unlink(self: Path, missing_ok: bool = False) -> None:
    if self == scratch_file and fail_once["flag"]:
      fail_once["flag"] = False
      raise OSError("simulated unlink EACCES")
    real_unlink(self, missing_ok=missing_ok)

  monkeypatch.setattr(Path, "unlink", flaky_unlink)
  registry.close_abandoned_launches(non_blocking=False)

  # First pass failed to unlink: launch must remain uncleaned and file still exists.
  assert scratch_file.exists()
  assert [item.launch_id for item in registry._run_store.uncleaned_aborted_launches()] == [
    reserved.launch_id
  ]

  # Second pass succeeds: file is gone and launch is marked cleaned.
  registry.close_abandoned_launches(non_blocking=False)
  assert not scratch_file.exists()
  assert list(registry._run_store.uncleaned_aborted_launches()) == []


def test_finalize_start_attempt_releases_owner_lease_fd_when_launch_read_fails(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A2 + A3: if launch_by_id raises during _finalize_start_attempt, owned_fds
  (including the flock-held owner_lease_fd) must still be closed in finally so
  the closer sees the lease released, closes the abandoned launch, and removes
  any stale starting task from memory."""
  import fcntl
  from agent_gateway.autonomous_control_files import secure_create_owned_file
  from agent_gateway.autonomous_run_store import LaunchCause, Reserved
  from agent_gateway.autonomous_runner_state import autonomous_owner_lease_is_released

  registry = _registry(tmp_path)
  lease_path = tmp_path / "bg_102.owner-lease"
  lease_fd, lease_stat = secure_create_owned_file(lease_path)
  fcntl.flock(lease_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
  assert not autonomous_owner_lease_is_released(
    lease_path,
    expected_device=lease_stat.st_dev,
    expected_inode=lease_stat.st_ino,
  )

  # Build a valid starting manifest pointing at this owner lease and reserve atomically.
  manifest = _write_manifest(
    tmp_path,
    task_id="bg_102",
    control_run_id="run_a2",
    state="starting",
    owner_lease_path=str(lease_path),
    owner_lease_device=lease_stat.st_dev,
    owner_lease_inode=lease_stat.st_ino,
  )
  registry._run_store.delete("bg_102")
  reserved = registry._run_store.reserve_launch(
    USER_ID,
    manifest,
    LaunchCause(kind="direct", key=None),
  )
  assert isinstance(reserved, Reserved)
  registry.rehydrate()
  stale_record = registry._tasks["bg_102"]
  stale_record.launch_ready.clear()

  original_launch_by_id = registry._run_store.launch_by_id

  def failing_launch_by_id(_launch_id: int):
    raise RuntimeError("simulated sqlite read failure during finalize")

  monkeypatch.setattr(registry._run_store, "launch_by_id", failing_launch_by_id)
  with pytest.raises(RuntimeError, match="simulated sqlite read failure"):
    asyncio.run(
      registry._finalize_start_attempt(
        task_id="bg_102",
        launch_id=reserved.launch_id,
        abort_reason="spawn_failed",
        record=stale_record,
        log_handle=None,
        event_channel_parent=None,
        event_channel_child=None,
        approval_channel_child=None,
        owned_fds=(lease_fd,),
        prepared_session_log=None,
        created_run_files=[],
      )
    )

  # Owner lease FD must have been closed despite launch_by_id raising.
  assert stale_record.launch_ready.is_set()
  assert autonomous_owner_lease_is_released(
    lease_path,
    expected_device=lease_stat.st_dev,
    expected_inode=lease_stat.st_ino,
  )

  # Restore launch_by_id and verify close_abandoned_launches closes the launch and
  # removes the stale starting task from memory (A3).
  monkeypatch.setattr(registry._run_store, "launch_by_id", original_launch_by_id)
  registry.close_abandoned_launches(non_blocking=False)
  closed = registry._run_store.launch_by_id(reserved.launch_id)
  assert closed is not None
  assert closed.phase == "aborted"
  assert "bg_102" not in registry._tasks

