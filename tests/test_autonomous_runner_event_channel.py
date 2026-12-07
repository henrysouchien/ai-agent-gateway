from __future__ import annotations

import asyncio
import fcntl
import importlib.util
import inspect
import json
import os
import signal
import select
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from control_plane.manifest_helpers import read_run_manifest

from dataclasses import replace
import pytest

from agent_gateway.autonomous_capability_handoff import (
  AutonomousCapabilityBinding,
)
from agent_gateway.autonomous_runner import AutonomousRegistry
from agent_gateway.autonomous_runner_state import (
  autonomous_owner_lease_is_released,
)
from model_authority.bind import CapabilityBind
from model_authority.binding import CredentialHandle
from hank_model_transport.capability_execution import MaterializedCredential
from agent_gateway.claim_signing_authority import (
  GatewayClaimSigningAuthority,
)
from model_authority.current import INITIAL_MODEL_REGISTRY, INITIAL_MODEL_SELECTION_POLICY

from agent_gateway.approval_store import SQLiteApprovalStore
from gateway_test_support.approval_policy_test_support import registry_launching_under
from gateway_test_support.control_plane_identity import fake_identity_resolver, fake_mcp_user_key_lookup


# Resolve by path because importlib collection binds `tests` to this package.
_signal_fence_spec = importlib.util.spec_from_file_location(
  "_test_signal_fence",
  Path(__file__).resolve().parents[3] / "tests" / "scripts" / "signal_fence.py",
)
assert _signal_fence_spec is not None and _signal_fence_spec.loader is not None
_signal_fence_module = importlib.util.module_from_spec(_signal_fence_spec)
_signal_fence_spec.loader.exec_module(_signal_fence_module)
_signal_fence = _signal_fence_module.signal_fence_fixture()

_HMAC_KEY = "autonomous-runner-event-channel-test-key"
_TENANT_ID = "autonomous-event-channel-tests"


@pytest.fixture(autouse=True)
def _session_log_root_for_spawn(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  session_log_base = tmp_path / "session-logs"
  session_log_base.mkdir(mode=0o700)
  monkeypatch.setenv(
    "AGENT_SESSION_LOG_BASE_DIR",
    str(session_log_base),
  )
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_REPO_API_DIR = Path(__file__).resolve().parents[1]
_CHILD_IMPORT_PREFIX = (
  "import sys;"
  f"sys.path.insert(0, {str(_PACKAGE_ROOT)!r});"
)


def _binding(request) -> AutonomousCapabilityBinding:
  handle = _service_credential_handle()
  entry = INITIAL_MODEL_REGISTRY.require("anthropic.claude-opus-5")
  return AutonomousCapabilityBinding(
    bind=request.required_bind or CapabilityBind(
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
      run_mode=request.run_mode,
      registry_revision=INITIAL_MODEL_REGISTRY.revision,
      policy_revision=INITIAL_MODEL_SELECTION_POLICY.revision,
      selection_source="capability_default",
    ),
    materialized_credential=MaterializedCredential(
      handle=handle,
      auth_config={
        "provider": handle.provider,
        "auth_mode": "api",
        "api_key": "event-channel-test-secret",
      },
    ),
  )


def _service_credential_handle() -> CredentialHandle:
  return CredentialHandle(
    handle_id="service:autonomous-event-channel-tests:anthropic",
    provider="anthropic",
    principal="service",
    tenant_id=_TENANT_ID,
    actor_id=None,
  )


def _registry(
  tmp_path: Path,
  *,
  child_source: str,
  user_event_bus: Any | None = None,
  approval_store: SQLiteApprovalStore | None = None,
) -> AutonomousRegistry:
  registry = AutonomousRegistry(
    api_dir=_REPO_API_DIR,
    tenant_id=_TENANT_ID,
    python_executable=sys.executable,
    log_dir=tmp_path,
    max_running=1,
    user_event_bus=user_event_bus,
    approval_store=approval_store,
    service_provider_handles={
      "anthropic": _service_credential_handle(),
    },
    autonomous_capability_binding_resolver=_binding,
    identity_resolver=fake_identity_resolver,
    mcp_user_key_lookup=fake_mcp_user_key_lookup,
    claim_signing_authority=GatewayClaimSigningAuthority(_HMAC_KEY),
  )
  registry._build_cmd = lambda **_kwargs: [
    sys.executable,
    "-c",
    _CHILD_IMPORT_PREFIX + child_source,
  ]
  return registry_launching_under(registry)


async def _start(registry: AutonomousRegistry) -> dict[str, Any]:
  return await registry.start(
    role="owner",
    profile="analyst",
    mode="task",
    task="event channel integration",
    user_id="owner-1",
    user_email="owner@example.test",
  )


_SUCCESS_CHILD = """
import json,os
from agent_gateway.autonomous_event_channel import (
  AUTONOMOUS_EVENT_CHANNEL_FD_ENV,
  adopt_inherited_autonomous_event_channel,
)
envelope=json.loads(__import__("pathlib").Path(os.environ["AGENT_AUTONOMOUS_CAPABILITY_ENVELOPE_FILE"]).read_text(encoding="utf-8"))
session_log_authority=envelope["workload"]["session_log_authority"]
if session_log_authority["layout"] == "v2":
    for env_name, device_name, inode_name in (
        ("AGENT_SESSION_LOG_ROOT_FD", "root_device", "root_inode"),
        ("AGENT_SESSION_LOG_ACTIVE_FD", "active_device", "active_inode"),
        ("AGENT_SESSION_LOG_META_FD", "meta_device", "meta_inode"),
    ):
        pinned=os.fstat(int(os.environ[env_name]))
        assert (pinned.st_dev, pinned.st_ino) == (
            session_log_authority[device_name],
            session_log_authority[inode_name],
        )
channel=adopt_inherited_autonomous_event_channel(
  int(os.environ[AUTONOMOUS_EVENT_CHANNEL_FD_ENV]),
  channel_id=envelope["channel_id"],
)
channel.start(timeout_seconds=20)
channel.send_event({"type":"text_delta","text":"hello"}, timeout_seconds=20)
channel.complete(
  {"type":"stream_complete","terminal_disposition":"completed"},
  timeout_seconds=20,
)
"""






def test_autonomous_start_uses_private_event_lifeline_and_lease_fds(
  monkeypatch,
  tmp_path: Path,
) -> None:
  import stat

  from agent_gateway import autonomous_runner

  async def case() -> None:
    captured: dict[str, Any] = {}
    real_spawn = autonomous_runner.asyncio.create_subprocess_exec

    async def recording_spawn(*args, **kwargs):
      captured.update(kwargs)
      captured["passed_fd_stats"] = {
        fd: os.fstat(fd)
        for fd in kwargs["pass_fds"]
      }
      captured["passed_fd_inheritable"] = {
        fd: os.get_inheritable(fd)
        for fd in kwargs["pass_fds"]
      }
      return await real_spawn(*args, **kwargs)

    monkeypatch.setattr(
      autonomous_runner.asyncio,
      "create_subprocess_exec",
      recording_spawn,
    )
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", _HMAC_KEY)
    monkeypatch.setenv("AGENT_SESSION_LOG_LAYOUT", "v2")
    registry = _registry(tmp_path, child_source=_SUCCESS_CHILD)
    real_sentinel_cmd = registry._owned_process_sentinel_cmd

    def recording_sentinel_cmd(
      target_cmd: list[str],
      *,
      owner_lifeline_fd: int,
      owner_lease_fd: int,
      status_fd: int,
    ) -> list[str]:
      captured["owner_lease_fd"] = owner_lease_fd
      captured["owner_lease_stat"] = os.fstat(owner_lease_fd)
      return real_sentinel_cmd(
        target_cmd,
        owner_lifeline_fd=owner_lifeline_fd,
        owner_lease_fd=owner_lease_fd,
        status_fd=status_fd,
      )

    monkeypatch.setattr(
      registry,
      "_owned_process_sentinel_cmd",
      recording_sentinel_cmd,
    )

    payload = await _start(registry)
    status = await registry.wait(payload["task_id"], timeout_sec=20)
    record = registry._tasks[payload["task_id"]]
    assert record.proc is not None

    assert status["state"] == "completed"
    assert captured["start_new_session"] is True
    passed_fd = int(
      captured["env"]["AGENT_AUTONOMOUS_EVENT_CHANNEL_FD"]
    )
    assert passed_fd in captured["pass_fds"]
    assert stat.S_ISSOCK(captured["passed_fd_stats"][passed_fd].st_mode)
    envelope = json.loads(
      Path(captured["env"]["AGENT_AUTONOMOUS_CAPABILITY_ENVELOPE_FILE"]).read_text(encoding="utf-8")
    )
    log_authority = envelope["workload"]["session_log_authority"]
    assert log_authority["layout"] == "v2"
    assert log_authority["base_path"] == captured["env"][
      "AGENT_SESSION_LOG_BASE_DIR"
    ]
    for env_name, device_name, inode_name, matches_kind in (
      ("AGENT_SESSION_LOG_ROOT_FD", "root_device", "root_inode", stat.S_ISDIR),
      ("AGENT_SESSION_LOG_ACTIVE_FD", "active_device", "active_inode", stat.S_ISREG),
      ("AGENT_SESSION_LOG_META_FD", "meta_device", "meta_inode", stat.S_ISREG),
    ):
      log_fd = int(captured["env"][env_name])
      assert log_fd in captured["pass_fds"]
      log_identity = captured["passed_fd_stats"][log_fd]
      assert matches_kind(log_identity.st_mode)
      assert (log_identity.st_dev, log_identity.st_ino) == (
        log_authority[device_name],
        log_authority[inode_name],
      )
    assert all(
      inheritable is False
      for inheritable in captured["passed_fd_inheritable"].values()
    )
    assert "AGENT_AUTONOMOUS_EVENTS_PATH" not in captured["env"]
    assert record.process_group_pid == record.proc.pid
    assert record.process_group_id == record.proc.pid
    assert [
      event["type"]
      for event in record.event_channel_projected_events
    ] == ["text_delta", "stream_complete"]
    assert len(record.event_channel_records) == 2
    assert record.event_channel_stream is not None
    assert all(
      stream_record is delivered_record
      for stream_record, delivered_record in zip(
        record.event_channel_stream.records,
        record.event_channel_records,
        strict=True,
      )
    )
    assert record.event_channel_acknowledgement is not None
    assert (
      record.event_channel_acknowledgement.event_digest
      == record.event_channel_stream.event_digest
    )
    assert record.event_channel is not None
    assert record.event_channel.fileno() == -1
    events_path = tmp_path / f"{payload['task_id']}.events.jsonl"
    assert events_path.exists()
    assert [
      json.loads(line)
      for line in events_path.read_text(encoding="utf-8").splitlines()
    ] == record.event_lines
    manifest = read_run_manifest(tmp_path, payload['task_id'])
    assert manifest["events_path"] == str(events_path)
    lease_fd = captured["owner_lease_fd"]
    assert lease_fd in captured["pass_fds"]
    lease_identity = captured["owner_lease_stat"]
    inherited_lease_identity = captured["passed_fd_stats"][lease_fd]
    assert (lease_identity.st_dev, lease_identity.st_ino) == (
      inherited_lease_identity.st_dev,
      inherited_lease_identity.st_ino,
    )
    assert manifest["owner_lease_device"] == lease_identity.st_dev
    assert manifest["owner_lease_inode"] == lease_identity.st_ino
    assert record.owner_lifeline_fd is None
    assert autonomous_owner_lease_is_released(
      record.owner_lease_path,
      expected_device=lease_identity.st_dev,
      expected_inode=lease_identity.st_ino,
    ) is True

  asyncio.run(case())


def test_interpreter_startup_stderr_before_dash_c_does_not_fail_the_run(
  monkeypatch,
  tmp_path: Path,
  _signal_fence,
) -> None:
  # `site` runs sitecustomize before any `-c` code, so a sitecustomize on the
  # inherited PYTHONPATH writes to fd 2 before the sentinel can rearrange it.
  # Every python child already starts through the signal fence's bootstrap
  # sitecustomize, which owns that module name; extend it with the noise.
  with (_signal_fence.bootstrap_path / "sitecustomize.py").open(
    "a", encoding="utf-8",
  ) as bootstrap:
    bootstrap.write("import os\nos.write(2, b'sitecustomize before -c\\n')\n")
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", _HMAC_KEY)

  async def case() -> None:
    registry = _registry(tmp_path, child_source=_SUCCESS_CHILD)
    started = await _start(registry)
    run_id = started["task_id"]
    status = await registry.wait(run_id, timeout_sec=20)
    record = registry._tasks[run_id]

    assert status["state"] == "completed", status
    assert record.error is None
    assert record.reaper_task is not None
    await asyncio.wait_for(record.reaper_task, timeout=20)
    # The reaper parsed the sentinel's status; a polluted pipe leaves it None.
    assert record.exit_code == 0
    run_log = record.log_path.read_text(encoding="utf-8")
    assert "sitecustomize before -c" in run_log

  asyncio.run(case())


def test_sentinel_import_stderr_stays_in_log_and_status_fd_is_not_inherited(
  tmp_path: Path,
) -> None:
  from agent_gateway.autonomous_runner_start import (
    _OWNED_PROCESS_SENTINEL_SOURCE,
    _create_owner_lifeline,
  )

  stub_root = tmp_path / "sentinel-imports"
  stub_package = stub_root / "agent_gateway"
  stub_package.mkdir(parents=True)
  (stub_package / "__init__.py").write_text("", encoding="utf-8")
  (stub_package / "secret_boundary.py").write_text(
    """
import logging
import os

logging.getLogger(__name__).warning("WARNING: sentinel import warning remains visible")
os.write(2, b"sentinel import wrote directly to stderr\\n")
SANITIZATION_FAILED = "sanitization failed"


class SecretBoundary:
    @classmethod
    def from_auth_config(cls, auth_config):
        return cls()

    def sanitize(self, value, *, sink):
        return value
""",
    encoding="utf-8",
  )
  report_path = tmp_path / "child-status-descriptors.json"
  log_path = tmp_path / "sentinel.log"
  lease_fd = os.open(
    tmp_path / "owner.lease",
    os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
    0o600,
  )
  fcntl.flock(lease_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
  owner_read_fd, owner_write_fd = _create_owner_lifeline()
  event_read_fd, event_write_fd = os.pipe()
  claim_read_fd, claim_write_fd = os.pipe()
  status_read_fd, status_write_fd = os.pipe()
  status_identity = os.fstat(status_write_fd)
  inherited_fds = (
    event_write_fd,
    claim_read_fd,
    owner_read_fd,
    lease_fd,
  )
  descriptor_limit = max(*inherited_fds, status_read_fd, status_write_fd) + 2
  target_source = """
import json
import os
from pathlib import Path
import sys

sys.stdin.buffer.read()
status_device, status_inode, descriptor_limit = map(int, sys.argv[2:])
inherited_status_descriptors = []
for descriptor in range(descriptor_limit):
    try:
        identity = os.fstat(descriptor)
    except OSError:
        continue
    if (identity.st_dev, identity.st_ino) == (status_device, status_inode):
        inherited_status_descriptors.append(descriptor)
Path(sys.argv[1]).write_text(
    json.dumps(inherited_status_descriptors), encoding="utf-8"
)
print("child stdout remains visible", flush=True)
print("child stderr remains visible", file=sys.stderr, flush=True)
"""
  env = dict(os.environ)
  for name in (
    "AGENT_AUTONOMOUS_APPROVAL_CHANNEL_FD",
    "AGENT_SESSION_LOG_ROOT_FD",
    "AGENT_SESSION_LOG_ACTIVE_FD",
    "AGENT_SESSION_LOG_META_FD",
  ):
    env.pop(name, None)
  env.update({
    "PYTHONPATH": str(stub_root),
    "AGENT_SESSION_LOG_LAYOUT": "v1",
    "AGENT_AUTONOMOUS_EVENT_CHANNEL_FD": str(event_write_fd),
    "AGENT_AUTONOMOUS_CLAIM_BROKER_FD": str(claim_read_fd),
    "AGENT_AUTONOMOUS_CREDENTIAL_HANDOFF": "stdin-json-v1",
  })
  sentinel = None
  try:
    with log_path.open("wb") as run_log:
      sentinel = subprocess.Popen(
        [
          sys.executable,
          "-c",
          _OWNED_PROCESS_SENTINEL_SOURCE,
          "1024",
          str(owner_read_fd),
          str(lease_fd),
          "0.1",
          str(status_write_fd),
          sys.executable,
          "-c",
          target_source,
          str(report_path),
          str(status_identity.st_dev),
          str(status_identity.st_ino),
          str(descriptor_limit),
        ],
        close_fds=True,
        env=env,
        pass_fds=(*inherited_fds, status_write_fd),
        start_new_session=True,
        stdin=subprocess.PIPE,
        stdout=run_log,
        stderr=run_log,
      )
      os.close(status_write_fd)
      status_write_fd = -1
      assert sentinel.stdin is not None
      sentinel.stdin.write(b'{"auth_config":{}}\n')
      sentinel.stdin.close()
      assert select.select([status_read_fd], [], [], 10)[0]
      status_line = bytearray()
      while not status_line.endswith(b"\n"):
        piece = os.read(status_read_fd, 1)
        assert piece, "sentinel closed its status pipe before a status"
        status_line.extend(piece)
      assert json.loads(status_line) == {
        "kind": "exited",
        "returncode": 0,
        "version": 1,
      }
      assert json.loads(report_path.read_text(encoding="utf-8")) == []
      run_log_text = log_path.read_text(encoding="utf-8")
      assert "sentinel import wrote directly to stderr" in run_log_text
      assert "WARNING: sentinel import warning remains visible" in run_log_text
      assert "child stdout remains visible" in run_log_text
      assert "child stderr remains visible" in run_log_text
      assert '"kind":"exited"' not in run_log_text
  finally:
    if sentinel is not None and sentinel.poll() is None:
      os.killpg(sentinel.pid, signal.SIGKILL)
      sentinel.wait(timeout=10)
    for descriptor in (
      lease_fd,
      owner_read_fd,
      owner_write_fd,
      event_read_fd,
      event_write_fd,
      claim_read_fd,
      claim_write_fd,
      status_read_fd,
      status_write_fd,
    ):
      if descriptor >= 0:
        os.close(descriptor)






def _spawn_owner_holder(owner_write_fd: int) -> subprocess.Popen[bytes]:
  # Stands in for the runner that owns the lifeline's write end. It reads a stdin
  # pipe the test process holds, so it exits when that process dies by any signal:
  # a bare `signal.pause()` holder outlived a SIGKILLed pytest, kept the write end
  # open, and the sentinel never saw lifeline EOF.
  return subprocess.Popen(
    [sys.executable, "-c", "import sys; sys.stdin.buffer.read()"],
    stdin=subprocess.PIPE,
    close_fds=True,
    pass_fds=(owner_write_fd,),
  )


def test_owner_holder_does_not_outlive_its_test_process() -> None:
  helper = (
    "import os, signal, subprocess, sys\n"
    + inspect.getsource(_spawn_owner_holder)
    + "\nread_fd, write_fd = os.pipe()\n"
    "holder = _spawn_owner_holder(write_fd)\n"
    "print(holder.pid, flush=True)\n"
    "os.kill(os.getpid(), signal.SIGKILL)\n"
  )
  completed = subprocess.run(
    [sys.executable, "-c", helper], capture_output=True, text=True, timeout=30,
  )
  assert completed.returncode == -signal.SIGKILL, completed.stderr
  holder_pid = int(completed.stdout.strip())
  deadline = time.monotonic() + 15
  while time.monotonic() < deadline:
    try:
      os.kill(holder_pid, 0)
    except ProcessLookupError:
      return
    time.sleep(0.05)
  os.kill(holder_pid, signal.SIGKILL)
  pytest.fail("owner holder survived the SIGKILL of the process that started it")


def test_owner_sigkill_reaps_target_grandchild_before_releasing_lease(
  tmp_path: Path,
) -> None:
  from agent_gateway.autonomous_runner_start import (
    _OWNED_PROCESS_SENTINEL_SOURCE,
    _create_owner_lifeline,
  )

  report_path = tmp_path / "owned-processes.json"
  lease_path = tmp_path / "owner.lease"
  lease_fd = os.open(
    lease_path,
    os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
    0o600,
  )
  os.fchmod(lease_fd, 0o600)
  lease_stat = os.fstat(lease_fd)
  fcntl.flock(lease_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
  owner_read_fd, owner_write_fd = _create_owner_lifeline()
  owner_read_stat = os.fstat(owner_read_fd)
  event_read_fd, event_write_fd = os.pipe()
  claim_broker_read_fd, claim_broker_write_fd = os.pipe()
  owner_process = _spawn_owner_holder(owner_write_fd)
  target_source = r"""
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

report_path = pathlib.Path(sys.argv[1])
lifeline_fd = int(sys.argv[2])
lifeline_device = int(sys.argv[3])
lifeline_inode = int(sys.argv[4])
lease_fd = int(sys.argv[5])
lease_device = int(sys.argv[6])
lease_inode = int(sys.argv[7])


def inherited_exact_identity(fd, device, inode):
    try:
        info = os.fstat(fd)
    except OSError:
        return False
    return (info.st_dev, info.st_ino) == (device, inode)


signal.signal(signal.SIGTERM, signal.SIG_IGN)
grandchild = subprocess.Popen(
    [
        sys.executable,
        "-c",
        "import signal,time;"
        "signal.signal(signal.SIGTERM,signal.SIG_IGN);"
        "time.sleep(60)",
    ],
    close_fds=True,
)
payload = json.dumps({
    "target_pid": os.getpid(),
    "grandchild_pid": grandchild.pid,
    "lifeline_inherited": inherited_exact_identity(
        lifeline_fd,
        lifeline_device,
        lifeline_inode,
    ),
    "lease_inherited": inherited_exact_identity(
        lease_fd,
        lease_device,
        lease_inode,
    ),
})
tmp = report_path.with_name(report_path.name + ".tmp")
tmp.write_text(payload, encoding="utf-8")
os.replace(tmp, report_path)
time.sleep(60)
"""
  env = dict(os.environ)
  env.pop("AGENT_AUTONOMOUS_APPROVAL_CHANNEL_FD", None)
  env["AGENT_AUTONOMOUS_EVENT_CHANNEL_FD"] = str(event_write_fd)
  env["AGENT_AUTONOMOUS_CLAIM_BROKER_FD"] = str(
    claim_broker_read_fd
  )
  env["AGENT_AUTONOMOUS_CREDENTIAL_HANDOFF"] = "stdin-json-v1"
  status_read_fd, status_write_fd = os.pipe()
  sentinel = subprocess.Popen(
    [
      sys.executable,
      "-c",
      _OWNED_PROCESS_SENTINEL_SOURCE,
      "1024",
      str(owner_read_fd),
      str(lease_fd),
      "1.0",
      str(status_write_fd),
      sys.executable,
      "-c",
      target_source,
      str(report_path),
      str(owner_read_fd),
      str(owner_read_stat.st_dev),
      str(owner_read_stat.st_ino),
      str(lease_fd),
      str(lease_stat.st_dev),
      str(lease_stat.st_ino),
    ],
    close_fds=True,
    env=env,
    pass_fds=(
      event_write_fd,
      claim_broker_read_fd,
      owner_read_fd,
      lease_fd,
      status_write_fd,
    ),
    start_new_session=True,
    stdin=subprocess.PIPE,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
  )
  os.close(status_write_fd)
  status_write_fd = -1
  assert sentinel.stdin is not None
  sentinel.stdin.write(b'{"auth_config":{}}\n')
  sentinel.stdin.close()
  os.close(event_write_fd)
  event_write_fd = -1
  os.close(claim_broker_read_fd)
  claim_broker_read_fd = -1
  os.close(claim_broker_write_fd)
  claim_broker_write_fd = -1
  os.close(owner_read_fd)
  owner_read_fd = -1
  os.close(lease_fd)
  lease_fd = -1
  os.close(owner_write_fd)
  owner_write_fd = -1
  try:
    deadline = time.monotonic() + 10
    report = None
    while time.monotonic() < deadline:
      try:
        raw = report_path.read_text(encoding="utf-8")
        if raw:
          report = json.loads(raw)
          break
      except (FileNotFoundError, json.JSONDecodeError):
        pass
      time.sleep(0.01)
    assert report is not None
    assert report["lifeline_inherited"] is False
    assert report["lease_inherited"] is False
    assert autonomous_owner_lease_is_released(
      lease_path,
      expected_device=lease_stat.st_dev,
      expected_inode=lease_stat.st_ino,
    ) is False

    owner_process.kill()
    assert owner_process.wait(timeout=10) == -signal.SIGKILL
    assert sentinel.poll() is None
    assert autonomous_owner_lease_is_released(
      lease_path,
      expected_device=lease_stat.st_dev,
      expected_inode=lease_stat.st_ino,
    ) is False
    assert sentinel.wait(timeout=10) == -signal.SIGKILL
    assert autonomous_owner_lease_is_released(
      lease_path,
      expected_device=lease_stat.st_dev,
      expected_inode=lease_stat.st_ino,
    ) is True

    for pid_field in ("target_pid", "grandchild_pid"):
      pid = int(report[pid_field])
      deadline = time.monotonic() + 10
      while time.monotonic() < deadline:
        try:
          os.kill(pid, 0)
        except ProcessLookupError:
          break
        subprocess.run(
          ["/usr/bin/true"],
          check=True,
          close_fds=True,
        )
        time.sleep(0.01)
      else:
        pytest.fail(f"{pid_field} survived owner-lifeline cleanup")
  finally:
    for fd in (
      event_read_fd,
      event_write_fd,
      claim_broker_read_fd,
      claim_broker_write_fd,
      owner_read_fd,
      owner_write_fd,
      lease_fd,
      status_read_fd,
      status_write_fd,
    ):
      if fd >= 0:
        try:
          os.close(fd)
        except OSError:
          pass
    if sentinel.poll() is None:
      os.killpg(sentinel.pid, signal.SIGKILL)
      sentinel.wait(timeout=10)
    if owner_process.poll() is None:
      owner_process.kill()
      owner_process.wait(timeout=10)
    if owner_process.stdin is not None:
      owner_process.stdin.close()


class _BlockingTerminalBus:
  def __init__(self, *, fail_terminal: bool = False) -> None:
    self.fail_terminal = fail_terminal
    self.terminal_started = asyncio.Event()
    self.release_terminal = asyncio.Event()
    self.events: list[dict[str, Any]] = []

  async def seed_replay_buffer(
    self,
    _user_id: str,
    _control_run_id: str,
    _events: list[dict[str, Any]],
    *,
    terminated: bool = False,
  ) -> int:
    _ = terminated
    return 0

  async def publish(
    self,
    *,
    user_id: str,
    control_run_id: str,
    event: dict[str, Any],
  ) -> None:
    _ = user_id, control_run_id
    self.events.append(dict(event))
    if event.get("type") != "stream_complete":
      return
    self.terminal_started.set()
    if self.fail_terminal:
      raise RuntimeError("durable delivery refused")
    await self.release_terminal.wait()

  def finalize(self, _user_id: str, _control_run_id: str, *, incarnation: int | None = None) -> None:
    _ = incarnation
    return None


def test_terminal_is_delivered_before_ack(monkeypatch, tmp_path: Path) -> None:
  async def case() -> None:
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", _HMAC_KEY)
    bus = _BlockingTerminalBus()
    registry = _registry(
      tmp_path,
      child_source=_SUCCESS_CHILD,
      user_event_bus=bus,
    )

    payload = await _start(registry)
    record = registry._tasks[payload["task_id"]]
    assert record.proc is not None
    # Starting a real child interpreter can exceed short fixed windows on a
    # CPU-saturated validation host; the event still makes this exit early.
    await asyncio.wait_for(bus.terminal_started.wait(), timeout=60)

    assert record.event_channel_acknowledgement is None
    assert record.proc.returncode is None

    bus.release_terminal.set()
    status = await registry.wait(payload["task_id"], timeout_sec=20)

    assert status["state"] == "completed"
    assert record.event_channel_acknowledgement is not None

  asyncio.run(case())


def test_publish_failure_never_acknowledges_child(
  monkeypatch,
  tmp_path: Path,
) -> None:
  async def case() -> None:
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", _HMAC_KEY)
    bus = _BlockingTerminalBus(fail_terminal=True)
    registry = _registry(
      tmp_path,
      child_source=_SUCCESS_CHILD,
      user_event_bus=bus,
    )

    payload = await _start(registry)
    status = await registry.wait(payload["task_id"], timeout_sec=20)
    record = registry._tasks[payload["task_id"]]

    assert status["state"] == "failed"
    assert "event channel failed" in (status["error"] or "")
    assert record.event_channel_acknowledgement is None
    assert record.event_channel_stream is None
    assert len(record.event_channel_records) == 2
    assert [
      event["type"]
      for event in record.event_channel_projected_events
    ] == ["text_delta"]

  asyncio.run(case())


def _invalid_child(mode: str) -> str:
  return f"""
import json,os,socket,struct
from agent_gateway.autonomous_event_channel import AUTONOMOUS_EVENT_CHANNEL_FD_ENV
envelope=json.loads(__import__("pathlib").Path(os.environ["AGENT_AUTONOMOUS_CAPABILITY_ENVELOPE_FILE"]).read_text(encoding="utf-8"))
channel_id=envelope["channel_id"]
sock=socket.socket(fileno=int(os.environ[AUTONOMOUS_EVENT_CHANNEL_FD_ENV]))
os.set_inheritable(sock.fileno(),False)
def frame(value):
  body=json.dumps(value,sort_keys=True,separators=(",",":")).encode()
  return struct.pack(">I",len(body))+body
sock.sendall(frame({{"kind":"HELLO","version":1,"channel_id":channel_id}}))
mode={mode!r}
if mode=="malformed":
  body=b"{{not-json"
  sock.sendall(struct.pack(">I",len(body))+body)
elif mode=="gap":
  sock.sendall(frame({{
    "kind":"EVENT","version":1,"channel_id":channel_id,"seq":1,
    "event":{{"type":"text_delta","text":"gap"}},
  }}))
else:
  sock.sendall(frame({{
    "kind":"EVENT","version":1,"channel_id":channel_id,"seq":0,
    "event":{{"type":"text_delta","text":"no terminal"}},
  }}))
sock.shutdown(socket.SHUT_WR)
try:
  sock.recv(1)
except OSError:
  pass
"""


@pytest.mark.parametrize("mode", ["malformed", "gap", "terminal_loss"])
def test_invalid_stream_never_receives_ack(
  monkeypatch,
  tmp_path: Path,
  mode: str,
) -> None:
  async def case() -> None:
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", _HMAC_KEY)
    registry = _registry(tmp_path, child_source=_invalid_child(mode))

    payload = await _start(registry)
    status = await registry.wait(payload["task_id"], timeout_sec=20)
    record = registry._tasks[payload["task_id"]]

    assert status["state"] == "failed"
    assert record.event_channel_acknowledgement is None
    assert record.event_channel_stream is None

  asyncio.run(case())


class _ReadyBus:
  def __init__(self) -> None:
    self.ready = asyncio.Event()

  async def seed_replay_buffer(
    self,
    _user_id: str,
    _control_run_id: str,
    _events: list[dict[str, Any]],
    *,
    terminated: bool = False,
  ) -> int:
    _ = terminated
    return 0

  async def publish(
    self,
    *,
    user_id: str,
    control_run_id: str,
    event: dict[str, Any],
  ) -> None:
    _ = user_id, control_run_id
    if event.get("type") == "ready":
      self.ready.set()

  def finalize(self, _user_id: str, _control_run_id: str, *, incarnation: int | None = None) -> None:
    _ = incarnation
    return None


def test_cancel_kills_owned_child_and_grandchild(
  monkeypatch,
  tmp_path: Path,
) -> None:
  async def case() -> None:
    pid_path = tmp_path / "grandchild.pid"
    child_source = f"""
import json,os,pathlib,signal,subprocess,sys
from agent_gateway.autonomous_event_channel import (
  AUTONOMOUS_EVENT_CHANNEL_FD_ENV,
  adopt_inherited_autonomous_event_channel,
)
envelope=json.loads(__import__("pathlib").Path(os.environ["AGENT_AUTONOMOUS_CAPABILITY_ENVELOPE_FILE"]).read_text(encoding="utf-8"))
channel=adopt_inherited_autonomous_event_channel(
  int(os.environ[AUTONOMOUS_EVENT_CHANNEL_FD_ENV]),
  channel_id=envelope["channel_id"],
)
channel.start(timeout_seconds=20)
grandchild=subprocess.Popen(
  [sys.executable,"-c","import signal; signal.pause()"],
  close_fds=True,
  stdout=subprocess.DEVNULL,
  stderr=subprocess.DEVNULL,
)
pathlib.Path({str(pid_path)!r}).write_text(str(grandchild.pid),encoding="utf-8")
channel.send_event({{"type":"ready"}}, timeout_seconds=20)
signal.pause()
"""
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", _HMAC_KEY)
    bus = _ReadyBus()
    registry = _registry(
      tmp_path,
      child_source=child_source,
      user_event_bus=bus,
    )

    payload = await _start(registry)
    # Starting a real child interpreter can exceed short fixed windows on a
    # CPU-saturated validation host; the event still makes this exit early.
    await asyncio.wait_for(bus.ready.wait(), timeout=60)
    grandchild_pid = int(pid_path.read_text(encoding="utf-8"))

    status = await registry.cancel(payload["task_id"])
    record = registry._tasks[payload["task_id"]]
    assert record.proc is not None

    assert status["state"] == "killed"
    assert record.proc.returncode is not None
    assert record.slot_reserved is False
    assert registry._reserved_slots == 0
    assert record.event_channel_acknowledgement is None
    with pytest.raises(ProcessLookupError):
      os.kill(grandchild_pid, 0)

  asyncio.run(case())


def test_sentinel_pins_group_through_child_exit_pid_churn_and_final_cleanup(
  monkeypatch,
  tmp_path: Path,
) -> None:
  async def case() -> None:
    pid_path = tmp_path / "orphaned-grandchild.pid"
    actual_exit_path = tmp_path / "actual-child-exited"
    child_source = f"""
import json,os,pathlib,subprocess,sys
from agent_gateway.autonomous_event_channel import (
  AUTONOMOUS_EVENT_CHANNEL_FD_ENV,
  adopt_inherited_autonomous_event_channel,
)
envelope=json.loads(__import__("pathlib").Path(os.environ["AGENT_AUTONOMOUS_CAPABILITY_ENVELOPE_FILE"]).read_text(encoding="utf-8"))
channel=adopt_inherited_autonomous_event_channel(
  int(os.environ[AUTONOMOUS_EVENT_CHANNEL_FD_ENV]),
  channel_id=envelope["channel_id"],
)
channel.start(timeout_seconds=20)
grandchild=subprocess.Popen(
  [sys.executable,"-c","import signal; signal.pause()"],
  close_fds=True,
  stdout=subprocess.DEVNULL,
  stderr=subprocess.DEVNULL,
)
pathlib.Path({str(pid_path)!r}).write_text(str(grandchild.pid),encoding="utf-8")
channel.complete(
  {{"type":"stream_complete","terminal_disposition":"completed"}},
  timeout_seconds=20,
)
pathlib.Path({str(actual_exit_path)!r}).write_text("done",encoding="utf-8")
"""
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", _HMAC_KEY)
    registry = _registry(tmp_path, child_source=child_source)
    signal_observations: list[tuple[int, int | None]] = []

    def tracked_group_signal(process_group_id: int, signal_number: int) -> None:
      record = registry._tasks["bg_0"]
      assert record.proc is not None
      signal_observations.append((signal_number, record.proc.returncode))
      assert record.proc.returncode is None
      if signal_number == signal.SIGKILL:
        assert actual_exit_path.read_text(encoding="utf-8") == "done"
        for _ in range(128):
          subprocess.run(
            ["/usr/bin/true"],
            check=True,
            close_fds=True,
          )
        assert record.proc.returncode is None
      os.killpg(process_group_id, signal_number)

    monkeypatch.setattr(
      "agent_gateway.autonomous_runner._signal_process_group",
      tracked_group_signal,
    )

    payload = await _start(registry)
    # This starts two real interpreters and must cover startup starvation as
    # well as the event-channel handshake before inspecting process state.
    status = await registry.wait(payload["task_id"], timeout_sec=60)
    record = registry._tasks[payload["task_id"]]
    assert record.proc is not None
    grandchild_pid = int(pid_path.read_text(encoding="utf-8"))

    assert signal_observations == [(signal.SIGKILL, None)]
    assert record.proc.returncode == -signal.SIGKILL
    assert record.exit_code == 0
    assert status["state"] == "completed"
    assert record.event_channel_acknowledgement is not None
    assert record.slot_reserved is False
    assert registry._reserved_slots == 0
    # Generous bound: real-process teardown under a CPU-saturated shard can
    # exceed short fixed windows; the loop exits early on success.
    for _ in range(6000):
      try:
        os.kill(grandchild_pid, 0)
      except ProcessLookupError:
        break
      await asyncio.sleep(0.01)
    else:
      pytest.fail("owned grandchild survived final sentinel group cleanup")

  asyncio.run(case())


def test_cancel_after_ack_commit_waits_for_completed_process(
  monkeypatch,
  tmp_path: Path,
) -> None:
  async def case() -> None:
    child_source = """
import json,os,time
from agent_gateway.autonomous_event_channel import (
  AUTONOMOUS_EVENT_CHANNEL_FD_ENV,
  adopt_inherited_autonomous_event_channel,
)
envelope=json.loads(__import__("pathlib").Path(os.environ["AGENT_AUTONOMOUS_CAPABILITY_ENVELOPE_FILE"]).read_text(encoding="utf-8"))
channel=adopt_inherited_autonomous_event_channel(
  int(os.environ[AUTONOMOUS_EVENT_CHANNEL_FD_ENV]),
  channel_id=envelope["channel_id"],
)
channel.start(timeout_seconds=20)
channel.complete(
  {"type":"stream_complete","terminal_disposition":"completed"},
  timeout_seconds=20,
)
time.sleep(1.5)
"""
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", _HMAC_KEY)
    registry = _registry(tmp_path, child_source=child_source)

    payload = await _start(registry)
    record = registry._tasks[payload["task_id"]]
    assert record.proc is not None
    # Generous bound: real child-interpreter startup under a CPU-saturated
    # shard can exceed 2s; the loop exits early on acknowledgement.
    for _ in range(6000):
      if record.event_channel_acknowledgement is not None:
        break
      await asyncio.sleep(0.01)
    else:
      pytest.fail("child stream was not acknowledged")

    status = await registry.cancel(payload["task_id"])

    assert status["state"] == "completed"
    assert record.cancellation_requested is False
    assert record.proc.returncode == -signal.SIGKILL
    assert record.exit_code == 0
    assert record.slot_reserved is False

  asyncio.run(case())


_PRIVATE_CAPTURE_CHILD = """
import json,os
from agent_gateway.autonomous_event_channel import (
  AUTONOMOUS_EVENT_CHANNEL_FD_ENV, adopt_inherited_autonomous_event_channel,
)
from agent_gateway.autonomous_launch_envelope import AutonomousSessionAuthority
from agent_gateway.admission import root_context
from agent_workflow_contracts.models import SelectionProvenance
from agent_gateway.approval_policy import (
  ApprovalRequest, approval_request_projection, sha256_args, utc_now,
)
from hank_model_transport.providers.anthropic_oauth import is_anthropic_generation_ref
envelope=json.loads(__import__("pathlib").Path(os.environ["AGENT_AUTONOMOUS_CAPABILITY_ENVELOPE_FILE"]).read_text(encoding="utf-8"))
channel=adopt_inherited_autonomous_event_channel(
  int(os.environ[AUTONOMOUS_EVENT_CHANNEL_FD_ENV]), channel_id=envelope["channel_id"],
)
session=AutonomousSessionAuthority.from_receipt(
  envelope["session_authority"],
).to_gateway_session()
provenance=envelope.get("selection_provenance")
context=root_context(
  session, withheld_tools=frozenset(), research_file_id=None,
  selection_provenance=SelectionProvenance.model_validate(provenance) if provenance is not None else None,
)
admitted=envelope.get("admitted_context")
tenant_storage_id=admitted["tenant"]["storage_id"] if admitted else context.tenant.storage_id
job_id=envelope["task_id"] if admitted else context.job_id
bind=envelope["capability_bind"]
generation=bind["credential_ref"] if is_anthropic_generation_ref(bind["credential_ref"]) else None
channel.start(timeout_seconds=20)
requests=[]
for index in (1,2):
  tool_call_id=f"private-call-{index}"
  approval_id=f"private-approval-{index}"
  nonce=f"original-private-nonce-{index}"
  prepared={"account":"original-account", "quantity":index, "secret":"private-"+"canary-"+str(index)}
  request=ApprovalRequest(
    approval_id=approval_id,tool_call_id=tool_call_id,parent_approval_id=None,
    approval_chain_id=approval_id,request_id="child-projected-run",session_id=session.session_id,
    run_id="child-projected-run",user_id=session.user_id,profile="analyst",channel="cli",
    tool_name="place_order",tool_class="irreversible",tool_args_redacted={"quantity":index},
    args_hash=sha256_args(prepared),reason="live order",blast_radius_summary="trade",
    state="pending_user",requested_at=utc_now(),policy_id="private-test",policy_version="1",
    policy_bundle_hash="private-test-bundle",
  )
  private={
    "approval_id":approval_id,"tool_call_id":tool_call_id,"nonce":nonce,"tool_name":"place_order",
    "prepared_input":prepared,"exact_backend":"docker","job_id":job_id,
    "tenant_storage_id":tenant_storage_id,"credential_generation_ref":generation,
    "dispatch_context":{
      "registry_scope":{"scope_type":"none"},
      "call_index":index,"advertised_tool_names":["place_order"],"skill_run_id":"original-skill",
      "step_id":"original-step","workspace_dir":"original-workspace","batch_id":None,
      "capture_readable_resource_snapshot":False,"allow_uncertain_mcp_replay":False,
    },
  }
  PRIVATE_PAYLOAD_OVERRIDE
  channel.send_private_executable_capture(private,timeout_seconds=20)
  requests.append({
    "type":"tool_approval_request","approval_id":approval_id,"tool_call_id":tool_call_id,
    "nonce":nonce,"tool_name":"place_order","tool_input":{"quantity":index},
    "durable_request":approval_request_projection(request),
  })
# Interleaved asks must consume their own original operands, not the last capture.
for event in reversed(requests):
  channel.send_event(event,timeout_seconds=20)
channel.complete({"type":"stream_complete","terminal_disposition":"completed"},timeout_seconds=20)
"""


@pytest.mark.parametrize("admitted_child", [False, True])
def test_private_child_operands_are_cold_readable_before_publication(
  tmp_path: Path,
  admitted_child: bool,
) -> None:
  async def case() -> None:
    store_path = tmp_path / "approvals.sqlite3"
    store = SQLiteApprovalStore(store_path)
    observed: list[dict[str, Any]] = []

    class PublicationObserver:
      async def publish(self, user_id, control_run_id, event) -> None:
        if event.get("type") == "tool_approval_request":
          cold = SQLiteApprovalStore(store_path)
          actual_child = registry._find_by_control_run_id(control_run_id)
          assert actual_child is not None
          binding, request = await cold._read_executable_binding_for_executor(
            approval_id=event["approval_id"],
            job_id=actual_child.task_id,
            tool_call_id=event["tool_call_id"],
            nonce=event["nonce"],
            tenant_storage_id="owner-1",
          )
          index = int(event["tool_call_id"].rsplit("-", 1)[1])
          assert dict(binding.prepared_input) == {
            "account": "original-account",
            "quantity": index,
            "secret": f"private-canary-{index}",
          }
          assert binding.exact_backend == "docker"
          assert request.request_id == control_run_id
          assert request.channel == "cli"
          observed.append(event)

      def finalize(self, user_id, control_run_id, *, incarnation=None) -> None:
        _ = user_id, control_run_id, incarnation
        return None

    registry = _registry(
      tmp_path / "runs",
      child_source=_PRIVATE_CAPTURE_CHILD.replace("PRIVATE_PAYLOAD_OVERRIDE", "pass"),
      user_event_bus=PublicationObserver(),
      approval_store=store,
    )
    if admitted_child:
      from agent_workflow_contracts import ResolvedAuthority
      from agent_workflow_contracts.models import (
        AdmittedContextWire, AdmittedLineage, AdmittedResearchBinding, AdmittedTenant, ToolGrant,
      )
      from agent_gateway.admission import AdmittedContext
      from agent_gateway.approval_route import NoApprovalRoute

      def admitted_binding(request):
        binding = _binding(request)
        handle = CredentialHandle(
          handle_id="anthropic-generation-private-source",
          provider="anthropic", principal="service", tenant_id=_TENANT_ID, actor_id=None,
        )
        binding = replace(
          binding,
          bind=binding.bind.model_copy(update={"credential_ref": handle.handle_id}),
          materialized_credential=MaterializedCredential(
            handle=handle, auth_config=binding.materialized_credential.auth_config,
          ),
        )
        wire = AdmittedContextWire(
          tenant=AdmittedTenant(tenant_id=_TENANT_ID, storage_id="owner-1", role="owner"),
          research_binding=AdmittedResearchBinding(),
          capability_bind=binding.bind,
          children=(),
          tool_grant=(),
          budget_share=None,
          env_projection=("PATH",),
          approval_route="parent_delegated",
          handle_grants=(),
          placement="local_stub",
          lineage=AdmittedLineage(parent_job_id="actual-parent-not-child-job", depth=1),
        )
        admitted = AdmittedContext(
          wire=wire,
          tool_authority=ResolvedAuthority(
            operation_name="private.capture",
            grant=ToolGrant(grant_id="private-grant", tools=(), digest="sha256:" + "0" * 64),
          ),
          approval_route=NoApprovalRoute(),
        )
        return replace(binding, admitted=admitted)

      registry._autonomous_capability_binding_resolver = admitted_binding
    payload = await _start(registry)
    status = await registry.wait(payload["task_id"], timeout_sec=60)
    assert status["state"] == "completed"
    assert len(observed) == 2
    record = registry._tasks[payload["task_id"]]
    assert record.channel is None
    cold = SQLiteApprovalStore(store_path)
    for index in (1, 2):
      binding, request = await cold._read_executable_binding_for_executor(
        approval_id=next(
          event["approval_id"] for event in observed
          if event["tool_call_id"] == f"private-call-{index}"
        ),
        job_id=record.task_id,
        tool_call_id=f"private-call-{index}",
        nonce=f"original-private-nonce-{index}",
        tenant_storage_id="owner-1",
      )
      assert request.user_id == "owner-1"
      assert request.channel == "cli"
      assert binding.job_id != "actual-parent-not-child-job"
      assert binding.credential_generation_ref == (
        "anthropic-generation-private-source" if admitted_child else None
      )
      assert dict(binding.dispatch_context) == {
        "registry_scope": {"scope_type": "none"},
        "call_index": index, "advertised_tool_names": ("place_order",),
        "skill_run_id": "original-skill", "step_id": "original-step",
        "workspace_dir": "original-workspace", "batch_id": None,
        "capture_readable_resource_snapshot": False, "allow_uncertain_mcp_replay": False,
      }
    with cold._connection() as conn:
      assert conn.execute("SELECT COUNT(*) FROM approval_executable_bindings").fetchone()[0] == 2
    public_bytes = json.dumps(record.event_lines).encode()
    public_bytes += b"".join(item.frame_bytes for item in record.event_channel_records)
    for path in (record.log_path, record.events_path):
      if path is not None and path.exists():
        public_bytes += path.read_bytes()
    assert b"private-canary" not in public_bytes
    assert b"private_executable_capture" not in public_bytes
    assert "private-canary" not in json.dumps(read_run_manifest(registry._log_dir, record.task_id))

  asyncio.run(case())


@pytest.mark.parametrize("field,replacement", [
  ("job_id", "parent-job-not-child"),
  ("tenant_storage_id", "another-owner"),
  ("credential_generation_ref", 1),
  ("credential_generation_ref", True),
  ("nonce", "different-from-public-nonce"),
  ("tool_name", "different-from-public-tool"),
  ("tool_call_id", "different-from-public-call"),
])
def test_private_capture_rejects_forged_child_identity_without_storing_request(
  tmp_path: Path,
  field: str,
  replacement: Any,
) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    source = _PRIVATE_CAPTURE_CHILD.replace(
      "PRIVATE_PAYLOAD_OVERRIDE", f"private[{field!r}]={replacement!r}",
    ).replace("for index in (1,2):", "for index in (1,):")
    registry = _registry(tmp_path / "runs", child_source=source, approval_store=store)
    payload = await _start(registry)
    status = await registry.wait(payload["task_id"], timeout_sec=60)
    assert status["state"] == "failed"
    with store._connection() as conn:
      assert conn.execute("SELECT COUNT(*) FROM approval_requests").fetchone()[0] == 0
      assert conn.execute("SELECT COUNT(*) FROM approval_executable_bindings").fetchone()[0] == 0
    assert "private-canary" not in json.dumps(status)
    record = registry._tasks[payload["task_id"]]
    assert not any(
      event.get("type") == "tool_approval_request" for event in record.event_lines or ()
    )

  asyncio.run(case())


def test_unmatched_private_capture_never_binds_another_ask(tmp_path: Path) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    source = _PRIVATE_CAPTURE_CHILD.replace(
      "PRIVATE_PAYLOAD_OVERRIDE", "private['approval_id']='another-approval'",
    ).replace("for index in (1,2):", "for index in (1,):")
    registry = _registry(tmp_path / "runs", child_source=source, approval_store=store)
    payload = await _start(registry)
    status = await registry.wait(payload["task_id"], timeout_sec=60)
    assert status["state"] == "failed"
    assert await store.get("another-approval") is None
    request = await store.get("private-approval-1")
    assert request is not None and request.state == "denied"
    with store._connection() as conn:
      assert conn.execute("SELECT COUNT(*) FROM approval_executable_bindings").fetchone()[0] == 0
    assert "private-canary" not in json.dumps(status)

  asyncio.run(case())


def test_private_capture_cannot_overwrite_pending_original_call(tmp_path: Path) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    source = _PRIVATE_CAPTURE_CHILD.replace(
      "PRIVATE_PAYLOAD_OVERRIDE", "pass",
    ).replace(
      "channel.send_private_executable_capture(private,timeout_seconds=20)",
      "channel.send_private_executable_capture(private,timeout_seconds=20)\n"
      "  private['prepared_input']['quantity']=999\n"
      "  channel.send_private_executable_capture(private,timeout_seconds=20)",
    )
    registry = _registry(tmp_path / "runs", child_source=source, approval_store=store)
    payload = await _start(registry)
    status = await registry.wait(payload["task_id"], timeout_sec=60)
    assert status["state"] == "failed"
    with store._connection() as conn:
      assert conn.execute(
        "SELECT COUNT(*) FROM approval_requests WHERE tool_call_id = ?", ("private-call-1",),
      ).fetchone()[0] == 0
      assert conn.execute("SELECT COUNT(*) FROM approval_executable_bindings").fetchone()[0] == 0

  asyncio.run(case())


_COMPLETED_RESULT_CHILD = """
import json,os
from agent_gateway.autonomous_event_channel import (
  AUTONOMOUS_EVENT_CHANNEL_FD_ENV, adopt_inherited_autonomous_event_channel,
)
envelope=json.loads(__import__("pathlib").Path(os.environ["AGENT_AUTONOMOUS_CAPABILITY_ENVELOPE_FILE"]).read_text(encoding="utf-8"))
launch=envelope["workload"]["approval_continuation"]
channel=adopt_inherited_autonomous_event_channel(
  int(os.environ[AUTONOMOUS_EVENT_CHANNEL_FD_ENV]), channel_id=envelope["channel_id"],
)
channel.start(timeout_seconds=20)
channel.send_private_executable_capture({"completed_executable_result":{
  "approval_id":launch["approval_id"],"job_id":launch["job_id"],
  "tool_call_id":launch["tool_call_id"],"nonce":launch["nonce"],
  "result_json":json.dumps([{"kind":"json","value":{"placed":1}},None]),
}},timeout_seconds=20)
channel.complete({"type":"stream_complete","terminal_disposition":"completed"},timeout_seconds=20)
"""


def test_successor_result_frame_is_recorded_in_the_parent_ledger_by_the_drain(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  from agent_gateway.control_plane.autonomous_approval_delivery import (
    decided_approval_continuation,
  )
  from agent_gateway.tool_availability import parse_tool_answer_record
  from .test_autonomous_runner import _TOOL_ANSWER

  async def case() -> None:
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", _HMAC_KEY)
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    first_source = (
      _PRIVATE_CAPTURE_CHILD.replace("PRIVATE_PAYLOAD_OVERRIDE", "pass")
      .replace("for index in (1,2):", "for index in (1,):")
      .replace('"terminal_disposition":"completed"', '"terminal_disposition":"awaiting_approval"')
    )
    registry = _registry(tmp_path / "runs", child_source=first_source, approval_store=store)
    parked = await _start(registry)
    assert (await registry.wait(parked["task_id"], timeout_sec=60))["state"] == "awaiting_approval"
    source = registry._tasks[parked["task_id"]]
    source.launch_tool_answer = parse_tool_answer_record(_TOOL_ANSWER, source="parked test run")
    [approval_id] = [
      event["approval_id"] for event in source.event_lines or ()
      if event.get("type") == "tool_approval_request"
    ]
    request = await store.get(approval_id)
    assert request is not None
    assert request.tool_call_id == "private-call-1"
    # The parked run keeps its ask open; the test models the owner's approval of it
    # as a fresh web sign-in's decision: the one a money call executes on.
    from agent_gateway.approval_policy import ApprovalVote
    from gateway_test_support.trade_decision_support import promote_money_call_action_grade
    await store.record_vote(
      request.approval_id,
      ApprovalVote(
        vote_id=f"vote-{request.approval_id}",
        approval_id=request.approval_id,
        decider_id="owner-1",
        decider_role="owner",
        decision="approved",
        decision_reason=None,
        decided_at=request.requested_at,
        caller_kind="human",
        decider_signed_in=True,
      ),
    )
    promote_money_call_action_grade(store.path, request.approval_id)
    binding, decision = await store._read_executable_binding_for_executor(
      approval_id=request.approval_id,
      job_id=source.task_id, tool_call_id="private-call-1",
      nonce="original-private-nonce-1", tenant_storage_id="owner-1",
    )
    decided = decided_approval_continuation(
      parked={"session_log_path": None, "pack_cursor": None},
      binding=binding, decision=decision,
    )
    assert not isinstance(decided, str)
    registry._build_cmd = lambda **_kwargs: [
      sys.executable, "-c", _CHILD_IMPORT_PREFIX + _COMPLETED_RESULT_CHILD,
    ]
    # start() commits the claim; the successor's returned frame completes it
    # only through the parent's drain.
    resumed = await registry.start(
      role="owner", profile="analyst", mode="task",
      task="event channel integration", user_id="owner-1",
      user_email="owner@example.test", owner_user_id="owner-1",
      resumed_from=source.control_run_id, approval_continuation=decided.signed,
      approval_claim_token=decided.claim_token,
    )
    status = await registry.wait(resumed["task_id"], timeout_sec=60)
    assert status["state"] == "completed"
    assert await store._read_completed_executable_result_for_executor(
      binding=binding,
    ) == ({"placed": 1}, None)

  asyncio.run(case())


_OPERATOR_PAUSED_CHILD = """
import json,os,time
from pathlib import Path
from agent_gateway.autonomous_event_channel import (
  AUTONOMOUS_EVENT_CHANNEL_FD_ENV,
  adopt_inherited_autonomous_event_channel,
)
envelope_path=Path(os.environ["AGENT_AUTONOMOUS_CAPABILITY_ENVELOPE_FILE"])
envelope=json.loads(envelope_path.read_text(encoding="utf-8"))
go=envelope_path.with_name(envelope["task_id"] + ".pause-go")
deadline=time.time()+15
while not go.exists():
    if time.time()>deadline:
        raise SystemExit("owner pause not recorded")
    time.sleep(0.01)
channel=adopt_inherited_autonomous_event_channel(
  int(os.environ[AUTONOMOUS_EVENT_CHANNEL_FD_ENV]),
  channel_id=envelope["channel_id"],
)
channel.start(timeout_seconds=20)
channel.send_event(
  {"type":"operator_pause","reason":"operator_pause","safe_boundary":"before_turn"},
  timeout_seconds=20,
)
channel.complete(
  {"type":"stream_complete","terminal_disposition":"interrupted","reason":"operator_pause"},
  timeout_seconds=20,
)
"""


def test_acknowledged_operator_pause_terminal_settles_the_run_paused(
  monkeypatch,
  tmp_path: Path,
) -> None:
  from agent_gateway.control_plane.runs_helpers import _autonomous_run_from_task

  async def case() -> None:
    monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", _HMAC_KEY)
    registry = _registry(tmp_path, child_source=_OPERATOR_PAUSED_CHILD)
    payload = await _start(registry)
    record = registry._tasks[payload["task_id"]]
    assert await registry.pause(record.task_id) == "requested"
    (tmp_path / f"{payload['task_id']}.pause-go").write_text("1", encoding="utf-8")
    status = await registry.wait(payload["task_id"], timeout_sec=20)
    record = registry._tasks[payload["task_id"]]

    assert status["state"] == "paused"
    assert record.error is None
    assert record.event_channel_acknowledgement is not None
    run = _autonomous_run_from_task(record, registry=registry, pending_approval_refs=[])
    assert run.state == "paused"
    assert run.terminal_receipt is not None
    assert run.terminal_receipt.disposition == "paused"
    manifest = read_run_manifest(tmp_path, payload['task_id'])
    assert manifest["state"] == "paused"
    await registry.shutdown(grace_sec=0.1)

    rehydrated = _registry(tmp_path, child_source=_OPERATOR_PAUSED_CHILD)
    assert rehydrated._tasks[payload["task_id"]].state == "paused"

  asyncio.run(case())
