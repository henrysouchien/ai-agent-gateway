from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from agent_gateway import gateway_server
from agent_gateway.claim_signing_authority import ClaimSubjectNotDelegatedError, DelegatedClaimSubject
from agent_gateway.startup_failures import GatewaySchemaIncompatibleError
from gateway_test_support.placed_claim_authority import (
  PLACED_EMAIL, PLACED_LOGIN_ID, PLACED_RISK_USER_ID, placed_claim_authority, shared_claim_authority,
)


def _claim_signing_key_fd() -> int:
  read_fd, write_fd = os.pipe()
  os.write(
    write_fd,
    b"gateway-server-test-claim-key-at-least-32-bytes",
  )
  os.close(write_fd)
  return read_fd


@pytest.fixture(autouse=True)
def _claim_boundary_hardening_stays_out_of_the_worker(monkeypatch: pytest.MonkeyPatch) -> None:
  # The hardening is process-wide and permanent: a pytest worker made non-dumpable refuses its
  # own children `/proc/<worker>/environ` in every later test it runs. The boundary itself is
  # proven in its own interpreter (test_claim_boundary_disables_core_dumps_before_fd_adoption).
  monkeypatch.setattr(gateway_server, "harden_claim_signing_process_boundary", lambda: None)


def test_run_gateway_server_uses_ordinary_tcp_server(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  seen: dict[str, object] = {}

  class _Config:
    def __init__(self, app: str, **kwargs: object) -> None:
      seen["app"] = app
      seen["config"] = dict(kwargs)

    def load(self) -> None:
      pass

  class _Server:
    def __init__(self, config: _Config) -> None:
      seen["server_config"] = config
      self.started = True

    def run(self) -> None:
      seen["ran"] = True

  monkeypatch.setattr(gateway_server.uvicorn, "Config", _Config)
  monkeypatch.setattr(gateway_server.uvicorn, "Server", _Server)
  installed: list[object] = []
  monkeypatch.setattr(
    gateway_server,
    "install_gateway_claim_signing_authority",
    installed.append,
  )

  gateway_server.run_gateway_server(
    claim_signing_key_fd=_claim_signing_key_fd(),
    workers=1,
    timeout_keep_alive=37,
    timeout_graceful_shutdown=29,
  )

  assert seen["app"] == "main:app"
  assert seen["config"] == {
    "host": "127.0.0.1",
    "port": 8001,
    "workers": 1,
    "loop": "asyncio",
    "timeout_keep_alive": 37,
    "timeout_graceful_shutdown": 29,
  }
  assert seen["ran"] is True
  assert seen["server_config"] is not None
  assert len(installed) == 1


def test_run_gateway_server_supports_tls_serving_shape(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  seen: dict[str, object] = {}

  class _Config:
    def __init__(self, app: str, **kwargs: object) -> None:
      seen["app"] = app
      seen["config"] = dict(kwargs)

    def load(self) -> None:
      pass

  class _Server:
    def __init__(self, config: _Config) -> None:
      seen["server_config"] = config
      self.started = True

    def run(self) -> None:
      seen["ran"] = True

  monkeypatch.setattr(gateway_server.uvicorn, "Config", _Config)
  monkeypatch.setattr(gateway_server.uvicorn, "Server", _Server)
  installed: list[object] = []
  monkeypatch.setattr(
    gateway_server,
    "install_gateway_claim_signing_authority",
    installed.append,
  )

  gateway_server.run_gateway_server(
    claim_signing_key_fd=_claim_signing_key_fd(),
    app="api.main:app",
    host="0.0.0.0",
    port=8000,
    ssl_keyfile="/tmp/localhost.key",
    ssl_certfile="/tmp/localhost.crt",
  )

  assert seen["app"] == "api.main:app"
  assert seen["config"] == {
    "host": "0.0.0.0",
    "port": 8000,
    "workers": 1,
    "loop": "asyncio",
    "timeout_keep_alive": 120,
    "timeout_graceful_shutdown": 30,
    "ssl_keyfile": "/tmp/localhost.key",
    "ssl_certfile": "/tmp/localhost.crt",
  }
  assert seen["ran"] is True
  assert len(installed) == 1


@pytest.mark.parametrize("run_exits", [False, True])
def test_run_gateway_server_reports_bind_failure(
  monkeypatch: pytest.MonkeyPatch,
  caplog: pytest.LogCaptureFixture,
  run_exits: bool,
) -> None:
  def fail_bind(server: gateway_server.uvicorn.Server) -> None:
    server.config.loaded = True
    server.lifespan = SimpleNamespace(
      startup_failed=False,
      error_occurred=False,
      should_exit=False,
    )
    if run_exits:
      raise SystemExit(3)

  monkeypatch.setattr(gateway_server.uvicorn.Server, "run", fail_bind)
  monkeypatch.setattr(
    gateway_server,
    "install_gateway_claim_signing_authority",
    lambda authority: None,
  )

  with pytest.raises(SystemExit) as failure:
    gateway_server.main([
      "--claim-signing-key-fd",
      str(_claim_signing_key_fd()),
    ])

  assert failure.value.code == 3
  failures = [
    record for record in caplog.records
    if "event=gateway_launch_failed" in record.getMessage()
  ]
  assert len(failures) == 1
  assert "failure_class=bind" in failures[0].getMessage()
  assert "exit_code=3" in failures[0].getMessage()


@pytest.mark.parametrize(
  ("startup_failure", "failure_class", "exit_code"),
  [
    (
      GatewaySchemaIncompatibleError("store is behind"),
      "schema",
      4,
    ),
    (RuntimeError("transient startup failure"), "lifespan", 3),
  ],
)
def test_run_gateway_server_classifies_schema_startup_failure(
  monkeypatch: pytest.MonkeyPatch,
  caplog: pytest.LogCaptureFixture,
  startup_failure: Exception,
  failure_class: str,
  exit_code: int,
) -> None:
  from contextlib import asynccontextmanager
  from types import ModuleType

  from starlette.applications import Starlette

  @asynccontextmanager
  async def lifespan(_app: Starlette):
    raise startup_failure
    yield

  module = ModuleType("_gateway_server_startup_failure_app")
  setattr(module, "app", Starlette(lifespan=lifespan))
  monkeypatch.setitem(sys.modules, module.__name__, module)

  with pytest.raises(SystemExit) as failure:
    gateway_server.run_gateway_server(
      claim_signing_key_fd=None,
      app=f"{module.__name__}:app",
      port=0,
    )

  assert failure.value.code == exit_code
  failures = [
    record for record in caplog.records
    if "event=gateway_launch_failed" in record.getMessage()
  ]
  assert len(failures) == 1
  assert f"failure_class={failure_class}" in failures[0].getMessage()
  assert f"exit_code={exit_code}" in failures[0].getMessage()


def test_gateway_start_runs_and_records_the_declared_loop_not_uvloop(
  caplog: pytest.LogCaptureFixture,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  # A real short-lived start: the app's lifespan observes the loop uvicorn
  # serves on, then fails so the server exits at once. uvloop may be importable
  # (Risk's uvicorn[standard]); the declaration must still win.
  import asyncio
  import logging
  from contextlib import asynccontextmanager
  from types import ModuleType

  from starlette.applications import Starlette

  observed: list[type] = []

  @asynccontextmanager
  async def lifespan(_app: Starlette):
    observed.append(type(asyncio.get_running_loop()))
    raise RuntimeError("stop after observing the loop")
    yield

  module = ModuleType("_gateway_server_loop_app")
  setattr(module, "app", Starlette(lifespan=lifespan))
  monkeypatch.setitem(sys.modules, module.__name__, module)

  with caplog.at_level(logging.INFO, logger=gateway_server.__name__):
    with pytest.raises(SystemExit):
      gateway_server.run_gateway_server(
        claim_signing_key_fd=None,
        app=f"{module.__name__}:app",
        port=0,
      )

  assert gateway_server.GATEWAY_EVENT_LOOP == "asyncio"
  assert len(observed) == 1
  assert observed[0].__module__ != "uvloop"
  lines = [
    record.getMessage() for record in caplog.records
    if record.getMessage().startswith("gateway event loop:")
  ]
  assert lines == [
    f"gateway event loop: asyncio ({observed[0].__module__}.{observed[0].__qualname__})"
  ]


def test_schema_failure_is_classified_when_gateway_server_runs_as_main(
  monkeypatch: pytest.MonkeyPatch,
  caplog: pytest.LogCaptureFixture,
) -> None:
  # gateway.service runs `python3 -m agent_gateway.gateway_server`, so that module
  # exists twice (as __main__ and by name); the app raises the class the named
  # module sees, and the __main__ copy must still classify it as schema / 4.
  import runpy
  from contextlib import asynccontextmanager
  from types import ModuleType

  from starlette.applications import Starlette

  @asynccontextmanager
  async def lifespan(_app: Starlette):
    raise GatewaySchemaIncompatibleError("store is behind")
    yield

  module = ModuleType("_gateway_server_startup_failure_app_main")
  setattr(module, "app", Starlette(lifespan=lifespan))
  monkeypatch.setitem(sys.modules, module.__name__, module)

  second_copy = runpy.run_module("agent_gateway.gateway_server", run_name="_gateway_server_second_copy")
  with pytest.raises(SystemExit) as failure:
    second_copy["run_gateway_server"](
      claim_signing_key_fd=None,
      app=f"{module.__name__}:app",
      port=0,
    )

  assert failure.value.code == 4
  failures = [
    record for record in caplog.records
    if "event=gateway_launch_failed" in record.getMessage()
  ]
  assert failures and "failure_class=schema" in failures[-1].getMessage()


@pytest.mark.parametrize(
  ("ssl_keyfile", "ssl_certfile"),
  [("/tmp/localhost.key", None), (None, "/tmp/localhost.crt")],
)
def test_run_gateway_server_rejects_partial_tls_pair(
  ssl_keyfile: str | None,
  ssl_certfile: str | None,
) -> None:
  with pytest.raises(ValueError):
    gateway_server.run_gateway_server(
      claim_signing_key_fd=-1,
      ssl_keyfile=ssl_keyfile,
      ssl_certfile=ssl_certfile,
    )


@pytest.mark.parametrize(
  ("workers", "timeout_keep_alive", "timeout_graceful_shutdown"),
  [
    (2, 120, 30),
    (1, 0, 30),
    (1, -1, 30),
    (1, True, 30),
    (1, 120, 0),
    (1, 120, -1),
    (1, 120, True),
  ],
)
def test_run_gateway_server_rejects_unsafe_process_shape(
  workers: int,
  timeout_keep_alive: int,
  timeout_graceful_shutdown: int,
) -> None:
  with pytest.raises(ValueError):
    gateway_server.run_gateway_server(
      claim_signing_key_fd=-1,
      workers=workers,
      timeout_keep_alive=timeout_keep_alive,
      timeout_graceful_shutdown=timeout_graceful_shutdown,
    )


_HARDENED_PROCESS_PROBE = """
import ctypes, json, resource, sys
from agent_gateway import gateway_server
gateway_server.harden_claim_signing_process_boundary()
dumpable = ctypes.CDLL(None).prctl(gateway_server._PR_GET_DUMPABLE, 0, 0, 0, 0) if sys.platform == "linux" else None
print(json.dumps({"core": list(resource.getrlimit(resource.RLIMIT_CORE)), "dumpable": dumpable}))
"""


def test_claim_boundary_disables_core_dumps_before_fd_adoption() -> None:
  probe = subprocess.run(
    [sys.executable, "-c", _HARDENED_PROCESS_PROBE], capture_output=True, text=True, timeout=60,
  )
  assert probe.returncode == 0, probe.stderr
  assert json.loads(probe.stdout) == {
    "core": [0, 0], "dumpable": 0 if sys.platform == "linux" else None,
  }


def test_a_placed_launch_signs_for_its_bundles_one_person_and_a_shared_launch_for_whoever_is_named(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  shared = shared_claim_authority(monkeypatch)
  assert gateway_server.placed_claim_subject() is None
  shared.bind_user(user_id="anyone", user_email="anyone@example.test")

  placed = placed_claim_authority(tmp_path, monkeypatch)
  assert gateway_server.placed_claim_subject() == DelegatedClaimSubject(
    user_id=str(PLACED_RISK_USER_ID), user_email=PLACED_EMAIL, login_id=PLACED_LOGIN_ID,
  )
  placed.bind_user(user_id=PLACED_LOGIN_ID, user_email=PLACED_EMAIL)
  with pytest.raises(ClaimSubjectNotDelegatedError):
    placed.bind_user(user_id="anyone", user_email="anyone@example.test")


def test_cli_forwards_graceful_shutdown_bound(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  seen: dict[str, object] = {}
  monkeypatch.setattr(
    gateway_server,
    "run_gateway_server",
    lambda **kwargs: seen.update(kwargs),
  )

  assert gateway_server.main([
    "--claim-signing-key-fd",
    "7",
    "--timeout-graceful-shutdown",
    "30",
  ]) == 0
  assert seen["claim_signing_key_fd"] == 7
  assert seen["timeout_graceful_shutdown"] == 30
