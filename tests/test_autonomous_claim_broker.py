from __future__ import annotations
from control_plane.manifest_helpers import read_run_manifest, store_run_manifest

import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, replace
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from typing import Any

from agent_gateway.autonomous_launch_envelope import (
  AutonomousControlAuthority,
  AutonomousSessionAuthority,
  sign_autonomous_launch_envelope,
)

import pytest

import agent_gateway.autonomous_claim_broker as broker_module
from agent_gateway.autonomous_claim_broker import (
  AUTONOMOUS_CLAIM_BROKER_FD_ENV,
  AutonomousClaimBroker,
  AutonomousClaimBrokerError,
  AutonomousClaimSigner,
)
from agent_gateway.autonomous_runner import AutonomousRegistry
from agent_gateway.autonomous_runner_state import (
  AutonomousTask,
  release_claim_broker,
)
from agent_gateway import claim_signing_authority as authority_module
from agent_gateway.claim_signing_authority import (
  GatewayClaimSigningAuthority,
)
from agent_gateway.launch_nonce_store import prepare_launch_nonce_store
from agent_gateway.server_artifact_helpers import (
  _verify_agent_claim_headers,
)
from agent_gateway.ttl_policy import AGENT_API_CLAIM_TTL, TtlResolver
from gateway_test_support.autonomous_launch_test_support import (
  _bind,
  _ordinary_session_authority,
  _workload,
)
from gateway_test_support.placed_claim_authority import (
  PLACED_EMAIL, PLACED_RISK_USER_ID,
  placed_bundle, placed_claim_authority, verified_by_org_key_holder,
)


_SECRET = "exact-autonomous-test-secret-at-least-32-bytes"
_ADVERSARIAL_IO_TIMEOUT_SECONDS = 0.2
_CLAIM_ENV_TO_FIELD = {
  "AGENT_API_CLAIM_AUDIENCE": "audience",
  "AGENT_API_CLAIM_ISSUED_AT": "issued_at",
  "AGENT_API_CLAIM_EXPIRY": "expiry",
  "AGENT_API_CLAIM_USER_ID": "user_id",
  "AGENT_API_CLAIM_USER_EMAIL": "user_email",
  "AGENT_API_CLAIM_NONCE": "nonce",
  "AGENT_API_CLAIM_SIGNATURE": "signature",
}


@dataclass
class _BrokerRuntime:
  claim_broker: AutonomousClaimBroker
  claim_signer: Any
  envelope_json: str
  resources: ExitStack

  def close(self) -> None:
    self.resources.close()


def _broker_runtime(
  *,
  broker_max_ttl_seconds: int = 600,
  ttl_resolver: TtlResolver | None = None,
  session_ttl_seconds: int = 600,
  create_signer: bool = True,
  placement: tuple[GatewayClaimSigningAuthority, str] | None = None,
  person: tuple[str, str, int] | None = None,
  workload: Any | None = None,
) -> _BrokerRuntime:
  """`placement` is a placed runtime's installed authority and its key; `person`
  the launching session's (owner id, email, Risk id) in place of the fixture's."""
  now_ns = time.time_ns()
  now_seconds = now_ns // 1_000_000_000
  authority = _ordinary_session_authority()
  ordinary = replace(
    authority.ordinary_authority,
    created_at=now_seconds - 1,
    expires_at=now_seconds + session_ttl_seconds,
  )
  if person is not None:
    owner_id, email, risk_user_id = person
    ordinary = replace(
      ordinary, user_id=owner_id, owner_user_id=owner_id, raw_user_id=owner_id,
      user_email=email, risk_user_id=risk_user_id, user_slug=None,
      user_aliases=(owner_id, email),
    )
  session_authority = AutonomousSessionAuthority.ordinary(ordinary)
  secret = _SECRET if placement is None else placement[1]
  with ExitStack() as resources:
    root = Path(resources.enter_context(TemporaryDirectory(prefix="claim-broker-test-"))).resolve()
    inbox = root / "operator-messages.jsonl"
    inbox.touch()
    inbox_stat = inbox.stat()
    ledger = prepare_launch_nonce_store(root / "admissions.sqlite3")
    control = AutonomousControlAuthority(
      control_mode="file",
      admission_ledger_path=ledger.path,
      admission_ledger_device=ledger.device,
      admission_ledger_inode=ledger.inode,
      operator_inbox_path=str(inbox),
      operator_inbox_device=inbox_stat.st_dev,
      operator_inbox_inode=inbox_stat.st_ino,
    )
    envelope_json = sign_autonomous_launch_envelope(
      secret,
      task_id="bg_7",
      control_run_id="run-7",
      owner_user_id=ordinary.owner_user_id,
      channel_id="ab" * 32,
      bind=_bind(),
      workload=_workload() if workload is None else workload,
      control_authority=control,
      session_authority=session_authority,
      now_ns=now_ns,
    )
    broker = AutonomousClaimBroker(
      (
        GatewayClaimSigningAuthority(_SECRET, ttl_resolver=ttl_resolver)
        if placement is None else placement[0]
      ),
      envelope_json,
      max_ttl_seconds=broker_max_ttl_seconds,
    )
    resources.callback(broker.close)
    signer = None
    if create_signer:
      signer = AutonomousClaimSigner(
        broker.take_child_fd(),
        envelope_json=envelope_json,
      )
      resources.callback(signer.close)
    return _BrokerRuntime(broker, signer, envelope_json, resources.pop_all())


def _claim_headers(claim: dict[str, str]) -> dict[str, str]:
  return {
    field: claim[env_name]
    for env_name, field in _CLAIM_ENV_TO_FIELD.items()
  }


def test_broker_signer_is_fixed_to_admitted_identity() -> None:
  runtime = _broker_runtime()
  try:
    signer = runtime.claim_signer
    assert signer.user_id == "42"
    assert signer.user_email == "owner@example.test"

    claim = signer.sign_claim(ttl_seconds=45)

    verified = _verify_agent_claim_headers(
      _SECRET,
      _claim_headers(claim),
    )
    assert verified is not None
    assert verified["user_id"] == "42"
    assert verified["user_email"] == "owner@example.test"
  finally:
    runtime.close()


def test_placed_brokers_child_claims_name_the_placed_person(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  bundle = placed_bundle()
  runtime = _broker_runtime(
    placement=(placed_claim_authority(tmp_path, monkeypatch, bundle), bundle.claim_signing.key),
    person=(str(PLACED_RISK_USER_ID), PLACED_EMAIL, PLACED_RISK_USER_ID),
  )
  try:
    verified = verified_by_org_key_holder(runtime.claim_signer.sign_claim(ttl_seconds=45))
    assert verified is not None
    assert (verified["user_id"], verified["user_email"]) == (str(PLACED_RISK_USER_ID), PLACED_EMAIL)
  finally:
    runtime.close()


def test_placed_broker_signs_nothing_for_a_launch_naming_another_person(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  bundle = placed_bundle()
  signed: list[dict[str, Any]] = []
  real_sign = authority_module.sign_user_claim

  def recording_sign(key: str, **kwargs: Any) -> dict[str, str]:
    signed.append(kwargs)
    return real_sign(key, **kwargs)

  monkeypatch.setattr(authority_module, "sign_user_claim", recording_sign)
  # The fixture's launching session is another person: owner id 42.
  runtime = _broker_runtime(
    placement=(placed_claim_authority(tmp_path, monkeypatch, bundle), bundle.claim_signing.key),
  )
  try:
    # The child is told a misplaced launch, by the authority's own code, not a broker fault.
    with pytest.raises(
      AutonomousClaimBrokerError,
      match="rejected the request: claim_subject_not_delegated: ClaimSubjectNotDelegatedError: ",
    ):
      runtime.claim_signer.sign_claim(ttl_seconds=45)
    assert signed == []
    assert runtime.claim_broker.claims_served == 0
  finally:
    runtime.close()


def test_broker_serves_past_the_retired_request_ceiling() -> None:
  served = 513
  runtime = _broker_runtime()
  try:
    for _index in range(served):
      # A 1-second claim can expire between mint and verify at an integer
      # second boundary; 60 s keeps the check on the count, not the clock.
      claim = runtime.claim_signer.sign_claim(ttl_seconds=60)
      assert _verify_agent_claim_headers(
        _SECRET,
        _claim_headers(claim),
      ) is not None
    runtime.close()
    assert runtime.claim_broker.claims_served == served
  finally:
    runtime.close()


def test_close_publishes_a_response_paused_before_the_count_increment(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  runtime = _broker_runtime()
  original_send = broker_module._send_frame
  response_sent = threading.Event()
  continue_serve = threading.Event()

  def pause_after_sign_response(
    sock: socket.socket,
    payload: dict[str, Any],
    *,
    deadline: float,
  ) -> None:
    original_send(sock, payload, deadline=deadline)
    if payload.get("op") == "sign" and payload.get("ok") is True:
      response_sent.set()
      if not continue_serve.wait(timeout=5):
        raise OSError("test gate timed out")

  monkeypatch.setattr(broker_module, "_send_frame", pause_after_sign_response)
  sign_errors: list[BaseException] = []

  def sign() -> None:
    try:
      runtime.claim_signer.sign_claim(ttl_seconds=60)
    except BaseException as exc:
      sign_errors.append(exc)

  close_started = threading.Event()
  close_returned = threading.Event()

  def close_broker() -> None:
    close_started.set()
    runtime.claim_broker.close()
    close_returned.set()

  sign_thread = threading.Thread(target=sign)
  close_thread = threading.Thread(target=close_broker)
  try:
    sign_thread.start()
    assert response_sent.wait(timeout=5)
    # The response is already readable, but the broker has not incremented.
    assert runtime.claim_broker.claims_served == 0
    close_thread.start()
    assert close_started.wait(timeout=5)
    # close() cannot return while the response is paused before the increment.
    assert not close_returned.wait(timeout=0.1)
    continue_serve.set()
    sign_thread.join(timeout=5)
    close_thread.join(timeout=5)
    assert close_returned.is_set()
    assert not sign_thread.is_alive()
    assert not close_thread.is_alive()
    assert sign_errors == []
    # close() joins _serve, so a post-close read cannot miss the response.
    assert runtime.claim_broker.claims_served == 1
  finally:
    continue_serve.set()
    if sign_thread.is_alive():
      sign_thread.join(timeout=5)
    if close_thread.is_alive():
      close_thread.join(timeout=5)
    runtime.close()


def test_failed_sign_response_is_not_counted(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  runtime = _broker_runtime()
  original_send = broker_module._send_frame

  def fail_sign_response(
    sock: socket.socket,
    payload: dict[str, Any],
    *,
    deadline: float,
  ) -> None:
    if payload.get("op") == "sign" and payload.get("ok") is True:
      raise OSError("forced sign response failure")
    original_send(sock, payload, deadline=deadline)

  monkeypatch.setattr(broker_module, "_send_frame", fail_sign_response)
  try:
    with pytest.raises(AutonomousClaimBrokerError):
      runtime.claim_signer.sign_claim(ttl_seconds=60)
    runtime.close()
    assert runtime.claim_broker.claims_served == 0
  finally:
    runtime.close()


def test_served_count_reaches_task_manifest_when_broker_closes(
  tmp_path: Path,
) -> None:
  served = 3
  runtime = _broker_runtime()
  try:
    for _index in range(served):
      runtime.claim_signer.sign_claim(ttl_seconds=1)
    inbox = tmp_path / "inbox"
    ledger = tmp_path / "ledger"
    record = AutonomousTask(
      task_id="bg_7",
      control_run_id="run-7",
      session_id="bg_7",
      channel_id="ab" * 32,
      user_id="42",
      user_email="owner@example.test",
      role="owner",
      profile="analyst",
      mode="task",
      task="sign claims",
      skill=None,
      pack=None,
      deliver=True,
      skill_resume_allowed=False,
      admitted_skill_execution_limits=None,
      context=None,
      ticker=None,
      channel="tui",
      dev_mode=False,
      dispatch_scope=None,
      cmd=["python", "-m", "job"],
      log_path=tmp_path / "bg_7.log",
      operator_inbox_path=inbox,
      approval_decisions_path=None,
      control_authority=AutonomousControlAuthority(
        control_mode="file",
        admission_ledger_path=str(ledger),
        admission_ledger_device=1,
        admission_ledger_inode=2,
        operator_inbox_path=str(inbox),
        operator_inbox_device=1,
        operator_inbox_inode=3,
      ),
      owner_lease_path=tmp_path / "lease",
      owner_lease_device=1,
      owner_lease_inode=2,
      started_at=100.0,
      capability_bind=_bind(),
      claim_broker=runtime.claim_broker,
    )
    release_claim_broker(record)
    registry = AutonomousRegistry(
      api_dir=tmp_path / "api",
      log_dir=tmp_path / "autonomous",
    )
    store_run_manifest(tmp_path / "autonomous", registry._manifest_payload(record))
    assert registry._commit_terminal_manifest_or_fence(record) is True
    manifest = read_run_manifest(tmp_path / "autonomous", "bg_7")
    assert manifest["claims_served"] == served
    assert record.claims_served == served
    assert record.claim_broker is None
  finally:
    runtime.close()

def test_broker_enforces_ttl_and_closes_after_rejection() -> None:
  runtime = _broker_runtime(
    broker_max_ttl_seconds=30,
  )
  try:
    with pytest.raises(AutonomousClaimBrokerError):
      runtime.claim_signer.sign_claim(ttl_seconds=31)
    with pytest.raises(AutonomousClaimBrokerError, match="closed"):
      runtime.claim_signer.sign_claim(ttl_seconds=30)
  finally:
    runtime.close()


def test_broker_resolves_stateful_entitlement_once_per_signing() -> None:
  calls: list[tuple[str, str]] = []

  def resolver(user_id: str, ttl_name: str) -> int:
    calls.append((user_id, ttl_name))
    return len(calls) * 90

  runtime = _broker_runtime(ttl_resolver=resolver)
  try:
    for expected in (90, 180):
      claim = runtime.claim_signer.sign_claim(ttl_seconds=45)
      assert (
        int(claim["AGENT_API_CLAIM_EXPIRY"])
        - int(claim["AGENT_API_CLAIM_ISSUED_AT"])
      ) == expected
      assert _verify_agent_claim_headers(_SECRET, _claim_headers(claim)) is not None
    assert calls == [("42", AGENT_API_CLAIM_TTL)] * 2
  finally:
    runtime.close()


@pytest.mark.parametrize(
  ("resolved_ttl", "max_ttl", "session_ttl", "reason"),
  (
    (31, 30, 600, "sign request is invalid"),
    (180, 600, 100, "session authority has expired"),
  ),
)
def test_broker_validates_resolved_ttl_before_minting(
  monkeypatch: pytest.MonkeyPatch,
  resolved_ttl: int,
  max_ttl: int,
  session_ttl: int,
  reason: str,
) -> None:
  calls: list[tuple[str, str]] = []
  minted: list[int] = []
  original_mint = GatewayClaimSigningAuthority._sign_resolved_user_claim

  def resolver(user_id: str, ttl_name: str) -> int:
    calls.append((user_id, ttl_name))
    return resolved_ttl

  def record_mint(
    self: GatewayClaimSigningAuthority,
    *,
    user_id: str,
    user_email: str | None,
    ttl_seconds: int,
  ) -> dict[str, str]:
    minted.append(ttl_seconds)
    return original_mint(
      self, user_id=user_id, user_email=user_email, ttl_seconds=ttl_seconds,
    )

  monkeypatch.setattr(
    GatewayClaimSigningAuthority, "_sign_resolved_user_claim", record_mint,
  )
  runtime = _broker_runtime(
    ttl_resolver=resolver,
    broker_max_ttl_seconds=max_ttl,
    session_ttl_seconds=session_ttl,
  )
  try:
    with pytest.raises(AutonomousClaimBrokerError, match=reason):
      runtime.claim_signer.sign_claim(ttl_seconds=20)
    assert calls == [("42", AGENT_API_CLAIM_TTL)]
    assert minted == []
  finally:
    runtime.close()


def test_broker_validates_entitlement_not_requested_fallback_ttl() -> None:
  runtime = _broker_runtime(
    ttl_resolver=lambda user_id, ttl_name: 20,
    broker_max_ttl_seconds=30,
  )
  try:
    claim = runtime.claim_signer.sign_claim(ttl_seconds=45)
    assert (
      int(claim["AGENT_API_CLAIM_EXPIRY"])
      - int(claim["AGENT_API_CLAIM_ISSUED_AT"])
    ) == 20
  finally:
    runtime.close()


@pytest.mark.parametrize("response_ttl", (None, True, 30.0, 0, -1, 601, 31))
def test_signer_binds_claim_to_exact_resolved_ttl_response(
  monkeypatch: pytest.MonkeyPatch,
  response_ttl: object,
) -> None:
  original_recv = broker_module._recv_frame

  def change_resolved_ttl(
    *args: Any,
    **kwargs: Any,
  ) -> dict[str, Any]:
    response = original_recv(*args, **kwargs)
    if "claim" in response:
      response["ttl_seconds"] = response_ttl
    return response

  monkeypatch.setattr(broker_module, "_recv_frame", change_resolved_ttl)
  runtime = _broker_runtime()
  try:
    with pytest.raises(AutonomousClaimBrokerError, match="invalid"):
      runtime.claim_signer.sign_claim(ttl_seconds=30)
    with pytest.raises(AutonomousClaimBrokerError, match="closed"):
      runtime.claim_signer.sign_claim(ttl_seconds=30)
  finally:
    runtime.close()



def test_broker_rejects_any_envelope_other_than_exact_launch() -> None:
  runtime = _broker_runtime()
  second_broker = AutonomousClaimBroker(
    GatewayClaimSigningAuthority(_SECRET),
    runtime.envelope_json,
  )
  child_fd = second_broker.take_child_fd()
  payload = json.loads(runtime.envelope_json)
  payload["task_id"] = "different-task"
  changed = json.dumps(
    payload,
    sort_keys=True,
    separators=(",", ":"),
    ensure_ascii=False,
    allow_nan=False,
  )
  try:
    with pytest.raises(
      AutonomousClaimBrokerError,
      match=(
        "rejected the request: broker_rejected_request: "
        "AutonomousClaimBrokerError: autonomous claim broker admission "
        "binding is invalid"
      ),
    ):
      AutonomousClaimSigner(
        child_fd,
        envelope_json=changed,
      )
  finally:
    second_broker.close()
    runtime.close()


def _admission_rejection_frame(envelope_json: str) -> dict[str, object]:
  broker = AutonomousClaimBroker(
    GatewayClaimSigningAuthority(_SECRET),
    envelope_json,
  )
  child_socket = socket.socket(fileno=broker.take_child_fd())
  try:
    broker_module._send_frame(
      child_socket,
      {
        "envelope": envelope_json,
        "op": "admit",
        "version": broker_module.AUTONOMOUS_CLAIM_BROKER_PROTOCOL_VERSION,
      },
      deadline=time.monotonic() + 1.0,
    )
    return broker_module._recv_frame(
      child_socket,
      deadline=time.monotonic() + 1.0,
    )
  finally:
    child_socket.close()
    broker.close()


def test_broker_rejection_keeps_store_refusal_distinct_from_policy() -> None:
  runtime = _broker_runtime()
  try:
    # The runtime's own signer already consumed this launch's nonce.
    frame = _admission_rejection_frame(runtime.envelope_json)
  finally:
    runtime.close()

  assert frame["ok"] is False
  assert frame["error"] == "launch_nonce_replay"
  assert str(frame["reason"]).startswith("LaunchNonceReplay")


def test_broker_rejection_reason_is_bounded(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  runtime = _broker_runtime()

  def unavailable(*_args: object, **_kwargs: object) -> None:
    raise broker_module.LaunchNonceStoreError("x" * 10_000)

  monkeypatch.setattr(broker_module, "consume_launch_nonce", unavailable)
  try:
    frame = _admission_rejection_frame(runtime.envelope_json)
  finally:
    runtime.close()

  assert frame["error"] == "launch_nonce_store"
  assert frame["reason"] == ("LaunchNonceStoreError: " + "x" * 10_000)[:500]



def test_broker_admission_waits_for_slow_child_boot() -> None:
  runtime = _broker_runtime()
  broker = AutonomousClaimBroker(
    GatewayClaimSigningAuthority(_SECRET),
    runtime.envelope_json,
    io_timeout_seconds=_ADVERSARIAL_IO_TIMEOUT_SECONDS,
  )
  child_fd = broker.take_child_fd()
  child_socket = socket.socket(fileno=child_fd)
  try:
    # A child that is still booting the runtime sends nothing at all. The
    # admission channel must stay open well past the per-frame I/O timeout;
    # only the signed session authority bounds the wait.
    time.sleep(_ADVERSARIAL_IO_TIMEOUT_SECONDS * 5)
    assert broker._thread.is_alive()
  finally:
    child_socket.close()
    broker.close()
    runtime.close()


def test_broker_parent_closure_fails_child_signing() -> None:
  runtime = _broker_runtime()
  try:
    runtime.claim_broker.close()
    with pytest.raises(AutonomousClaimBrokerError):
      runtime.claim_signer.sign_claim(ttl_seconds=30)
  finally:
    runtime.close()



def _broker_with_controlled_clock(
  monkeypatch: pytest.MonkeyPatch,
) -> tuple[
  _BrokerRuntime,
  dict[str, float],
  AutonomousClaimBroker,
  AutonomousClaimSigner,
]:
  clock = {
    "wall": broker_module.time.time() + 500.0,
    "monotonic": 500.0,
  }
  monkeypatch.setattr(
    broker_module.time,
    "time",
    lambda: clock["wall"],
  )
  monkeypatch.setattr(
    broker_module.time,
    "monotonic",
    lambda: clock["monotonic"],
  )
  runtime = _broker_runtime()
  return (
    runtime,
    clock,
    runtime.claim_broker,
    runtime.claim_signer,
  )


def test_broker_rejects_wall_clock_rollback(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  runtime, clock, broker, signer = _broker_with_controlled_clock(
    monkeypatch
  )
  try:
    clock["wall"] -= 1
    clock["monotonic"] += 1
    with pytest.raises(AutonomousClaimBrokerError):
      signer.sign_claim(ttl_seconds=30)
  finally:
    signer.close()
    broker.close()
    runtime.close()


def test_broker_monotonic_deadline_survives_frozen_wall_clock(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  runtime, clock, broker, signer = _broker_with_controlled_clock(
    monkeypatch
  )
  try:
    clock["monotonic"] += 101
    with pytest.raises(AutonomousClaimBrokerError):
      signer.sign_claim(ttl_seconds=1)
  finally:
    signer.close()
    broker.close()
    runtime.close()


@pytest.mark.parametrize(
  "fragment",
  (
    b"\x00\x00",
    struct.pack("!I", 32) + b"{",
  ),
  ids=("partial-header", "partial-body"),
)
def test_broker_partial_admission_frame_times_out_and_closes(
  fragment: bytes,
) -> None:
  runtime = _broker_runtime()
  broker = AutonomousClaimBroker(
    GatewayClaimSigningAuthority(_SECRET),
    runtime.envelope_json,
    io_timeout_seconds=_ADVERSARIAL_IO_TIMEOUT_SECONDS,
  )
  child_fd = broker.take_child_fd()
  child_socket = socket.socket(fileno=child_fd)
  started = time.monotonic()
  try:
    child_socket.sendall(fragment)
    broker._thread.join(timeout=2.0)
    assert not broker._thread.is_alive()
    assert time.monotonic() - started < 1.5
  finally:
    child_socket.close()
    broker.close()
    runtime.close()


@pytest.mark.parametrize(
  "fragment",
  (
    b"\x00\x00",
    struct.pack("!I", 32) + b"{",
  ),
  ids=("partial-header", "partial-body"),
)
def test_signer_partial_admission_response_times_out_and_closes(
  fragment: bytes,
) -> None:
  server_socket, child_socket = socket.socketpair()
  child_fd = child_socket.detach()
  peer_errors: list[BaseException] = []

  def partial_peer() -> None:
    try:
      broker_module._recv_frame(
        server_socket,
        deadline=time.monotonic() + 1.0,
      )
      server_socket.sendall(fragment)
      time.sleep(_ADVERSARIAL_IO_TIMEOUT_SECONDS * 2)
    except BaseException as exc:
      peer_errors.append(exc)
    finally:
      server_socket.close()

  peer = threading.Thread(target=partial_peer, daemon=True)
  peer.start()
  started = time.monotonic()
  with pytest.raises(
    AutonomousClaimBrokerError,
    match="deadline",
  ):
    AutonomousClaimSigner(
      child_fd,
      envelope_json="{}",
      io_timeout_seconds=_ADVERSARIAL_IO_TIMEOUT_SECONDS,
    )
  assert time.monotonic() - started < 1.5
  with pytest.raises(OSError):
    os.fstat(child_fd)
  peer.join(timeout=2.0)
  assert not peer.is_alive()
  assert peer_errors == []


def test_frame_send_times_out_when_peer_does_not_read() -> None:
  sender, non_reader = socket.socketpair()
  sender.setblocking(False)
  sender.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1024)
  started = time.monotonic()
  try:
    with pytest.raises(
      AutonomousClaimBrokerError,
      match="deadline",
    ):
      broker_module._send_frame(
        sender,
        {"payload": "x" * (256 * 1024)},
        deadline=(
          time.monotonic()
          + _ADVERSARIAL_IO_TIMEOUT_SECONDS
        ),
      )
    assert time.monotonic() - started < 1.5
  finally:
    sender.close()
    non_reader.close()


def test_take_child_fd_closes_detached_fd_when_hardening_fails(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  runtime = _broker_runtime()
  broker = AutonomousClaimBroker(
    GatewayClaimSigningAuthority(_SECRET),
    runtime.envelope_json,
  )
  detached_fds: list[int] = []

  def fail_set_inheritable(fd: int, _inheritable: bool) -> None:
    detached_fds.append(fd)
    raise OSError("hardening failed")

  monkeypatch.setattr(
    broker_module.os,
    "set_inheritable",
    fail_set_inheritable,
  )
  try:
    with pytest.raises(OSError, match="hardening failed"):
      broker.take_child_fd()
    assert len(detached_fds) == 1
    with pytest.raises(OSError):
      os.fstat(detached_fds[0])
    assert broker._child_socket is None
  finally:
    broker.close()
    runtime.close()


def test_broker_constructor_closes_both_sockets_on_setup_failure(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  runtime = _broker_runtime()

  class SetupSocket:
    def __init__(self, *, fail: bool) -> None:
      self.closed = False
      self.fail = fail

    def set_inheritable(self, _inheritable: bool) -> None:
      if self.fail:
        raise OSError("socket setup failed")

    def setblocking(self, _blocking: bool) -> None:
      pass

    def close(self) -> None:
      self.closed = True

  server_socket = SetupSocket(fail=False)
  child_socket = SetupSocket(fail=True)
  monkeypatch.setattr(
    broker_module.socket,
    "socketpair",
    lambda *_args: (server_socket, child_socket),
  )
  try:
    with pytest.raises(OSError, match="socket setup failed"):
      AutonomousClaimBroker(
        GatewayClaimSigningAuthority(_SECRET),
        runtime.envelope_json,
      )
    assert server_socket.closed is True
    assert child_socket.closed is True
  finally:
    runtime.close()


def test_broker_constructor_closes_all_sockets_when_thread_start_fails(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  runtime = _broker_runtime()
  original_socketpair = socket.socketpair
  created_sockets: list[socket.socket] = []

  def tracked_socketpair(*args):
    pair = original_socketpair(*args)
    created_sockets.extend(pair)
    return pair

  def fail_thread_start(_thread: threading.Thread) -> None:
    raise RuntimeError("thread start failed")

  monkeypatch.setattr(
    broker_module.socket,
    "socketpair",
    tracked_socketpair,
  )
  monkeypatch.setattr(
    broker_module.threading.Thread,
    "start",
    fail_thread_start,
  )
  try:
    with pytest.raises(RuntimeError, match="thread start failed"):
      AutonomousClaimBroker(
        GatewayClaimSigningAuthority(_SECRET),
        runtime.envelope_json,
      )
    assert len(created_sockets) == 2
    assert all(sock.fileno() == -1 for sock in created_sockets)
  finally:
    runtime.close()


def test_signer_constructor_closes_owned_fd_on_socket_setup_failure(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  server_socket, child_socket = socket.socketpair()
  child_fd = child_socket.detach()

  class FailingSocket:
    def __init__(self, *, fileno: int) -> None:
      assert fileno == child_fd
      self.fd = fileno

    def setblocking(self, _blocking: bool) -> None:
      raise RuntimeError("signer socket setup failed")

    def close(self) -> None:
      os.close(self.fd)

  monkeypatch.setattr(
    broker_module.socket,
    "socket",
    FailingSocket,
  )
  try:
    with pytest.raises(
      AutonomousClaimBrokerError,
      match="descriptor is invalid",
    ):
      AutonomousClaimSigner(
        child_fd,
        envelope_json="{}",
      )
    with pytest.raises(OSError):
      os.fstat(child_fd)
  finally:
    server_socket.close()


def test_exec_child_never_receives_global_key_in_proc_environ(tmp_path: Path) -> None:
  runtime = _broker_runtime(create_signer=False)
  broker = runtime.claim_broker
  child_fd = broker.take_child_fd()
  child_env = dict(os.environ)
  child_env.pop("AGENT_API_USER_CLAIM_HMAC_KEY", None)
  child_env[AUTONOMOUS_CLAIM_BROKER_FD_ENV] = str(child_fd)
  envelope_path = tmp_path / "launch-envelope.json"
  with os.fdopen(os.open(envelope_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as envelope_file:
    envelope_file.write(runtime.envelope_json)
  child_env["AGENT_AUTONOMOUS_CAPABILITY_ENVELOPE_FILE"] = str(envelope_path)
  package_root = Path(__file__).resolve().parents[1]
  child_env["PYTHONPATH"] = str(package_root)
  probe = tmp_path / "probe.py"
  probe.write_text(
    r"""import json
import os
from pathlib import Path
import subprocess
from agent_gateway.autonomous_claim_broker import AutonomousClaimSigner

fd = int(os.environ.pop("AGENT_AUTONOMOUS_CLAIM_BROKER_FD"))
envelope = Path(os.environ.pop("AGENT_AUTONOMOUS_CAPABILITY_ENVELOPE_FILE")).read_text(encoding="utf-8")
signer = AutonomousClaimSigner(fd, envelope_json=envelope)
if Path("/proc/self/environ").exists():
  raw = open("/proc/self/environ", "rb").read()
else:
  raw = subprocess.check_output(["/bin/ps", "eww", "-p", str(os.getpid()), "-o", "command="])
claim = signer.sign_claim(ttl_seconds=30)
print(json.dumps({
  "key_name_present": b"AGENT_API_USER_CLAIM_HMAC_KEY=" in raw,
  "key_value_present": b"exact-autonomous-test-secret-at-least-32-bytes" in raw,
  "broker_fd_inheritable": os.get_inheritable(signer._socket.fileno()),
  "user_id": claim["AGENT_API_CLAIM_USER_ID"],
}, sort_keys=True))
signer.close()
""",
    encoding="utf-8",
  )
  try:
    completed = subprocess.run(
      [sys.executable, str(probe)],
      cwd=package_root,
      env=child_env,
      pass_fds=(child_fd,),
      check=True,
      capture_output=True,
      text=True,
      timeout=15,
    )
  finally:
    os.close(child_fd)
    runtime.close()
  result = json.loads(completed.stdout)
  assert result == {
    "broker_fd_inheritable": False,
    "key_name_present": False,
    "key_value_present": False,
    "user_id": "42",
  }


def test_broker_signs_investment_job_principal_claim_for_macro_desk_state(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  import base64
  from cryptography.hazmat.primitives import serialization
  from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
  from agent_gateway.investment_capability_claim import (
    INVESTMENT_CAPABILITY_CLAIM_PRIVATE_KEY_ENV,
    InvestmentCapabilityClaimError,
  )

  private_key = Ed25519PrivateKey.generate()
  raw_private = private_key.private_bytes(
    encoding=serialization.Encoding.Raw,
    format=serialization.PrivateFormat.Raw,
    encryption_algorithm=serialization.NoEncryption(),
  )
  b64_private = base64.urlsafe_b64encode(raw_private).rstrip(b"=").decode("ascii")
  monkeypatch.setenv(INVESTMENT_CAPABILITY_CLAIM_PRIVATE_KEY_ENV, b64_private)

  runtime = _broker_runtime()
  try:
    signer = runtime.claim_signer
    token = signer.sign_investment_job_principal_claim(
      tool_name="get_macro_history",
      jti="call_macro_1",
    )
    parts = token.split(".")
    assert len(parts) == 3
    payload_bytes = base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4))
    payload = json.loads(payload_bytes.decode("utf-8"))
    assert payload["tool_name"] == "get_macro_history"
    assert payload["jti"] == "call_macro_1"
    assert payload["kind"] == "job_principal"
    assert payload["user_id"] == "7"
    assert payload["tenant"]["storage_id"]
    deadline = time.monotonic() + 2.0
    while runtime.claim_broker.claims_served < 1 and time.monotonic() < deadline:
      time.sleep(0.005)
    assert runtime.claim_broker.claims_served == 1

    with pytest.raises(InvestmentCapabilityClaimError):
      signer.sign_investment_job_principal_claim(
        tool_name="unsupported_tool",
        jti="call_bad",
      )

    monkeypatch.delenv(INVESTMENT_CAPABILITY_CLAIM_PRIVATE_KEY_ENV, raising=False)
    with pytest.raises(InvestmentCapabilityClaimError):
      signer.sign_investment_job_principal_claim(
        tool_name="get_macro_history",
        jti="call_macro_2",
      )
    # Broker stays alive after an unavailable investment-key refusal.
    claim = signer.sign_claim(ttl_seconds=30)
    assert claim["AGENT_API_CLAIM_USER_ID"] == "42"
  finally:
    runtime.close()


def test_broker_signs_investment_capability_claim_for_autonomous_quant_research(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  import base64
  from cryptography.hazmat.primitives import serialization
  from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
  from agent_gateway.investment_capability_claim import (
    INVESTMENT_CAPABILITY_CLAIM_PRIVATE_KEY_ENV,
    InvestmentCapabilityClaimError,
    InvestmentCapabilityGrant,
    configure_investment_capability_grants,
    investment_capability_grants,
  )
  from agent_gateway.skill_limits import SkillExecutionLimits

  private_key = Ed25519PrivateKey.generate()
  raw_private = private_key.private_bytes(
    encoding=serialization.Encoding.Raw,
    format=serialization.PrivateFormat.Raw,
    encryption_algorithm=serialization.NoEncryption(),
  )
  b64_private = base64.urlsafe_b64encode(raw_private).rstrip(b"=").decode("ascii")
  monkeypatch.setenv(INVESTMENT_CAPABILITY_CLAIM_PRIVATE_KEY_ENV, b64_private)

  previous_grants = investment_capability_grants()
  configure_investment_capability_grants(
    {
      "quant-research": InvestmentCapabilityGrant(
        capability_ids=("quant_research",),
        effect_classes=("read", "research_write", "state_write"),
        tool_names=(
          "cancel_investment_run",
          "get_investment_artifact",
          "get_investment_capability",
          "get_investment_run",
          "list_investment_artifacts",
          "list_investment_capabilities",
          "start_quant_research",
        ),
      ),
    }
  )

  quant_workload = replace(
    _workload(),
    mode="skill",
    task=None,
    skill="quant-research",
    ticker="PCTY",
    research_file_id=7,
    admitted_skill_execution_limits=SkillExecutionLimits(),
  )
  runtime = _broker_runtime(workload=quant_workload)
  try:
    signer = runtime.claim_signer
    token = signer.sign_investment_capability_claim(
      tool_name="start_quant_research",
      jti="call_quant_1",
      skill_run_id="sr_quant_1",
    )
    parts = token.split(".")
    assert len(parts) == 3
    payload_bytes = base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4))
    payload = json.loads(payload_bytes.decode("utf-8"))
    assert payload["tool_name"] == "start_quant_research"
    assert payload["jti"] == "call_quant_1"
    assert payload["skill_run_id"] == "sr_quant_1"
    assert payload["research_file_id"] == 7
    assert payload["user_id"] == "7"
    deadline = time.monotonic() + 2.0
    while runtime.claim_broker.claims_served < 1 and time.monotonic() < deadline:
      time.sleep(0.005)
    assert runtime.claim_broker.claims_served == 1

    with pytest.raises(InvestmentCapabilityClaimError):
      signer.sign_investment_capability_claim(
        tool_name="unsupported_tool",
        jti="call_bad",
        skill_run_id="sr_quant_1",
      )

    monkeypatch.delenv(INVESTMENT_CAPABILITY_CLAIM_PRIVATE_KEY_ENV, raising=False)
    with pytest.raises(InvestmentCapabilityClaimError):
      signer.sign_investment_capability_claim(
        tool_name="start_quant_research",
        jti="call_quant_2",
        skill_run_id="sr_quant_1",
      )
    # Broker stays alive after an unavailable investment-key refusal.
    claim = signer.sign_claim(ttl_seconds=30)
    assert claim["AGENT_API_CLAIM_USER_ID"] == "42"
  finally:
    configure_investment_capability_grants(previous_grants)
    runtime.close()
