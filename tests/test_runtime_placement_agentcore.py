from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from email.utils import formatdate
from fnmatch import fnmatchcase
import hmac
import hashlib
import json
import secrets
from io import BytesIO
from pathlib import Path
import stat
import threading
import time
from typing import Any, cast
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from botocore.credentials import Credentials
from botocore.exceptions import ClientError
from websockets.asyncio.client import connect as websocket_connect
from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from hank_contracts.agent_api import AGENT_API_CLAIM_ENV_VARS
from hank_contracts.user_claims import derive_user_claim_key
from agent_gateway.claim_signing_authority import GatewayClaimSigningAuthority
from agent_gateway.runtime_placement import (
  DESK_LEASE_SECONDS, RUNTIME_UNRESPONSIVE_WINDOW_SECONDS, DeskLeaseRefused, RuntimeBusy, RuntimePlacement,
)
from agent_gateway.runtime_placement_agentcore import (
  AgentCoreRuntimeBackend,
  desk_observer_policy,
  desk_prelease_policy,
  desk_session_policy,
  generate_ws_connection,
  mint_desk_credentials,
  mint_observer_credentials,
)
from agent_gateway.runtime_tunnel import TunnelEndpoint, TunnelRequest, TunnelResponse
from agent_gateway.runtime_tunnel import attach_hello_frame, parse_attach_proof
from agent_gateway.user_identity_mapping import placed_own_key_rows
from v1_bundle_fixture import downgrade_bundle
from hank_model_transport.user_runtime_credentials import (
  ALLOWED_PER_USER_CHANNELS,
  derive_runtime_channel_key,
  bundle_from_json,
  tunnel_attach_proof,
  DeskReplica,
  USER_RUNTIME_CREDENTIALS_FILE_ENV,
  UserRuntimeIdentity,
  claim_user_id,
  placement_approval_claim_key,
  PredecessorInstance,
  load_user_runtime_credentials,
  mint_placement_secret,
)


ORG_KEY = "agentcore-test-org-authority-at-least-32-bytes"
RUNTIME_ARN = "arn:aws:bedrock-agentcore:us-east-2:123456789012:runtime/test_runtime-abc123"
RUNTIME_QUALIFIER = "ai_0123456789ab_abcdef012345"
ROLE_ARN = "arn:aws:iam::123456789012:role/desk-replica"
BUCKET = "private-desk-replicas"
SESSION_HEADER = "X-Amzn-Bedrock-AgentCore-Runtime-Session-Id"
# What the edge presents to the runtime at init; the fake runtime does not check it.
LOGIN_KEY = "alice-runtime-login-key"
IDENTITY = UserRuntimeIdentity(
  slug="alice",
  email="alice@example.test", risk_user_id=17, role="invite", capabilities=("research",),
)
SHARED_ENV = {
  "AGENT_API_USER_CLAIM_HMAC_KEY": ORG_KEY,
  "GATEWAY_USER_KEYS": '[{"slug":"other-user","risk_user_id":18,"key":"other-user-secret"}]',
  "GATEWAY_API_KEY_WEB": "shared-web-authority",
  "GATEWAY_RESOLVER_HMAC_KEY": "shared-resolver-signing-authority",
  "RISK_MODULE_RESOLVER_URL": "https://private-resolver.example.test",
  "RISK_API_URL": "https://private-risk.example.test",
  "EDGAR_API_KEY": "shared-edgar-authority",
  "ANTHROPIC_API_KEY": "shared-model-authority",
  "AWS_ACCESS_KEY_ID": "shared-aws-access",
  "AWS_SECRET_ACCESS_KEY": "shared-aws-secret",
  "AWS_SESSION_TOKEN": "shared-aws-session",
  "GATEWAY_SUBJECT_ASSERTION_ED25519_PUBLIC_KEYS": '{"test":"public-key"}',
  "GATEWAY_APPROVAL_DB_PATH": "/edge/private/approvals.sqlite3",
  "AGENT_AUTONOMOUS_APPROVALS_DB_PATH": "/edge/private/autonomous-approvals.sqlite3",
  "AGENT_AUTONOMOUS_APPROVAL_DECISIONS_PATH": "/edge/private/approval-decisions.jsonl",
  "GATEWAY_APPROVAL_AUDIT_DIR": "/edge/private/approval-audit",
  "HANK_APPROVALS_EGRESS_URL": "https://private-approvals.example.test",
}
FIRST_CHUNK = b'data: {"type":"delta","text":"first"}\n\n'
LAST_CHUNK = b'data: {"type":"complete"}\n\n'
LEASE_DEADLINE = datetime(2026, 10, 30, 12, 34, 56, 123456, tzinfo=timezone.utc)


async def _body(*chunks: bytes) -> AsyncIterator[bytes]:
  for chunk in chunks:
    yield chunk


class _FakeWriterClient:
  def __init__(self, owner: _FakeSession) -> None:
    self.owner = owner

  def list_objects_v2(self, *, Bucket: str, Prefix: str) -> dict[str, Any]:
    assert Bucket == BUCKET
    storage_id = Prefix.split("/")[1]
    assert Prefix == f"users/{storage_id}/writer.json"
    self.owner.events.append(("read", storage_id))
    now = self.owner.writer_now
    self.owner.writer_now += self.owner.writer_clock_step
    response: dict[str, Any] = {"ResponseMetadata": {"HTTPHeaders": {"date": formatdate(now, usegmt=True)}}}
    if storage_id in self.owner.writers:
      response["Contents"] = [{"Key": Prefix}]
    return response

  def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
    assert Bucket == BUCKET
    storage_id = Key.split("/")[1]
    now = self.owner.writer_now
    self.owner.writer_now += self.owner.writer_clock_step
    headers = {"date": formatdate(now, usegmt=True)}
    record = self.owner.writers.get(storage_id)
    if record is None:
      raise ClientError({
        "Error": {"Code": "NoSuchKey", "Message": "writer absent"},
        "ResponseMetadata": {"HTTPHeaders": headers},
      }, "GetObject")
    return {
      "Body": BytesIO(json.dumps(record).encode()),
      "ResponseMetadata": {"HTTPHeaders": headers},
    }


class _FakeSession:
  def __init__(self) -> None:
    self.credentials = Credentials("EDGEACCESS", "edge-secret", "edge-session-token")
    self.client_calls: list[tuple[str, str | None]] = []
    self.assume_calls: list[dict[str, Any]] = []
    self.stop_calls: list[dict[str, Any]] = []
    self.expirations: list[datetime] = []
    self.stop_error: ClientError | None = None
    self.writers: dict[str, dict[str, Any]] = {}
    self.writer_now = datetime.now(timezone.utc).timestamp()
    self.writer_clock_step = 0.0
    self.events: list[tuple[str, str]] = []
  def client(self, name: str, region_name: str | None = None, **kwargs: Any) -> Any:
    assert name in {"sts", "bedrock-agentcore", "s3"}
    self.client_calls.append((name, region_name))
    if name == "s3":
      assert set(kwargs) == {"aws_access_key_id", "aws_secret_access_key", "aws_session_token"}
      return _FakeWriterClient(self)
    return self
  def get_credentials(self) -> Credentials:
    return self.credentials

  def assume_role(self, **kwargs: Any) -> dict[str, Any]:
    self.assume_calls.append(kwargs)
    ordinal = len(self.assume_calls)
    expiration = (
      self.expirations.pop(0) if self.expirations
      else datetime.now(timezone.utc) + timedelta(hours=1)
    )
    return {"Credentials": {
      "AccessKeyId": f"DESKACCESS{ordinal}",
      "SecretAccessKey": f"desk-secret-{ordinal}",
      "SessionToken": f"desk-token-{ordinal}",
      "Expiration": expiration,
    }}

  def stop_runtime_session(self, **kwargs: Any) -> dict[str, Any]:
    self.events.append(("stop", kwargs["runtimeSessionId"]))
    assert isinstance(kwargs["runtimeSessionId"], str)
    self.stop_calls.append(kwargs)
    if self.stop_error is not None:
      raise self.stop_error
    return {}


class _ExpiredWriterOwner:
  """Stub the lease owner's successful CAS after its prior deadline."""

  def __init__(self, prior: dict[str, Any], epoch: int) -> None:
    self.prior = prior
    self.now = prior["expires_at"] + 1
    self.epoch = epoch

  def acquire(self, holder: str) -> dict[str, Any]:
    assert self.now > self.prior["expires_at"]
    return {
      "epoch": self.epoch, "holder": holder,
      "expires_at": self.now + DESK_LEASE_SECONDS, "state": "held",
    }


class _FakeRuntime:
  """Serve on another loop: backend.start()/health() intentionally block the caller."""

  def __init__(self) -> None:
    self.loop = asyncio.new_event_loop()
    self.thread = threading.Thread(target=self._run, daemon=True, name="fake-agentcore-runtime")
    self.server: Server | None = None
    self.url = ""
    self.connections: dict[str, ServerConnection] = {}
    self.bootstraps: list[tuple[str, dict[str, Any]]] = []
    self.credential_updates: list[tuple[str, dict[str, Any]]] = []
    self.session_bundles: dict[str, dict[str, Any]] = {}
    # (session, verified) per proof the edge answered a nonce with; sessions refused with 1008.
    self.attach_proofs: list[tuple[str, bool]] = []
    self.attach_refusals: list[str] = []
    self.always_ask_proof = False
    self.initializations: dict[str, dict[str, Any]] = {}
    self.leases: dict[str, dict[str, Any]] = {}
    self.next_epoch = 41
    # Epoch facts desk_sync would have written into the lease it hands the edge.
    self.lease_facts: dict[str, Any] = {}
    self.refusal: str | None = None
    # Admission frames the edge sent, and sessions that will not acknowledge them.
    self.admissions: list[tuple[str, dict[str, Any]]] = []
    self.admission_silent: set[str] = set()
    # Whole-desk flush frames the edge sent, and how each session answers (None: never).
    self.flushes: list[tuple[str, dict[str, Any]]] = []
    self.flush_answers: dict[str, dict[str, Any] | None] = {}
    self.refusal_writer: dict[str, Any] | None = None
    self.lease_override: dict[str, Any] | None = None
    self.writer_owner: Any = None
    self.product_requests: list[tuple[str, TunnelRequest]] = []
    self.edge_frames: list[dict[str, Any]] = []
    self.runtime_frames: list[dict[str, Any]] = []
    self.connect_calls: list[tuple[str, dict[str, str]]] = []
    self.changed = threading.Condition()
    self.stream_release: asyncio.Event | None = None
    self.lease_gate: asyncio.Event | None = None
    self.after_lease_gate: threading.Event | None = None
    self.ready_gate: asyncio.Event | None = None
    self.health_status = 200
    self.thread.start()
    try:
      asyncio.run_coroutine_threadsafe(self._start(), self.loop).result(timeout=5)
    except BaseException:
      self.loop.call_soon_threadsafe(self.loop.stop)
      self.thread.join(timeout=5)
      self.loop.close()
      raise

  def _run(self) -> None:
    asyncio.set_event_loop(self.loop)
    self.loop.run_forever()

  async def _start(self) -> None:
    self.server = await serve(self._connection, "127.0.0.1", 0)
    assert self.server.sockets
    port = self.server.sockets[0].getsockname()[1]
    self.url = f"ws://127.0.0.1:{port}/ws"

  def connect(
    self, url: str, *, additional_headers: Mapping[str, str], **kwargs: Any,
  ) -> Any:
    self.connect_calls.append((url, dict(additional_headers)))
    return websocket_connect(self.url, additional_headers=additional_headers, **kwargs)

  async def _connection(self, websocket: ServerConnection) -> None:
    assert websocket.request is not None
    session_id = websocket.request.headers[SESSION_HEADER]
    # Speak the adapter's attach handshake: a nonce only once this session holds a bundle.
    bundle_json = self.session_bundles.get(session_id)
    bundle = bundle_from_json(bundle_json) if bundle_json is not None else None
    nonce = secrets.token_hex(32) if bundle is not None or self.always_ask_proof else None
    await websocket.send(attach_hello_frame(nonce))
    if nonce is not None:
      try:
        proof = parse_attach_proof(await asyncio.wait_for(websocket.recv(), 3))
      except (ConnectionClosed, TimeoutError):
        return
      verified = bundle is not None and hmac.compare_digest(tunnel_attach_proof(bundle, nonce), proof)
      self.attach_proofs.append((session_id, verified))
      if not verified:
        self.attach_refusals.append(session_id)
        await websocket.close(code=1008)
        return
    self.connections[session_id] = websocket

    async def send(text: str) -> None:
      self.runtime_frames.append(json.loads(text))
      await websocket.send(text)

    async def control(kind: str, body: dict[str, Any]) -> None:
      with self.changed:
        if kind == "bootstrap":
          self.bootstraps.append((session_id, body))
          self.initializations.setdefault(session_id, body)
        elif kind == "credentials":
          self.credential_updates.append((session_id, body))
          if "bundle" in body:
            self.session_bundles[session_id] = body["bundle"]
        elif kind == "admission":
          self.admissions.append((session_id, body))
        elif kind == "flush":
          self.flushes.append((session_id, body))
        else:
          raise AssertionError(f"Unexpected edge control: {kind}")
        self.changed.notify_all()
      if kind == "bootstrap":
        if self.lease_gate is not None:
          await self.lease_gate.wait()
        if self.writer_owner is not None and session_id not in self.leases:
          try:
            self.leases[session_id] = self.writer_owner.acquire(session_id)
          except DeskLeaseRefused as exc:
            await endpoint.control("failed", {
              "error": "DeskLeaseRefused", "finding": str(exc),
              "writer": exc.record.model_dump() if exc.record is not None else None,
            })
            return
        if self.refusal is not None:
          await endpoint.control("failed", {
            "error": "DeskLeaseRefused", "finding": self.refusal, "writer": self.refusal_writer,
          })
          return
        if session_id not in self.leases:
          self.leases[session_id] = {
            "epoch": self.next_epoch, "holder": f"runtime-{session_id}",
            "expires_at": (datetime.now(timezone.utc) + timedelta(seconds=DESK_LEASE_SECONDS)).timestamp(),
            "state": "held", **self.lease_facts,
          }
          self.next_epoch += 1
        await endpoint.control("lease", self.leases[session_id] if self.lease_override is None else self.lease_override)
        if self.after_lease_gate is not None:
          self.after_lease_gate.wait(timeout=30)
      elif kind == "admission":
        if session_id not in self.admission_silent:
          await endpoint.control("admission", body)
      elif kind == "flush":
        answer = self.flush_answers.get(session_id, {"durable": True})
        if answer is not None:
          await endpoint.control("flush", {"seq": body["seq"], **answer})
      elif kind == "credentials":
        if "bundle" in body:
          assert body["bundle"]["generation"] == self.leases[session_id]["epoch"]
        if self.ready_gate is not None:
          await self.ready_gate.wait()
        await endpoint.control("ready", {"generation": self.leases[session_id]["epoch"]})

    async def product(request: TunnelRequest) -> TunnelResponse:
      self.product_requests.append((session_id, request))
      path = urlsplit(request.path).path
      if path == "/api/health":
        return TunnelResponse(
          self.health_status, [("content-type", "application/json")],
          _body(json.dumps({"status": "ok" if self.health_status == 200 else "error"}).encode()),
        )
      if path == "/api/chat/init":
        assert request.method == "POST"
        assert session_id in self.initializations
        return TunnelResponse(200, [("content-type", "application/json")], _body(
          json.dumps({"session_id": f"product-{session_id}", "session_token": "user-token"}).encode(),
        ))
      if path == "/api/chat":
        self.stream_release = asyncio.Event()

        async def stream() -> AsyncIterator[bytes]:
          yield FIRST_CHUNK
          assert self.stream_release is not None
          await self.stream_release.wait()
          yield LAST_CHUNK

        return TunnelResponse(201, [
          ("content-type", "text/event-stream"), ("x-runtime-response", "preserved"),
          ("set-cookie", "one=1"), ("set-cookie", "two=2"),
        ], stream())
      if path == "/api/never-answers":
        # The request frame has been read; the runtime never answers it.
        await asyncio.Event().wait()
      if path == "/api/egress-probe":
        response = await endpoint.request(
          "POST", "/risk/api/positions?book=long%2Fshort",
          [("x-user-request", "runtime-value")], request.body,
        )
        return TunnelResponse(response.status, response.headers, response.body)
      return TunnelResponse(404, [], _body(b"missing"))

    endpoint = TunnelEndpoint(send=send, handler=product, on_control=control, odd_ids=True)
    try:
      async for text in websocket:
        assert isinstance(text, str)
        self.edge_frames.append(json.loads(text))
        await endpoint.feed(text)
    except ConnectionClosed:
      pass
    finally:
      endpoint.close()
      if self.connections.get(session_id) is websocket:
        self.connections.pop(session_id, None)

  def wait_bootstraps(self, count: int) -> None:
    with self.changed:
      assert self.changed.wait_for(lambda: len(self.bootstraps) >= count, timeout=5)

  def wait_admissions(self, count: int) -> None:
    with self.changed:
      assert self.changed.wait_for(lambda: len(self.admissions) >= count, timeout=5)

  def wait_credentials(self, count: int) -> None:
    with self.changed:
      assert self.changed.wait_for(lambda: len(self.credential_updates) >= count, timeout=5)

  def release_stream(self) -> None:
    assert self.stream_release is not None
    self.loop.call_soon_threadsafe(self.stream_release.set)

  def renew(self, session_id: str, expires_at: float) -> None:
    async def notify() -> None:
      record = {**self.leases[session_id], "expires_at": expires_at}
      self.leases[session_id] = record
      await self.connections[session_id].send(json.dumps({
        "t": "control", "kind": "lease", "body": record,
      }))

    asyncio.run_coroutine_threadsafe(notify(), self.loop).result(timeout=5)

  def drop(self, session_id: str) -> None:
    async def disconnect() -> None:
      await self.connections[session_id].close(code=1012, reason="transient runtime socket loss")

    asyncio.run_coroutine_threadsafe(disconnect(), self.loop).result(timeout=5)

  def hold_lease(self) -> None:
    async def hold() -> None:
      self.lease_gate = asyncio.Event()

    asyncio.run_coroutine_threadsafe(hold(), self.loop).result(timeout=5)

  def release_lease(self) -> None:
    if self.lease_gate is not None:
      self.loop.call_soon_threadsafe(self.lease_gate.set)

  def hold_ready(self) -> None:
    async def hold() -> None:
      self.ready_gate = asyncio.Event()

    asyncio.run_coroutine_threadsafe(hold(), self.loop).result(timeout=5)

  def release_ready(self) -> None:
    if self.ready_gate is not None:
      self.loop.call_soon_threadsafe(self.ready_gate.set)

  def close(self) -> None:
    async def shutdown() -> None:
      if self.stream_release is not None:
        self.stream_release.set()
      if self.ready_gate is not None:
        self.ready_gate.set()
      if self.lease_gate is not None:
        self.lease_gate.set()
      if self.server is not None:
        self.server.close()
        await self.server.wait_closed()
      tasks = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
      for task in tasks:
        task.cancel()
      await asyncio.gather(*tasks, return_exceptions=True)

    try:
      asyncio.run_coroutine_threadsafe(shutdown(), self.loop).result(timeout=5)
    finally:
      self.loop.call_soon_threadsafe(self.loop.stop)
      self.thread.join(timeout=5)
      assert not self.thread.is_alive()
      self.loop.close()


@pytest.fixture
def fake_runtime() -> Iterator[_FakeRuntime]:
  runtime = _FakeRuntime()
  try:
    yield runtime
  finally:
    runtime.close()


@pytest.fixture
def aws_session() -> _FakeSession:
  return _FakeSession()


@pytest.fixture
def egress_approval_keys() -> list[str]:
  """The sealed approval claim key each egress handler was built with, in build order."""
  return []


@pytest.fixture
def egress_calls() -> list[tuple[UserRuntimeIdentity, str, int, Mapping[str, str]]]:
  return []


@pytest.fixture
def egress_requests() -> list[TunnelRequest]:
  return []


@pytest.fixture
def agentcore_extra_env() -> dict[str, str]:
  return SHARED_ENV


@pytest.fixture
def runtime_qualifier() -> str:
  return RUNTIME_QUALIFIER


@pytest.fixture
def backend(
  tmp_path: Path, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
  egress_calls: list[tuple[UserRuntimeIdentity, str, int, Mapping[str, str]]],
  egress_approval_keys: list[str],
  egress_requests: list[TunnelRequest], runtime_qualifier: str, agentcore_extra_env: dict[str, str],
  monkeypatch: pytest.MonkeyPatch,
) -> Iterator[AgentCoreRuntimeBackend]:
  def egress_factory(
    identity: UserRuntimeIdentity, storage_id: str, placement_generation: int, approval_claim_key: str,
    config: Mapping[str, str],
  ) -> Any:
    egress_calls.append((identity, storage_id, placement_generation, dict(config)))
    egress_approval_keys.append(approval_claim_key)

    async def handle(request: TunnelRequest) -> TunnelResponse:
      egress_requests.append(request)
      return TunnelResponse(202, [("x-edge-response", "preserved")], _body(b"edge-response"))

    return handle

  monkeypatch.setattr(
    "agent_gateway.runtime_placement_agentcore._synchronised_edge_clock", lambda: (time.time(), 0.002),
  )
  runtime = AgentCoreRuntimeBackend(
    placement_root=tmp_path / "placements", org_claim_key=ORG_KEY,
    runtime_arn=RUNTIME_ARN, runtime_qualifier=runtime_qualifier,
    desk_bucket=BUCKET, desk_role_arn=ROLE_ARN,
    extra_env=agentcore_extra_env, egress_factory=egress_factory,
    session=aws_session, connect=fake_runtime.connect, ready_timeout=5,
  )
  monkeypatch.setattr(
    "agent_gateway.runtime_placement_agentcore._supervise_agentcore_shutdown",
    lambda **_kwargs: runtime._shutdown_owned(),
  )
  try:
    yield runtime
  finally:
    runtime.close()
    assert runtime._thread is not None and runtime._loop is not None
    assert not runtime._thread.is_alive()
    assert runtime._loop.is_closed()


def _desk() -> DeskReplica:
  return DeskReplica(
    url=f"s3://{BUCKET}", aws_access_key_id=None,
    aws_secret_access_key=None, aws_session_token=None, expires_at=None,
  )


def test_desk_session_policy_grants_only_the_users_replica_prefix() -> None:
  assert desk_session_policy(BUCKET, "17", LEASE_DEADLINE.timestamp()) == {
    "Version": "2012-10-17",
    "Statement": [
      {
        "Effect": "Allow",
        "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:AbortMultipartUpload"],
        "Resource": f"arn:aws:s3:::{BUCKET}/users/17/*",
        "Condition": {"DateLessThan": {"aws:CurrentTime": "2026-10-30T12:34:56.123456Z"}},
      },
      {
        "Effect": "Allow",
        "Action": "s3:ListBucket",
        "Resource": f"arn:aws:s3:::{BUCKET}",
        "Condition": {
          "StringLike": {"s3:prefix": ["users/17/*", "users/17/"]},
        },
      },
    ],
  }


def test_only_the_replica_writing_policy_may_abort_a_multipart_upload() -> None:
  deadline = LEASE_DEADLINE.timestamp()
  abort = "s3:AbortMultipartUpload"
  assert abort in json.dumps(desk_session_policy(BUCKET, "17", deadline))
  assert abort not in json.dumps(desk_prelease_policy(BUCKET, "17", deadline))
  assert abort not in json.dumps(desk_observer_policy(BUCKET, "17", deadline))


def test_the_module_level_minters_assume_the_desk_role_under_each_session_name_and_policy() -> None:
  sts = _FakeSession()
  deadline = LEASE_DEADLINE.timestamp()
  prelease = mint_desk_credentials(sts, role_arn=ROLE_ARN, bucket=BUCKET, storage_id="17", expires_at=deadline)
  held = mint_desk_credentials(
    sts, role_arn=ROLE_ARN, bucket=BUCKET, storage_id="17", expires_at=deadline, generation=41,
  )
  observer = mint_observer_credentials(
    sts, role_arn=ROLE_ARN, bucket=BUCKET, storage_id="17", expires_at=deadline,
  )
  assert [(call["RoleSessionName"], json.loads(call["Policy"])) for call in sts.assume_calls] == [
    ("hank-desk-17-prelease", desk_prelease_policy(BUCKET, "17", deadline)),
    ("hank-desk-17-g41", desk_session_policy(BUCKET, "17", deadline)),
    ("hank-desk-17-observer", desk_observer_policy(BUCKET, "17", deadline)),
  ]
  assert all(call["RoleArn"] == ROLE_ARN and call["DurationSeconds"] == 900 for call in sts.assume_calls)
  # The credential carries the lease deadline, not the STS session expiry.
  assert prelease == {
    "AccessKeyId": "DESKACCESS1", "SecretAccessKey": "desk-secret-1", "SessionToken": "desk-token-1",
    "Expiration": "2026-10-30T12:34:56.123456Z",
  }
  assert held["AccessKeyId"] == "DESKACCESS2" and observer["AccessKeyId"] == "DESKACCESS3"
  assert held["Expiration"] == observer["Expiration"] == prelease["Expiration"]


def test_prelease_policy_can_only_cas_writer_and_read_desk_until_deadline() -> None:
  policy = desk_prelease_policy(BUCKET, "17", LEASE_DEADLINE.timestamp())
  deadline = {"DateLessThan": {"aws:CurrentTime": "2026-10-30T12:34:56.123456Z"}}
  assert policy == {
    "Version": "2012-10-17",
    "Statement": [
      {
        "Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"],
        "Resource": f"arn:aws:s3:::{BUCKET}/users/17/writer.json", "Condition": deadline,
      },
      {
        "Effect": "Allow", "Action": "s3:GetObject",
        "Resource": f"arn:aws:s3:::{BUCKET}/users/17/*", "Condition": deadline,
      },
      {
        "Effect": "Allow", "Action": "s3:ListBucket", "Resource": f"arn:aws:s3:::{BUCKET}",
        "Condition": {"StringLike": {"s3:prefix": ["users/17/*", "users/17/"]}},
      },
    ],
  }


def test_observer_policy_can_only_list_and_read_exact_writer_until_deadline() -> None:
  policy = desk_observer_policy(BUCKET, "17", LEASE_DEADLINE.timestamp())
  deadline = {"DateLessThan": {"aws:CurrentTime": "2026-10-30T12:34:56.123456Z"}}
  assert policy == {
    "Version": "2012-10-17",
    "Statement": [
      {
        "Effect": "Allow", "Action": "s3:GetObject",
        "Resource": f"arn:aws:s3:::{BUCKET}/users/17/writer.json", "Condition": deadline,
      },
      {
        "Effect": "Allow", "Action": "s3:ListBucket",
        "Resource": f"arn:aws:s3:::{BUCKET}",
        "Condition": {"StringEquals": {"s3:prefix": "users/17/writer.json"}, **deadline},
      },
    ],
  }
  assert "PutObject" not in json.dumps(policy) and "DeleteObject" not in json.dumps(policy)


@pytest.mark.parametrize(("storage_id", "prefix", "allowed"), [
  ("17", "users/17/", True),
  ("17", "users/17/research.db", True),
  ("17", "users/17", False),
  ("17", "users/1", False),
  ("17", "users/170/", False),
  ("17", "users/", False),
  ("1", "users/1/", True),
  ("1", "users/1/research.db", True),
  ("1", "users/1", False),
  ("1", "users/10/", False),
])
def test_listbucket_prefix_cannot_enumerate_numeric_siblings(
  storage_id: str, prefix: str, allowed: bool,
) -> None:
  policy = desk_session_policy(BUCKET, storage_id, LEASE_DEADLINE.timestamp())
  patterns = policy["Statement"][1]["Condition"]["StringLike"]["s3:prefix"]
  assert any(fnmatchcase(prefix, pattern) for pattern in patterns) is allowed


def test_stop_and_replace_retain_historical_generations_for_later_proof(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime,
) -> None:
  first = backend.start("17", IDENTITY, _desk())
  assert first.handle is not None
  fake_runtime.writer_owner = _ExpiredWriterOwner(fake_runtime.leases[first.handle], first.generation + 1)
  replacement = backend.replace(first)
  assert replacement.handle is not None
  assert set(backend.store.list_shutdown_sessions()) == {
    (first.handle, "17", first.generation),
    (replacement.handle, "17", replacement.generation),
  }
  backend.stop(replacement)
  assert set(backend.store.list_shutdown_sessions()) == {
    (first.handle, "17", first.generation),
    (replacement.handle, "17", replacement.generation),
  }


def test_websocket_sigv4_url_and_headers_are_deterministic(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  instant = datetime(2026, 10, 13, 12, 34, 56, tzinfo=timezone.utc)
  monkeypatch.setattr("botocore.auth.get_current_datetime", lambda: instant)
  credentials = Credentials(
    "AKIDEXAMPLE", "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY", "fixed-session-token",
  )
  url, headers = generate_ws_connection(
    RUNTIME_ARN, "test-session-one", "us-east-2", credentials, runtime_qualifier="DEFAULT",
  )
  assert url == (
    "wss://bedrock-agentcore.us-east-2.amazonaws.com/runtimes/"
    "arn%3Aaws%3Abedrock-agentcore%3Aus-east-2%3A123456789012%3Aruntime%2F"
    "test_runtime-abc123/ws?qualifier=DEFAULT"
  )
  assert headers == {
    "host": "bedrock-agentcore.us-east-2.amazonaws.com",
    "X-Amz-Date": "20261013T123456Z",
    "X-Amz-Security-Token": "fixed-session-token",
    "Authorization": (
      "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20261013/us-east-2/bedrock-agentcore/aws4_request, "
      "SignedHeaders=host;x-amz-date;x-amz-security-token, "
      "Signature=45530c2616ea75f0f98b8352bb17843fefe9ca3039b78273959143b2d2dc7d4c"
    ),
    SESSION_HEADER: "test-session-one",
  }
  second_url, second_headers = generate_ws_connection(
    RUNTIME_ARN, "test-session-two", "us-east-2", credentials, runtime_qualifier="DEFAULT",
  )
  assert second_url == url
  assert second_headers == {**headers, SESSION_HEADER: "test-session-two"}
  # The SDK appends the session id after signing; the websocket library supplies
  # its own Upgrade, Connection, and Sec-WebSocket-* handshake headers.
  assert SESSION_HEADER.lower() not in headers["Authorization"].lower()
  assert not {"upgrade", "connection", "sec-websocket-key", "sec-websocket-version"} & {
    name.lower() for name in headers
  }


def test_websocket_endpoint_qualifier_is_part_of_the_signed_query(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  instant = datetime(2026, 10, 13, 12, 34, 56, tzinfo=timezone.utc)
  monkeypatch.setattr("botocore.auth.get_current_datetime", lambda: instant)
  credentials = Credentials("EDGEACCESS", "edge-secret", "edge-session-token")
  qualifiers = ("DEFAULT", RUNTIME_QUALIFIER, "ai_fedcba987654_543210fedcba")
  connections = [
    generate_ws_connection(
      RUNTIME_ARN, "same-user-session", "us-east-2", credentials, runtime_qualifier=qualifier,
    )
    for qualifier in qualifiers
  ]
  assert [parse_qs(urlsplit(url).query) for url, _ in connections] == [
    {"qualifier": [qualifier]} for qualifier in qualifiers
  ]
  # Identical credentials, time, runtime and session isolate the signed query:
  # appending a qualifier after signing would leave these signatures equal.
  assert len({headers["Authorization"] for _, headers in connections}) == len(qualifiers)


@pytest.mark.parametrize("runtime_qualifier", [
  RUNTIME_QUALIFIER, "ai_fedcba987654_543210fedcba",
])
def test_backend_connects_and_stops_at_the_configured_endpoint(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
  runtime_qualifier: str,
) -> None:
  placement = backend.start("17", IDENTITY, _desk())
  assert fake_runtime.connect_calls
  assert all(
    parse_qs(urlsplit(url).query) == {"qualifier": [runtime_qualifier]}
    and headers[SESSION_HEADER] == placement.handle
    for url, headers in fake_runtime.connect_calls
  )
  backend.stop(placement)
  assert aws_session.stop_calls == [{
    "agentRuntimeArn": RUNTIME_ARN, "runtimeSessionId": placement.handle,
    "qualifier": runtime_qualifier,
  }]


def test_cold_start_mints_prelease_only_after_websocket_connects(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  import agent_gateway.runtime_placement_agentcore as owner

  now = [LEASE_DEADLINE.timestamp()]
  import time as real_time
  monkeypatch.setattr(owner, "time", SimpleNamespace(
    time=lambda: now[0], monotonic=real_time.monotonic, sleep=real_time.sleep,
  ))

  @asynccontextmanager
  async def cold_connect(*args: Any, **kwargs: Any):
    # Connection establishment includes container cold start, not desk lease time.
    now[0] += DESK_LEASE_SECONDS * 2
    async with fake_runtime.connect(*args, **kwargs) as socket:
      yield socket

  backend._connect = cold_connect
  placement = backend.start("17", IDENTITY, _desk())
  assert placement.state == "ready"
  bootstrap = fake_runtime.bootstraps[0][1]
  deadline = datetime.fromisoformat(bootstrap["desk"]["credentials"]["Expiration"]).timestamp()
  assert deadline == now[0] + DESK_LEASE_SECONDS
  prelease = aws_session.assume_calls[0]
  assert prelease["RoleSessionName"] == "hank-desk-17-prelease"
  assert json.loads(prelease["Policy"]) == desk_prelease_policy(BUCKET, "17", deadline)
  assert bootstrap["lease_seconds"] == DESK_LEASE_SECONDS


def test_start_bootstraps_private_bundle_without_shared_authority(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
  egress_calls: list[tuple[UserRuntimeIdentity, str, int, Mapping[str, str]]],
  egress_approval_keys: list[str],
) -> None:
  placement = backend.start("17", IDENTITY, _desk())
  assert placement.state == "ready"
  assert placement.backend == "agentcore"
  assert placement.generation == 41
  assert placement.handle is not None
  assert placement.url == f"agentcore://{placement.handle}"
  assert placement.bundle_path == str(backend.placement_root / "17" / "bundle.json")
  bundle_path = Path(placement.bundle_path)
  assert stat.S_IMODE(bundle_path.stat().st_mode) == 0o600
  bundle = load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: placement.bundle_path})
  assert bundle is not None
  assert bundle.user == IDENTITY
  assert bundle.placement == "agentcore"
  assert bundle.predecessor_stopped_generation is None
  assert bundle.desk == _desk()
  assert bundle.generation == placement.generation
  assert bundle.claim_signing.key == derive_user_claim_key(
    ORG_KEY, claim_user_id(IDENTITY), "alice@example.test",
  )
  assert bundle.approval_claim_signing.key == placement_approval_claim_key(bundle.placement_secret)
  assert fake_runtime.bootstraps[0][0] == placement.handle
  bootstrap = fake_runtime.bootstraps[0][1]
  assert set(bootstrap) == {
    "storage_id", "desk", "env", "lease_seconds", "edge_sent_at", "edge_sent_maxerror_s", "session_id",
  }
  assert bootstrap["session_id"].startswith(f"{placement.handle}:")
  assert len(bootstrap["session_id"]) > len(placement.handle) + 1
  assert bootstrap["storage_id"] == placement.storage_id
  assert bootstrap["lease_seconds"] == DESK_LEASE_SECONDS
  assert fake_runtime.credential_updates[0][1]["bundle"] == json.loads(bundle_path.read_text())
  assert fake_runtime.credential_updates[0][1]["desk"]["AccessKeyId"] == "DESKACCESS2"
  assert bootstrap["desk"]["url"] == f"s3://{BUCKET}"
  assert bootstrap["desk"]["credentials"] == {
    "AccessKeyId": "DESKACCESS1", "SecretAccessKey": "desk-secret-1",
    "SessionToken": "desk-token-1",
    "Expiration": bootstrap["desk"]["credentials"]["Expiration"],
  }
  assert datetime.fromisoformat(bootstrap["desk"]["credentials"]["Expiration"]).tzinfo is not None
  environment = bootstrap["env"]
  assert environment["CHAT_API_SECRET"]
  assert {name: value for name, value in environment.items() if name != "CHAT_API_SECRET"} == {
    "GATEWAY_SUBJECT_ASSERTION_ED25519_PUBLIC_KEYS": SHARED_ENV["GATEWAY_SUBJECT_ASSERTION_ED25519_PUBLIC_KEYS"],
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8090/egress/anthropic",
    "RISK_API_URL": "http://127.0.0.1:8090/egress/risk",
    "EDGAR_API_URL": "http://127.0.0.1:8090/egress/edgar",
    "RISK_MODULE_RESOLVER_URL": "http://127.0.0.1:8090/egress/resolver/api/internal/resolve-credential",
    "HANK_APPROVALS_EGRESS_URL": "http://127.0.0.1:8090/egress/approvals",
    "HANK_APPROVAL_TRANSPORT": "agentcore",
  }
  wire = json.dumps(bootstrap)
  for name, authority in SHARED_ENV.items():
    if name != "GATEWAY_SUBJECT_ASSERTION_ED25519_PUBLIC_KEYS":
      assert authority not in wire
  for authority in ("EDGEACCESS", "edge-secret", "edge-session-token"):
    assert authority not in wire
  assert aws_session.client_calls == [("sts", "us-east-2"), ("bedrock-agentcore", "us-east-2")]
  assert len(aws_session.assume_calls) == 2
  prelease, held = aws_session.assume_calls
  prelease_deadline = json.loads(prelease["Policy"])["Statement"][0]["Condition"]["DateLessThan"]["aws:CurrentTime"]
  assert bootstrap["desk"]["credentials"]["Expiration"] == prelease_deadline
  assert prelease == {
    "RoleArn": ROLE_ARN, "RoleSessionName": "hank-desk-17-prelease", "DurationSeconds": 900,
    "Policy": json.dumps(desk_prelease_policy(
      BUCKET, "17", datetime.fromisoformat(prelease_deadline.replace("Z", "+00:00")).timestamp(),
    )),
  }
  assert held == {
    "RoleArn": ROLE_ARN, "RoleSessionName": "hank-desk-17-g41", "DurationSeconds": 900,
    "Policy": json.dumps(desk_session_policy(BUCKET, "17", fake_runtime.leases[placement.handle]["expires_at"])),
  }
  held_deadline = json.loads(held["Policy"])["Statement"][0]["Condition"]["DateLessThan"]["aws:CurrentTime"]
  assert fake_runtime.credential_updates[0][1]["desk"]["Expiration"] == held_deadline
  assert egress_calls == [(IDENTITY, "17", placement.generation, SHARED_ENV)]
  # The edge handler is built with the bundle's sealed approval claim key, nothing derived from the org key.
  sealed = load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: placement.bundle_path})
  assert sealed is not None
  assert egress_approval_keys == [sealed.approval_claim_signing.key]
  assert fake_runtime.product_requests == []
  assert backend.health(placement)
  assert fake_runtime.product_requests[-1] == (
    placement.handle, TunnelRequest("GET", "/api/health", [], b""),
  )
  fake_runtime.health_status = 503
  assert not backend.health(placement)
  fake_runtime.health_status = 200
  retained_bundle = bundle_path.read_bytes()
  assert backend.start("17", IDENTITY, _desk()) == placement
  assert len(fake_runtime.bootstraps) == 1
  assert len(aws_session.assume_calls) == 2
  assert bundle_path.read_bytes() == retained_bundle
  # SQLite is a routing index; neither derived authority nor AWS material lives
  # in it, and its sidecar WAL is held to the same boundary.
  for path in (backend.store.path, Path(str(backend.store.path) + "-wal")):
    if path.exists():
      for secret in (
        ORG_KEY, bundle.claim_signing.key,
        bundle.approval_claim_signing.key, "desk-secret-1", "edge-secret",
      ):
        assert secret.encode() not in path.read_bytes()
  assert ORG_KEY not in repr(backend)


@pytest.mark.parametrize("writer_state", ("held", "released"))
def test_stopped_session_replacement_refuses_unexpired_writer(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
  egress_calls: list[tuple[UserRuntimeIdentity, str, int, Mapping[str, str]]],
  writer_state: str,
) -> None:
  from agent_gateway.runtime_placement import WriterRecord

  first = backend.start("17", IDENTITY, _desk())
  assert first.handle is not None
  writer = WriterRecord.model_validate({
    **fake_runtime.leases[first.handle], "state": writer_state,
  })
  assert writer.expires_at > datetime.now(timezone.utc).timestamp()
  attempts: list[str] = []

  class UnexpiredWriterOwner:
    def acquire(self, holder: str) -> dict[str, Any]:
      attempts.append(holder)
      raise DeskLeaseRefused("prior writer deadline has not expired", record=writer)

  fake_runtime.writer_owner = UnexpiredWriterOwner()
  bundle_before = Path(first.bundle_path).read_bytes()
  updates_before = len(fake_runtime.credential_updates)
  backend.stop(first)
  with pytest.raises(DeskLeaseRefused, match="prior writer deadline") as caught:
    backend.replace(first)
  assert caught.value.record is not None
  assert caught.value.record == writer
  assert caught.value.record.holder == writer.holder
  assert caught.value.record.epoch == first.generation
  assert len(attempts) == 1
  assert attempts[0] != first.handle
  stored = backend.store.get("17")
  assert stored is not None
  assert stored.state != "ready"
  assert stored.handle is None
  assert stored.generation == first.generation
  assert Path(first.bundle_path).read_bytes() == bundle_before
  assert len(egress_calls) == 1
  assert len(fake_runtime.credential_updates) == updates_before
  assert len(fake_runtime.leases) == 1
  assert fake_runtime.next_epoch == first.generation + 1
  assert len(aws_session.stop_calls) == 2


def test_stop_uses_runtime_session_and_replacement_advances_generation(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
  egress_calls: list[tuple[UserRuntimeIdentity, str, int, Mapping[str, str]]],
) -> None:
  first = backend.start("17", IDENTITY, _desk())
  original_bundle = load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: first.bundle_path})
  assert original_bundle is not None
  assert first.handle is not None
  fake_runtime.writer_owner = _ExpiredWriterOwner(fake_runtime.leases[first.handle], 508)
  replacement = backend.replace(first)
  assert replacement.state == "ready"
  assert replacement.generation == 508
  assert replacement.handle is not None
  assert replacement.handle != first.handle
  assert replacement.url != first.url
  assert replacement.bundle_path == first.bundle_path
  replacement_bundle = load_user_runtime_credentials({
    USER_RUNTIME_CREDENTIALS_FILE_ENV: replacement.bundle_path,
  })
  assert replacement_bundle is not None
  assert replacement_bundle.user == original_bundle.user
  assert replacement_bundle.desk == original_bundle.desk
  assert replacement_bundle.generation == replacement.generation
  assert replacement_bundle.claim_signing.key == derive_user_claim_key(
    ORG_KEY, claim_user_id(IDENTITY), IDENTITY.email,
  )
  assert replacement_bundle.claim_signing.key == original_bundle.claim_signing.key
  assert replacement_bundle.approval_claim_signing.key == placement_approval_claim_key(
    replacement_bundle.placement_secret,
  )
  assert replacement_bundle.placement_secret != original_bundle.placement_secret
  assert replacement_bundle.approval_claim_signing.key != original_bundle.approval_claim_signing.key
  original_approval_authority = GatewayClaimSigningAuthority(original_bundle.approval_claim_signing.key)
  replacement_approval_authority = GatewayClaimSigningAuthority(replacement_bundle.approval_claim_signing.key)
  original_approval_environment = original_approval_authority.sign_user_claim(
    user_id=IDENTITY.slug, user_email=IDENTITY.email,
  )
  replacement_approval_environment = replacement_approval_authority.sign_user_claim(
    user_id=IDENTITY.slug, user_email=IDENTITY.email,
  )
  original_approval_claim = {
    field: original_approval_environment[env_name]
    for field, env_name in AGENT_API_CLAIM_ENV_VARS.items()
  }
  replacement_approval_claim = {
    field: replacement_approval_environment[env_name]
    for field, env_name in AGENT_API_CLAIM_ENV_VARS.items()
  }
  assert original_approval_authority.verify_user_claim(original_approval_claim) is not None
  assert replacement_approval_authority.verify_user_claim(original_approval_claim) is None
  assert replacement_approval_authority.verify_user_claim(replacement_approval_claim) is not None
  assert original_approval_authority.verify_user_claim(replacement_approval_claim) is None
  retained_bundle = Path(replacement.bundle_path).read_bytes()
  assert backend.start("17", IDENTITY, _desk()) == replacement
  assert Path(replacement.bundle_path).read_bytes() == retained_bundle
  assert aws_session.stop_calls == [{
    "agentRuntimeArn": RUNTIME_ARN, "runtimeSessionId": first.handle, "qualifier": RUNTIME_QUALIFIER,
  }]
  assert [session_id for session_id, _ in fake_runtime.bootstraps] == [
    first.handle, replacement.handle,
  ]
  assert all("takeover_epoch" not in body for _, body in fake_runtime.bootstraps)
  assert [body["bundle"]["generation"] for _, body in fake_runtime.credential_updates] == [41, 508]
  assert egress_calls == [
    (IDENTITY, "17", first.generation, SHARED_ENV),
    (IDENTITY, "17", replacement.generation, SHARED_ENV),
  ]
  assert aws_session.assume_calls[3]["RoleSessionName"] == "hank-desk-17-g508"
  backend.stop(first)
  assert backend.store.get("17") == replacement
  assert len(aws_session.stop_calls) == 1
  assert backend.health(replacement)
  stopped = backend.stop(replacement)
  assert stopped.state == "stopped"
  assert stopped.handle is None
  assert backend.store.get("17") == stopped
  assert not backend.health(stopped)
  assert aws_session.stop_calls[-1] == {
    "agentRuntimeArn": RUNTIME_ARN, "runtimeSessionId": replacement.handle, "qualifier": RUNTIME_QUALIFIER,
  }


@pytest.mark.parametrize("found", ["v1", "v2", "v3"])
@pytest.mark.parametrize("running", [True, False])
def test_a_placement_whose_bundle_has_another_schema_version_is_re_minted_in_place(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
  caplog: pytest.LogCaptureFixture, running: bool, found: str,
) -> None:
  first = backend.start("17", IDENTITY, _desk())
  old_handle = first.handle
  if not running:
    first = backend.stop(first)
    assert first.state == "stopped"
  stops_before = len(aws_session.stop_calls)
  downgrade_bundle(first.bundle_path, found, ORG_KEY)

  with caplog.at_level("WARNING", logger="agent_gateway.runtime_placement"):
    second = backend.start("17", IDENTITY, _desk())

  assert second.state == "ready" and second.generation == first.generation + 1
  assert second.handle != old_handle
  # The old session is stopped by its row's handle (already so when it was stopped before).
  if running:
    assert aws_session.stop_calls[stops_before]["runtimeSessionId"] == old_handle
  assert f"bundle schema user-runtime-credentials.{found} -> user-runtime-credentials.v4: re-minting storage 17" in caplog.text
  bundle = load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: second.bundle_path})
  assert bundle is not None and bundle.generation == second.generation
  assert bundle.approval_claim_signing.key == placement_approval_claim_key(bundle.placement_secret)
  assert backend.start("17", IDENTITY, _desk()) == second


@pytest.mark.parametrize(
  "mismatch", ("generation", "generic_key", "approval_key", "both", "approval_key_non_ascii", "approval_key_previous_placement"),
)
def test_ready_bundle_must_match_current_placement_generation(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, mismatch: str,
) -> None:
  first = backend.start("17", IDENTITY, _desk())
  bundle_path = Path(first.bundle_path)
  stale_bundle = json.loads(bundle_path.read_text())
  if mismatch in ("generation", "both"):
    stale_bundle["generation"] = first.generation + 1
  if mismatch == "generic_key":
    stale_bundle["claim_signing"]["key"] = derive_user_claim_key(
      "other-org-authority-at-least-32-bytes", claim_user_id(IDENTITY), IDENTITY.email,
    )
  if mismatch in ("approval_key", "both"):
    # A key that does not come from the bundle's own sealed secret (here: one the org key derives).
    stale_bundle["approval_claim_signing"]["key"] = hmac.new(
      ORG_KEY.encode(), b"user-claim-approval.v2", hashlib.sha256,
    ).hexdigest()
  if mismatch == "approval_key_non_ascii":
    # A corrupted or edited bundle: re-minted, never a TypeError out of the constant-time compare.
    stale_bundle["approval_claim_signing"]["key"] = "clé-π-\u2603"
  if mismatch == "approval_key_previous_placement":
    stale_bundle["approval_claim_signing"]["key"] = placement_approval_claim_key(mint_placement_secret())
  bundle_path.write_text(json.dumps(stale_bundle))

  replacement = backend.start("17", IDENTITY, _desk())

  assert replacement.generation == first.generation + 1
  assert replacement.handle != first.handle
  bundle = load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: replacement.bundle_path})
  assert bundle is not None
  assert bundle.generation == replacement.generation
  assert bundle.claim_signing.key == derive_user_claim_key(
    ORG_KEY, claim_user_id(IDENTITY), IDENTITY.email,
  )
  assert bundle.approval_claim_signing.key == placement_approval_claim_key(bundle.placement_secret)
  assert fake_runtime.credential_updates[-1][1]["bundle"]["generation"] == replacement.generation
  assert backend.start("17", IDENTITY, _desk()) == replacement
  assert len(fake_runtime.bootstraps) == 2


def test_a_ready_session_whose_health_goes_unanswered_is_refused_busy_until_the_window_then_replaced(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Busy is not dead on AgentCore too: an unanswered health check of a session the edge holds no terminal
  failure for stops nothing; an answer clears it; only unanswered checks spanning the window replace it."""
  first = backend.start("17", IDENTITY, _desk())
  clock = [0.0]
  monkeypatch.setattr(backend, "_clock", lambda: clock[0])
  # Each sign-in's wait advances the injected clock; a whole wait is one unanswered check.
  monkeypatch.setattr(backend, "_sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
  fake_runtime.health_status = 503
  for now in (0.0, 100.0, RUNTIME_UNRESPONSIVE_WINDOW_SECONDS - 1):
    clock[0] = now
    with pytest.raises(RuntimeBusy):
      backend.start("17", IDENTITY, _desk())
  assert aws_session.stop_calls == []
  assert backend.store.get("17") == first
  fake_runtime.health_status = 200
  assert backend.start("17", IDENTITY, _desk()) == first  # it answers again: reused, silence cleared

  fake_runtime.health_status = 503
  for now in (1000.0, 1000.0 + RUNTIME_UNRESPONSIVE_WINDOW_SECONDS / 2):
    clock[0] = now
    with pytest.raises(RuntimeBusy):
      backend.start("17", IDENTITY, _desk())
  assert aws_session.stop_calls == []
  clock[0] = 1000.0 + RUNTIME_UNRESPONSIVE_WINDOW_SECONDS
  replaced = backend.start("17", IDENTITY, _desk())
  assert replaced.generation == first.generation + 1 and replaced.handle != first.handle
  assert [call["runtimeSessionId"] for call in aws_session.stop_calls] == [first.handle]


def test_a_ready_session_that_failed_for_good_is_re_minted_at_once(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  first = backend.start("17", IDENTITY, _desk())
  assert first.handle is not None
  monkeypatch.setattr(backend, "_clock", lambda: 0.0)  # no window has passed: gone needs none
  # What `_maintain` records when a session can never serve again (a refused lease or boot).
  with backend._sessions_guard:
    backend._sessions[first.handle].error = DeskLeaseRefused("runtime no longer holds its desk writer lease", record=None)
  replaced = backend.start("17", IDENTITY, _desk())
  assert replaced.generation == first.generation + 1 and replaced.handle != first.handle
  assert [call["runtimeSessionId"] for call in aws_session.stop_calls] == [first.handle]


def test_five_key_channels_of_one_user_init_through_the_router_on_one_session(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime,
) -> None:
  # The public path: the router verifies each channel's roster key and starts the one user's
  # placement through `start`. Only the first init places; every later channel reaches the same
  # session under the credential derived for it, never a null key and never the roster key.
  from api.user_runtime_router import build_user_runtime_router

  channels = ("cli", "excel", "mcp", "telegram", "tui")
  keys = {channel: f"agentcore-router-{channel}-key" for channel in channels}
  roster = {
    hashlib.sha256(key.encode()).hexdigest(): {
      "channel": channel, "slug": "alice", "email": "alice@example.test",
      "risk_user_id": 17, "role": "invite", "capabilities": ["research"],
    }
    for channel, key in keys.items()
  }
  app = build_user_runtime_router(
    store=backend.store, backend=backend, roster_hash_to_identity=roster, org_claim_key=ORG_KEY,
    approval_service=cast(Any, object()),
  )

  async def scenario() -> list[str]:
    handles: list[str | None] = []
    async with httpx.AsyncClient(
      transport=httpx.ASGITransport(app=app), base_url="http://edge.test", timeout=30,
    ) as client:
      for channel in channels:
        response = await client.post(
          "/api/chat/init", json={"api_key": keys[channel], "context": {"channel": channel}},
        )
        assert response.status_code == 200, (channel, response.text)
        placement = backend.store.get("17")
        assert placement is not None and placement.generation == 41
        handles.append(placement.handle)
    assert len(set(handles)) == 1
    return [
      json.loads(request.body)["api_key"]
      for _session, request in fake_runtime.product_requests if request.path.endswith("/chat/init")
    ]

  presented = asyncio.run(asyncio.wait_for(scenario(), timeout=60))
  running = load_user_runtime_credentials(
    {USER_RUNTIME_CREDENTIALS_FILE_ENV: backend.store.get("17").bundle_path},  # pyright: ignore[reportOptionalMemberAccess]
  )
  assert running is not None
  assert presented == [derive_runtime_channel_key(running.placement_secret, channel) for channel in channels]
  assert len(fake_runtime.bootstraps) == 1


def test_transport_initialization_and_streaming_preserve_http_request_and_response(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime,
) -> None:
  placement = backend.start("17", IDENTITY, _desk())
  path = "/api/chat?model=a%2Fb&name=Alice%20Desk&tag=one&tag=two"
  payload = b'{"message":"research"}\x00\xff'

  async def scenario() -> None:
    async with httpx.AsyncClient(
      transport=backend.transport(placement), base_url="http://user-runtime", timeout=5,
    ) as client:
      initialized = await client.post("/api/chat/init", json={"api_key": LOGIN_KEY})
      assert initialized.status_code == 200
      assert initialized.json()["session_id"] == f"product-{placement.handle}"
      token = initialized.json()["session_token"]
      async with client.stream(
        "POST", path, content=payload,
        headers=[("Authorization", f"Bearer {token}"), ("X-Client-Detail", "one"), ("X-Client-Detail", "two")],
      ) as response:
        assert response.status_code == 201
        assert response.headers["content-type"] == "text/event-stream"
        assert response.headers["x-runtime-response"] == "preserved"
        assert response.headers.get_list("set-cookie") == ["one=1", "two=2"]
        chunks = response.aiter_raw()
        try:
          # The peer withholds its final chunk. Seeing this before releasing it
          # proves the cross-loop transport does not buffer an SSE response.
          assert await asyncio.wait_for(anext(chunks), timeout=5) == FIRST_CHUNK
        finally:
          fake_runtime.release_stream()
        assert b"".join([chunk async for chunk in chunks]) == LAST_CHUNK

  asyncio.run(asyncio.wait_for(scenario(), timeout=10))
  session_id, request = fake_runtime.product_requests[-1]
  assert session_id == placement.handle
  assert request.method == "POST"
  assert request.path == path
  assert request.body == payload
  assert ("authorization", "Bearer user-token") in request.headers
  assert [value for name, value in request.headers if name == "x-client-detail"] == ["one", "two"]
  assert all(frame["id"] % 2 == 0 for frame in fake_runtime.edge_frames if frame["t"] == "req")


def test_runtime_odd_id_egress_requests_share_the_product_tunnel(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime,
  egress_requests: list[TunnelRequest],
) -> None:
  placement = backend.start("17", IDENTITY, _desk())
  payload = b"runtime-body\x00\xff"

  async def scenario() -> None:
    async with httpx.AsyncClient(
      transport=backend.transport(placement), base_url="http://user-runtime", timeout=5,
    ) as client:
      response = await client.post("/api/egress-probe", content=payload)
      assert response.status_code == 202
      assert response.headers["x-edge-response"] == "preserved"
      assert response.content == b"edge-response"

  asyncio.run(asyncio.wait_for(scenario(), timeout=10))
  assert egress_requests == [TunnelRequest(
    "POST", "/risk/api/positions?book=long%2Fshort",
    [("x-user-request", "runtime-value")], payload,
  )]
  odd_requests = [frame for frame in fake_runtime.runtime_frames if frame["t"] == "req"]
  assert len(odd_requests) == 1
  assert odd_requests[0]["id"] == 1
  edge_requests = [frame for frame in fake_runtime.edge_frames if frame["t"] == "req"]
  assert len(edge_requests) == 1
  assert edge_requests[0]["id"] == 2


def test_socket_reconnect_reuses_session_and_idempotent_bootstrap(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
  egress_calls: list[tuple[UserRuntimeIdentity, str, int, Mapping[str, str]]],
) -> None:
  placement = backend.start("17", IDENTITY, _desk())
  assert placement.handle is not None
  first_bootstrap = fake_runtime.bootstraps[0][1]
  assert backend.health(placement)
  fake_runtime.drop(placement.handle)
  fake_runtime.wait_bootstraps(2)
  assert backend.health(placement)
  # A re-send within one instance keeps its key; the equality below also covers it.
  assert fake_runtime.bootstraps[0][1]["session_id"] == fake_runtime.bootstraps[1][1]["session_id"]
  assert backend.store.get("17") == placement
  stamps = [body.pop("edge_sent_at") for _, body in fake_runtime.bootstraps]
  assert all(stamp > 0 for stamp in stamps)
  assert [body.pop("edge_sent_maxerror_s") for _, body in fake_runtime.bootstraps] == [0.002, 0.002]
  first_bootstrap = {
    key: value for key, value in first_bootstrap.items() if key not in {"edge_sent_at", "edge_sent_maxerror_s"}
  }
  assert fake_runtime.bootstraps == [
    (placement.handle, first_bootstrap),
    (placement.handle, {
      **first_bootstrap,
      "desk": {**first_bootstrap["desk"], "credentials": fake_runtime.credential_updates[0][1]["desk"]},
    }),
  ]
  assert fake_runtime.initializations == {placement.handle: first_bootstrap}
  assert len(fake_runtime.connect_calls) == 2
  assert all(
    headers[SESSION_HEADER] == placement.handle for _, headers in fake_runtime.connect_calls
  )
  assert fake_runtime.connect_calls[0][0] == fake_runtime.connect_calls[1][0]
  assert len(aws_session.assume_calls) == 3
  assert aws_session.stop_calls == []
  assert len(egress_calls) == 1

  async def scenario() -> None:
    async with httpx.AsyncClient(
      transport=backend.transport(placement), base_url="http://user-runtime", timeout=5,
    ) as client:
      response = await client.post("/api/chat/init", json={"api_key": LOGIN_KEY})
      assert response.status_code == 200
      assert response.json()["session_id"] == f"product-{placement.handle}"

  asyncio.run(asyncio.wait_for(scenario(), timeout=10))


def test_reconnect_after_credentials_answers_the_attach_nonce_with_a_verifying_proof(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime,
) -> None:
  placement = backend.start("17", IDENTITY, _desk())
  assert placement.handle is not None
  # The first dial precedes any bundle delivery: the runtime asked for no proof.
  assert fake_runtime.attach_proofs == []
  fake_runtime.drop(placement.handle)
  fake_runtime.wait_bootstraps(2)
  assert backend.health(placement)
  assert fake_runtime.attach_proofs == [(placement.handle, True)]
  assert fake_runtime.attach_refusals == []

  async def scenario() -> None:
    async with httpx.AsyncClient(
      transport=backend.transport(placement), base_url="http://user-runtime", timeout=5,
    ) as client:
      response = await client.post("/api/chat/init", json={"api_key": LOGIN_KEY})
      assert response.status_code == 200

  asyncio.run(asyncio.wait_for(scenario(), timeout=10))


def test_edge_without_a_bundle_sends_no_proof_and_builds_no_endpoint(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime,
) -> None:
  from agent_gateway.runtime_placement_agentcore import _Session

  fake_runtime.always_ask_proof = True
  state = _Session("17", IDENTITY, "unminted-session-handle-0123456789abcdef")
  state.bootstrap = {"storage_id": "17"}
  with backend._sessions_guard:
    backend._sessions[state.handle] = state
  try:
    async def launch() -> None:
      state.task = asyncio.create_task(backend._maintain(state))

    backend._submit(launch()).result(timeout=5)
    # The edge refuses each dial (raising internally) and redials after its 1 s pause.
    deadline = time.monotonic() + 8
    while len(fake_runtime.connect_calls) < 2 and time.monotonic() < deadline:
      time.sleep(0.05)
    assert len(fake_runtime.connect_calls) >= 2
    assert fake_runtime.attach_proofs == []
    assert fake_runtime.bootstraps == []
    assert state.endpoint is None
  finally:
    with backend._sessions_guard:
      backend._sessions.pop(state.handle, None)
    assert state.task is not None
    backend._loop.call_soon_threadsafe(state.task.cancel)  # type: ignore[union-attr]


def test_self_admission_close_is_acknowledged_redelivered_on_reconnect_and_reopened(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, monkeypatch: pytest.MonkeyPatch,
) -> None:
  placement = backend.start("17", IDENTITY, _desk())
  handle = placement.handle
  assert handle is not None
  # Every connect delivers the edge's current state after bootstrap.
  fake_runtime.wait_admissions(1)
  assert [body["closed"] for _, body in fake_runtime.admissions] == [False]
  controls = [frame["kind"] for frame in fake_runtime.edge_frames if frame["t"] == "control"]
  assert controls.index("bootstrap") < controls.index("admission")

  assert backend.close_self_admission([placement]) == frozenset({"17"})
  assert fake_runtime.admissions[-1][1]["closed"] is True
  fake_runtime.drop(handle)
  fake_runtime.wait_bootstraps(2)
  fake_runtime.wait_admissions(3)
  assert fake_runtime.admissions[-1][0] == handle and fake_runtime.admissions[-1][1]["closed"] is True

  backend.open_self_admission()
  fake_runtime.wait_admissions(4)
  assert fake_runtime.admissions[-1][1]["closed"] is False
  seqs = [body["seq"] for _, body in fake_runtime.admissions]
  assert seqs == sorted(set(seqs))

  # An unacknowledged close is bounded and not confirmed.
  monkeypatch.setattr("agent_gateway.runtime_placement_agentcore.SELF_ADMISSION_CONFIRM_SECONDS", 0.2)
  fake_runtime.admission_silent.add(handle)
  assert backend.close_self_admission([placement]) == frozenset()
  assert fake_runtime.admissions[-1][1]["closed"] is True
  assert backend.health(placement)



def test_a_replacement_stop_waits_for_the_runtimes_whole_desk_flush_before_stopping_the_session(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
) -> None:
  placement = backend.start("17", IDENTITY, _desk())
  stopped = backend.stop(placement, require_durable=True)
  assert stopped.state == "stopped"
  assert [session for session, _ in fake_runtime.flushes] == [placement.handle]
  assert len(aws_session.stop_calls) == 1
  controls = [frame["kind"] for frame in fake_runtime.edge_frames if frame["t"] == "control"]
  assert controls.count("flush") == 1


@pytest.mark.parametrize("answer", [
  pytest.param({"durable": False, "reason": "the replica is behind"}, id="refused"),
  pytest.param(None, id="silent"),
  pytest.param({"durable": True, "surprise": 1}, id="malformed"),
])
def test_a_flush_the_runtime_refuses_or_does_not_answer_defers_the_stop(
  answer: dict[str, Any] | None, backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime,
  aws_session: _FakeSession, monkeypatch: pytest.MonkeyPatch,
) -> None:
  from agent_gateway.desk_durability import DeskNotDurable

  monkeypatch.setattr("agent_gateway.runtime_placement_agentcore.DESK_FLUSH_ACK_SECONDS", 0.3)
  placement = backend.start("17", IDENTITY, _desk())
  assert placement.handle is not None
  fake_runtime.flush_answers[placement.handle] = answer
  with pytest.raises(DeskNotDurable):
    backend.stop(placement, require_durable=True)
  assert aws_session.stop_calls == []
  assert backend.store.get("17") == placement  # the row still routes to the runtime
  assert backend.health(placement)
  fake_runtime.flush_answers[placement.handle] = {"durable": True}
  assert backend.stop(placement, require_durable=True).state == "stopped"  # the deferred stop is retried
  assert len(aws_session.stop_calls) == 1


def test_a_refused_flush_names_the_runtimes_reason(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime,
) -> None:
  from agent_gateway.desk_durability import DeskNotDurable

  placement = backend.start("17", IDENTITY, _desk())
  assert placement.handle is not None
  fake_runtime.flush_answers[placement.handle] = {"durable": False, "reason": "semantic.json does not exist"}
  with pytest.raises(DeskNotDurable, match="semantic.json does not exist"):
    backend.stop(placement, require_durable=True)


def test_an_ordinary_stop_and_a_runtime_the_edge_holds_no_tunnel_to_ask_no_flush(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
) -> None:
  placement = backend.start("17", IDENTITY, _desk())
  backend.stop(placement)
  assert fake_runtime.flushes == []
  # A placement whose session this edge no longer holds cannot be asked; its stop is not refused.
  orphan = replace(placement, handle="hank-u17-not-held", generation=placement.generation + 1)
  backend.store.upsert(orphan)
  assert backend.stop(orphan, require_durable=True).state == "stopped"
  assert fake_runtime.flushes == []


def test_desk_credentials_remint_only_on_actual_lease_deadline_and_reconnect(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
) -> None:
  # An expiring STS session does not allocate a fresh write deadline.
  aws_session.expirations.extend([
    datetime.now(timezone.utc) + timedelta(seconds=1),
    datetime.now(timezone.utc) + timedelta(seconds=1),
  ])
  placement = backend.start("17", IDENTITY, _desk())
  assert placement.handle is not None
  original_bundle = Path(placement.bundle_path).read_bytes()
  initial_update = fake_runtime.credential_updates[0][1]
  initial_record = fake_runtime.leases[placement.handle]
  with fake_runtime.changed:
    assert not fake_runtime.changed.wait_for(lambda: len(fake_runtime.credential_updates) > 1, timeout=1.2)
  assert len(aws_session.assume_calls) == 2
  assert len(fake_runtime.credential_updates) == 1
  renewed_deadline = initial_record["expires_at"] + 37.125
  fake_runtime.renew(placement.handle, renewed_deadline)
  fake_runtime.wait_credentials(2)
  session_id, update = fake_runtime.credential_updates[1]
  assert session_id == placement.handle
  assert set(update) == {"desk"}
  assert update["desk"]["AccessKeyId"] == "DESKACCESS3"
  assert initial_update["desk"]["AccessKeyId"] == "DESKACCESS2"
  assert len(aws_session.assume_calls) == 3
  assert aws_session.assume_calls[2] == {
    "RoleArn": ROLE_ARN, "RoleSessionName": f"hank-desk-17-g{placement.generation}",
    "DurationSeconds": 900,
    "Policy": json.dumps(desk_session_policy(BUCKET, "17", renewed_deadline)),
  }
  old_condition = json.loads(aws_session.assume_calls[1]["Policy"])["Statement"][0]["Condition"]
  new_condition = json.loads(aws_session.assume_calls[2]["Policy"])["Statement"][0]["Condition"]
  assert old_condition != new_condition
  assert new_condition == {"DateLessThan": {
    "aws:CurrentTime": datetime.fromtimestamp(renewed_deadline, timezone.utc).isoformat().replace("+00:00", "Z"),
  }}
  assert update["desk"]["Expiration"] == new_condition["DateLessThan"]["aws:CurrentTime"]
  assert Path(placement.bundle_path).read_bytes() == original_bundle
  assert backend.store.get("17") == placement
  assert backend.health(placement)
  fake_runtime.drop(placement.handle)
  fake_runtime.wait_bootstraps(2)
  latest_bootstrap = fake_runtime.bootstraps[-1][1]
  assert latest_bootstrap["desk"]["credentials"] == update["desk"]
  assert "generation" not in latest_bootstrap
  assert "bundle" not in latest_bootstrap
  assert backend.health(placement)
  assert len(aws_session.assume_calls) == 4
  assert aws_session.assume_calls[3]["Policy"] == aws_session.assume_calls[2]["Policy"]
  assert len(fake_runtime.initializations) == 1
  assert aws_session.stop_calls == []


def test_missing_aws_session_stops_locally_and_allows_a_new_generation(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
) -> None:
  placement = backend.start("17", IDENTITY, _desk())
  aws_session.stop_error = ClientError({
    "Error": {"Code": "ResourceNotFoundException", "Message": "Runtime session already expired"},
  }, "StopRuntimeSession")
  stopped = backend.stop(placement)
  assert stopped.state == "stopped"
  assert stopped.handle is None
  assert backend.store.get("17") == stopped
  assert not backend.health(stopped)
  aws_session.stop_error = None
  assert placement.handle is not None
  fake_runtime.writer_owner = _ExpiredWriterOwner(
    fake_runtime.leases[placement.handle], placement.generation + 1,
  )
  restarted = backend.start("17", IDENTITY, _desk())
  assert restarted.state == "ready"
  assert restarted.generation == placement.generation + 1
  assert restarted.handle is not None
  assert restarted.handle != placement.handle
  assert [session_id for session_id, _ in fake_runtime.bootstraps] == [
    placement.handle, restarted.handle,
  ]
  assert all("takeover_epoch" not in body for _, body in fake_runtime.bootstraps)
  assert [body["bundle"]["generation"] for _, body in fake_runtime.credential_updates] == [
    placement.generation, restarted.generation,
  ]
  assert aws_session.stop_calls == [{
    "agentRuntimeArn": RUNTIME_ARN, "runtimeSessionId": placement.handle, "qualifier": RUNTIME_QUALIFIER,
  }]
  assert backend.health(restarted)


def test_aws_stop_errors_preserve_the_handle_for_retry(
  backend: AgentCoreRuntimeBackend, aws_session: _FakeSession,
) -> None:
  placement = backend.start("17", IDENTITY, _desk())
  aws_session.stop_error = ClientError({
    "Error": {"Code": "AccessDeniedException", "Message": "Runtime termination was denied"},
  }, "StopRuntimeSession")
  with pytest.raises(ClientError, match="AccessDeniedException"):
    backend.stop(placement)
  retained = backend.store.get("17")
  assert retained is not None
  assert retained.handle == placement.handle
  assert retained.generation == placement.generation
  assert aws_session.stop_calls == [{
    "agentRuntimeArn": RUNTIME_ARN, "runtimeSessionId": placement.handle, "qualifier": RUNTIME_QUALIFIER,
  }]
  aws_session.stop_error = None
  stopped = backend.stop(retained)
  assert stopped.state == "stopped"
  assert stopped.handle is None
  assert backend.store.get("17") == stopped
  assert len(aws_session.stop_calls) == 2
  assert aws_session.stop_calls[1] == aws_session.stop_calls[0]


def test_stop_wakes_http_request_waiting_for_reconnect_readiness(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  placement = backend.start("17", IDENTITY, _desk())
  assert placement.handle is not None
  fake_runtime.hold_ready()
  fake_runtime.drop(placement.handle)
  fake_runtime.wait_bootstraps(2)
  waiting = threading.Event()
  ensure_session = backend._ensure_session

  async def observed_ensure_session(current: RuntimePlacement) -> Any:
    assert current.handle is not None
    assert not backend._sessions[current.handle].ready.is_set()
    waiting.set()
    return await ensure_session(current)

  monkeypatch.setattr(backend, "_ensure_session", observed_ensure_session)

  async def scenario() -> None:
    async with httpx.AsyncClient(
      transport=backend.transport(placement), base_url="http://user-runtime", timeout=5,
    ) as client:
      request = asyncio.create_task(client.post("/api/chat/init", json={"api_key": LOGIN_KEY}))
      try:
        assert await asyncio.to_thread(waiting.wait, 5)
        stopped = backend.stop(placement)
        assert stopped.state == "stopped"
        assert stopped.handle is None
        # The ready timeout is five seconds; stop must settle this captured
        # waiter now, rather than leaving it attached to a disconnected session.
        with pytest.raises(httpx.ReadError, match="TunnelClosed"):
          await asyncio.wait_for(request, timeout=1)
      finally:
        fake_runtime.release_ready()
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)

  asyncio.run(asyncio.wait_for(scenario(), timeout=10))
  stored = backend.store.get("17")
  assert stored is not None
  assert stored.state == "stopped"


@pytest.mark.parametrize("refused_record", [
  None,
  {
    "epoch": 900, "holder": "another-runtime", "expires_at": 1793370000.0, "state": "held",
    "took_over": "expired", "predecessor_released": False, "unmirrored": [],
  },
])
def test_refused_restore_surfaces_finding_without_placement_bundle_or_generation(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
  egress_calls: list[tuple[UserRuntimeIdentity, str, int, Mapping[str, str]]],
  refused_record: dict[str, Any] | None,
) -> None:
  fake_runtime.refusal = "Finding: writer.json is held by another runtime at epoch 900"
  fake_runtime.refusal_writer = refused_record
  with pytest.raises(DeskLeaseRefused, match="Finding: writer.json is held") as caught:
    backend.start("17", IDENTITY, _desk())
  if refused_record is None:
    assert caught.value.record is None
  else:
    assert caught.value.record is not None
    assert caught.value.record.model_dump() == refused_record
  assert backend.store.get("17") is None
  assert not (backend.placement_root / "17" / "bundle.json").exists()
  assert egress_calls == []
  assert fake_runtime.credential_updates == []
  assert len(aws_session.assume_calls) == 1
  assert len(aws_session.stop_calls) == 1
  fake_runtime.refusal = None
  fake_runtime.next_epoch = 901
  placement = backend.start("17", IDENTITY, _desk())
  assert placement.generation == 901


@pytest.mark.parametrize("bad_record", [
  {"epoch": "41", "holder": "holder", "expires_at": 1793370000.0, "state": "held"},
  {"epoch": True, "holder": "holder", "expires_at": 1793370000.0, "state": "held"},
  {"epoch": 41, "holder": "holder", "expires_at": float("inf"), "state": "held"},
  {"epoch": 41, "holder": "holder", "expires_at": 1793370000.0, "state": "held", "extra": 1},
])
def test_lease_control_parses_writer_record_before_minting_or_placement(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
  bad_record: dict[str, Any],
) -> None:
  from pydantic import ValidationError

  fake_runtime.lease_override = bad_record
  fake_runtime.after_lease_gate = threading.Event()
  try:
    with pytest.raises(ValidationError):
      backend.start("17", IDENTITY, _desk())
    backend.close()
  finally:
    fake_runtime.after_lease_gate.set()
  assert backend.store.get("17") is None
  assert not (backend.placement_root / "17" / "bundle.json").exists()
  assert len(aws_session.assume_calls) == 1
  assert fake_runtime.credential_updates == []


@pytest.mark.parametrize("runtime_qualifier", [
  RUNTIME_QUALIFIER, "ai_fedcba987654_543210fedcba",
])
def test_shutdown_stops_live_starting_retained_and_preplacement_handles_before_g6_waits(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
  runtime_qualifier: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
  backend.store.retain_shutdown_session("20", "hank-u20-retained-prelease")
  first = backend.start("17", IDENTITY, _desk())
  second = backend.start("18", replace(IDENTITY, risk_user_id=18), _desk())
  assert first.handle is not None and second.handle is not None
  # Shutdown owns persisted handles independently of their routing state.
  backend.store.upsert(replace(first, state="starting"))
  backend.store.upsert(replace(second, state="stopped"))

  # A restore can hold an in-memory AWS session before its lease event creates
  # the placement row. Store-only census would orphan precisely this handle.
  fake_runtime.hold_lease()
  from agent_gateway.runtime_placement_agentcore import _Session
  pending = _Session("19", replace(IDENTITY, risk_user_id=19), "hank-u19-prelease")
  backend._submit(backend._launch_session(pending)).result()
  fake_runtime.wait_bootstraps(3)
  assert backend.store.get("19") is None

  now = aws_session.writer_now
  aws_session.writers["17"] = {
    **fake_runtime.leases[first.handle], "expires_at": now + 2, "state": "released",
  }
  aws_session.writers["18"] = {
    **fake_runtime.leases[second.handle], "epoch": second.generation + 1,
    "expires_at": now + 3600, "state": "held",
  }
  aws_session.writers["19"] = {
    "epoch": 999, "holder": "unknown-prelease-writer", "expires_at": now + 2, "state": "held",
  }
  aws_session.writer_clock_step = 1
  import agent_gateway.runtime_placement_agentcore as owner
  import time as real_time
  monkeypatch.setattr(owner, "time", SimpleNamespace(
    time=real_time.time, monotonic=real_time.monotonic, sleep=lambda _seconds: None,
  ))

  backend.shutdown()

  assert {call["runtimeSessionId"] for call in aws_session.stop_calls} == {
    first.handle, second.handle, "hank-u19-prelease", "hank-u20-retained-prelease",
  }
  assert all(call["qualifier"] == runtime_qualifier for call in aws_session.stop_calls)
  first_read = next(index for index, event in enumerate(aws_session.events) if event[0] == "read")
  assert all(event[0] == "stop" for event in aws_session.events[:first_read])
  assert {"17", "18", "19", "20"} <= {
    event[1] for event in aws_session.events if event[0] == "read"
  }
  # A newer legitimate epoch proves the old deadline passed; its renewal is
  # not our shutdown's to await. Unknown pre-placement writers stay conservative.
  assert sum(event == ("read", "18") for event in aws_session.events) == 1
  for storage_id in ("17", "18"):
    stored = backend.store.get(storage_id)
    assert stored is not None and stored.state == "stopped" and stored.handle is None
  assert backend.store.get("19") is None
  assert backend._thread is not None and backend._loop is not None
  assert not backend._thread.is_alive() and backend._loop.is_closed()
  assert backend.store.list_shutdown_sessions() == []


def test_observer_expiry_covers_remaining_observation_budget_not_writer_deadline(
  backend: AgentCoreRuntimeBackend, aws_session: _FakeSession,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  import agent_gateway.runtime_placement_agentcore as owner

  monkeypatch.setattr(owner, "time", SimpleNamespace(
    time=lambda: 1000.0, monotonic=lambda: 50.0, sleep=lambda _seconds: None,
  ))
  backend._await_writer_safe("20", None, 100.0)
  assert aws_session.assume_calls == [{
    "RoleArn": ROLE_ARN, "RoleSessionName": "hank-desk-20-observer", "DurationSeconds": 900,
    "Policy": json.dumps(desk_observer_policy(BUCKET, "20", 1110.0)),
  }]


def test_shutdown_writer_proof_failure_is_non_successful_and_retains_handle(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  placement = backend.start("17", IDENTITY, _desk())
  assert placement.handle is not None
  aws_session.writers["17"] = {
    **fake_runtime.leases[placement.handle], "state": "released",
    "expires_at": aws_session.writer_now + 30,
  }

  def unproven(_storage_id: str, _generation: int | None, _deadline: float) -> None:
    raise TimeoutError("G6 deadline remains unproven")

  monkeypatch.setattr(backend, "_await_writer_safe", unproven)
  with pytest.raises(ExceptionGroup, match="shutdown did not complete") as caught:
    backend.shutdown()
  assert any(isinstance(error, TimeoutError) for error in caught.value.exceptions)
  retained = backend.store.get("17")
  assert retained is not None and retained.state == "stopped"
  assert backend.store.list_shutdown_sessions() == [(placement.handle, "17", placement.generation)]
  assert aws_session.stop_calls[-1]["qualifier"] == RUNTIME_QUALIFIER


def test_an_instance_without_the_bundle_before_the_lease_gets_a_new_session_id(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime,
) -> None:
  from agent_gateway.runtime_placement_agentcore import _Session

  fake_runtime.hold_lease()
  pending = _Session("19", replace(IDENTITY, risk_user_id=19), "hank-u19-prelease")
  backend._submit(backend._launch_session(pending)).result()
  fake_runtime.wait_bootstraps(1)
  assert backend.store.get("19") is None
  fake_runtime.drop(pending.handle)
  fake_runtime.wait_bootstraps(2)
  first, second = (body["session_id"] for _, body in fake_runtime.bootstraps[:2])
  assert first.startswith(f"{pending.handle}:") and second.startswith(f"{pending.handle}:")
  assert first != second


def test_a_fresh_instance_while_the_placement_is_starting_gets_a_new_session_id(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime,
) -> None:
  from agent_gateway.runtime_placement_agentcore import _Session

  fake_runtime.hold_ready()
  pending = _Session("19", replace(IDENTITY, risk_user_id=19), "hank-u19-starting")
  backend._submit(backend._launch_session(pending)).result()
  fake_runtime.wait_credentials(1)
  placement = backend.store.get("19")
  assert placement is not None and placement.state == "starting"
  # A replacement microVM holds no bundle, so it asks for no attach proof.
  with fake_runtime.changed:
    fake_runtime.session_bundles.pop(pending.handle)
  fake_runtime.drop(pending.handle)
  fake_runtime.wait_bootstraps(2)
  first, second = (body["session_id"] for _, body in fake_runtime.bootstraps[:2])
  assert first.startswith(f"{pending.handle}:") and second.startswith(f"{pending.handle}:")
  assert first != second


def test_shutdown_aws_failure_durably_retains_preplacement_handle(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
) -> None:
  from agent_gateway.runtime_placement_agentcore import _Session

  fake_runtime.hold_lease()
  pending = _Session("19", replace(IDENTITY, risk_user_id=19), "hank-u19-prelease")
  backend._submit(backend._launch_session(pending)).result()
  fake_runtime.wait_bootstraps(1)
  assert backend.store.get("19") is None
  aws_session.stop_error = ClientError({
    "Error": {"Code": "AccessDeniedException", "Message": "denied"},
  }, "StopRuntimeSession")
  with pytest.raises(ExceptionGroup, match="shutdown did not complete") as caught:
    backend.shutdown()
  assert any(isinstance(error, ClientError) for error in caught.value.exceptions)
  assert backend.store.list_shutdown_sessions() == [("hank-u19-prelease", "19", None)]


def test_close_bounds_stuck_tunnel_cleanup_without_executor_join(
  backend: AgentCoreRuntimeBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
  from agent_gateway.runtime_placement_agentcore import _Session

  backend._sessions["stuck"] = _Session("17", IDENTITY, "stuck")

  async def stuck_disconnect(_handle: str) -> None:
    await asyncio.Event().wait()

  monkeypatch.setattr(backend, "_disconnect", stuck_disconnect)
  with pytest.raises(TimeoutError, match="time budget"):
    backend.close(timeout=0.05)
  assert backend._thread is not None and backend._loop is not None
  assert not backend._thread.is_alive() and backend._loop.is_closed()


MAX_LIFETIME_ENV = "AGENTCORE_RUNTIME_MAX_LIFETIME_S"
WITH_CAP = {**SHARED_ENV, MAX_LIFETIME_ENV: "28800"}


def _bundle(placement: RuntimePlacement) -> Any:
  bundle = load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: placement.bundle_path})
  assert bundle is not None
  return bundle


@pytest.mark.parametrize(("facts", "fence"), [
  ({"took_over": "expired", "predecessor_released": False}, True),
  ({"took_over": "expired", "predecessor_released": True}, True),
  ({"took_over": "termination_proven", "predecessor_released": False}, False),
  ({"took_over": "first", "predecessor_released": False}, False),
  ({}, False),
], ids=["expired", "expired-released", "termination-proven", "first", "no-facts"])
def test_how_the_epoch_was_won_reaches_the_bundle_and_the_fence_only_follows_an_expired_takeover(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, facts: dict[str, Any], fence: bool,
) -> None:
  fake_runtime.lease_facts = facts
  placement = backend.start("17", IDENTITY, _desk())
  bundle = _bundle(placement)
  assert (bundle.took_over, bundle.predecessor_released) == (
    facts.get("took_over"), facts.get("predecessor_released"),
  )
  assert bundle.fence is fence
  # The runtime's own bundle, delivered over the credentials control path, says the same.
  delivered = next(body["bundle"] for _, body in fake_runtime.credential_updates if "bundle" in body)
  assert delivered["took_over"] == facts.get("took_over")
  assert delivered["predecessor_released"] == facts.get("predecessor_released")
  assert delivered["fence"] is fence


@pytest.mark.parametrize("agentcore_extra_env", [WITH_CAP])
def test_the_edge_times_the_instance_at_the_ready_acknowledgement_with_the_deploys_cap(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime,
) -> None:
  fake_runtime.hold_ready()
  outcome: list[RuntimePlacement] = []
  starter = threading.Thread(target=lambda: outcome.append(backend.start("17", IDENTITY, _desk())))
  starter.start()
  fake_runtime.wait_credentials(1)
  # The lease is accepted and the bundle minted; the instance has not acknowledged bootstrap.
  assert backend.store.instance("17", 41) is None
  before = time.time()
  fake_runtime.release_ready()
  starter.join(timeout=10)
  after = time.time()
  assert not starter.is_alive()
  recorded = backend.store.instance("17", outcome[0].generation)
  assert recorded is not None
  assert (recorded.generation, recorded.max_lifetime_s) == (41, 28800)
  assert before <= recorded.instance_seen_at <= after


@pytest.mark.parametrize("agentcore_extra_env", [WITH_CAP])
def test_the_successor_is_handed_the_predecessors_instance_with_the_epoch(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime,
) -> None:
  fake_runtime.lease_facts = {"took_over": "first", "predecessor_released": False}
  first = backend.start("17", IDENTITY, _desk())
  assert _bundle(first).predecessor_instance is None
  first_instance = backend.store.instance("17", first.generation)
  assert first_instance is not None
  backend.stop(first)

  fake_runtime.lease_facts = {"took_over": "expired", "predecessor_released": True}
  second = backend.start("17", IDENTITY, _desk())
  assert second.generation == first.generation + 1
  bundle = _bundle(second)
  assert bundle.fence is True
  assert bundle.predecessor_instance == PredecessorInstance(
    first.generation, first_instance.instance_seen_at, 28800, first_instance.instance_seen_maxerror_s,
  )
  second_instance = backend.store.instance("17", second.generation)
  assert second_instance is not None
  assert second_instance.instance_seen_at >= first_instance.instance_seen_at
  # Each generation keeps its own record.
  assert backend.store.instance("17", first.generation) == first_instance


def test_a_missing_cap_is_recorded_unknown_and_handed_unknown(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime,
) -> None:
  fake_runtime.lease_facts = {"took_over": "first", "predecessor_released": False}
  first = backend.start("17", IDENTITY, _desk())
  recorded = backend.store.instance("17", first.generation)
  assert recorded is not None and recorded.max_lifetime_s is None
  backend.stop(first)
  second = backend.start("17", IDENTITY, _desk())
  handed = _bundle(second).predecessor_instance
  assert handed is not None and handed.generation == first.generation
  assert handed.instance_seen_at == recorded.instance_seen_at
  assert handed.max_lifetime_s is None


@pytest.mark.parametrize("agentcore_extra_env", [WITH_CAP])
def test_a_second_ready_for_a_generation_does_not_move_its_instance_time(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime,
) -> None:
  placement = backend.start("17", IDENTITY, _desk())
  recorded = backend.store.instance("17", placement.generation)
  assert recorded is not None
  assert placement.handle is not None
  # A renewal re-delivers credentials; the runtime answers each with ready again.
  fake_runtime.renew(placement.handle, time.time() + 2 * DESK_LEASE_SECONDS)
  fake_runtime.wait_credentials(2)
  time.sleep(0.3)
  assert backend.store.instance("17", placement.generation) == recorded


def _meet_a_fresh_instance(
  fake_runtime: _FakeRuntime, aws_session: _FakeSession,
  placement: RuntimePlacement,
) -> tuple[float, list[float]]:
  """Replace the instance behind a ready handle: the same session id, no bundle, no lease.

  Publishes the predecessor's writer record, unexpired at the observer's first read and
  expired shortly after. Returns its deadline and the observer's clock at each bootstrap."""
  assert placement.handle is not None
  expires_at = aws_session.writer_now + 2.5
  aws_session.writers["17"] = {**fake_runtime.leases[placement.handle], "expires_at": expires_at}
  aws_session.writer_clock_step = 1
  clock_at_bootstrap: list[float] = []

  class _Marked(list[tuple[str, dict[str, Any]]]):
    def append(self, item: tuple[str, dict[str, Any]]) -> None:
      clock_at_bootstrap.append(aws_session.writer_now)
      super().append(item)

  with fake_runtime.changed:
    fake_runtime.bootstraps = _Marked(fake_runtime.bootstraps)
    fake_runtime.session_bundles.pop(placement.handle, None)
    fake_runtime.leases.pop(placement.handle, None)
    fake_runtime.initializations.pop(placement.handle, None)
  fake_runtime.drop(placement.handle)
  return expires_at, clock_at_bootstrap


def test_a_fresh_instance_under_a_ready_handle_is_placed_as_a_new_generation(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
) -> None:
  fake_runtime.lease_facts = {"took_over": "first", "predecessor_released": False}
  first = backend.start("17", IDENTITY, _desk())
  assert first.handle is not None
  first_instance = backend.store.instance("17", first.generation)
  assert first_instance is not None
  assume_before = len(aws_session.assume_calls)
  fake_runtime.lease_facts = {"took_over": "expired", "predecessor_released": False}
  expires_at, clock_at_bootstrap = _meet_a_fresh_instance(fake_runtime, aws_session, first)

  deadline = time.monotonic() + 5
  second = backend.store.get("17")
  while second is None or second.generation != first.generation + 1 or second.state != "ready":
    assert time.monotonic() < deadline, "the fresh instance was never placed as a new generation"
    time.sleep(0.05)
    second = backend.store.get("17")
  assert second.handle == first.handle
  first_session_id = fake_runtime.bootstraps[0][1]["session_id"]
  second_session_id = fake_runtime.bootstraps[1][1]["session_id"]
  assert first_session_id.startswith(f"{first.handle}:") and second_session_id.startswith(f"{first.handle}:")
  assert first_session_id != second_session_id
  bundle = _bundle(second)
  assert bundle.fence is True and bundle.took_over == "expired"
  assert bundle.predecessor_instance == PredecessorInstance(
    first.generation, first_instance.instance_seen_at, first_instance.max_lifetime_s,
    first_instance.instance_seen_maxerror_s,
  )
  second_instance = backend.store.instance("17", second.generation)
  assert second_instance is not None
  assert second_instance.instance_seen_at >= first_instance.instance_seen_at
  assert backend.store.instance("17", first.generation) == first_instance
  # The fresh instance was bootstrapped only after the observer read the predecessor's
  # record past its deadline, with prelease credentials rather than epoch-N ones.
  assert clock_at_bootstrap and clock_at_bootstrap[0] >= expires_at
  after_drop = aws_session.assume_calls[assume_before:]
  names = [call["RoleSessionName"] for call in after_drop]
  assert names[0].endswith("-observer")
  prelease_at = next(index for index, name in enumerate(names) if name.endswith("-prelease"))
  assert prelease_at > 0
  prelease_key = f"DESKACCESS{assume_before + prelease_at + 1}"
  assert fake_runtime.bootstraps[1][1]["desk"]["credentials"]["AccessKeyId"] == prelease_key
  assert aws_session.stop_calls == []
  assert not backend.health(first)
  assert backend.health(second)


def test_a_fresh_instance_is_never_adopted_at_its_predecessors_epoch(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
) -> None:
  fake_runtime.lease_facts = {"took_over": "first", "predecessor_released": False}
  first = backend.start("17", IDENTITY, _desk())
  assert first.handle is not None
  first_instance = backend.store.instance("17", first.generation)
  assert first_instance is not None
  credentials_before = len(fake_runtime.credential_updates)
  # The fresh instance hands back a held lease at the predecessor's epoch and holder.
  fake_runtime.lease_override = dict(fake_runtime.leases[first.handle])
  _meet_a_fresh_instance(fake_runtime, aws_session, first)

  deadline = time.monotonic() + 5
  while True:
    with backend._sessions_guard:
      state = backend._sessions.get(first.handle)
    if state is not None and state.error is not None:
      break
    assert time.monotonic() < deadline, "the epoch-N lease was never refused"
    time.sleep(0.05)
  assert isinstance(state.error, DeskLeaseRefused)
  assert len(fake_runtime.credential_updates) == credentials_before
  assert backend.store.instance("17", first.generation) == first_instance
  assert backend.store.instance("17", first.generation + 1) is None
  assert backend.store.get("17") == first
  assert not backend.health(first)


@pytest.mark.parametrize("raw", ["0", "-5", "eight", "28800.5"])
def test_a_malformed_cap_in_the_deploys_environment_refuses_the_backend(
  tmp_path: Path, aws_session: _FakeSession, raw: str,
) -> None:
  with pytest.raises(ValueError, match=MAX_LIFETIME_ENV):
    AgentCoreRuntimeBackend(
      placement_root=tmp_path / "placements", org_claim_key=ORG_KEY,
      runtime_arn=RUNTIME_ARN, runtime_qualifier=RUNTIME_QUALIFIER,
      desk_bucket=BUCKET, desk_role_arn=ROLE_ARN,
      extra_env={**SHARED_ENV, MAX_LIFETIME_ENV: raw}, session=aws_session, tunnels=False,
    )


def test_bootstrap_and_instance_stamps_each_carry_the_maxerror_of_their_own_clock_read(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, monkeypatch: pytest.MonkeyPatch,
) -> None:
  reads: list[tuple[float, float]] = []

  def synchronised() -> tuple[float, float]:
    read = (time.time(), 0.001 * (len(reads) + 1))
    reads.append(read)
    return read

  monkeypatch.setattr("agent_gateway.runtime_placement_agentcore._synchronised_edge_clock", synchronised)
  placement = backend.start("17", IDENTITY, _desk())
  assert placement.handle is not None
  fake_runtime.drop(placement.handle)
  fake_runtime.wait_bootstraps(2)
  bodies = [body for _, body in fake_runtime.bootstraps[:2]]
  stamps = [(body["edge_sent_at"], body["edge_sent_maxerror_s"]) for body in bodies]
  assert stamps[0] in reads and stamps[1] in reads and stamps[0] != stamps[1]
  assert stamps[0][0] < stamps[1][0]
  recorded = backend.store.instance("17", placement.generation)
  assert recorded is not None
  assert (recorded.instance_seen_at, recorded.instance_seen_maxerror_s) in reads
  assert (recorded.instance_seen_at, recorded.instance_seen_maxerror_s) != stamps[0]


@pytest.mark.parametrize("cause", ["unsynchronised", "unreadable"])
def test_an_unsynchronised_clock_at_send_fails_placement_and_sends_no_bootstrap(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, monkeypatch: pytest.MonkeyPatch, cause: str,
) -> None:
  from agent_gateway.runtime_placement_agentcore import EdgeClockUnsynchronised

  def refuse() -> tuple[float, float]:
    raise EdgeClockUnsynchronised(f"edge clock {cause}")

  monkeypatch.setattr("agent_gateway.runtime_placement_agentcore._synchronised_edge_clock", refuse)
  with pytest.raises(EdgeClockUnsynchronised, match=cause):
    backend.start("17", IDENTITY, _desk())
  assert fake_runtime.bootstraps == []


def test_an_unsynchronised_clock_at_the_ready_acknowledgement_records_no_instance_and_fails_placement(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, monkeypatch: pytest.MonkeyPatch,
) -> None:
  from agent_gateway.runtime_placement_agentcore import EdgeClockUnsynchronised

  calls: list[int] = []

  def second_read_unsynchronised() -> tuple[float, float]:
    calls.append(1)
    if len(calls) > 1:
      raise EdgeClockUnsynchronised("edge clock is unsynchronised (STA_UNSYNC)")
    return time.time(), 0.001

  monkeypatch.setattr(
    "agent_gateway.runtime_placement_agentcore._synchronised_edge_clock", second_read_unsynchronised,
  )
  with pytest.raises(EdgeClockUnsynchronised):
    backend.start("17", IDENTITY, _desk())
  assert fake_runtime.bootstraps and all(backend.store.instance("17", generation) is None for generation in range(1, 50))


def _stub_libc(monkeypatch: pytest.MonkeyPatch, platform: str, fill: Any) -> None:
  import ctypes
  from agent_gateway import runtime_placement_agentcore as module

  def call(pointer: Any) -> int:
    return fill(ctypes.addressof(pointer._obj))

  class Function:
    argtypes: Any = None
    restype: Any = None
    __call__ = staticmethod(call)

  libc = SimpleNamespace(adjtimex=Function(), ntp_gettime=Function())
  monkeypatch.setattr(module.ctypes, "CDLL", lambda *args, **kwargs: libc)
  monkeypatch.setattr(module.sys, "platform", platform)
  monkeypatch.setattr(module.time, "time", lambda: 9_999_999_999.0)  # a clock step after the sample


@pytest.mark.parametrize(
  ("status", "frac", "expected_frac"),
  [(0x2000, 250_000_000, 0.25), (0x0000, 250_000, 0.25)],
)
def test_edge_clock_linux_takes_time_from_the_same_adjtimex_sample(
  monkeypatch: pytest.MonkeyPatch, status: int, frac: int, expected_frac: float,
) -> None:
  import ctypes
  import struct
  from agent_gateway.runtime_placement_agentcore import EdgeClockUnsynchronised, _synchronised_edge_clock

  def fill(address: int) -> int:
    raw = bytearray(208)
    struct.pack_into("<q", raw, 24, 1500)  # maxerror (us)
    struct.pack_into("<i", raw, 40, status)
    struct.pack_into("<qq", raw, 72, 1_700_000_000, frac)  # timeval
    ctypes.memmove(address, bytes(raw), len(raw))
    return 0

  _stub_libc(monkeypatch, "linux", fill)
  assert _synchronised_edge_clock() == (1_700_000_000 + expected_frac, 0.0015)


def test_edge_clock_linux_refuses_unsynchronised_sample(monkeypatch: pytest.MonkeyPatch) -> None:
  import ctypes
  import struct
  from agent_gateway.runtime_placement_agentcore import EdgeClockUnsynchronised, _synchronised_edge_clock

  def fill(address: int) -> int:
    raw = bytearray(208)
    struct.pack_into("<i", raw, 40, 0x0040)
    ctypes.memmove(address, bytes(raw), len(raw))
    return 5

  _stub_libc(monkeypatch, "linux", fill)
  with pytest.raises(EdgeClockUnsynchronised):
    _synchronised_edge_clock()


@pytest.mark.parametrize(("state", "refused"), [(0, False), (5, True)])
def test_edge_clock_darwin_takes_time_from_ntp_gettime(
  monkeypatch: pytest.MonkeyPatch, state: int, refused: bool,
) -> None:
  import ctypes
  import struct
  from agent_gateway.runtime_placement_agentcore import EdgeClockUnsynchronised, _synchronised_edge_clock

  def fill(address: int) -> int:
    raw = struct.pack("<qqqqqi", 1_700_000_000, 500_000_000, 2500, 0, 37, state)
    ctypes.memmove(address, raw, len(raw))
    return state

  _stub_libc(monkeypatch, "darwin", fill)
  if refused:
    with pytest.raises(EdgeClockUnsynchronised):
      _synchronised_edge_clock()
  else:
    assert _synchronised_edge_clock() == (1_700_000_000.5, 0.0025)


def _no_launch(backend: AgentCoreRuntimeBackend, monkeypatch: pytest.MonkeyPatch) -> list[str]:
  calls: list[str] = []

  def refuse(name: str) -> Any:
    async def launched(*_args: Any, **_kwargs: Any) -> Any:
      calls.append(name)
      raise AssertionError(f"{name} must not run")
    return launched

  for name in ("_ensure_session", "_launch_session", "_wait_ready"):
    monkeypatch.setattr(backend, name, refuse(name))
  return calls


def test_a_request_that_may_not_launch_reaches_a_running_session(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, monkeypatch: pytest.MonkeyPatch,
) -> None:
  placement = backend.start("17", IDENTITY, _desk())
  launched = _no_launch(backend, monkeypatch)

  async def scenario() -> int:
    async with httpx.AsyncClient(
      transport=backend.transport(placement, launch=False), base_url="http://user-runtime", timeout=5,
    ) as client:
      return (await client.get("/api/health")).status_code

  assert asyncio.run(asyncio.wait_for(scenario(), timeout=10)) == 200
  assert launched == []


def test_a_request_that_may_not_launch_is_not_sent_when_the_session_is_not_ready(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, monkeypatch: pytest.MonkeyPatch,
) -> None:
  placement = backend.start("17", IDENTITY, _desk())
  assert placement.handle is not None
  fake_runtime.hold_ready()
  fake_runtime.drop(placement.handle)
  fake_runtime.wait_bootstraps(2)
  sent = len(fake_runtime.product_requests)
  launched = _no_launch(backend, monkeypatch)

  async def scenario() -> None:
    async with httpx.AsyncClient(
      transport=backend.transport(placement, launch=False), base_url="http://user-runtime", timeout=5,
    ) as client:
      with pytest.raises(httpx.ConnectError):
        await client.post("/api/never-answers", content=b"{}")

  try:
    asyncio.run(asyncio.wait_for(scenario(), timeout=10))
  finally:
    fake_runtime.release_ready()
  assert launched == []
  assert len(fake_runtime.product_requests) == sent


@pytest.mark.parametrize("closure", ["stopped", "replaced_generation"])
def test_a_request_that_may_not_launch_is_not_sent_when_the_placement_no_longer_owns_the_session(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, monkeypatch: pytest.MonkeyPatch, closure: str,
) -> None:
  placement = backend.start("17", IDENTITY, _desk())
  if closure == "stopped":
    backend.stop(placement)
    stale = placement
  else:
    stale = replace(placement, generation=placement.generation + 1)
  sent = len(fake_runtime.product_requests)
  launched = _no_launch(backend, monkeypatch)

  async def scenario() -> None:
    async with httpx.AsyncClient(
      transport=backend.transport(stale, launch=False), base_url="http://user-runtime", timeout=5,
    ) as client:
      with pytest.raises(httpx.ConnectError):
        await client.post("/api/chat/init", content=b"{}")

  asyncio.run(asyncio.wait_for(scenario(), timeout=10))
  assert launched == []
  assert len(fake_runtime.product_requests) == sent


def test_a_tunnel_dropped_after_the_request_frame_is_a_read_error_and_never_a_launch(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, monkeypatch: pytest.MonkeyPatch,
) -> None:
  placement = backend.start("17", IDENTITY, _desk())
  assert placement.handle is not None
  launched = _no_launch(backend, monkeypatch)

  async def scenario() -> None:
    async with httpx.AsyncClient(
      transport=backend.transport(placement, launch=False), base_url="http://user-runtime", timeout=5,
    ) as client:
      request = asyncio.create_task(client.post("/api/never-answers", content=b"{}"))
      for _ in range(100):
        if any(r.path == "/api/never-answers" for _, r in fake_runtime.product_requests):
          break
        await asyncio.sleep(0.05)
      else:
        raise AssertionError("the request frame never reached the runtime")
      assert placement.handle is not None
      await asyncio.to_thread(fake_runtime.drop, placement.handle)
      with pytest.raises(httpx.ReadError):
        await asyncio.wait_for(request, timeout=5)

  asyncio.run(asyncio.wait_for(scenario(), timeout=15))
  assert launched == []


def test_degraded_desks_names_only_the_sessions_whose_latest_record_holds_a_namer_past_the_threshold() -> None:
  from agent_gateway.runtime_placement import HELD_NAMER_DEGRADED_PASSES, HeldNamer, WriterRecord

  def record(passes: int | None) -> WriterRecord:
    held = [] if passes is None else [HeldNamer(path="model-documents/7/binding.json", reason="refused", since=1.0, passes=passes)]
    return WriterRecord(epoch=1, holder="h", expires_at=2.0, state="held", held_namers=held)

  sessions = {
    "h1": SimpleNamespace(storage_id="2", lease=record(HELD_NAMER_DEGRADED_PASSES)),
    "h2": SimpleNamespace(storage_id="1", lease=record(HELD_NAMER_DEGRADED_PASSES - 1)),
    "h3": SimpleNamespace(storage_id="3", lease=record(None)),
    "h4": SimpleNamespace(storage_id="4", lease=None),
    "h5": SimpleNamespace(storage_id="0", lease=record(HELD_NAMER_DEGRADED_PASSES + 5)),
  }

  backend = object.__new__(AgentCoreRuntimeBackend)
  setattr(backend, "_sessions", sessions)

  assert backend.degraded_desks() == ["0", "2"]


def test_start_joins_owned_starting_generation_under_reused_handle_instead_of_stopping_it(
  backend: AgentCoreRuntimeBackend, fake_runtime: _FakeRuntime, aws_session: _FakeSession,
) -> None:
  fake_runtime.lease_facts = {"took_over": "first", "predecessor_released": False}
  first = backend.start("17", IDENTITY, _desk())
  assert first.handle is not None

  gate = threading.Event()
  fake_runtime.after_lease_gate = gate
  fake_runtime.lease_facts = {"took_over": "expired", "predecessor_released": False}
  _meet_a_fresh_instance(fake_runtime, aws_session, first)

  deadline = time.monotonic() + 5
  starting = backend.store.get("17")
  while starting is None or starting.generation != first.generation + 1 or starting.state != "starting":
    assert time.monotonic() < deadline, "fresh instance never reached starting state"
    time.sleep(0.05)
    starting = backend.store.get("17")
  assert starting.handle == first.handle

  result: list[RuntimePlacement] = []
  errors: list[BaseException] = []

  def run_start() -> None:
    try:
      result.append(backend.start("17", IDENTITY, _desk()))
    except BaseException as exc:
      errors.append(exc)

  caller = threading.Thread(target=run_start, daemon=True)
  caller.start()
  try:
    time.sleep(0.2)
    assert aws_session.stop_calls == [], f"start() stopped live owned starting generation: {aws_session.stop_calls}"
  finally:
    gate.set()
  caller.join(timeout=10)
  assert not caller.is_alive(), "start() did not finish after ready"
  assert errors == [], f"start() raised: {errors}"
  assert len(result) == 1
  joined = result[0]
  assert joined.state == "ready"
  assert joined.handle == first.handle
  assert joined.generation == first.generation + 1
  assert aws_session.stop_calls == []
