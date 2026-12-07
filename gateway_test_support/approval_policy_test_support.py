"""Approval policy doubles shared by gateway approval tests."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Literal

from agent_gateway.approval_policy import ApprovalDecision, ApprovalPolicyMode
from agent_gateway.single_user_policy import (
  ApprovalSettings,
  SingleUserApprovalPolicy,
  pin_approval_settings,
)


@contextmanager
def launching_under(approval_policy: ApprovalPolicyMode) -> Iterator[ApprovalSettings]:
  """Stand in for the entry a launch site always runs under in the product.

  The control door's dispatch, a schedule fire and a batch dispatch bind the
  owner's row before `AutonomousRegistry.start` or `acquire_batch`; a test that
  calls a launch site directly binds what that entry would have read.
  """

  with pin_approval_settings(ApprovalSettings(approval_policy)) as settings:
    yield settings


class FixedOutcomeApprovalPolicy(SingleUserApprovalPolicy):
  """Decide every approval with one configured policy outcome."""

  def __init__(
    self,
    outcome: Literal["request_user_approval", "auto_approve", "auto_deny"],
  ) -> None:
    super().__init__()
    self.outcome: Literal["request_user_approval", "auto_approve", "auto_deny"] = outcome

  async def decide(self, **_kwargs: Any) -> ApprovalDecision:
    return ApprovalDecision(outcome=self.outcome, reason="capture test")


class RecordingApprovalPolicy(FixedOutcomeApprovalPolicy):
  """A fixed-outcome policy that keeps every request the ledger lifecycle asked it about."""

  def __init__(
    self,
    outcome: Literal["request_user_approval", "auto_approve", "auto_deny"],
    *,
    reason: str = "capture test",
    allow_persistent_grant: bool = False,
  ) -> None:
    super().__init__(outcome)
    self.reason = reason
    self.allow_persistent_grant = allow_persistent_grant
    self.requests: list[Any] = []

  async def decide(self, **kwargs: Any) -> ApprovalDecision:
    self.requests.append(kwargs["request"])
    return ApprovalDecision(
      outcome=self.outcome,
      reason=self.reason,
      expiry_seconds=600,
      allow_persistent_grant=self.allow_persistent_grant,
    )


class LedgerApproval:
  """An approval route over a real ledger, decided by one fixed policy outcome.

  Pass `route` as a dispatcher's `approval_route`; `policy.requests` holds each
  request the lifecycle recorded and asked the policy about.
  """

  def __init__(
    self,
    outcome: Literal["request_user_approval", "auto_approve", "auto_deny"] = "auto_approve",
    *,
    reason: str = "capture test",
    allow_persistent_grant: bool = False,
    store_path: Any | None = None,
    session: Any | None = None,
  ) -> None:
    import shutil
    import tempfile
    import weakref
    from pathlib import Path

    from agent_gateway.approval_route import DurableLocalApprovalRoute
    from agent_gateway.approval_store import SQLiteApprovalStore
    from agent_gateway.session import SessionStore

    if store_path is not None:
      path = Path(store_path)
    else:
      # The ledger's directory goes when this object does; a bare mkdtemp outlives every test.
      store_dir = tempfile.mkdtemp()
      weakref.finalize(self, shutil.rmtree, store_dir, ignore_errors=True)
      path = Path(store_dir) / "approvals.sqlite3"
    self._db_path = path
    self.store = SQLiteApprovalStore(path)
    self.policy = RecordingApprovalPolicy(
      outcome, reason=reason, allow_persistent_grant=allow_persistent_grant,
    )
    if session is not None:
      self.session = session
    else:
      self.session = SessionStore(ttl=3600).create_session(
        api_key_hash="hash",
        user_id="test-user",
        role="owner",
      )
      self.session.signed_in_person = True
    self.route = DurableLocalApprovalRoute(self.store, self.policy, self.session)

  async def wait_pending(self, tool_call_id: str) -> dict[str, Any]:
    """The pending-tools entry the lifecycle published for this call."""
    import asyncio

    for _ in range(500):
      for request in reversed(self.policy.requests):
        if request.tool_call_id == tool_call_id:
          pending = self.session.pending_tools.get(request.approval_id)
          if pending is not None:
            return pending
      await asyncio.sleep(0.001)
    raise AssertionError("approval request was not queued")

  async def vote(
    self,
    tool_call_id: str,
    *,
    approved: bool,
    allow_tool_type: bool = False,
    reason: str | None = None,
    passkey_verified: bool = False,
  ) -> dict[str, Any]:
    """Record the owner's vote on the pending entry and release the waiting call."""
    from types import SimpleNamespace

    from agent_gateway.approval_policy import (
      ApprovalVote,
      new_approval_id,
      normalize_decider_surface,
      parse_decider_sign_in_method,
      utc_now,
    )
    from agent_gateway.approvals import _approval_request_to_dict, _record_vote_and_unblock

    pending = await self.wait_pending(tool_call_id)
    if passkey_verified and approved:
      import sqlite3

      approval_id = str(pending["approval_id"])
      sign_in_method = parse_decider_sign_in_method(getattr(self.session, "sign_in_method", None))
      vote = ApprovalVote(
        vote_id=new_approval_id(),
        approval_id=approval_id,
        decider_id=self.session.user_id,
        decider_role="owner",
        caller_kind="human",
        decision="approved",
        decision_reason=reason,
        decided_at=utc_now(),
        decider_signed_in=self.session.signed_in_person,
        decider_sign_in_method=sign_in_method,
        decider_signed_in_at=getattr(self.session, "signed_in_at", None),
        decider_surface=normalize_decider_surface(getattr(self.session, "channel", None)),
        approval_grade="session",
      )
      await self.store.record_vote(approval_id, vote)
      with sqlite3.connect(self._db_path) as conn:
        conn.execute(
          "UPDATE approval_requests SET approval_grade = 'action', "
          "decider_passkey_credential_id = 'test-harness-passkey', "
          "passkey_authenticator_data = X'01', "
          "passkey_client_data_json = X'7b7d', "
          "passkey_signature = X'01' WHERE approval_id = ?",
          (approval_id,),
        )
        conn.commit()
      updated = await self.store.get(approval_id)
      assert updated is not None
      approval_queue = self.session.approval_queues.get(approval_id)
      if approval_queue is not None:
        pending["status"] = "approval_received"
        await approval_queue.put(
          {
            "approved": True,
            "allow_tool_type": allow_tool_type,
            "approval_id": approval_id,
          }
        )
      return {"approval": _approval_request_to_dict(updated)}
    return await _record_vote_and_unblock(
      target_session=self.session,
      pending_entry=pending,
      tool_call_id=tool_call_id,
      nonce=pending["nonce"],
      decider_id=self.session.user_id,
      decider_role="owner",
      caller_kind="human",
      # The deciding session's own fact, as the product doors pass it: a test that decides an
      # order marks its session `signed_in_person` (a fresh web sign-in).
      decider_signed_in=self.session.signed_in_person,
      approved=approved,
      allow_tool_type=allow_tool_type,
      reason=reason,
      app_state=SimpleNamespace(
        gateway_approval_store=self.store,
        gateway_approval_policy=self.policy,
      ),
    )


def tenant_approval_store(store_dir: Any | None = None) -> Any:
  """A real `SQLiteApprovalStore` for a test factory that builds a session or app state.

  The tenant's `approval_policy` row is read through the real entry; a tenant with
  no row reads the packaged default. Without `store_dir` the ledger sits in a
  temp directory that goes when the store does.
  """
  import shutil
  import tempfile
  import weakref
  from pathlib import Path

  from agent_gateway.approval_store import SQLiteApprovalStore

  if store_dir is not None:
    return SQLiteApprovalStore(Path(store_dir) / "approvals.sqlite3")
  scratch = tempfile.mkdtemp()
  store = SQLiteApprovalStore(Path(scratch) / "approvals.sqlite3")
  weakref.finalize(store, shutil.rmtree, scratch, ignore_errors=True)
  return store


def registry_launching_under(registry: Any, approval_policy: ApprovalPolicyMode = "approve_all") -> Any:
  """Make `registry.start` run under the entry a launch always has in the product.

  The control door binds the owner's row before `start`; a test that calls
  `start` directly binds the setting the test means, per launch.
  """
  entry_start = registry.start

  async def start(**kwargs: Any) -> Any:
    with launching_under(approval_policy):
      return await entry_start(**kwargs)

  registry.start = start
  return registry
