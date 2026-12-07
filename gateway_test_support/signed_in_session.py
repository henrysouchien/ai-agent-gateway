"""The signed-in test session: the one way a gateway test makes a session a person's.

A key is access only. A session's caller kind is `human` exactly when the approval owner records
the person's presence, and until a channel connection lands that presence is `signed_in_person`:
a web subject assertion verified for the init that minted the session. A test that presses approve
or deny, or writes the approval setting, therefore needs a signed-in session; a session opened with
a plain key is an agent's and every approval door refuses it (403 `approval_requires_human_caller`).

`sign_in_session` gives a session an app already opened the presence the real web init gives it:
the same two fields `chat init` and the control mint set from a verified assertion, the second
through the one function that owns the caller kind. A resolver a test builds states presence with
`ResolverResult(signed_in_person=True)`. Never hand the signed-in session to the agent under test.
"""

from __future__ import annotations

from typing import Any, Mapping

from agent_gateway.approvals import caller_kind_from_presence
from agent_gateway.session import GatewaySession


def sign_in(session: GatewaySession) -> GatewaySession:
  """Give a session a test built directly (not minted by an init door) a fresh web sign-in's presence."""
  session.signed_in_person = True
  session.caller_kind = caller_kind_from_presence(signed_in_person=True)
  return session


def sign_in_session(app: Any, session_payload: Mapping[str, Any]) -> GatewaySession:
  """Mark the stored session behind `session_payload` as a fresh web sign-in's, and return it."""
  session = app.state.auth.session_store.get_session(session_payload["session_id"])
  if session is None:
    raise LookupError(f"no stored session {session_payload['session_id']!r} to sign in")
  return sign_in(session)
