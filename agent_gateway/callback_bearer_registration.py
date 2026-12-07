"""A placed runtime states its agent-tool callback bearers to the edge that routes them.

The runtime mints the per-turn delegated bearer an agent tool's callback presents
(`AuthManager.issue_tool_callback_token`). A shared service (Risk's research MCP) presents
it back at the edge router, which routes a bearer only by a hash it has bound. A bearer the
edge issued is bound from the edge's own response; this one never crosses the edge, so the
runtime binds it here, by hash only, under the placement's signed approval claim: the same
authority and origin as `/egress/approvals` (`HANK_APPROVALS_EGRESS_URL`).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from urllib.parse import urlsplit, urlunsplit

CALLBACK_BEARERS_EGRESS_PATH = "/egress/callback-bearers"

CallbackBearerRegistrar = Callable[[str, int], None]


class CallbackBearerRegistrationError(RuntimeError):
  """The edge did not bind the bearer, so a callback presenting it would be refused."""


def callback_bearers_url(approvals_egress_url: str) -> str:
  """The callback-bearer door on the approvals egress URL's own origin."""
  parts = urlsplit(approvals_egress_url)
  return urlunsplit((parts.scheme, parts.netloc, CALLBACK_BEARERS_EGRESS_PATH, "", ""))


def build_callback_bearer_registrar(
  environ: Mapping[str, str],
) -> CallbackBearerRegistrar | None:
  """The registrar of a locally placed runtime; None unplaced (the gateway itself verifies
  the bearers it minted) and on AgentCore, whose egress has no callback-bearer door."""
  from .approval_subsystem import load_placed_approval_configuration
  from .claim_signing_authority import GatewayClaimSigningAuthority, agent_api_claim_http_headers

  configuration = load_placed_approval_configuration(environ)
  if configuration is None or configuration.transport != "local":
    return None
  url = callback_bearers_url(str(configuration.approvals_egress_url))
  delegation = configuration.credentials.approval_claim_signing
  authority = GatewayClaimSigningAuthority(delegation.key)

  def register(token_hash: str, expires_at: int) -> None:
    import httpx

    headers = {"content-type": "application/json"}
    headers.update(agent_api_claim_http_headers(
      authority.sign_user_claim(user_id=delegation.user_id, user_email=delegation.user_email),
    ))
    body = json.dumps({"token_hash": token_hash, "expires_at": expires_at}).encode()
    try:
      with httpx.Client(trust_env=False, timeout=10.0) as client:
        response = client.post(url, content=body, headers=headers)
    except httpx.HTTPError as exc:
      raise CallbackBearerRegistrationError(f"callback bearer registration failed: {exc}") from exc
    if response.status_code != 204:
      raise CallbackBearerRegistrationError(
        f"callback bearer registration refused: {response.status_code} {response.text[:200]}"
      )

  return register


__all__ = [
  "CALLBACK_BEARERS_EGRESS_PATH",
  "CallbackBearerRegistrar",
  "CallbackBearerRegistrationError",
  "build_callback_bearer_registrar",
  "callback_bearers_url",
]
