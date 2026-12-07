"""A bundle as the v1 schema wrote it, for tests that restart a placement carrying one."""
from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path

V1_SCHEMA = "user-runtime-credentials.v1"


def downgrade_bundle_to_v1(path: str | Path) -> None:
  """Rewrite the v2 bundle at `path` in place as v1: its user names a caller's key and channel."""
  target = Path(path)
  value = json.loads(target.read_text())
  value["schema_version"] = V1_SCHEMA
  value["user"] = {
    "key": "v1-roster-key", "channel": "cli", "slug": value["user"]["slug"],
    "email": value["user"]["email"], "risk_user_id": value["user"]["risk_user_id"],
    "role": value["user"]["role"], "capabilities": value["user"]["capabilities"],
  }
  target.write_text(json.dumps(value))
  target.chmod(0o600)


V2_SCHEMA = "user-runtime-credentials.v2"


def retired_org_derivation(org_claim_key: str, scheme: str, slug: str, email: str, generation: int) -> str:
  """The approval key the v2 schema derived from the org claim key: anyone holding that key (Risk does) could compute it."""
  uid, address = slug.encode(), email.encode()
  message = (
    scheme.encode() + b"\n" + str(len(uid)).encode() + b":" + uid + b"\n"
    + str(len(address)).encode() + b":" + address + b"\n" + str(generation).encode()
  )
  return hmac.new(org_claim_key.encode(), message, hashlib.sha256).hexdigest()


def downgrade_bundle_to_v2(path: str | Path, org_claim_key: str) -> None:
  """Rewrite the current bundle at `path` in place as v2: no placement secret, the approval key derived from the org key."""
  target = Path(path)
  value = json.loads(target.read_text())
  value["schema_version"] = V2_SCHEMA
  del value["placement_secret"]
  approval = value["approval_claim_signing"]
  approval["scheme"] = "user-claim-approval.v1"
  approval["key"] = retired_org_derivation(
    org_claim_key, "user-claim-approval.v1", value["user"]["slug"], value["user"]["email"], value["generation"],
  )
  target.write_text(json.dumps(value))
  target.chmod(0o600)


V3_SCHEMA = "user-runtime-credentials.v3"


def downgrade_bundle_to_v3(path: str | Path) -> None:
  """Rewrite the current bundle at `path` in place as v3: no `kind`; a web_only user names a random `web_key`."""
  target = Path(path)
  value = json.loads(target.read_text())
  value["schema_version"] = V3_SCHEMA
  kind = value["user"].pop("kind")
  value["user"]["web_key"] = "v3-random-edge-key" if kind == "web_only" else None
  target.write_text(json.dumps(value))
  target.chmod(0o600)


def downgrade_bundle(path: str | Path, found: str, org_claim_key: str) -> None:
  """Rewrite the current bundle at `path` in place as the `found` schema ("v1", "v2" or "v3") wrote it."""
  if found == "v1":
    downgrade_bundle_to_v1(path)
  elif found == "v2":
    downgrade_bundle_to_v2(path, org_claim_key)
  else:
    assert found == "v3"
    downgrade_bundle_to_v3(path)
