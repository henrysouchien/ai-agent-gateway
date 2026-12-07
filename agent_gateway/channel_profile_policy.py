"""The channel's profile allowlist: one rule for every door that names a profile.

Auth partition (ruled 2026-10-08, Reading A): a session authenticated on a
channel may only run the profiles that channel was admitted to, so a channel
credential cannot select a profile with broader tool authority than the
channel was granted. The allowlist is ``GatewayServerConfig.channel_profile_allowlist``;
a channel absent from it is unrestricted, and a session with no channel is not
partitioned. Chat init, the control dispatch and the jobs run owner all reach
this through one call; the refusal is owner-minted, and each door maps it at
its own boundary (HTTP 403, or a recorded launch refusal).
"""

from __future__ import annotations

from collections.abc import Mapping

from .named_refusal import NamedRefusal

ChannelProfileAllowlist = Mapping[str, frozenset[str]]
PROFILE_NOT_PERMITTED_ON_CHANNEL = "profile_not_permitted_on_channel"


def require_profile_permitted_on_channel(
  allowlist: ChannelProfileAllowlist | None,
  *,
  channel: str | None,
  profile: str,
) -> None:
  if allowlist is None or channel is None:
    return
  allowed_profiles = allowlist.get(channel)
  if allowed_profiles is not None and profile not in set(allowed_profiles):
    raise NamedRefusal(
      PROFILE_NOT_PERMITTED_ON_CHANNEL,
      f"Profile '{profile}' is not permitted on channel '{channel}'",
      transport="forbidden",
    )


__all__ = [
  "PROFILE_NOT_PERMITTED_ON_CHANNEL",
  "ChannelProfileAllowlist",
  "require_profile_permitted_on_channel",
]
