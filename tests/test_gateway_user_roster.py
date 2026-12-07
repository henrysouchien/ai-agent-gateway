"""The roster rows of one Risk user state one person (docs/design/one-person-one-runtime-the-web-is-a-door-2026-11-14.md, §1)."""
from __future__ import annotations

from typing import Any, cast

import pytest

from agent_gateway.gateway_user_roster import parse_roster_entries
from agent_gateway.session_capabilities import SHARED_COMMUNITY_SUBJECT_CAPABILITY


def _row(channel: str, key: str, **overrides: Any) -> dict[str, Any]:
  row: dict[str, Any] = {
    "key": key, "channel": channel, "slug": "alice", "email": "alice@example.test",
    "risk_user_id": 1, "role": "owner", "capabilities": ["team_workspace_write"],
  }
  row.update(overrides)
  return row


def test_non_community_rows_of_one_risk_user_that_agree_are_one_person() -> None:
  keys, channels, identities = parse_roster_entries([_row("cli", "k-cli"), _row("excel", "k-excel"), _row("tui", "k-tui")])
  assert keys == {"k-cli", "k-excel", "k-tui"}
  assert sorted(channels.values()) == ["cli", "excel", "tui"]
  assert len({tuple(sorted((name, str(value)) for name, value in identity.items())) for identity in identities.values()}) == 1


@pytest.mark.parametrize(("field", "change"), [
  ("slug", {"slug": "alicia"}),
  ("email", {"email": "alice-new@example.test"}),
  ("role", {"role": "invite"}),
  ("capabilities", {"capabilities": ["enrolled_alerts_write"]}),
])
def test_non_community_rows_of_one_risk_user_that_disagree_are_refused_naming_the_field_and_no_value(
  field: str, change: dict[str, Any],
) -> None:
  rows = [_row("cli", "k-cli"), _row("excel", "k-excel", **change)]
  with pytest.raises(SystemExit) as refused:
    parse_roster_entries(rows)
  message = str(refused.value)
  assert message == (
    "GATEWAY_USER_KEYS entries 0 and 1 state one risk_user_id "
    f"but disagree on {field}"
  )
  for value in (*change.values(),):
    for item in (value if isinstance(value, list) else [value]):
      assert item not in message


def test_the_refusal_names_the_second_row_that_disagrees_whatever_the_order() -> None:
  rows = [_row("cli", "k-cli"), _row("excel", "k-excel"), _row("tui", "k-tui", role="invite")]
  with pytest.raises(SystemExit, match="entries 0 and 2 .* disagree on role"):
    parse_roster_entries(rows)


def test_a_shared_community_row_states_a_different_identity_and_is_not_compared() -> None:
  # A discord row is a shared-community identity under the default roster; so is any row that says so.
  rows = [
    _row("cli", "k-cli"),
    _row("discord", "k-discord", slug="community", email="community@example.test", role="invite", capabilities=[]),
    _row("tui", "k-tui", shared_community_identity=True, slug="community2", email="c2@example.test", role="invite"),
  ]
  _, _, identities = parse_roster_entries(rows)
  community = [
    identity for identity in identities.values()
    if SHARED_COMMUNITY_SUBJECT_CAPABILITY in cast(list[str], identity.get("capabilities", []))
  ]
  assert len(community) == 2
  assert sum(1 for identity in identities.values() if identity["slug"] == "alice") == 1


def test_rows_of_different_risk_users_are_independent() -> None:
  rows = [_row("cli", "k-1"), _row("cli", "k-2", slug="bob", email="bob@example.test", risk_user_id=2, role="invite")]
  assert len(parse_roster_entries(rows)[2]) == 2


def test_two_shared_community_rows_of_one_risk_user_may_differ_from_each_other() -> None:
  rows = [
    _row("discord", "k-d1", slug="community-a", email="a@example.test"),
    _row("discord", "k-d2", slug="community-b", email="b@example.test", role="invite"),
  ]
  assert len(parse_roster_entries(rows)[2]) == 2


@pytest.mark.parametrize("role", ["Owner", "OWNER", " owner", "owner ", "admin", "", 0, False, None, 1, ["owner"]], ids=repr)
def test_a_stated_role_outside_the_two_is_refused_by_field_never_read_as_absent(role: object) -> None:
  with pytest.raises(SystemExit) as refused:
    parse_roster_entries([_row("cli", "k-cli", role=role)])
  assert str(refused.value) == "GATEWAY_USER_KEYS entry 0 (slug=alice) role must be one of owner, invite"


def test_an_absent_role_is_a_missing_field() -> None:
  row = _row("cli", "k-cli")
  del row["role"]
  with pytest.raises(SystemExit) as refused:
    parse_roster_entries([row])
  assert str(refused.value) == "GATEWAY_USER_KEYS entry 0 (slug=alice) missing fields: role"


@pytest.mark.parametrize("role", ["owner", "invite"])
def test_a_role_stated_exactly_is_the_identity_role(role: str) -> None:
  _, _, identities = parse_roster_entries([_row("cli", "k-cli", role=role)])
  assert [identity["role"] for identity in identities.values()] == [role]


@pytest.mark.parametrize("bad_id", [True, False, 13.9, 13.0, "13.9", [13], {"id": 13}], ids=repr)
def test_malformed_risk_user_id_is_refused_never_coerced(bad_id: object) -> None:
  with pytest.raises(SystemExit, match="risk_user_id must be an integer"):
    parse_roster_entries([_row("cli", "k-cli", risk_user_id=bad_id)])


@pytest.mark.parametrize("good_id", [13, "13", " 13 "])
def test_exact_integer_or_integer_string_risk_user_id_is_accepted(good_id: object) -> None:
  _, _, identities = parse_roster_entries([_row("cli", "k-cli", risk_user_id=good_id)])
  assert [identity["risk_user_id"] for identity in identities.values()] == [13]
