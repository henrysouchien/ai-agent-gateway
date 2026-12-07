import pytest

from agent_gateway.autonomous_run_store import (
  AutonomousRunStoreSchemaError,
  StoredRunOwnerError,
  parse_run_identity,
  stored_run_owner,
)
from agent_gateway.autonomous_runner_state import _manifest_identity_payload


@pytest.mark.parametrize(
  ("owner", "defect"),
  [
    ("", "is blank"),
    ("   ", "is blank"),
    (None, "is null"),
    (7, "is a int, not text"),
    (True, "is a bool, not text"),
    ([7], "is a list, not text"),
    ({"id": 7}, "is a dict, not text"),
    (" alice ", "has surrounding whitespace"),
  ],
  ids=["blank", "whitespace", "null", "int", "bool", "list", "dict", "padded"],
)
def test_a_present_malformed_owner_is_refused_and_never_falls_back_to_user_id(owner: object, defect: str) -> None:
  record = {"owner_user_id": owner, "user_id": "alice"}
  with pytest.raises(StoredRunOwnerError) as raised:
    stored_run_owner("run-1", record)
  assert (raised.value.run_id, raised.value.field, raised.value.defect) == ("run-1", "owner_user_id", defect)
  assert str(raised.value) == f"autonomous run run-1: owner_user_id {defect}"
  with pytest.raises(StoredRunOwnerError):
    _manifest_identity_payload(record, run_id="run-1", user_email=None)


def test_an_absent_owner_is_refused() -> None:
  with pytest.raises(StoredRunOwnerError, match="owner_user_id is absent"):
    stored_run_owner("run-1", {"user_id": "alice"})


def test_a_well_formed_owner_is_the_owner_even_when_user_id_differs() -> None:
  assert stored_run_owner("run-1", {"owner_user_id": "42", "user_id": "alice"}) == "42"
  identity = _manifest_identity_payload({"owner_user_id": "42", "user_id": "alice"}, run_id="run-1", user_email=None)
  assert identity["owner_user_id"] == "42"


def test_a_parse_error_names_the_field_and_type_never_the_value() -> None:
  with pytest.raises(AutonomousRunStoreSchemaError) as raised:
    parse_run_identity(["secret-value"], field="user_slug")
  assert "user_slug" in str(raised.value) and "list" in str(raised.value)
  assert "secret-value" not in str(raised.value)
