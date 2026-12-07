import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway.runner_prompt_rules import (  # noqa: E402
  last_user_message,
  prepend_system_prompt_preamble,
)


def test_prepend_system_prompt_preamble_handles_string_list_and_missing_values() -> None:
  blocks = [("static", True), ("dynamic", False)]

  assert prepend_system_prompt_preamble("base", "coord") == "coord\n\nbase"
  assert prepend_system_prompt_preamble("", "coord") == "coord"
  assert prepend_system_prompt_preamble(None, "coord") == "coord"
  assert prepend_system_prompt_preamble(blocks, "coord") == [
    ("coord", False),
    ("static", True),
    ("dynamic", False),
  ]
  assert blocks == [("static", True), ("dynamic", False)]


def test_last_user_message_returns_copy_of_latest_user_message() -> None:
  latest_user = {"role": "user", "content": "latest", "metadata": {"id": "u2"}}
  messages = [
    {"role": "system", "content": "setup"},
    {"role": "user", "content": "earlier"},
    {"role": "assistant", "content": "reply"},
    latest_user,
  ]

  result = last_user_message(messages)

  assert result == latest_user
  assert result is not latest_user
  assert result is not None
  result["content"] = "changed"
  assert latest_user["content"] == "latest"


def test_last_user_message_returns_none_without_user_message() -> None:
  messages = [
    {"role": "system", "content": "setup"},
    {"role": "assistant", "content": "reply"},
  ]

  assert last_user_message(messages) is None
