"""A user's tool settings: the store the tool-settings route asks, and its errors.

The design is ``docs/design/tool-availability-settings-one-owner-2026-11-11.md``
(*The settings*, "Where they are kept"). A user's settings are one rules
document per tenant, held as the ``tool_availability.ToolRulesDocument`` it
parses to. The application owns where it is kept and passes
``GatewayServerConfig.tool_settings_store_for``; the gateway owns the
interface, the typed errors and the parse of a stored value. It is not the
approval store and nothing in it holds an effect back: a tool setting is never
a safety control.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any, NoReturn, Protocol

from .tool_availability import ToolRulesDocument, ToolRulesError, parse_tool_rules_document


TOOL_SETTINGS_REPAIR = (
  "`hank control tool-settings-reset` (DELETE /control/tool-settings) discards the "
  "stored settings and returns to the product defaults; `hank control "
  "tool-settings-set FILE` (PUT /control/tool-settings) then writes new settings"
)


class ToolSettingsUnreadable(RuntimeError):
  """The stored value does not parse; it is left as it is until the user resets it."""

  def __init__(self, source: str, where: str, problem: str) -> None:
    super().__init__(f"{source}: {where}: {problem}; {TOOL_SETTINGS_REPAIR}")
    self.source = source
    self.where = where
    self.problem = problem
    self.repair = TOOL_SETTINGS_REPAIR


class ToolSettingsStoreUnavailable(RuntimeError):
  """The store could not be read or written; a write that raises this changed nothing."""

  def __init__(self, source: str, problem: str) -> None:
    super().__init__(f"{source}: unavailable: {problem}")
    self.source = source
    self.problem = problem


class ToolSettingsStore(Protocol):
  """One tenant's tool settings, as the route asks for them."""

  def read_tool_settings(self) -> ToolRulesDocument:
    """The stored settings, or the empty document when there are none.

    Raises ``ToolSettingsUnreadable`` or ``ToolSettingsStoreUnavailable``.
    """
    ...

  def replace_tool_settings(self, document: object) -> ToolRulesDocument:
    """Replace the whole document once ``accept_tool_settings`` accepts it.

    Returns after the change is durable. Raises ``ToolRulesError`` for a refused
    document, ``ToolSettingsUnreadable`` when the stored value does not parse
    (it is not replaced) and ``ToolSettingsStoreUnavailable``.
    """
    ...

  def reset_tool_settings(self) -> None:
    """Remove the stored value, readable or not; returns after that is durable."""
    ...


ToolSettingsStoreFor = Callable[[str], ToolSettingsStore]
"""The application's store for one tenant, named by its parsed storage id."""


def empty_tool_settings_document() -> dict[str, Any]:
  """The document a user with no stored settings has: no rules of their own."""
  return ToolRulesDocument().to_json()


def decode_tool_settings_json(raw: bytes | str, *, source: str) -> object:
  """Decode one JSON document, refusing text a reader could take two ways."""

  def _refuse(problem: str) -> NoReturn:
    raise ToolRulesError(source, "document", problem)

  def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    seen: set[str] = set()
    for key, _value in pairs:
      if key in seen:
        _refuse(f"duplicate key {key!r}")
      seen.add(key)
    return dict(pairs)

  if isinstance(raw, bytes):
    try:
      raw = raw.decode("utf-8")
    except UnicodeDecodeError:
      _refuse("must be UTF-8 JSON")
  try:
    return json.loads(
      raw,
      object_pairs_hook=_unique_keys,
      parse_constant=lambda constant: _refuse(f"non-finite number {constant}"),
    )
  except json.JSONDecodeError as exc:
    _refuse(f"is not JSON: {exc.msg} at line {exc.lineno} column {exc.colno}")


def _unstorable_string_at(value: object, where: str) -> str | None:
  """The place of the first string in ``value`` that UTF-8 cannot hold, if any."""
  if isinstance(value, str):
    try:
      value.encode("utf-8")
    except UnicodeEncodeError:
      return where
    return None
  if isinstance(value, Mapping):
    for key, item in value.items():
      if _unstorable_string_at(key, where) is not None:
        return where
      found = _unstorable_string_at(item, f"{where}.{key}" if where else str(key))
      if found is not None:
        return found
  elif isinstance(value, list):
    for index, item in enumerate(value):
      found = _unstorable_string_at(item, f"{where}[{index}]")
      if found is not None:
        return found
  return None


def accept_tool_settings(document: object) -> ToolRulesDocument:
  """A submitted document as settings, or ``ToolRulesError`` with the finding."""
  source = "submitted tool settings"
  unstorable = _unstorable_string_at(document, "")
  if unstorable is not None:
    raise ToolRulesError(source, unstorable or "document", "holds text that cannot be stored (not valid Unicode)")
  return parse_tool_rules_document(document, source=source)


def parse_stored_tool_settings(text: str, *, source: str) -> ToolRulesDocument:
  """A stored document as settings, or ``ToolSettingsUnreadable`` naming ``source``."""
  try:
    return parse_tool_rules_document(decode_tool_settings_json(text, source=source), source=source)
  except ToolRulesError as exc:
    raise ToolSettingsUnreadable(source, exc.where, exc.problem) from exc


__all__ = [
  "TOOL_SETTINGS_REPAIR",
  "ToolSettingsStore",
  "ToolSettingsStoreFor",
  "ToolSettingsStoreUnavailable",
  "ToolSettingsUnreadable",
  "accept_tool_settings",
  "decode_tool_settings_json",
  "empty_tool_settings_document",
  "parse_stored_tool_settings",
]
