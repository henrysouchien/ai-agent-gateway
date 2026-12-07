from __future__ import annotations

from .model_bound_wire import serialize_model_bound_result


def _model_bound_string_chars(text: str) -> int:
  """Characters ``text`` adds inside a model-bound JSON string, quotes excluded."""

  return len(serialize_model_bound_result(text)) - 2


def json_bounded_text_prefix(value: str, *, max_wire_chars: int) -> str:
  """Return the longest prefix whose model-bound JSON string body fits.

  The measure is ``serialize_model_bound_result``, the serialization the
  model-bound tool-result cap is defined over: ASCII-escaped JSON, where a
  BMP non-ASCII character becomes ``\\uXXXX`` (6 characters) and an astral one
  a surrogate pair (12). The prefix is cut on the source text, so neither a
  character nor its escape is ever split, and ``len(result)`` is the code-point
  count a caller's ``after_char`` cursor advances by.
  """

  if type(value) is not str:
    raise TypeError("paged text must be exact text")
  if type(max_wire_chars) is not int or max_wire_chars < 1:
    raise ValueError("max_wire_chars must be a positive integer")
  # Every character escapes on its own to at least one wire character, so the
  # serialized length strictly increases with the prefix and the answer holds
  # at most ``max_wire_chars`` characters.
  low = 0
  high = min(len(value), max_wire_chars)
  while low < high:
    middle = (low + high + 1) // 2
    if _model_bound_string_chars(value[:middle]) <= max_wire_chars:
      low = middle
    else:
      high = middle - 1
  return value[:low]


__all__ = ["json_bounded_text_prefix"]
