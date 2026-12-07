from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_DATA_GOT_DETAILS_ENTRY_LIMIT = 5
_DATA_GOT_DETAILS_CHAR_LIMIT = 500


def classify_semantic_tool_error(result: Any) -> dict[str, Any] | None:
  if not isinstance(result, dict):
    return None

  if result.get("success") is False:
    return {
      "code": "tool_success_false",
      "message": _semantic_error_message(result, "Tool result reported success=false"),
      "source": "success",
      "success": False,
    }

  status = result.get("status")
  if isinstance(status, str) and status.strip().lower() == "error":
    empty_detail = not status_error_has_detail(result)
    payload: dict[str, Any] = {
      "code": "tool_status_error",
      "message": _semantic_error_message(
        result,
        "Tool result reported status=error without error detail"
        if empty_detail
        else "Tool result reported status=error",
      ),
      "source": "status",
      "status": status,
    }
    nested_code = _nested_error_code(result)
    if nested_code:
      payload["sub_code"] = nested_code
    elif empty_detail:
      payload["sub_code"] = "empty_error_detail"
    owner_data = _owner_error_data(result)
    if owner_data is not None:
      payload["data"] = owner_data
    retryable = result.get("retryable")
    if not isinstance(retryable, bool) and isinstance(result.get("error"), Mapping):
      nested_retryable = result["error"].get("retryable")
      if isinstance(nested_retryable, bool):
        retryable = nested_retryable
    if isinstance(retryable, bool):
      payload["retryable"] = retryable
    return payload

  # `status: unavailable` beside a typed `error_type` is the owner's refusal to
  # answer (Risk's TransactionProviderUnavailableError.to_payload), the failure
  # its REST route returns as 503. An `unavailable` read with no typed refusal is
  # an answer about a section (`reason`), not a failed call.
  error_type = result.get("error_type")
  if (
    isinstance(status, str)
    and status.strip().lower() == "unavailable"
    and isinstance(error_type, str)
    and error_type.strip()
  ):
    semantic: dict[str, Any] = {
      "code": "tool_status_unavailable",
      "message": _semantic_error_message(result, "Tool result reported status=unavailable"),
      "source": "status",
      "status": status,
      "sub_code": error_type.strip(),
    }
    retry_after_seconds = result.get("retry_after_seconds")
    if isinstance(retry_after_seconds, int) and not isinstance(retry_after_seconds, bool):
      semantic["retry_after_seconds"] = retry_after_seconds
    return semantic

  return None


def _owner_error_data(result: dict[str, Any]) -> dict[str, Any] | None:
  """The owner's typed repair facts (`reason`, `got`, `fix`, `example`, `next_call`).

  A refusal carries them in `error.data`, in an FMS envelope's `fms_error.data`
  (Risk's research adapter returns the FMS refusal there, beside an `error` that is
  only a string), or in the result's own `data`. They travel on the classified
  error as they are, so a consumer reads the owner's fields instead of text folded
  into `message`.
  """
  for holder in (result.get("error"), result.get("fms_error"), result):
    if isinstance(holder, dict):
      data = holder.get("data")
      if isinstance(data, dict) and data:
        return dict(data)
  return None


def _semantic_error_message(result: dict[str, Any], fallback: str) -> str:
  message = _base_semantic_error_message(result, fallback)
  validation_summary = _validation_errors_summary(result)
  nested = result.get("error")
  if not validation_summary and isinstance(nested, dict):
    validation_summary = _validation_errors_summary(nested)
  if validation_summary and "validation_errors:" not in message:
    message = f"{message}; {validation_summary}"
  return message


def _base_semantic_error_message(result: dict[str, Any], fallback: str) -> str:
  nested = result.get("error")
  if isinstance(nested, dict):
    for key in ("message", "detail", "reason"):
      value = nested.get(key)
      if isinstance(value, str) and value.strip():
        return value.strip()
  elif isinstance(nested, str) and nested.strip():
    return nested.strip()

  for key in ("message", "error_message", "detail", "reason"):
    value = result.get(key)
    if isinstance(value, str) and value.strip():
      return value.strip()

  return fallback


def status_error_has_detail(result: dict[str, Any]) -> bool:
  nested = result.get("error")
  if isinstance(nested, dict):
    if _nested_error_code(result) or _base_semantic_error_message({"error": nested}, "") or _validation_errors_summary(nested):
      return True
  elif isinstance(nested, str):
    if nested.strip():
      return True
  elif nested not in (None, "", {}, []):
    return True

  for key in ("message", "error_message", "detail", "reason", "code", "sub_code", "error_code", "error_type", "type"):
    value = result.get(key)
    if isinstance(value, str) and value.strip():
      return True
    if value not in (None, "", {}, []):
      return True

  return bool(_validation_errors_summary(result))


def _format_validation_error(error: Any) -> str:
  if not isinstance(error, dict):
    return str(error).strip()

  loc = error.get("loc")
  if isinstance(loc, (list, tuple)):
    location = ".".join(str(part) for part in loc if str(part))
  elif loc is not None:
    location = str(loc)
  else:
    location = ""

  message = ""
  for key in ("msg", "message", "reason", "detail"):
    value = error.get(key)
    if isinstance(value, str) and value.strip():
      message = value.strip()
      break
  if not message:
    ctx = error.get("ctx")
    if isinstance(ctx, dict):
      ctx_error = ctx.get("error")
      if ctx_error is not None:
        message = str(ctx_error).strip()
  if not message:
    error_type = error.get("type")
    message = str(error_type).strip() if error_type is not None else "validation error"

  return f"{location}: {message}" if location else message


def _data_got_details_summary(result: dict[str, Any]) -> str:
  data = result.get("data")
  if not isinstance(data, dict):
    return ""
  raw_details = data.get("got")
  if not isinstance(raw_details, list) or not raw_details:
    return ""

  formatted = [
    text
    for detail in raw_details[:_DATA_GOT_DETAILS_ENTRY_LIMIT]
    if (text := _format_validation_error(detail))
  ]
  if not formatted:
    return ""

  summary = "details=" + "; ".join(formatted)
  remaining = len(raw_details) - _DATA_GOT_DETAILS_ENTRY_LIMIT
  if remaining > 0:
    summary += f"; ... (+{remaining} more)"
  if len(summary) > _DATA_GOT_DETAILS_CHAR_LIMIT:
    summary = summary[: _DATA_GOT_DETAILS_CHAR_LIMIT - 3].rstrip() + "..."
  return summary


def _validation_errors_summary(result: dict[str, Any]) -> str:
  raw_errors = result.get("validation_errors")
  if not isinstance(raw_errors, list) or not raw_errors:
    raw_errors = result.get("errors")
  if not isinstance(raw_errors, list) or not raw_errors:
    return _data_got_details_summary(result)

  limit = 4
  formatted = [
    text
    for error in raw_errors[:limit]
    if (text := _format_validation_error(error))
  ]
  if not formatted:
    return ""
  remaining = len(raw_errors) - limit
  if remaining > 0:
    formatted.append(f"+{remaining} more")

  summary = "validation_errors: " + "; ".join(formatted)
  required_fields = result.get("required_fields")
  if isinstance(required_fields, list) and required_fields:
    fields = ", ".join(str(field) for field in required_fields if str(field))
    if fields:
      summary += f"; required_fields: {fields}"
  if len(summary) > 800:
    summary = summary[:797].rstrip() + "..."
  return summary


def _nested_error_code(result: dict[str, Any]) -> str:
  nested = result.get("error")
  if isinstance(nested, dict):
    for key in ("code", "sub_code", "error_code", "error_type", "type"):
      value = nested.get(key)
      if value is not None and str(value).strip():
        return str(value).strip()
  for key in ("code", "sub_code", "error_code", "error_type", "type"):
    value = result.get(key)
    if value is not None and str(value).strip():
      return str(value).strip()
  return ""
