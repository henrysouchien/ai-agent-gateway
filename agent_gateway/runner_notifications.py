from __future__ import annotations

from typing import Any, List, Optional, Tuple, Union

from .child_result_trust import UNTRUSTED_CHILD_RESULTS_POLICY


def notification_delivery_set(
  notification_queue: Any,
  *,
  max_count: int,
) -> Tuple[Any, ...]:
  """Return exactly the notification objects the reminder will render.

  Same guard and same ``peek`` bound as ``build_notification_reminder``:
  this is the delivered set for one provider request, recorded at build
  time and acked at that request's response boundary (A-M7).
  """
  return tuple(
    notification_queue.peek(max_count=max_count)
    if notification_queue.pending_count > 0
    else []
  )


def build_child_trust_policy() -> str:
  """The standing child-result trust policy: the same bytes on every request."""
  return "\n".join((
    '<untrusted-child-results trust="untrusted-data">',
    f"  <handling-policy>{UNTRUSTED_CHILD_RESULTS_POLICY}</handling-policy>",
    "</untrusted-child-results>",
  ))


def build_notification_reminder(notification_queue: Any, *, max_count: int) -> str:
  """Return the queued notifications as untrusted data; "" when none is queued."""
  if notification_queue.pending_count <= 0:
    return ""
  notifications = notification_queue.peek(max_count=max_count)
  parts = [
    '<untrusted-child-results trust="untrusted-data">',
    *(notification.format_xml() for notification in notifications),
  ]
  remaining = notification_queue.pending_count - len(notifications)
  if remaining > 0:
    parts.append(f"[{remaining} more task notification(s) pending]")
  parts.append("</untrusted-child-results>")
  return "\n".join(parts)


def consume_notifications(notification_queue: Any, *, max_count: int) -> int:
  """Drain up to max_count notifications. Returns count consumed."""
  return len(notification_queue.drain(max_count=max_count))


def inject_system_prompt_reminder(
  system_prompt: Optional[Union[str, List[Tuple[str, bool]]]],
  reminder: str,
) -> Optional[Union[str, List[Tuple[str, bool]]]]:
  if not reminder:
    return system_prompt
  if isinstance(system_prompt, list):
    return [*system_prompt, (reminder, False)]
  base = system_prompt or ""
  if base:
    return f"{base}\n\n{reminder}"
  return reminder
