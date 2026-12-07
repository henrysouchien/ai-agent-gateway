from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union


def prepend_system_prompt_preamble(
  system_prompt: Optional[Union[str, List[Tuple[str, bool]]]],
  preamble: str,
) -> Union[str, List[Tuple[str, bool]]]:
  if isinstance(system_prompt, list):
    return [(preamble, False)] + list(system_prompt)
  if system_prompt:
    return f"{preamble}\n\n{system_prompt}"
  return preamble


def last_user_message(request_messages: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
  for msg in reversed(request_messages):
    if msg.get("role") == "user":
      return dict(msg)
  return None
