from __future__ import annotations


MAX_NOTIFICATIONS_PER_TURN = 5

MAX_TOKENS_NUDGE = (
  "[System: Your previous response was cut off at the output-token limit, and "
  "any partial tool call in it was discarded. Continue the task: if you were "
  "making a tool call, re-issue that call complete, with every section and field "
  "you decided on, as the first thing in your response. Do not restate prior "
  "reasoning.]"
)

# The user turn the runner adds when a restored transcript ends on an assistant
# turn with no pending tool call (a non-max_tokens stop).
CONTINUE_NUDGE = "Continue from where you left off."


__all__ = [
  "CONTINUE_NUDGE",
  "MAX_NOTIFICATIONS_PER_TURN",
  "MAX_TOKENS_NUDGE",
]
