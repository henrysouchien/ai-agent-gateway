"""Ordinary chat text never trips the body bearer-token check; a pasted token still does."""
from __future__ import annotations

import base64
import json

import pytest
from pydantic import ValidationError

from agent_gateway import server_models
from agent_gateway.server_models import ChatRequest


def _chat_request(history_text: str) -> ChatRequest:
  return ChatRequest.model_validate({
    "messages": [
      {"role": "user", "content": "How big should my emergency fund be?"},
      {"role": "assistant", "content": history_text},
      {"role": "user", "content": "Yes please"},
    ]
  })


def _commercial_token() -> str:
  issuer = next(iter(server_models._COMMERCIAL_TOKEN_ISSUERS))
  payload = base64.urlsafe_b64encode(json.dumps({"iss": issuer}).encode()).decode().rstrip("=")
  return f"eyJhbGciOiJIUzI1NiJ9.{payload}.c2lnbmF0dXJl"


def test_two_periods_around_non_ascii_text_is_not_a_token() -> None:
  # Seen live: one such reply in a conversation's history failed every later turn with 422
  # "string argument should contain only ASCII characters".
  text = "That target is not meaningful. Set it to 3–6 months of real expenses instead. Want me to?"
  assert _chat_request(text).messages[1].content == text


def test_prose_with_dotted_words_is_not_a_token() -> None:
  text = "See e.g. the 3.5.1 release notes at docs.example.com/a.b.c. Also i.e. v1.2.3, then www.x.y.z."
  assert _chat_request(text).messages[1].content == text


@pytest.mark.parametrize(
  "text",
  [
    "{token}",
    "{token} and here is what I want to know. Can you help? Thanks.",
    "My key is {token}. What next?",
    "Earlier text.\n{token}\nMore text. Even more.",
  ],
)
def test_a_token_in_the_body_is_refused_alone_or_inside_prose(text: str) -> None:
  with pytest.raises(ValidationError, match="commercial bearer material"):
    _chat_request(text.format(token=_commercial_token()))
