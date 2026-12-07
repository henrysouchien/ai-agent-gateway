from __future__ import annotations

import pytest

from agent_gateway.model_bound_wire import serialize_model_bound_result
from agent_gateway.text_paging import json_bounded_text_prefix


def _wire_chars(text: str) -> int:
  return len(serialize_model_bound_result(text)) - 2


def _pages(text: str, max_wire_chars: int) -> list[str]:
  pages: list[str] = []
  after_char = 0
  while after_char < len(text):
    page = json_bounded_text_prefix(
      text[after_char:],
      max_wire_chars=max_wire_chars,
    )
    assert page
    pages.append(page)
    after_char += len(page)
  return pages


@pytest.mark.parametrize(
  ("text", "page_chars"),
  [
    pytest.param("漢字" * 20_000, 4_000, id="cjk"),
    pytest.param("🙂🚀" * 20_000, 2_000, id="emoji"),
  ],
)
def test_non_ascii_page_is_bounded_by_escaped_wire_characters(
  text: str,
  page_chars: int,
) -> None:
  page = json_bounded_text_prefix(text, max_wire_chars=24_000)

  assert len(page) == page_chars
  assert _wire_chars(page) == 24_000


@pytest.mark.parametrize(
  "text",
  [
    pytest.param("漢字仮名" * 9_001, id="cjk"),
    pytest.param("🙂🚀🧮" * 7_001, id="emoji"),
    pytest.param(
      ("alpha🙂 漢字 café \"q\" \\ \n\t\x01\x7f — 𐍈" * 3_001) + "end",
      id="mixed",
    ),
  ],
)
def test_pages_fit_the_bound_and_reassemble_exactly(text: str) -> None:
  max_wire_chars = 24_000
  pages = _pages(text, max_wire_chars)

  assert "".join(pages) == text
  assert len(pages) > 1
  for index, page in enumerate(pages):
    assert _wire_chars(page) <= max_wire_chars
    if index < len(pages) - 1:
      following = text[sum(len(item) for item in pages[: index + 1])]
      assert _wire_chars(page + following) > max_wire_chars


def test_astral_character_is_never_split_from_its_surrogate_pair() -> None:
  assert json_bounded_text_prefix("🙂🙂", max_wire_chars=11) == ""
  assert json_bounded_text_prefix("🙂🙂", max_wire_chars=12) == "🙂"
  assert json_bounded_text_prefix("a漢", max_wire_chars=6) == "a"
  assert json_bounded_text_prefix("a漢", max_wire_chars=7) == "a漢"


def test_ascii_paging_is_unchanged() -> None:
  text = 'plain "quoted" back\\slash\nline\ttab\x01ctl ' * 3
  expected = {
    1: 1, 5: 5, 7: 6, 8: 7, 9: 8, 20: 18, 21: 19, 22: 19, 23: 20,
    30: 26, 31: 27, 32: 28, 100: 80,
  }

  for max_wire_chars, prefix_chars in expected.items():
    page = json_bounded_text_prefix(text, max_wire_chars=max_wire_chars)
    assert page == text[:prefix_chars]
  assert json_bounded_text_prefix("x" * 50, max_wire_chars=24_000) == "x" * 50


def test_delete_control_counts_at_its_escaped_size() -> None:
  assert json_bounded_text_prefix("\x7fa", max_wire_chars=5) == ""
  assert json_bounded_text_prefix("\x7fa", max_wire_chars=6) == "\x7f"


@pytest.mark.parametrize("max_wire_chars", [0, -1, True, 2.0])
def test_bound_must_be_a_positive_integer(max_wire_chars: object) -> None:
  with pytest.raises(ValueError, match="max_wire_chars must be a positive integer"):
    json_bounded_text_prefix("text", max_wire_chars=max_wire_chars)  # type: ignore[arg-type]


def test_paged_value_must_be_exact_text() -> None:
  with pytest.raises(TypeError, match="paged text must be exact text"):
    json_bounded_text_prefix(b"text", max_wire_chars=10)  # type: ignore[arg-type]
