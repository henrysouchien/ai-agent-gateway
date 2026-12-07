from __future__ import annotations

import json
from typing import Any, Dict

from ..runner import ToolResultContext
from ..tool_dispatch_declarations import canonical_dispatch_tool_name


def _load_result_payload(content: Any) -> Dict[str, Any] | None:
  if not isinstance(content, str):
    return None
  try:
    parsed = json.loads(content)
  except Exception:
    return None
  return parsed if isinstance(parsed, dict) else None


def strip_code_execute_base64_content(content: str) -> str:
  """The model-visible form of one serialized `code_execute` result.

  Image bytes become `[image: <name>]` placeholders. Native `computations`,
  `sources`, `nested_calls`, published `derived` rows, declared `figures`
  (and `figures_more`) and the `stdout_tail`/`stderr_tail` duplicates of the
  single stdout/stderr copy are dropped: they stay on the host's cell record,
  and the citation hook's text block carries what of them the model reads.
  Empty `displays`/`images` and a null `error` are dropped too; `spill` refs
  are kept. Content that is not a result object is returned unchanged. A
  foreground cell's result entry and a background cell's job result both pass
  through here.
  """
  result = _load_result_payload(content)
  if result is None:
    return content

  updated = False
  for key in (
    "computations", "sources", "_source_raw_items", "nested_calls", "derived", "figures", "figures_more",
    "typed_copies", "stdout_tail", "stderr_tail", "kernel_locals",
  ):
    if key in result:
      result.pop(key, None)
      updated = True
  for key in ("displays", "images"):
    if key in result and result[key] == []:
      result.pop(key, None)
      updated = True
  if "error" in result and result["error"] is None:
    result.pop("error", None)
    updated = True
  displays = result.get("displays")
  if isinstance(displays, list):
    for index, bundle in enumerate(displays):
      if not isinstance(bundle, dict):
        continue
      for mime in tuple(bundle):
        if mime.startswith("image/") and mime != "image/svg+xml":
          bundle[mime] = f"[image: display_{index + 1}]"
          updated = True

  images = result.get("images")
  if isinstance(images, list):
    sanitized_images = []
    for image in images:
      if not isinstance(image, dict):
        sanitized_images.append(image)
        continue
      next_image = dict(image)
      if "data_base64" in next_image:
        filename = str(next_image.get("filename") or "image")
        next_image["data_base64"] = f"[image: {filename}]"
        updated = True
      sanitized_images.append(next_image)
    result["images"] = sanitized_images

  if not updated:
    return content
  return json.dumps(result, default=str)


def strip_code_execute_base64_hook(ctx: ToolResultContext) -> None:
  """Sanitize model-visible code-execution results.

  Use this in `on_tool_result` pipelines when you want tool results to stay
  readable in logs or downstream model messages.
  """
  if (
    canonical_dispatch_tool_name(ctx.tool_name) != "code_execute"
    or ctx.result_entry is None
    or ctx.error is not None
  ):
    return
  content = ctx.result_entry.get("content")
  if not isinstance(content, str):
    return
  stripped = strip_code_execute_base64_content(content)
  if stripped is not content:
    ctx.result_entry["content"] = stripped
