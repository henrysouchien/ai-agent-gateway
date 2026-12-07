from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Literal

# Nested host/MCP calls default to unbounded wait (matching top-level MCP's
# read_timeout_seconds=None). Pure Python compute loops remain bounded by
# CodeExecutionConfig.default_timeout_ms (30s). A caller or config can still
# supply an explicit positive host_wait_ms / timeout_ms / timeout bound.
DEFAULT_CALL_HOST_WAIT_MS: int | None = None


def configured_host_wait_ms(configured: int | None) -> int | None:
  """A positive configured cell default, or None when unbounded default applies.

  ``0`` and a negative value are not bounds. A caller-supplied non-positive
  operand is refused at the `code_execute` input parse, not replaced here.
  """
  if isinstance(configured, bool) or not isinstance(configured, int) or configured < 1:
    return None
  return configured


def effective_default_host_wait_ms(configured: int | None) -> int | None:
  """The bound the tool description states: positive int, or None (unbounded). Never ``0``."""
  resolved = configured_host_wait_ms(configured)
  return resolved if resolved is not None else DEFAULT_CALL_HOST_WAIT_MS


@dataclass
class CodeExecutionConfig:
  """Configuration for built-in code execution.

  Fields are grouped into kernel placement, script preamble generation,
  environment preparation, working-directory management, output limits, and tool
  description customization.
  """

  # Placement of the session's one Python kernel: "local" runs it on the host,
  # "docker" runs the same kernel in a container. `readonly_mounts` are host
  # directories mounted read-only at the same absolute path in the container.
  placement: Literal["local", "docker"] = "local"
  docker_image: str = ""
  readonly_mounts: tuple[str, ...] = ()

  # Preamble
  preamble_suffix: str = ""

  # Environment
  extra_env: Dict[str, str] | None = None
  prepare_env: Callable[[Dict[str, str]], Dict[str, str]] | None = None

  # Work directory
  work_dir_root: str | None = None
  work_dir_prefix: str = "code_exec_"

  # Limits
  max_output_bytes: int = 100 * 1024
  max_images: int = 5
  max_image_base64_bytes: int = 500 * 1024
  default_timeout_ms: int = 30_000
  # Each nested host/MCP call's wall bound when its own input declares none.
  # None, ``0`` and a negative value are not bounds: the call owner applies
  # `DEFAULT_CALL_HOST_WAIT_MS` (`effective_default_host_wait_ms`). A
  # caller-supplied non-positive `host_wait_ms` is refused at input parse.
  # Recorded beside the measured host wait on a result. It never counts
  # against `default_timeout_ms`, which bounds compute only.
  default_host_wait_ms: int | None = None
  # Bounds the interpreter's boot: the cell frame's write to the runner's
  # `started` frame, outside `default_timeout_ms`. A session's first cell waits
  # on the interpreter importing; on a host at load ~90 that took 1.3-6.2 s
  # (median 3.8 s), so 60 s is ~10x the worst observed. A boot that outlasts it
  # fails as `kernel_boot_failed`, not as a timeout.
  kernel_boot_timeout_ms: int = 60_000

  # Tool schema
  tool_description_suffix: str = ""
