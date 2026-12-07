from __future__ import annotations

import asyncio
import json as json_mod
import os
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional
from weakref import WeakValueDictionary

from .agent_session_log import _atomic_write_sidecar
from .events import event_to_dict
from .product_config import gateway_product_id
from .session import GatewaySession, SessionStream
from .session_recap import compute_recap, compute_recap_from_events
from .secret_boundary import sanitize_tool_event
from .server_models import _SIDECAR_SLUG_RE


_TRANSCRIPT_SESSION_LOCKS: WeakValueDictionary[tuple[int, str, str], asyncio.Lock] = WeakValueDictionary()


def _session_transcript_lock(transcript_dir: Optional[Path], session_id: str) -> asyncio.Lock:
  loop = asyncio.get_running_loop()
  key = (id(loop), "" if transcript_dir is None else str(transcript_dir), session_id)
  lock = _TRANSCRIPT_SESSION_LOCKS.get(key)
  if lock is None:
    lock = asyncio.Lock()
    _TRANSCRIPT_SESSION_LOCKS[key] = lock
  return lock


_OPENAI_REPLAY_ONLY_KEYS = frozenset({
  "signature",
  "thinkingSignature",
  "textSignature",
  "encrypted_content",
  "openai_history_version",
})


def _log_safe_openai_history(value: Any) -> Any:
  """Remove replay-only OpenAI state before transcript or recap processing."""
  if isinstance(value, dict):
    return {
      key: _log_safe_openai_history(item)
      for key, item in value.items()
      if key not in _OPENAI_REPLAY_ONLY_KEYS
    }
  if isinstance(value, list):
    return [_log_safe_openai_history(item) for item in value]
  return value


def _now_iso() -> str:
  return datetime.now(UTC).isoformat()


def _sidecar_slug(value: str | None) -> str | None:
  if value is None:
    return None
  slug = _SIDECAR_SLUG_RE.sub("-", str(value).strip().lower().replace("_", "-")).strip("-")[:64]
  return slug or None


def _maybe_write_chat_log_meta(
  transcript_dir: Path,
  session_id: str,
  *,
  user_id: str | None,
  channel: str | None,
  atomic_write_sidecar: Callable[[Path, Dict[str, Any]], None] = _atomic_write_sidecar,
  now_iso: Callable[[], str] = _now_iso,
  product_id_resolver: Callable[[], str | None] = gateway_product_id,
  sidecar_slug: Callable[[str | None], str | None] = _sidecar_slug,
) -> None:
  meta_path = transcript_dir / f"{session_id}.meta.json"
  if meta_path.exists():
    try:
      now = time.time()
      os.utime(meta_path, (now, now))
    except OSError:
      pass
    return
  atomic_write_sidecar(
    meta_path,
    {
      "schema_version": 1,
      "agent_session_id": session_id,
      "agent_id": None,
      "user_id": user_id,
      "product_id": product_id_resolver() or None,
      "file_kind": None,
      "channel": sidecar_slug(channel),
      "profile": None,
      "created_at": now_iso(),
    },
  )


def _serialize_transcript_entry(entry: Mapping[str, Any], *, ts: float | None = None) -> str:
  # Sanitize at WRITE time, not only on the read path: replay-only OpenAI state
  # (encrypted_content, text/thinking signatures, history version) must never be
  # persisted to GATEWAY_LOG_DIR at all. Sanitizing only when transcripts are read
  # back for recaps is too late -- the ciphertext is already on disk, which is the
  # disclosure D17 forbids.
  payload = sanitize_tool_event(
    _log_safe_openai_history(dict(entry)),
    sink="chat_transcript",
  )
  payload["ts"] = time.time() if ts is None else ts
  return json_mod.dumps(payload, default=str) + "\n"


_TRANSCRIPT_YIELD_CHUNK = 128
_TRANSCRIPT_YIELD_SLEEP_S = 0.0002


def _write_transcript_batch(
  transcript_dir: Optional[Path],
  session_id: str,
  entries: Sequence[Mapping[str, Any]],
  *,
  user_id: str | None = None,
  channel: str | None = None,
  write_chat_log_meta: Callable[..., None] = _maybe_write_chat_log_meta,
  warn: Callable[..., None] | None = None,
) -> bool:
  if transcript_dir is None:
    return False
  if not entries:
    return True
  try:
    write_chat_log_meta(transcript_dir, session_id, user_id=user_id, channel=channel)
  except Exception:
    if warn is not None:
      warn("Chat log sidecar write failed for %s (telemetry-only)", session_id, exc_info=True)
  path = transcript_dir / f"{session_id}.jsonl"
  total = len(entries)
  try:
    with open(path, "a", encoding="utf-8") as handle:
      for start in range(0, total, _TRANSCRIPT_YIELD_CHUNK):
        batch_slice = entries[start : start + _TRANSCRIPT_YIELD_CHUNK]
        chunk_text = "".join(_serialize_transcript_entry(entry) for entry in batch_slice)
        handle.write(chunk_text)
        if start + _TRANSCRIPT_YIELD_CHUNK < total:
          time.sleep(_TRANSCRIPT_YIELD_SLEEP_S)
  except Exception:
    return False
  try:
    meta_path = transcript_dir / f"{session_id}.meta.json"
    if meta_path.exists():
      transcript_mtime = path.stat().st_mtime
      os.utime(meta_path, (transcript_mtime, transcript_mtime))
  except OSError:
    pass
  return True


def _write_transcript(
  transcript_dir: Optional[Path],
  session_id: str,
  entry: Dict[str, Any],
  *,
  user_id: str | None = None,
  channel: str | None = None,
  write_chat_log_meta: Callable[..., None] = _maybe_write_chat_log_meta,
  warn: Callable[..., None] | None = None,
) -> bool:
  return _write_transcript_batch(
    transcript_dir,
    session_id,
    (entry,),
    user_id=user_id,
    channel=channel,
    write_chat_log_meta=write_chat_log_meta,
    warn=warn,
  )


async def _write_transcript_async(
  transcript_dir: Optional[Path],
  session_id: str,
  entry: Dict[str, Any],
  *,
  user_id: str | None = None,
  channel: str | None = None,
  write_transcript: Callable[..., Any] | None = None,
  write_chat_log_meta: Callable[..., None] = _maybe_write_chat_log_meta,
  warn: Callable[..., None] | None = None,
) -> bool:
  if transcript_dir is None and write_transcript is None:
    return False
  lock = _session_transcript_lock(transcript_dir, session_id)
  async with lock:
    if write_transcript is not None:
      written = await asyncio.to_thread(
        write_transcript,
        transcript_dir,
        session_id,
        entry,
        user_id=user_id,
        channel=channel,
      )
      return written is not False
    return await asyncio.to_thread(
      _write_transcript_batch,
      transcript_dir,
      session_id,
      (entry,),
      user_id=user_id,
      channel=channel,
      write_chat_log_meta=write_chat_log_meta,
      warn=warn,
    )


def _write_turn_transcript_entry(
  active_turn: SessionStream,
  seq: int,
  event: Dict[str, Any],
  *,
  transcript_dir: Optional[Path],
  session_id: str,
  user_id: str | None,
  channel: str | None,
  write_transcript: Callable[..., Any],
) -> bool:
  """Append one turn-log entry to the session transcript, once per ``seq``.

  The one writer for a turn's log entries: a live stream subscriber writes each
  entry as it sends it, and the turn's close writes whatever no subscriber sent
  — the tail a client that stopped reading at the terminal never saw.
  Acknowledges ``seq`` only when the append succeeded (or was handled by a
  legacy void writer), so a transient I/O failure can be retried at close or
  included by cumulative recap.
  """
  if seq in active_turn.transcript_written_seqs:
    return True
  written = write_transcript(
    transcript_dir,
    session_id,
    event,
    user_id=user_id,
    channel=channel,
  )
  if written is False:
    return False
  active_turn.transcript_written_seqs.add(seq)
  return True


async def _write_turn_transcript_entries_async(
  active_turn: SessionStream,
  seq_events: Sequence[tuple[int, Dict[str, Any]]],
  *,
  transcript_dir: Optional[Path],
  session_id: str,
  user_id: str | None,
  channel: str | None,
  write_transcript: Callable[..., Any] | None = None,
  write_chat_log_meta: Callable[..., None] = _maybe_write_chat_log_meta,
  warn: Callable[..., None] | None = None,
) -> bool:
  """Append a batch of ``(seq, event)`` pairs off the HTTP event loop, exact-once per ``seq``."""
  if not seq_events:
    return True
  if transcript_dir is None and write_transcript is None:
    return False
  lock = _session_transcript_lock(transcript_dir, session_id)
  async with lock:
    seen: set[int] = set()
    pending: list[tuple[int, Dict[str, Any]]] = []
    for raw_seq, event in seq_events:
      seq = int(raw_seq)
      if seq in active_turn.transcript_written_seqs or seq in seen:
        continue
      seen.add(seq)
      pending.append((seq, event))
    if not pending:
      return True
    if write_transcript is not None:
      def _write_custom() -> tuple[list[int], bool]:
        acked: list[int] = []
        all_ok = True
        for seq, event in pending:
          res = write_transcript(
            transcript_dir,
            session_id,
            event,
            user_id=user_id,
            channel=channel,
          )
          if res is False:
            all_ok = False
          else:
            acked.append(seq)
        return acked, all_ok

      acked_seqs, ok = await asyncio.to_thread(_write_custom)
      active_turn.transcript_written_seqs.update(acked_seqs)
      return ok

    ok = await asyncio.to_thread(
      _write_transcript_batch,
      transcript_dir,
      session_id,
      [event for _, event in pending],
      user_id=user_id,
      channel=channel,
      write_chat_log_meta=write_chat_log_meta,
      warn=warn,
    )
    if ok:
      active_turn.transcript_written_seqs.update(seq for seq, _ in pending)
    return ok


async def _catch_up_turn_transcript_async(
  active_turn: SessionStream,
  event_log: Any,
  *,
  transcript_dir: Optional[Path],
  session_id: str,
  user_id: str | None,
  channel: str | None,
  event_for_wire_fn: Callable[[Any, Any], Dict[str, Any]],
  write_transcript: Callable[..., Any] | None = None,
  write_chat_log_meta: Callable[..., None] = _maybe_write_chat_log_meta,
  warn: Callable[..., None] | None = None,
) -> bool:
  """Flush all unwritten ``event_log`` entries in a single worker-thread batch under the session lock."""
  if transcript_dir is None and write_transcript is None:
    return False
  lock = _session_transcript_lock(transcript_dir, session_id)
  async with lock:
    written_snapshot = frozenset(active_turn.transcript_written_seqs)
    internal_entries = getattr(event_log, "_entries", None)
    entries_snapshot = (
      tuple(internal_entries)
      if isinstance(internal_entries, list)
      else tuple(event_log.entries)
    )
    if not entries_snapshot:
      return True

    if write_transcript is not None:
      def _write_custom_catchup() -> tuple[list[int], bool]:
        acked: list[int] = []
        all_ok = True
        seen_seqs: set[int] = set()
        for idx, entry in enumerate(entries_snapshot, start=1):
          seq = int(entry.seq)
          if seq in written_snapshot or seq in seen_seqs:
            continue
          seen_seqs.add(seq)
          res = write_transcript(
            transcript_dir,
            session_id,
            event_for_wire_fn(entry, event_log),
            user_id=user_id,
            channel=channel,
          )
          if res is False:
            all_ok = False
          else:
            acked.append(seq)
          if idx % _TRANSCRIPT_YIELD_CHUNK == 0:
            time.sleep(0)
        return acked, all_ok

      acked_seqs, ok = await asyncio.to_thread(_write_custom_catchup)
      active_turn.transcript_written_seqs.update(acked_seqs)
      return ok

    def _prepare_and_write_batch() -> tuple[list[int], bool]:
      if transcript_dir is None:
        return [], False
      seqs: list[int] = []
      seen_seqs: set[int] = set()
      unwritten: list[Any] = []
      for entry in entries_snapshot:
        seq = int(entry.seq)
        if seq in written_snapshot or seq in seen_seqs:
          continue
        seen_seqs.add(seq)
        seqs.append(seq)
        unwritten.append(entry)
      if not unwritten:
        return [], True
      try:
        write_chat_log_meta(transcript_dir, session_id, user_id=user_id, channel=channel)
      except Exception:
        if warn is not None:
          warn("Chat log sidecar write failed for %s (telemetry-only)", session_id, exc_info=True)
      path = transcript_dir / f"{session_id}.jsonl"
      total = len(unwritten)
      try:
        with open(path, "a", encoding="utf-8") as handle:
          for start in range(0, total, _TRANSCRIPT_YIELD_CHUNK):
            batch_slice = unwritten[start : start + _TRANSCRIPT_YIELD_CHUNK]
            chunk_text = "".join(
              _serialize_transcript_entry(event_for_wire_fn(item, event_log))
              for item in batch_slice
            )
            handle.write(chunk_text)
            if start + _TRANSCRIPT_YIELD_CHUNK < total:
              time.sleep(_TRANSCRIPT_YIELD_SLEEP_S)
      except Exception:
        return [], False
      try:
        meta_path = transcript_dir / f"{session_id}.meta.json"
        if meta_path.exists():
          transcript_mtime = path.stat().st_mtime
          os.utime(meta_path, (transcript_mtime, transcript_mtime))
      except OSError:
        pass
      return seqs, True

    seqs, ok = await asyncio.to_thread(_prepare_and_write_batch)
    if ok:
      active_turn.transcript_written_seqs.update(seqs)
    return ok


def _cleanup_old_transcripts(
  transcript_dir: Optional[Path],
  retention_days: int,
  *,
  now: float | None = None,
) -> int:
  if transcript_dir is None or retention_days <= 0 or not transcript_dir.exists():
    return 0

  cutoff = (time.time() if now is None else now) - (retention_days * 86400)
  removed = 0
  transcript_freshness: dict[str, float] = {}
  for transcript in transcript_dir.glob("*.jsonl"):
    try:
      transcript_freshness[transcript.name.removesuffix(".jsonl")] = transcript.stat().st_mtime
    except OSError:
      continue

  for path in transcript_dir.iterdir():
    if not path.is_file():
      continue
    if path.suffix != ".jsonl" and not path.name.endswith(".meta.json"):
      continue
    try:
      effective_mtime = path.stat().st_mtime
      if path.name.endswith(".meta.json"):
        session_key = path.name.removesuffix(".meta.json")
        effective_mtime = max(effective_mtime, transcript_freshness.get(session_key, 0.0))
      if effective_mtime <= cutoff:
        path.unlink()
        removed += 1
    except OSError:
      continue
  return removed


def _compute_session_recap_payload(
  session: GatewaySession,
  active_turn: SessionStream,
  *,
  trigger: str,
) -> Dict[str, Any]:
  recap = compute_recap(
    active_turn.event_log,
    session_id=session.session_id,
    started_at=float(session.created_at),
    trigger=trigger,  # type: ignore[arg-type]
    usage=getattr(session, "cached_usage", None),
  )
  return event_to_dict(recap)


def _read_session_transcript_events(
  transcript_dir: Optional[Path],
  session_id: str,
) -> list[Dict[str, Any]]:
  if transcript_dir is None:
    return []
  path = transcript_dir / f"{session_id}.jsonl"
  if not path.exists():
    return []

  events: list[Dict[str, Any]] = []
  try:
    lines = path.read_text(encoding="utf-8").splitlines()
  except OSError:
    return []

  for line in lines:
    if not line.strip():
      continue
    try:
      payload = json_mod.loads(line)
    except json_mod.JSONDecodeError:
      continue
    if not isinstance(payload, dict):
      continue
    if payload.get("type") == "session_recap":
      continue
    events.append(
      sanitize_tool_event(
        _log_safe_openai_history(dict(payload)),
        sink="transcript_replay",
      )
    )
  return events


def _compute_cumulative_session_recap_payload(
  session: GatewaySession,
  active_turn: SessionStream | None,
  transcript_dir: Optional[Path],
  *,
  trigger: str,
  event_for_wire: Callable[[Any, Any], Dict[str, Any]],
) -> Dict[str, Any]:
  events = _read_session_transcript_events(transcript_dir, session.session_id)
  if active_turn is not None:
    written_seqs = active_turn.transcript_written_seqs if transcript_dir is not None else set()
    for entry in active_turn.event_log.entries:
      if entry.seq in written_seqs:
        continue
      event = event_for_wire(entry, active_turn.event_log)
      if event.get("type") == "session_recap":
        continue
      events.append(_log_safe_openai_history(event))

  recap = compute_recap_from_events(
    events,
    session_id=session.session_id,
    started_at=float(session.created_at),
    trigger=trigger,  # type: ignore[arg-type]
    usage=getattr(session, "cached_usage", None),
  )
  return event_to_dict(recap)
