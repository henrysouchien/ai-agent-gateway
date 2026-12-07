"""Notification lifecycle per destination (design 2026-11-30, section 3.2, slice S1).

A send that may have reached the provider is `delivery_unknown` and is never sent again
unless the person asks; settles are conditional on the attempt that claimed the row.
"""

from __future__ import annotations

import asyncio
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest

PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway.approval_notifications import (  # noqa: E402
  ApprovalNotificationDestination,
  NotificationNotSent,
  NotificationRefused,
)
from agent_gateway.approval_store import SQLiteApprovalStore  # noqa: E402
from test_approval_notifications import _persist_pending, _request  # noqa: E402


def _store(tmp_path: Path, sender: Any, name: str = "approvals.sqlite3") -> SQLiteApprovalStore:
  return SQLiteApprovalStore(
    tmp_path / name,
    notification_destination_resolver=lambda _r: [
      ApprovalNotificationDestination(channel="telegram", destination="chat-1")
    ],
    notification_sender=sender,
  )


async def _queued(store: SQLiteApprovalStore):
  request = await _persist_pending(store, _request(tool_class="irreversible"))
  await store.enqueue_pending_approval_notification(request)
  return request


async def _only_row(store: SQLiteApprovalStore, approval_id: str) -> dict[str, Any]:
  rows = await store.list_approval_notification_outbox(approval_id)
  assert len(rows) == 1
  return rows[0]


def test_unconfirmed_send_is_unknown_and_never_requeued(tmp_path: Path) -> None:
  async def _case() -> None:
    calls: list[dict[str, Any]] = []

    async def timeout_after_accept(row: dict[str, Any]) -> None:
      calls.append(row)
      raise TimeoutError("read timed out after provider accepted")

    store = _store(tmp_path, timeout_after_accept)
    request = await _queued(store)
    assert await store.deliver_pending_approval_notifications() == 1
    row = await _only_row(store, request.approval_id)
    assert row["state"] == "delivery_unknown"
    assert row["unknown_cause"] == "send_unconfirmed"
    # Neither the person's failed-retry route nor delivery nor maintenance sends it again.
    retry = await store.retry_failed_approval_notifications(request.approval_id)
    assert retry["requeued"] == 0
    await store.maintain_pending()
    assert await store.deliver_pending_approval_notifications() == 0
    assert len(calls) == 1
    projection = await store.get_approval_notification_projection(request.approval_id)
    assert projection == {
      "state": "delivery_unknown",
      "channels": ["telegram"],
      "unknown_deliveries": [
        {
          "channel": "telegram",
          "destination": "chat-1",
          "attempt_id": row["attempt_id"],
          "unknown_cause": "send_unconfirmed",
        }
      ],
    }

  asyncio.run(_case())


def test_provider_refusal_and_unsent_are_retryable(tmp_path: Path) -> None:
  async def _case() -> None:
    errors: list[Exception] = [NotificationRefused("chat not found"), NotificationNotSent("held")]

    async def sender(_row: dict[str, Any]) -> None:
      raise errors.pop(0)

    store = _store(tmp_path, sender)
    request = await _queued(store)
    assert await store.deliver_pending_approval_notifications() == 1
    assert (await _only_row(store, request.approval_id))["state"] == "failed_retryable"
    assert (await store.retry_failed_approval_notifications(request.approval_id))["requeued"] == 1
    assert await store.deliver_pending_approval_notifications() == 1
    assert (await _only_row(store, request.approval_id))["state"] == "failed_retryable"

  asyncio.run(_case())


def test_cancelled_worker_settles_unknown_and_reraises(tmp_path: Path) -> None:
  async def _case() -> None:
    started = asyncio.Event()

    async def hang(_row: dict[str, Any]) -> None:
      started.set()
      await asyncio.sleep(60)

    store = _store(tmp_path, hang)
    request = await _queued(store)
    task = asyncio.ensure_future(store.deliver_pending_approval_notifications())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
      await task
    row = await _only_row(store, request.approval_id)
    assert row["state"] == "delivery_unknown"
    assert row["unknown_cause"] == "send_unconfirmed"

  asyncio.run(_case())


def test_abandoned_dispatch_of_another_process_is_unknown_not_retryable(tmp_path: Path) -> None:
  async def _case() -> None:
    async def killed(_row: dict[str, Any]) -> None:
      raise KeyboardInterrupt("process died mid-send")

    first = _store(tmp_path, killed)
    request = await _queued(first)
    # A kill leaves the row as `dispatching`: forge that by claiming without settling.
    rows = await first._claim_pending_notification_rows(limit=1)
    assert rows and rows[0]["attempt_id"]
    second = _store(tmp_path, None)
    await second.maintain_pending()
    row = await _only_row(second, request.approval_id)
    assert row["state"] == "delivery_unknown"
    assert row["unknown_cause"] == "attempt_abandoned"
    assert (await second.retry_failed_approval_notifications(request.approval_id))["requeued"] == 0

  asyncio.run(_case())


def test_stale_attempt_cannot_settle_a_newer_attempt(tmp_path: Path) -> None:
  async def _case() -> None:
    async def sender(_row: dict[str, Any]) -> None:
      return None

    store = _store(tmp_path, sender)
    request = await _queued(store)
    claimed = (await store._claim_pending_notification_rows(limit=1))[0]
    stale = dict(claimed, attempt_id="not-the-claiming-attempt")
    assert await store._settle_notification(stale, "sent") is False
    row = await _only_row(store, request.approval_id)
    assert row["state"] == "dispatching"
    assert await store._settle_notification(claimed, "sent") is True
    assert (await _only_row(store, request.approval_id))["state"] == "sent"

  asyncio.run(_case())


def test_person_resend_of_unknown_requires_the_shown_attempt(tmp_path: Path) -> None:
  async def _case() -> None:
    outcomes: list[bool] = [False, True]

    async def sender(_row: dict[str, Any]) -> None:
      if not outcomes.pop(0):
        raise TimeoutError("unconfirmed")

    store = _store(tmp_path, sender)
    request = await _queued(store)
    await store.deliver_pending_approval_notifications()
    row = await _only_row(store, request.approval_id)
    wrong = await store.resend_unknown_approval_notification(
      request.approval_id, "telegram", "chat-1", attempt_id="stale", accept_duplicate=True
    )
    assert wrong["requeued"] == 0
    no_ack = await store.resend_unknown_approval_notification(
      request.approval_id, "telegram", "chat-1", attempt_id=row["attempt_id"], accept_duplicate=False
    )
    assert no_ack["requeued"] == 0
    ok = await store.resend_unknown_approval_notification(
      request.approval_id, "telegram", "chat-1", attempt_id=row["attempt_id"], accept_duplicate=True
    )
    assert ok["requeued"] == 1
    assert await store.deliver_pending_approval_notifications() == 1
    assert (await _only_row(store, request.approval_id))["state"] == "sent"

  asyncio.run(_case())


def test_maintenance_closes_rows_of_an_ended_ask_and_keeps_where_they_were(tmp_path: Path) -> None:
  async def _case() -> None:
    async def timeout(_row: dict[str, Any]) -> None:
      raise TimeoutError

    store = _store(tmp_path, timeout)
    request = await _queued(store)
    await store.deliver_pending_approval_notifications()
    await store.transition_state(
      request.approval_id, "denied", expected_state_version=request.state_version
    )
    await store.maintain_pending()
    row = await _only_row(store, request.approval_id)
    assert row["state"] == "closed"
    assert row["closed_from"] == "delivery_unknown"

  asyncio.run(_case())


def test_legacy_outbox_rows_migrate_without_requeue(tmp_path: Path) -> None:
  path = tmp_path / "legacy.sqlite3"

  async def _seed() -> str:
    store = _store(tmp_path, None, "legacy.sqlite3")
    request = await _persist_pending(store, _request(tool_class="irreversible"))
    return request.approval_id

  approval_id = asyncio.run(_seed())
  conn = sqlite3.connect(path)
  conn.executescript(
    """
    DROP TABLE approval_notification_outbox;
    CREATE TABLE approval_notification_outbox (
      approval_id TEXT NOT NULL REFERENCES approval_requests(approval_id) ON DELETE CASCADE,
      channel TEXT NOT NULL, destination TEXT NOT NULL, state TEXT NOT NULL,
      message TEXT NOT NULL, dedupe_key TEXT NOT NULL,
      attempt_count INTEGER NOT NULL DEFAULT 0, last_error TEXT,
      created_at TEXT NOT NULL, updated_at TEXT NOT NULL, sent_at TEXT,
      PRIMARY KEY (approval_id, channel, destination)
    );
    """
  )
  for dest, state, attempts in (
    ("a", "processing", 1),
    ("b", "failed_retryable", 1),
    ("c", "pending", 2),
    ("d", "pending", 0),
    ("e", "sent", 1),
  ):
    conn.execute(
      "INSERT INTO approval_notification_outbox VALUES (?, 'telegram', ?, ?, 'm', 'k', ?, NULL, 't', 't', NULL)",
      (approval_id, dest, state, attempts),
    )
  conn.commit()
  conn.close()

  async def _after() -> dict[str, tuple[str, Any]]:
    store = _store(tmp_path, None, "legacy.sqlite3")
    rows = await store.list_approval_notification_outbox(approval_id)
    return {r["destination"]: (r["state"], r["unknown_cause"]) for r in rows}

  states = asyncio.run(_after())
  assert states == {
    "a": ("delivery_unknown", "legacy_processing"),
    "b": ("delivery_unknown", "legacy_unconfirmed"),
    "c": ("delivery_unknown", "legacy_unconfirmed"),
    "d": ("pending", None),
    "e": ("sent", None),
  }


def test_maintain_pending_redrives_live_owed_notification(tmp_path: Path) -> None:
  async def _run() -> list[dict[str, Any]]:
    store = _store(tmp_path, None, "owed_redrive.sqlite3")
    req = _request(tool_class="irreversible")
    await store.admit_ask(req, target_state="pending_user", nonce="n-owed")
    before = await store.list_approval_notification_outbox(req.approval_id)
    assert any(r["state"] == "owed" for r in before)
    await store.maintain_pending()
    return await store.list_approval_notification_outbox(req.approval_id)

  after = asyncio.run(_run())
  assert all(r["state"] != "owed" for r in after)
  assert len(after) >= 1
