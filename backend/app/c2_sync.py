"""Optional asynchronous C2 event outbox.

Local evidence and SQLite are authoritative.  This service only reads already
persisted events and attempts upstream delivery; it is never called from an AI
inference thread and cannot make camera processing depend on the network.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable

import httpx


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def build_c2_event(event: Any) -> dict:
    """Map the unified local event to the stable external C2 contract."""
    payload = event.model_dump() if hasattr(event, "model_dump") else dict(event)
    metadata = dict(payload.get("metadata") or {})
    face = metadata.get("face_recognition") or metadata.get("identity")
    anpr = metadata.get("anpr") or {}
    vehicle = dict(anpr) if isinstance(anpr, dict) else {"anpr": anpr}
    if metadata.get("vehicle_type"):
        vehicle.setdefault("type", metadata["vehicle_type"])
    return {
        "schema": "ibvap.c2.event.v1",
        "event_id": payload["event_id"],
        "camera_id": payload["camera_id"],
        "track_id": payload["track_id"],
        "object_type": payload.get("object_type"),
        "event_type": payload["event_type"],
        "severity": payload["severity"],
        "timestamp": payload.get("timestamp") or payload.get("timestamp_utc"),
        "description": payload.get("description") or payload.get("explanation"),
        "identity": face,
        "vehicle": vehicle or None,
        "zone": {"id": payload.get("zone_id"), "rule_id": metadata.get("rule_id")},
        "evidence": {
            "path": payload.get("evidence_path"),
            "snapshot": payload.get("snapshot_path"),
            "clip": payload.get("clip_path"),
        },
        "metadata": metadata,
        "human_verification_required": bool(metadata.get("human_verification_required", False)),
    }


@dataclass(frozen=True)
class C2SyncConfig:
    enabled: bool = False
    endpoint: str = ""
    token: str = ""
    poll_seconds: float = 5.0
    request_timeout_seconds: float = 5.0
    retry_base_seconds: float = 5.0
    retry_max_seconds: float = 300.0
    batch_size: int = 25


Sender = Callable[[str, dict, dict, float], Awaitable[None]]


class C2SyncService:
    """Retries the SQLite outbox independently of local event generation."""

    def __init__(self, database, config: C2SyncConfig, sender: Sender | None = None):
        self.database = database
        self.config = config
        self.sender = sender or self._http_send
        self._wake = asyncio.Event()
        self._running = False
        self._task: asyncio.Task | None = None
        self.last_success_utc: str | None = None
        self.last_error: str | None = None
        self._client: httpx.AsyncClient | None = None

    @property
    def operational(self) -> bool:
        return self.config.enabled and bool(self.config.endpoint)

    async def _http_send(self, endpoint: str, payload: dict, headers: dict, timeout: float) -> None:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=timeout)
        response = await self._client.post(endpoint, json=payload, headers=headers, timeout=timeout)
        response.raise_for_status()

    def start(self) -> None:
        if not self.operational or self._task is not None:
            return
        self._running = True
        self._task = asyncio.create_task(self._run(), name="c2-event-sync")

    async def stop(self) -> None:
        self._running = False
        self._wake.set()
        if self._task:
            await self._task
            self._task = None
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    def notify(self) -> None:
        """Wake the async worker after local persistence; safe only on its event loop."""
        if self.operational:
            self._wake.set()

    async def _run(self) -> None:
        while self._running:
            try:
                await self.run_once()
            except Exception as error:
                # A database/transient sync error is contained here as well.
                self.last_error = str(error)[:500]
            self._wake.clear()
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=max(0.2, self.config.poll_seconds))
            except asyncio.TimeoutError:
                pass

    async def run_once(self) -> int:
        if not self.operational:
            return 0
        now = _utc_now()
        events = await self.database.get_sync_candidates(now.isoformat(), self.config.batch_size)
        sent = 0
        headers = {"Content-Type": "application/json"}
        if self.config.token:
            headers["Authorization"] = f"Bearer {self.config.token}"
        for event in events:
            try:
                await self.sender(self.config.endpoint, build_c2_event(event), {**headers, "Idempotency-Key": event.event_id},
                                  self.config.request_timeout_seconds)
                synced_at = _utc_now().isoformat()
                await self.database.mark_sync_succeeded(event.event_id, synced_at)
                self.last_success_utc, self.last_error = synced_at, None
                sent += 1
            except Exception as error:
                attempted = _utc_now()
                delay = min(self.config.retry_max_seconds,
                            self.config.retry_base_seconds * (2 ** min(event.sync_attempts, 8)))
                await self.database.mark_sync_failed(
                    event.event_id, str(error), attempted.isoformat(),
                    (attempted + timedelta(seconds=delay)).isoformat(),
                )
                self.last_error = str(error)[:500]
        return sent

    async def status(self) -> dict:
        return {
            "enabled": self.config.enabled,
            "operational": self.operational,
            "endpoint_configured": bool(self.config.endpoint),
            "worker_running": bool(self._task and not self._task.done()),
            "last_success_utc": self.last_success_utc,
            "last_error": self.last_error,
            "outbox": await self.database.get_sync_summary(),
        }
