import asyncio

import numpy as np

from ai.evidence import EvidenceManager
from backend.app.c2_sync import C2SyncConfig, C2SyncService, build_c2_event
from backend.app.database import Database
from backend.app.models import IntrusionEventSchema


def event_payload(event_id="offline-event", sync_state="PENDING"):
    return IntrusionEventSchema(
        event_id=event_id,
        event_type="restricted_zone_entry",
        timestamp_utc="2026-08-30T12:00:00+00:00",
        timestamp="2026-08-30T12:00:00+00:00",
        camera_id="north_gate",
        track_id=17,
        object_type="person",
        confidence=.91,
        zone_id="restricted_zone_1",
        severity="high",
        explanation="Person entered restricted zone",
        description="Person entered restricted zone",
        metadata={
            "rule_id": "restricted_zone_1",
            "face_recognition": {"status": "AUTHORIZED", "name": "Consented Demo User"},
            "anpr": {"plate": "DL01AB1234", "status": "NORMAL"},
        },
        evidence_path=f"/evidence/north_gate/{event_id}",
        snapshot_path=f"/evidence/north_gate/{event_id}/snapshot.jpg",
        clip_path=f"/evidence/north_gate/{event_id}/incident.mp4",
        sync_state=sync_state,
    )


def test_c2_schema_contains_identity_vehicle_zone_and_evidence():
    payload = build_c2_event(event_payload())
    assert payload["schema"] == "ibvap.c2.event.v1"
    assert payload["identity"]["status"] == "AUTHORIZED"
    assert payload["vehicle"]["plate"] == "DL01AB1234"
    assert payload["zone"]["id"] == "restricted_zone_1"
    assert payload["evidence"]["snapshot"].endswith("snapshot.jpg")


def test_offline_failure_preserves_local_event_and_retries_after_restore(tmp_path):
    async def scenario():
        evidence = EvidenceManager(str(tmp_path / "evidence" / "north_gate"), 5,
                                   before_seconds=1, after_seconds=1,
                                   public_prefix="/evidence/north_gate")
        payload = event_payload().model_dump()
        frame = np.full((48, 64, 3), 80, dtype=np.uint8)
        evidence.capture(payload, frame)
        evidence.close()

        database = Database(str(tmp_path / "events.db"))
        await database.init()
        await database.insert_event(IntrusionEventSchema(**payload))

        async def upstream_down(*_args):
            raise OSError("C2 endpoint unavailable")

        service = C2SyncService(database, C2SyncConfig(
            enabled=True, endpoint="http://127.0.0.1:9/api/events",
            retry_base_seconds=.01, retry_max_seconds=.01,
        ), sender=upstream_down)
        assert await service.run_once() == 0
        failed = await database.get_event("offline-event")
        assert failed.sync_state == "FAILED"
        assert failed.sync_attempts == 1
        assert "unavailable" in failed.last_sync_error
        assert (tmp_path / "evidence" / "north_gate" / "offline-event" / "snapshot.jpg").exists()

        delivered = []

        async def upstream_restored(_url, item, _headers, _timeout):
            delivered.append(item)

        await database.retry_failed_syncs()
        service.sender = upstream_restored
        assert await service.run_once() == 1
        synced = await database.get_event("offline-event")
        summary = await database.get_sync_summary()
        await database.close()
        return synced, delivered, summary

    synced, delivered, summary = asyncio.run(scenario())
    assert synced.sync_state == "SYNCED"
    assert synced.sync_attempts == 2
    assert delivered[0]["event_id"] == "offline-event"
    assert summary["SYNCED"] == 1


def test_disabled_sync_makes_no_outbound_call(tmp_path):
    async def scenario():
        database = Database(str(tmp_path / "events.db"))
        await database.init()
        await database.insert_event(event_payload("local-only", "LOCAL_ONLY"))
        called = False

        async def sender(*_args):
            nonlocal called
            called = True

        service = C2SyncService(database, C2SyncConfig(enabled=False), sender=sender)
        sent = await service.run_once()
        event = await database.get_event("local-only")
        await database.close()
        return sent, event, called

    sent, event, called = asyncio.run(scenario())
    assert sent == 0
    assert called is False
    assert event.sync_state == "LOCAL_ONLY"
