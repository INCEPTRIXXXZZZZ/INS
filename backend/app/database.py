"""
IBVAP Database — SQLite persistence for intrusion events.
Uses aiosqlite for async access from FastAPI.
"""

import aiosqlite
import json
import numpy as np
import sqlite3
import os
from typing import List, Optional

from backend.app.models import IntrusionEventSchema

# Default database path
DEFAULT_DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "events.db")

INCIDENT_TABLE_SQL = """CREATE TABLE IF NOT EXISTS incidents (
    incident_id TEXT PRIMARY KEY, camera_id TEXT NOT NULL, first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL, severity TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'NEW',
    title TEXT NOT NULL, summary TEXT NOT NULL, signals TEXT NOT NULL DEFAULT '[]',
    event_ids TEXT NOT NULL DEFAULT '[]', track_ids TEXT NOT NULL DEFAULT '[]',
    zone_ids TEXT NOT NULL DEFAULT '[]', priority_reasons TEXT NOT NULL DEFAULT '[]',
    event_count INTEGER NOT NULL DEFAULT 1, acknowledged_at TEXT, resolved_at TEXT,
    operator_note TEXT
)"""

SIGHTINGS_TABLE_SQL = """CREATE TABLE IF NOT EXISTS identity_sightings (
    sighting_id INTEGER PRIMARY KEY AUTOINCREMENT, identity_kind TEXT NOT NULL,
    identity_value TEXT NOT NULL, camera_id TEXT NOT NULL, zone_id TEXT,
    track_id INTEGER, timestamp_utc TEXT NOT NULL
)"""


def _json_list(value) -> list:
    if isinstance(value, list):
        return value
    try:
        return json.loads(value or "[]")
    except (TypeError, json.JSONDecodeError):
        return []


class Database:
    """Async SQLite database for event persistence."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = os.path.abspath(db_path)
        self._db: Optional[aiosqlite.Connection] = None

    async def init(self) -> None:
        """Initialize database and create tables."""
        # Ensure directory exists
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

        self._db = await aiosqlite.connect(self.db_path)
        self._db.row_factory = aiosqlite.Row
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.execute("PRAGMA busy_timeout=5000")
        await self._db.execute("PRAGMA foreign_keys=ON")

        await self._db.execute("""
            CREATE TABLE IF NOT EXISTS events (
                event_id TEXT PRIMARY KEY,
                event_type TEXT NOT NULL,
                timestamp_utc TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                track_id INTEGER NOT NULL,
                object_type TEXT NOT NULL,
                confidence REAL NOT NULL,
                zone_id TEXT NOT NULL,
                severity TEXT NOT NULL,
                explanation TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'NEW',
                acknowledged_at TEXT,
                resolved_at TEXT,
                operator_note TEXT,
                evidence_path TEXT,
                score INTEGER NOT NULL DEFAULT 0,
                timestamp TEXT,
                description TEXT,
                metadata TEXT NOT NULL DEFAULT '{}',
                snapshot_path TEXT,
                clip_path TEXT,
                sync_state TEXT NOT NULL DEFAULT 'LOCAL_ONLY',
                sync_attempts INTEGER NOT NULL DEFAULT 0,
                last_sync_error TEXT,
                last_sync_attempt_utc TEXT,
                next_sync_attempt_utc TEXT,
                synced_utc TEXT
            )
        """)
        await self._db.execute("""CREATE TABLE IF NOT EXISTS plate_watchlist (
            plate TEXT PRIMARY KEY, label TEXT NOT NULL, severity TEXT NOT NULL DEFAULT 'high', notes TEXT, enabled INTEGER NOT NULL DEFAULT 1, created_utc TEXT NOT NULL
        )""")
        await self._db.execute(INCIDENT_TABLE_SQL)
        await self._db.execute(SIGHTINGS_TABLE_SQL)
        await self._db.execute("CREATE INDEX IF NOT EXISTS idx_sightings_identity_time ON identity_sightings(identity_kind, identity_value, timestamp_utc)")
        await self._db.execute("CREATE INDEX IF NOT EXISTS idx_events_timestamp_utc ON events(timestamp_utc DESC)")
        await self._db.execute("CREATE INDEX IF NOT EXISTS idx_events_camera_time ON events(camera_id, timestamp_utc DESC)")
        await self._db.execute("CREATE INDEX IF NOT EXISTS idx_events_sync_state ON events(sync_state)")
        await self._db.execute("CREATE INDEX IF NOT EXISTS idx_incidents_last_seen ON incidents(last_seen DESC)")
        await self._db.execute("CREATE INDEX IF NOT EXISTS idx_incidents_camera_status ON incidents(camera_id, status)")
        await self._create_face_gallery_tables()
        await self._ensure_columns()
        await self._ensure_watchlist_columns()
        await self._db.commit()
        print(f"[Database] Initialized at {self.db_path}")

    async def close(self) -> None:
        """Close database connection."""
        if self._db:
            await self._db.close()

    async def insert_event(self, event: IntrusionEventSchema) -> None:
        """Insert a new intrusion event atomically with its correlated incident."""
        try:
            await self._db.execute(
                """
                INSERT INTO events (event_id, event_type, timestamp_utc, camera_id,
                                   track_id, object_type, confidence, zone_id,
                                   severity, explanation, status, acknowledged_at, resolved_at, operator_note,
                                   evidence_path, score,
                                   timestamp, description, metadata, snapshot_path, clip_path,
                                   sync_state, sync_attempts, last_sync_error, synced_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.event_type,
                    event.timestamp_utc,
                    event.camera_id,
                    event.track_id,
                    event.object_type,
                    event.confidence,
                    event.zone_id,
                    event.severity,
                    event.explanation,
                    event.status, event.acknowledged_at, event.resolved_at, event.operator_note,
                    event.evidence_path, event.score,
                    event.timestamp or event.timestamp_utc,
                    event.description or event.explanation,
                    json.dumps(event.metadata),
                    event.snapshot_path,
                    event.clip_path,
                    event.sync_state,
                    event.sync_attempts,
                    event.last_sync_error,
                    event.synced_utc,
                ),
            )
            await self._upsert_incident(event.model_dump())
            await self._db.commit()
        except Exception:
            await self._db.rollback()
            raise

    async def _upsert_incident(self, event: dict) -> None:
        metadata = event.get("metadata") or {}
        incident_id = metadata.get("incident_id")
        if not incident_id:
            return
        row = await (await self._db.execute("SELECT * FROM incidents WHERE incident_id=?", (incident_id,))).fetchone()
        signals = _json_list(row["signals"] if row else [])
        event_ids = _json_list(row["event_ids"] if row else [])
        track_ids = _json_list(row["track_ids"] if row else [])
        zone_ids = _json_list(row["zone_ids"] if row else [])
        reasons = _json_list(row["priority_reasons"] if row else [])
        for target, value in ((signals, event["event_type"]), (event_ids, event["event_id"]),
                              (track_ids, event.get("track_id")), (zone_ids, event.get("zone_id"))):
            if value is not None and value not in target:
                target.append(value)
        for reason in metadata.get("priority_reasons", []):
            if reason not in reasons:
                reasons.append(reason)
        severity_order = {"INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
        severity = event["severity"] if not row or severity_order.get(event["severity"], 0) > severity_order.get(row["severity"], 0) else row["severity"]
        title = " + ".join(str(item).replace("_", " ").title() for item in signals[:3])
        summary = f"{len(event_ids)} related signal(s) on camera {event['camera_id']}: {', '.join(signals)}"
        await self._db.execute("""INSERT INTO incidents
            (incident_id,camera_id,first_seen,last_seen,severity,status,title,summary,signals,event_ids,track_ids,zone_ids,priority_reasons,event_count)
            VALUES (?,?,?,?,?,'NEW',?,?,?,?,?,?,?,?)
            ON CONFLICT(incident_id) DO UPDATE SET last_seen=excluded.last_seen,severity=excluded.severity,
            title=excluded.title,summary=excluded.summary,signals=excluded.signals,event_ids=excluded.event_ids,
            track_ids=excluded.track_ids,zone_ids=excluded.zone_ids,priority_reasons=excluded.priority_reasons,event_count=excluded.event_count""",
            (incident_id, event["camera_id"], row["first_seen"] if row else event["timestamp_utc"], event["timestamp_utc"], severity,
             title, summary, json.dumps(signals), json.dumps(event_ids), json.dumps(track_ids), json.dumps(zone_ids), json.dumps(reasons), len(event_ids)))

    async def get_incidents(self, limit: int = 100, offset: int = 0, camera_id: str | None = None) -> list[dict]:
        where = " WHERE camera_id=?" if camera_id is not None else ""
        params = (camera_id, limit, offset) if camera_id is not None else (limit, offset)
        rows = await (await self._db.execute(f"SELECT * FROM incidents{where} ORDER BY last_seen DESC LIMIT ? OFFSET ?", params)).fetchall()
        return [self._incident_row(row) for row in rows]

    async def get_incident(self, incident_id: str) -> dict | None:
        row = await (await self._db.execute("SELECT * FROM incidents WHERE incident_id=?", (incident_id,))).fetchone()
        return self._incident_row(row) if row else None

    @staticmethod
    def _incident_row(row) -> dict:
        item = dict(row)
        for key in ("signals", "event_ids", "track_ids", "zone_ids", "priority_reasons"):
            item[key] = _json_list(item.get(key))
        return item

    async def update_incident_workflow(self, incident_id: str, status: str, timestamp_utc: str, operator_note: str | None = None) -> dict | None:
        if status not in {"ACKNOWLEDGED", "RESOLVED"}:
            raise ValueError("Unsupported workflow status")
        incident = await self.get_incident(incident_id)
        if incident is None:
            return None
        if incident.get("status") == "RESOLVED" and status == "ACKNOWLEDGED":
            return incident
        field = "acknowledged_at" if status == "ACKNOWLEDGED" else "resolved_at"
        await self._db.execute(f"UPDATE incidents SET status=?, {field}=?, operator_note=COALESCE(?,operator_note) WHERE incident_id=?",
                               (status, timestamp_utc, operator_note, incident_id))
        await self._db.executemany(f"UPDATE events SET status=?, {field}=?, operator_note=COALESCE(?,operator_note) WHERE event_id=?",
                                  [(status, timestamp_utc, operator_note, event_id) for event_id in incident["event_ids"]])
        await self._db.commit()
        return await self.get_incident(incident_id)

    async def get_events(
        self, limit: int = 50, offset: int = 0, camera_id: str | None = None
    ) -> List[IntrusionEventSchema]:
        """Get events, newest first."""
        where = " WHERE camera_id=?" if camera_id is not None else ""
        params = (camera_id, limit, offset) if camera_id is not None else (limit, offset)
        cursor = await self._db.execute(f"SELECT * FROM events{where} ORDER BY timestamp_utc DESC LIMIT ? OFFSET ?", params)
        rows = await cursor.fetchall()
        return [
            self._row_to_event(row)
            for row in rows
        ]

    async def get_event(self, event_id: str) -> Optional[IntrusionEventSchema]:
        """Get a single event by ID."""
        cursor = await self._db.execute(
            "SELECT * FROM events WHERE event_id = ?", (event_id,)
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return self._row_to_event(row)

    def _row_to_event(self, row) -> IntrusionEventSchema:
        return IntrusionEventSchema(
            event_id=row["event_id"],
            event_type=row["event_type"],
            timestamp_utc=row["timestamp_utc"],
            camera_id=row["camera_id"],
            track_id=row["track_id"],
            object_type=row["object_type"],
            confidence=row["confidence"],
            zone_id=row["zone_id"],
            severity=row["severity"],
            explanation=row["explanation"],
            timestamp=(row["timestamp"] if "timestamp" in row.keys() else None) or row["timestamp_utc"],
            description=(row["description"] if "description" in row.keys() else None) or row["explanation"],
            metadata=json.loads(row["metadata"] or "{}") if "metadata" in row.keys() else {},
            snapshot_path=row["snapshot_path"] if "snapshot_path" in row.keys() else None,
            clip_path=row["clip_path"] if "clip_path" in row.keys() else None,
            status=row["status"] if "status" in row.keys() else "unreviewed",
            acknowledged_at=row["acknowledged_at"] if "acknowledged_at" in row.keys() else None,
            resolved_at=row["resolved_at"] if "resolved_at" in row.keys() else None,
            operator_note=row["operator_note"] if "operator_note" in row.keys() else None,
            evidence_path=row["evidence_path"] if "evidence_path" in row.keys() else None,
            score=row["score"] if "score" in row.keys() else 0,
            sync_state=row["sync_state"] if "sync_state" in row.keys() else "LOCAL_ONLY",
            sync_attempts=row["sync_attempts"] if "sync_attempts" in row.keys() else 0,
            last_sync_error=row["last_sync_error"] if "last_sync_error" in row.keys() else None,
            synced_utc=row["synced_utc"] if "synced_utc" in row.keys() else None,
        )

    async def _ensure_columns(self) -> None:
        cursor = await self._db.execute("PRAGMA table_info(events)")
        existing = {row[1] for row in await cursor.fetchall()}
        for name, definition in {
            "status": "TEXT NOT NULL DEFAULT 'NEW'",
            "acknowledged_at": "TEXT",
            "resolved_at": "TEXT",
            "operator_note": "TEXT",
            "evidence_path": "TEXT",
            "score": "INTEGER NOT NULL DEFAULT 0",
            "timestamp": "TEXT",
            "description": "TEXT",
            "metadata": "TEXT NOT NULL DEFAULT '{}'",
            "snapshot_path": "TEXT",
            "clip_path": "TEXT",
            "sync_state": "TEXT NOT NULL DEFAULT 'LOCAL_ONLY'",
            "sync_attempts": "INTEGER NOT NULL DEFAULT 0",
            "last_sync_error": "TEXT",
            "last_sync_attempt_utc": "TEXT",
            "next_sync_attempt_utc": "TEXT",
            "synced_utc": "TEXT",
        }.items():
            if name not in existing:
                await self._db.execute(f"ALTER TABLE events ADD COLUMN {name} {definition}")
        await self._db.execute("""UPDATE events SET status = CASE UPPER(status)
            WHEN 'UNREVIEWED' THEN 'NEW' WHEN 'FALSE_POSITIVE' THEN 'RESOLVED'
            WHEN 'ACKNOWLEDGED' THEN 'ACKNOWLEDGED' WHEN 'RESOLVED' THEN 'RESOLVED' ELSE 'NEW' END""")
        await self._db.execute("""UPDATE events SET severity = CASE UPPER(severity)
            WHEN 'WARNING' THEN 'MEDIUM' WHEN 'INFO' THEN 'INFO' WHEN 'LOW' THEN 'LOW'
            WHEN 'MEDIUM' THEN 'MEDIUM' WHEN 'HIGH' THEN 'HIGH' WHEN 'CRITICAL' THEN 'CRITICAL'
            ELSE 'INFO' END""")

    async def update_event_workflow(self, event_id: str, status: str, timestamp_utc: str,
                                    operator_note: str | None = None) -> Optional[IntrusionEventSchema]:
        status = status.upper()
        if status == "ACKNOWLEDGED":
            await self._db.execute("""UPDATE events SET status='ACKNOWLEDGED',
                acknowledged_at=COALESCE(acknowledged_at, ?),
                operator_note=COALESCE(?, operator_note)
                WHERE event_id=? AND status!='RESOLVED'""", (timestamp_utc, operator_note, event_id))
        elif status == "RESOLVED":
            await self._db.execute("""UPDATE events SET status='RESOLVED',
                acknowledged_at=COALESCE(acknowledged_at, ?), resolved_at=?,
                operator_note=COALESCE(?, operator_note) WHERE event_id=?""",
                (timestamp_utc, timestamp_utc, operator_note, event_id))
        else:
            raise ValueError("status must be ACKNOWLEDGED or RESOLVED")
        await self._db.commit()
        return await self.get_event(event_id)

    async def update_event_status(self, event_id: str, status: str) -> Optional[IntrusionEventSchema]:
        """Backward-compatible adapter used by older callers."""
        from datetime import datetime, timezone
        mapped = "RESOLVED" if status.lower() in {"false_positive", "resolved"} else "ACKNOWLEDGED"
        note = "Marked false positive" if status.lower() == "false_positive" else None
        return await self.update_event_workflow(event_id, mapped, datetime.now(timezone.utc).isoformat(), note)

    async def get_event_count(self) -> int:
        """Get total event count."""
        cursor = await self._db.execute("SELECT COUNT(*) FROM events")
        row = await cursor.fetchone()
        return row[0]

    async def get_sync_candidates(self, now_utc: str, limit: int = 25) -> list[IntrusionEventSchema]:
        """Return retryable outbox rows without removing local events."""
        cursor = await self._db.execute(
            """SELECT * FROM events
               WHERE sync_state IN ('PENDING','FAILED')
                 AND (next_sync_attempt_utc IS NULL OR next_sync_attempt_utc <= ?)
               ORDER BY timestamp_utc ASC LIMIT ?""",
            (now_utc, limit),
        )
        return [self._row_to_event(row) for row in await cursor.fetchall()]

    async def mark_sync_succeeded(self, event_id: str, timestamp_utc: str) -> None:
        await self._db.execute(
            """UPDATE events SET sync_state='SYNCED', sync_attempts=sync_attempts+1,
               last_sync_error=NULL, last_sync_attempt_utc=?, next_sync_attempt_utc=NULL,
               synced_utc=? WHERE event_id=?""",
            (timestamp_utc, timestamp_utc, event_id),
        )
        await self._db.commit()

    async def mark_sync_failed(self, event_id: str, error: str, attempted_utc: str, retry_utc: str) -> None:
        await self._db.execute(
            """UPDATE events SET sync_state='FAILED', sync_attempts=sync_attempts+1,
               last_sync_error=?, last_sync_attempt_utc=?, next_sync_attempt_utc=?
               WHERE event_id=?""",
            (error[:500], attempted_utc, retry_utc, event_id),
        )
        await self._db.commit()

    async def retry_failed_syncs(self) -> int:
        cursor = await self._db.execute(
            "UPDATE events SET sync_state='PENDING', next_sync_attempt_utc=NULL WHERE sync_state='FAILED'"
        )
        await self._db.commit()
        return cursor.rowcount

    async def get_sync_summary(self) -> dict:
        cursor = await self._db.execute("SELECT sync_state, COUNT(*) AS count FROM events GROUP BY sync_state")
        counts = {row["sync_state"]: row["count"] for row in await cursor.fetchall()}
        return {state: int(counts.get(state, 0)) for state in ("LOCAL_ONLY", "PENDING", "SYNCED", "FAILED")}

    async def list_watchlist(self) -> list[dict]:
        cursor = await self._db.execute("SELECT * FROM plate_watchlist ORDER BY created_utc DESC")
        return [dict(row) for row in await cursor.fetchall()]

    async def upsert_watchlist(self, item: dict) -> dict:
        await self._db.execute("INSERT INTO plate_watchlist (plate,label,severity,notes,enabled,created_utc) VALUES (?,?,?,?,?,?) ON CONFLICT(plate) DO UPDATE SET label=excluded.label,severity=excluded.severity,notes=excluded.notes,enabled=excluded.enabled", (item["plate"].upper().replace(" ", ""), item["label"], item.get("severity", "high"), item.get("notes"), int(item.get("enabled", True)), item["created_utc"]))
        await self._db.commit(); return item

    async def remove_watchlist(self, plate: str) -> None:
        await self._db.execute("DELETE FROM plate_watchlist WHERE plate = ?", (plate.upper().replace(" ", ""),)); await self._db.commit()

    async def _ensure_watchlist_columns(self) -> None:
        columns = {row[1] for row in await (await self._db.execute("PRAGMA table_info(plate_watchlist)")).fetchall()}
        if "enabled" not in columns: await self._db.execute("ALTER TABLE plate_watchlist ADD COLUMN enabled INTEGER NOT NULL DEFAULT 1")

    async def _create_face_gallery_tables(self) -> None:
        await self._db.execute("""CREATE TABLE IF NOT EXISTS persons (
            person_id TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            category TEXT NOT NULL CHECK(category IN ('AUTHORIZED','WATCHLIST')),
            consent_reference TEXT NOT NULL,
            enabled INTEGER NOT NULL DEFAULT 1,
            created_utc TEXT NOT NULL,
            updated_utc TEXT NOT NULL
        )""")
        await self._db.execute("""CREATE TABLE IF NOT EXISTS face_embeddings (
            embedding_id TEXT PRIMARY KEY,
            person_id TEXT NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
            model_name TEXT NOT NULL,
            embedding BLOB NOT NULL,
            dimension INTEGER NOT NULL,
            quality_score REAL NOT NULL,
            source_sha256 TEXT,
            created_utc TEXT NOT NULL
        )""")
        await self._db.execute("CREATE INDEX IF NOT EXISTS idx_face_embeddings_person ON face_embeddings(person_id)")

    async def list_persons(self) -> list[dict]:
        cursor = await self._db.execute("""SELECT p.person_id, p.display_name, p.category,
            p.consent_reference, p.enabled, p.created_utc, p.updated_utc,
            COUNT(e.embedding_id) AS embedding_count
            FROM persons p LEFT JOIN face_embeddings e ON e.person_id = p.person_id
            GROUP BY p.person_id ORDER BY p.display_name""")
        return [dict(row) for row in await cursor.fetchall()]

    async def remove_person(self, person_id: str) -> bool:
        cursor = await self._db.execute("DELETE FROM persons WHERE person_id = ?", (person_id,))
        await self._db.commit()
        return cursor.rowcount > 0

    async def clear_incident_history(self) -> dict:
        """Clear operator history rows while retaining evidence files and audit records."""
        event_count = int((await (await self._db.execute("SELECT COUNT(*) FROM events")).fetchone())[0])
        incident_count = int((await (await self._db.execute("SELECT COUNT(*) FROM incidents")).fetchone())[0])
        await self._db.execute("DELETE FROM incidents")
        await self._db.execute("DELETE FROM events")
        await self._db.commit()
        return {"events_cleared": event_count, "incidents_cleared": incident_count,
                "evidence_retained": True, "audit_retained": True}


class SyncDatabase:
    """Synchronous SQLite database for use in pipeline thread."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = os.path.abspath(db_path)
        self._db: Optional[sqlite3.Connection] = None

    def init(self) -> None:
        """Initialize database."""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._db = sqlite3.connect(self.db_path)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA busy_timeout=5000")
        self._db.execute("PRAGMA foreign_keys=ON")

        self._db.execute("""
            CREATE TABLE IF NOT EXISTS events (
                event_id TEXT PRIMARY KEY,
                event_type TEXT NOT NULL,
                timestamp_utc TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                track_id INTEGER NOT NULL,
                object_type TEXT NOT NULL,
                confidence REAL NOT NULL,
                zone_id TEXT NOT NULL,
                severity TEXT NOT NULL,
                explanation TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'NEW',
                acknowledged_at TEXT,
                resolved_at TEXT,
                operator_note TEXT,
                evidence_path TEXT,
                score INTEGER NOT NULL DEFAULT 0,
                timestamp TEXT,
                description TEXT,
                metadata TEXT NOT NULL DEFAULT '{}',
                snapshot_path TEXT,
                clip_path TEXT,
                sync_state TEXT NOT NULL DEFAULT 'LOCAL_ONLY',
                sync_attempts INTEGER NOT NULL DEFAULT 0,
                last_sync_error TEXT,
                last_sync_attempt_utc TEXT,
                next_sync_attempt_utc TEXT,
                synced_utc TEXT
            )
        """)
        self._db.execute("""CREATE TABLE IF NOT EXISTS plate_watchlist (
            plate TEXT PRIMARY KEY, label TEXT NOT NULL, severity TEXT NOT NULL DEFAULT 'high', notes TEXT, enabled INTEGER NOT NULL DEFAULT 1, created_utc TEXT NOT NULL
        )""")
        self._db.execute(INCIDENT_TABLE_SQL)
        self._db.execute(SIGHTINGS_TABLE_SQL)
        self._db.execute("CREATE INDEX IF NOT EXISTS idx_sightings_identity_time ON identity_sightings(identity_kind, identity_value, timestamp_utc)")
        self._db.execute("CREATE INDEX IF NOT EXISTS idx_events_timestamp_utc ON events(timestamp_utc DESC)")
        self._db.execute("CREATE INDEX IF NOT EXISTS idx_events_camera_time ON events(camera_id, timestamp_utc DESC)")
        self._db.execute("CREATE INDEX IF NOT EXISTS idx_events_sync_state ON events(sync_state)")
        self._db.execute("CREATE INDEX IF NOT EXISTS idx_incidents_last_seen ON incidents(last_seen DESC)")
        self._db.execute("CREATE INDEX IF NOT EXISTS idx_incidents_camera_status ON incidents(camera_id, status)")
        self._create_face_gallery_tables()
        watchlist_columns = {row[1] for row in self._db.execute("PRAGMA table_info(plate_watchlist)").fetchall()}
        if "enabled" not in watchlist_columns: self._db.execute("ALTER TABLE plate_watchlist ADD COLUMN enabled INTEGER NOT NULL DEFAULT 1")
        existing = {row[1] for row in self._db.execute("PRAGMA table_info(events)").fetchall()}
        for name, definition in {
            "status": "TEXT NOT NULL DEFAULT 'NEW'",
            "acknowledged_at": "TEXT",
            "resolved_at": "TEXT",
            "operator_note": "TEXT",
            "evidence_path": "TEXT",
            "score": "INTEGER NOT NULL DEFAULT 0",
            "timestamp": "TEXT",
            "description": "TEXT",
            "metadata": "TEXT NOT NULL DEFAULT '{}'",
            "snapshot_path": "TEXT",
            "clip_path": "TEXT",
            "sync_state": "TEXT NOT NULL DEFAULT 'LOCAL_ONLY'",
            "sync_attempts": "INTEGER NOT NULL DEFAULT 0",
            "last_sync_error": "TEXT",
            "last_sync_attempt_utc": "TEXT",
            "next_sync_attempt_utc": "TEXT",
            "synced_utc": "TEXT",
        }.items():
            if name not in existing:
                self._db.execute(f"ALTER TABLE events ADD COLUMN {name} {definition}")
        self._db.execute("""UPDATE events SET status = CASE UPPER(status)
            WHEN 'UNREVIEWED' THEN 'NEW' WHEN 'FALSE_POSITIVE' THEN 'RESOLVED'
            WHEN 'ACKNOWLEDGED' THEN 'ACKNOWLEDGED' WHEN 'RESOLVED' THEN 'RESOLVED' ELSE 'NEW' END""")
        self._db.execute("""UPDATE events SET severity = CASE UPPER(severity)
            WHEN 'WARNING' THEN 'MEDIUM' WHEN 'INFO' THEN 'INFO' WHEN 'LOW' THEN 'LOW'
            WHEN 'MEDIUM' THEN 'MEDIUM' WHEN 'HIGH' THEN 'HIGH' WHEN 'CRITICAL' THEN 'CRITICAL'
            ELSE 'INFO' END""")
        self._db.commit()

    def insert_event(self, event_dict: dict) -> None:
        """Insert a new intrusion event from dict."""
        self._db.execute(
            """
            INSERT INTO events (event_id, event_type, timestamp_utc, camera_id,
                               track_id, object_type, confidence, zone_id,
                               severity, explanation, status, acknowledged_at, resolved_at, operator_note,
                               evidence_path, score,
                               timestamp, description, metadata, snapshot_path, clip_path,
                               sync_state, sync_attempts, last_sync_error, synced_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_dict["event_id"],
                event_dict["event_type"],
                event_dict["timestamp_utc"],
                event_dict["camera_id"],
                event_dict["track_id"],
                event_dict["object_type"],
                event_dict["confidence"],
                event_dict["zone_id"],
                event_dict["severity"],
                event_dict["explanation"],
                event_dict.get("status", "NEW"),
                event_dict.get("acknowledged_at"),
                event_dict.get("resolved_at"),
                event_dict.get("operator_note"),
                event_dict.get("evidence_path"),
                event_dict.get("score", 0),
                event_dict.get("timestamp", event_dict["timestamp_utc"]),
                event_dict.get("description", event_dict["explanation"]),
                json.dumps(event_dict.get("metadata", {})),
                event_dict.get("snapshot_path"),
                event_dict.get("clip_path"),
                event_dict.get("sync_state", "LOCAL_ONLY"),
                int(event_dict.get("sync_attempts", 0)),
                event_dict.get("last_sync_error"),
                event_dict.get("synced_utc"),
            ),
        )
        try:
            self._upsert_incident(event_dict)
            self._db.commit()
        except Exception:
            self._db.rollback()
            raise

    def _upsert_incident(self, event: dict) -> None:
        metadata = event.get("metadata") or {}
        incident_id = metadata.get("incident_id")
        if not incident_id:
            return
        row = self._db.execute("SELECT * FROM incidents WHERE incident_id=?", (incident_id,)).fetchone()
        signals = _json_list(row["signals"] if row else [])
        event_ids = _json_list(row["event_ids"] if row else [])
        track_ids = _json_list(row["track_ids"] if row else [])
        zone_ids = _json_list(row["zone_ids"] if row else [])
        reasons = _json_list(row["priority_reasons"] if row else [])
        for target, value in ((signals, event["event_type"]), (event_ids, event["event_id"]),
                              (track_ids, event.get("track_id")), (zone_ids, event.get("zone_id"))):
            if value is not None and value not in target:
                target.append(value)
        for reason in metadata.get("priority_reasons", []):
            if reason not in reasons:
                reasons.append(reason)
        severity_order = {"INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
        severity = event["severity"] if not row or severity_order.get(event["severity"], 0) > severity_order.get(row["severity"], 0) else row["severity"]
        title = " + ".join(str(item).replace("_", " ").title() for item in signals[:3])
        summary = f"{len(event_ids)} related signal(s) on camera {event['camera_id']}: {', '.join(signals)}"
        self._db.execute("""INSERT INTO incidents
            (incident_id,camera_id,first_seen,last_seen,severity,status,title,summary,signals,event_ids,track_ids,zone_ids,priority_reasons,event_count)
            VALUES (?,?,?,?,?,'NEW',?,?,?,?,?,?,?,?)
            ON CONFLICT(incident_id) DO UPDATE SET last_seen=excluded.last_seen,severity=excluded.severity,
            title=excluded.title,summary=excluded.summary,signals=excluded.signals,event_ids=excluded.event_ids,
            track_ids=excluded.track_ids,zone_ids=excluded.zone_ids,priority_reasons=excluded.priority_reasons,event_count=excluded.event_count""",
            (incident_id, event["camera_id"], row["first_seen"] if row else event["timestamp_utc"], event["timestamp_utc"], severity,
             title, summary, json.dumps(signals), json.dumps(event_ids), json.dumps(track_ids), json.dumps(zone_ids), json.dumps(reasons), len(event_ids)))

    def record_sighting(self, identity_kind: str, identity_value: str, camera_id: str, zone_id: str,
                        track_id: int, timestamp_utc: str, window_seconds: int = 86400) -> int:
        from datetime import datetime, timedelta
        threshold = (datetime.fromisoformat(timestamp_utc.replace("Z", "+00:00")) - timedelta(seconds=window_seconds)).isoformat()
        self._db.execute("INSERT INTO identity_sightings(identity_kind,identity_value,camera_id,zone_id,track_id,timestamp_utc) VALUES(?,?,?,?,?,?)",
                         (identity_kind, identity_value, camera_id, zone_id, track_id, timestamp_utc))
        count = self._db.execute("SELECT COUNT(*) FROM identity_sightings WHERE identity_kind=? AND identity_value=? AND timestamp_utc>=?",
                                 (identity_kind, identity_value, threshold)).fetchone()[0]
        self._db.commit()
        return int(count)

    def get_watchlist_plate(self, plate: str):
        return self._db.execute("SELECT * FROM plate_watchlist WHERE plate = ? AND enabled = 1", (plate.upper().replace(" ", ""),)).fetchone()

    def _create_face_gallery_tables(self) -> None:
        self._db.execute("""CREATE TABLE IF NOT EXISTS persons (
            person_id TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            category TEXT NOT NULL CHECK(category IN ('AUTHORIZED','WATCHLIST')),
            consent_reference TEXT NOT NULL,
            enabled INTEGER NOT NULL DEFAULT 1,
            created_utc TEXT NOT NULL,
            updated_utc TEXT NOT NULL
        )""")
        self._db.execute("""CREATE TABLE IF NOT EXISTS face_embeddings (
            embedding_id TEXT PRIMARY KEY,
            person_id TEXT NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
            model_name TEXT NOT NULL,
            embedding BLOB NOT NULL,
            dimension INTEGER NOT NULL,
            quality_score REAL NOT NULL,
            source_sha256 TEXT,
            created_utc TEXT NOT NULL
        )""")
        self._db.execute("CREATE INDEX IF NOT EXISTS idx_face_embeddings_person ON face_embeddings(person_id)")

    def upsert_person(self, person_id: str, display_name: str, category: str, consent_reference: str, timestamp_utc: str) -> None:
        self._db.execute("""INSERT INTO persons
            (person_id, display_name, category, consent_reference, enabled, created_utc, updated_utc)
            VALUES (?, ?, ?, ?, 1, ?, ?)
            ON CONFLICT(person_id) DO UPDATE SET
                display_name=excluded.display_name,
                category=excluded.category,
                consent_reference=excluded.consent_reference,
                enabled=1,
                updated_utc=excluded.updated_utc""",
            (person_id, display_name, category, consent_reference, timestamp_utc, timestamp_utc),
        )
        self._db.commit()

    def add_face_embedding(self, embedding_id: str, person_id: str, model_name: str,
                           embedding, quality_score: float, source_sha256: str | None,
                           timestamp_utc: str) -> None:
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        self._db.execute("""INSERT INTO face_embeddings
            (embedding_id, person_id, model_name, embedding, dimension, quality_score, source_sha256, created_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (embedding_id, person_id, model_name, vector.tobytes(), len(vector),
             float(quality_score), source_sha256, timestamp_utc),
        )
        self._db.commit()

    def load_face_embeddings(self) -> list[dict]:
        rows = self._db.execute("""SELECT p.person_id, p.display_name, p.category,
            e.embedding, e.dimension, e.model_name, e.quality_score
            FROM persons p JOIN face_embeddings e ON e.person_id = p.person_id
            WHERE p.enabled = 1 ORDER BY p.person_id, e.created_utc""").fetchall()
        results = []
        for row in rows:
            vector = np.frombuffer(row["embedding"], dtype=np.float32).copy()
            if len(vector) != row["dimension"]:
                continue
            item = dict(row)
            item["embedding"] = vector
            results.append(item)
        return results

    def list_persons(self) -> list[dict]:
        rows = self._db.execute("""SELECT p.person_id, p.display_name, p.category,
            p.consent_reference, p.enabled, p.created_utc, p.updated_utc,
            COUNT(e.embedding_id) AS embedding_count
            FROM persons p LEFT JOIN face_embeddings e ON e.person_id = p.person_id
            GROUP BY p.person_id ORDER BY p.display_name""").fetchall()
        return [dict(row) for row in rows]

    def close(self) -> None:
        """Close database connection."""
        if self._db:
            self._db.close()
