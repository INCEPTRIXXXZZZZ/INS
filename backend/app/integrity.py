"""Small append-only hash chain for locally captured evidence."""

import hashlib
import json
import threading
import os
from datetime import datetime, timezone
from pathlib import Path


class AuditChain:
    def __init__(self, path: str):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self._last_hash = "GENESIS"
        self._last_size = 0

    @staticmethod
    def file_hash(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def append(self, action: str, event_id: str, files: list[Path]) -> dict:
        with self.lock:
            size = self.path.stat().st_size if self.path.exists() else 0
            previous = self._last_hash if size == self._last_size else "GENESIS"
            if size and size != self._last_size:
                with self.path.open(encoding="utf-8") as handle:
                    for line in handle:
                        previous = json.loads(line)["record_hash"]
            record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "action": action, "event_id": event_id,
                      "files": {str(path.name): self.file_hash(path) for path in files if path.exists()},
                      "file_paths": {str(path.name): os.path.relpath(path.resolve(), self.path.parent.resolve()) for path in files if path.exists()},
                      "previous_hash": previous}
            canonical = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
            record["record_hash"] = hashlib.sha256(canonical).hexdigest()
            with self.path.open("a", encoding="utf-8") as file: file.write(json.dumps(record, sort_keys=True) + "\n")
            self._last_hash = record["record_hash"]
            self._last_size = self.path.stat().st_size
            return record

    def verify(self, check_files: bool = False) -> dict:
        if not self.path.exists(): return {"valid": True, "records": 0, "reason": "no audit records"}
        previous = "GENESIS"; count = 0; checked = 0; unverifiable = 0
        try:
            with self.lock, self.path.open(encoding="utf-8") as handle:
                for line in handle:
                    record = json.loads(line); expected = record.pop("record_hash", None)
                    if record.get("previous_hash") != previous: return {"valid": False, "records": count, "reason": "chain link mismatch"}
                    actual = hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                    if actual != expected: return {"valid": False, "records": count, "reason": "record hash mismatch"}
                    if check_files:
                        for name, expected_file in record.get("files", {}).items():
                            relative = record.get("file_paths", {}).get(name)
                            if relative is None:
                                unverifiable += 1
                                continue
                            path = self.path.parent / relative
                            if not path.is_file() or self.file_hash(path) != expected_file:
                                return {"valid": False, "records": count, "reason": "evidence file missing or hash mismatch", "event_id": record["event_id"], "file": name}
                            checked += 1
                    previous = expected; count += 1
        except (OSError, ValueError, KeyError) as error:
            return {"valid": False, "records": count, "reason": f"Audit unreadable: {error}"}
        return {"valid": True, "records": count, "reason": "verified", "scope": "chain_and_available_file_paths" if check_files else "chain_only",
                "checked_files": checked, "legacy_files_without_paths": unverifiable}
