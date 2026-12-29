"""Consent-gated CLI enrollment for the local IBVAP face gallery."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ai.face_recognition import FaceRecognitionService
from backend.app.database import SyncDatabase


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(description="Manage consented IBVAP demo identities")
    subcommands = command.add_subparsers(dest="command", required=True)

    enroll = subcommands.add_parser("enroll", help="Extract and store one face embedding")
    enroll.add_argument("--image", required=True, help="Local consented portrait image")
    enroll.add_argument("--person-id", required=True, help="Stable non-secret identifier")
    enroll.add_argument("--name", required=True, help="Display name for operators")
    enroll.add_argument("--category", required=True, choices=("AUTHORIZED", "WATCHLIST"))
    enroll.add_argument(
        "--consent-reference",
        required=True,
        help="Demo consent/policy reference; raw images are not copied into the gallery",
    )
    subcommands.add_parser("list", help="List enrolled identities without exporting embeddings")
    return command


def main() -> int:
    args = parser().parse_args()
    database = SyncDatabase(str(PROJECT_ROOT / "data" / "events.db"))
    database.init()
    try:
        if args.command == "list":
            print(json.dumps(database.list_persons(), indent=2))
            return 0

        image_path = Path(args.image).expanduser().resolve()
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        source_bytes = image_path.read_bytes()
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not decode image: {image_path}")
        service = FaceRecognitionService(
            PROJECT_ROOT,
            database,
            enabled=True,
            config={"similarity_threshold": 0.45},
        )
        if not service.enabled:
            raise RuntimeError(service.status)
        result = service.enroll_identity(
            image,
            args.person_id,
            args.name,
            args.category,
            args.consent_reference,
            source_bytes,
        )
        print(json.dumps(result, indent=2))
        return 0
    except Exception as error:
        print(f"Enrollment failed: {error}", file=sys.stderr)
        return 1
    finally:
        database.close()


if __name__ == "__main__":
    raise SystemExit(main())
