"""Minimal external C2 console for the existing IBVAP event WebSocket.

Usage:
  python tools/c2_demo_client.py
  python tools/c2_demo_client.py --url ws://127.0.0.1:8000/live/events
"""

from __future__ import annotations

import argparse
import asyncio
import json

import websockets


def display(event: dict) -> None:
    metadata = event.get("metadata") or {}
    identity = metadata.get("face_recognition") or metadata.get("identity") or {}
    anpr = metadata.get("anpr") or {}
    identity_text = identity.get("name") or identity.get("display_name") or identity.get("status") or "-"
    plate_text = anpr.get("plate") or metadata.get("plate") or "-"
    print(
        f"{event.get('timestamp') or event.get('timestamp_utc', '-')} | "
        f"{event.get('camera_id', '-')} | {event.get('event_type', '-')} | "
        f"{str(event.get('severity', '-')).upper()} | identity={identity_text} | plate={plate_text}",
        flush=True,
    )


async def listen(url: str, retry_seconds: float) -> None:
    while True:
        try:
            print(f"Connecting to {url} ...", flush=True)
            async with websockets.connect(url, ping_interval=20, ping_timeout=20) as socket:
                print("Connected. Waiting for IBVAP events.", flush=True)
                async for message in socket:
                    display(json.loads(message))
        except (OSError, websockets.WebSocketException, json.JSONDecodeError) as error:
            print(f"C2 feed unavailable: {error}; retrying in {retry_seconds:g}s", flush=True)
            await asyncio.sleep(retry_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Display IBVAP events as an external C2 console.")
    parser.add_argument("--url", default="ws://127.0.0.1:8000/live/events")
    parser.add_argument("--retry-seconds", type=float, default=3.0)
    args = parser.parse_args()
    try:
        asyncio.run(listen(args.url, max(0.5, args.retry_seconds)))
    except KeyboardInterrupt:
        print("\nC2 demo client stopped.")


if __name__ == "__main__":
    main()
