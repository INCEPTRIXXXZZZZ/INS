"""
IBVAP WebSocket — Real-time event broadcasting.
"""

import json
import asyncio
from typing import List
from fastapi import WebSocket, WebSocketDisconnect


class ConnectionManager:
    """Manages WebSocket connections for live event streaming."""

    def __init__(self):
        self.active_connections: List[WebSocket] = []
        self._broadcast_lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket) -> None:
        """Accept and register a new WebSocket connection."""
        await websocket.accept()
        self.active_connections.append(websocket)
        print(f"[WebSocket] Client connected. Total: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket) -> None:
        """Remove a disconnected WebSocket."""
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        print(f"[WebSocket] Client disconnected. Total: {len(self.active_connections)}")

    async def broadcast_event(self, event_data: dict) -> None:
        """Broadcast an event to all connected clients."""
        if not self.active_connections:
            return

        message = json.dumps(event_data)
        async def send(connection):
            try:
                await asyncio.wait_for(connection.send_text(message), timeout=2.0)
            except Exception:
                self.disconnect(connection)
        async with self._broadcast_lock:
            await asyncio.gather(*(send(connection) for connection in list(self.active_connections)))


# Global connection manager instance
ws_manager = ConnectionManager()
