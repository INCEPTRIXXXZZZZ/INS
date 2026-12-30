"""Optional SigLIP + Qdrant semantic video search adapter."""

from __future__ import annotations

from typing import Any
from integrations.adapters.base import IntegrationAdapter


class SemanticSearchAdapter(IntegrationAdapter):
    integration_id = "semantic_video_search"
    pip_package = "qdrant-client"
    hf_model = "google/siglip-base-patch16-224"

    def __init__(self, qdrant_url: str = "http://127.0.0.1:6333", collection: str = "cctv_frames"):
        self.qdrant_url = qdrant_url
        self.collection = collection

    def is_available(self) -> bool:
        return self.has_module("qdrant_client") and self.has_module("transformers")

    def search(self, query_vector: list[float], limit: int = 10, camera_id: str | None = None) -> list[dict[str, Any]]:
        if not self.is_available():
            raise RuntimeError("Install optional packages: pip install qdrant-client transformers")
        from qdrant_client import QdrantClient  # type: ignore
        from qdrant_client.http import models  # type: ignore

        client = QdrantClient(url=self.qdrant_url)
        qfilter = None
        if camera_id:
            qfilter = models.Filter(
                must=[models.FieldCondition(key="camera_id", match=models.MatchValue(value=camera_id))]
            )
        hits = client.search(
            collection_name=self.collection,
            query_vector=query_vector,
            query_filter=qfilter,
            limit=limit,
        )
        return [{"id": h.id, "score": float(h.score), "payload": h.payload} for h in hits]
