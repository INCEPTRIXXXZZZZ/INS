"""Isolated optional adapters for external CCTV & AI integrations."""

from integrations.adapters.base import IntegrationAdapter
from integrations.adapters.registry_status import get_integrations_status

__all__ = ["IntegrationAdapter", "get_integrations_status"]
