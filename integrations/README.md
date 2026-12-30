# Isolated CCTV & AI Integrations (`integrations/`)

This folder safely catalogs and integrates external open-source CCTV, NVR, AI model, and analytics repositories **without modifying or damaging** the core app (`ai/`, `backend/`, `frontend/`, `cloud_app.py`).

## Directory Layout
```text
integrations/
├── registry.json          # Master manifest of all researched repos, licenses & tasks
├── README.md              # This guide
├── adapters/              # Zero-crash lazy-loaded Python adapters (safe when deps missing)
└── vendor/                # Gitignored shallow clones created by scripts/import_integrations.py
```

## Safe Import Commands

List all cataloged integrations and check whether they are cloned locally:
```powershell
python scripts/import_integrations.py --list
```

Clone a specific pillar safely into `integrations/vendor/<pillar>/<id>` (`--depth 1`):
```powershell
python scripts/import_integrations.py --pillar night_vision
python scripts/import_integrations.py --pillar safety_hazards
python scripts/import_integrations.py --pillar anpr_identity_privacy
```

Clone specific repos by ID:
```powershell
python scripts/import_integrations.py --ids fast_alpr zero_dce supervision boxmot
```

Clone **every** repo in the catalog (gitignored — zero bloat to `INCEPTRIXXXZZZZ/INS`):
```powershell
python scripts/import_integrations.py --all
```

Dry-run first (see exact commands without cloning):
```powershell
python scripts/import_integrations.py --all --dry-run
```

## Standalone Heavy Services (Docker)
Run optional infrastructure side-by-side without polluting `.venv`:
```powershell
docker compose -f docker-compose.integrations.yml up -d go2rtc mediamtx qdrant
```
