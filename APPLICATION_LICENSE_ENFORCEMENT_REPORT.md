# Application License Enforcement Report

- **Server-side enforcement**: FastAPI (`main.py`) and Redis queue (`job_store.py`) govern job submission, worker execution, and approved-only ZIP delivery.
- **Commercial model guard**: `COMMERCIAL_MODEL_INVENTORY.json` records admitted vs blocked models; `CodeFormer` and `InsightFace` remain blocked for commercial production.
