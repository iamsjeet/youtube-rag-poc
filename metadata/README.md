# Local Metadata Directory

Local project datasets are **intentionally excluded from Git** and source archives:

- `videos.csv` — Your local video manifest (excluded by `.gitignore`).
- `raw_metadata.json` — Raw metadata retrieved locally (excluded).
- `ingestion_ledger.json` — Local incremental ingestion state (excluded).

## Getting Started

Copy `videos.example.csv` to `videos.csv` (or generate it locally with `src.metadata_enrichment` from your own `input/videos.txt`):

```powershell
Copy-Item metadata\videos.example.csv metadata\videos.csv
```

Replace the placeholder rows with your authorized video records before running ingestion. Do not commit real private video inventories or generated ledgers.
