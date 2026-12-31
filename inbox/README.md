# Manual retrieval dropbox

Place archives, journal supplements, or public-use extracts listed in [MANUAL_RETRIEVAL.md](../MANUAL_RETRIEVAL.md) inside `inbox/<item_id>/` (or directly in `inbox/` named `<study_id>.zip`).

Once files are placed here, run:

```powershell
uv run gpg ingest --study <study_id> --archive inbox/<filename>.zip
```

The ingestion command verifies the SHA-256 checksum, unpacks the contents into `replications/<study_id>/upstream/extracted/`, records every script and data file in `replications/<study_id>/inventory.json`, and updates `replications/<study_id>/manifest.json`. Everything inside `inbox/` except this `README.md` is ignored by Git.
