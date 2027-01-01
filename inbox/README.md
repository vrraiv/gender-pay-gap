# Manual Retrieval Inbox

Drop archives or public-use microdata extracts downloaded from [MANUAL_RETRIEVAL.md](../MANUAL_RETRIEVAL.md) or [PHASE_A_SHORTLIST.md](../PHASE_A_SHORTLIST.md) into this directory, then run:

```powershell
uv run gpg ingest-inbox
```

The `ingest-inbox` command matches files automatically by target filename, openICPSR project number (such as `112751-V1.zip`), Harvard Dataverse persistent identifier, publisher supplement filename, or study/dataset slug. All raw archives and data files placed here remain gitignored and mirror to Cloudflare R2 via `uv run gpg r2-push`.
