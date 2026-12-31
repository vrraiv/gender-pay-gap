# Subagent Collection Protocol

Each collection subagent operates on an assigned shard slug `<shard_id>` (for example, `01_surveys_meta_us_trends`) inside `C:\projects\gender-pay-gap` and writes only to its own shard files plus non-overlapping `replications/<study_id>/` folders via the `gpg` CLI.

## Assigned output files per shard

1. `catalog/shards/<shard_id>_studies.jsonl` – one JSON object per line matching `gpg.schema.StudyRecord`.
2. `catalog/shards/<shard_id>_packages.jsonl` – one JSON object per line matching `gpg.schema.ReplicationPackageRecord`.
3. `catalog/shards/<shard_id>_datasets.jsonl` – one JSON object per line matching `gpg.schema.DatasetRecord`.
4. `catalog/shards/<shard_id>_manual.jsonl` – one JSON object per line matching `gpg.schema.ManualRetrievalItem`.
5. `docs/lit_review/<shard_id>.md` – thematic synthesis note summarizing the empirical findings, specification debates, key estimates, and replication availability in that strand.

## Downloading open replication packages

Always run from `C:\projects\gender-pay-gap` using `uv run gpg`:

- **Harvard Dataverse:** `uv run gpg fetch-dataverse --study <study_id> --pid "doi:10.7910/DVN/XXXXXX" --year <YYYY> --venue "<Venue>"`
- **Borealis (Canadian Dataverse / CJE):** `uv run gpg fetch-dataverse --study <study_id> --pid "doi:10.5683/SP3/XXXXXX" --server "https://borealisdata.ca" --year <YYYY> --venue "Canadian Journal of Economics"`
- **Zenodo:** `uv run gpg fetch-zenodo --study <study_id> --record <RECORD_ID> --year <YYYY> --venue "<Venue>"`
- **GitHub:** `uv run gpg fetch-github --study <study_id> --repo "<owner>/<repo>" --year <YYYY> --venue "<Venue>"`
- **Direct open zip or script URL:** `uv run gpg fetch-url --study <study_id> --url "<https://...>" --title "<Title>" --source "<Archive Name>" --year <YYYY>`

## Mandatory compliance rules

- Never bypass, solve, wait out, or work around any CAPTCHA, Cloudflare Turnstile challenge, paywall, or login screen (including openICPSR login/Turnstile pages and publisher portals returning HTTP 401 or 403).
- Whenever `gpg fetch-*` exits with code 2 (`GATED_OR_SKIPPED`) or a deposit resides on openICPSR / a login-gated journal supplement, record its metadata in `<shard_id>_packages.jsonl` with `"retrieval_status": "gated_manual_retrieval"` and add a detailed entry to `<shard_id>_manual.jsonl` so the owner can retrieve it cleanly.
