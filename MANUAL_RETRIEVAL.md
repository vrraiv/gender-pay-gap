# Manual Retrieval Queue

Several major archives in economics require an interactive researcher login, an anti-bot verification step, or a public-use data extract agreement before files can be downloaded. Rather than attempting to bypass access controls or verification gates, the pipeline records every gated package and dataset in `catalog/manual_retrieval.jsonl` and summarizes them below for owner retrieval.

Once you download an archive from this list, place it in `inbox/` using the suggested file name and run `uv run gpg ingest --study <study_id> --archive inbox/<filename>` so that its scripts and checksums are added to `replications/<study_id>/`.

## Gated replication packages and journal supplements

No items are currently queued in this category.

## Public-use and scientific-use microdata extracts

No items are currently queued in this category.
