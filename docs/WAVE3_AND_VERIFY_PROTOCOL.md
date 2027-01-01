# Wave 2 Provenance Verification and Wave 3 Extraction Protocol

Read `C:\projects\gender-pay-gap\CLAUDE.md` and `C:\projects\gender-pay-gap\docs\WAVE2_PROTOCOL.md` first.

## 1. Mandatory Causal Conditioning Rule (from `CLAUDE.md`)

- Whenever extracting or replicating a wage/earnings study, **extract BOTH unconditional/pre-market specifications (`Tier 1` raw/cohort gaps and `Tier 2` age/schooling benchmarks) AND mediator/collider-conditioned specifications (`Tier 3` experience/hours and `Tier 4` occupation/industry/firm FE)** whenever the paper or dataset provides both. Never extract only an author's heavily controlled residual column, and never write prose claiming that occupation, firm, hours, or experience controls "explain away" the gender pay gap.
- For AKM matched employer-employee studies, record in `notes` (and `controls_occupation` / `controls_hours` / `controls_tenure`) whether those variables were absorbed *inside* the first-stage AKM worker-firm estimation step or omitted from the AKM step.

## 2. Deterministic PDF Provenance Verification (`verify_provenance.py`)

For every record extracted from a local PDF (`literature/pdfs/downloads/<study_id>/main.pdf`), run the official verifier script:

```powershell
uv run "C:\Users\Vikram\.gemini\config\plugins\scientific-literature\skills\dataset_curator\scripts\verify_provenance.py" `
  -i "C:\projects\gender-pay-gap\literature\pdfs\verified\<shard_id>\<study_id>.raw.json" `
  -o "C:\projects\gender-pay-gap\literature\pdfs\verified\<shard_id>\<study_id>.json" `
  -p "C:\projects\gender-pay-gap\literature\pdfs\downloads\<study_id>"
```

### How to format `provenance` so `verify_provenance.py` computes tight `[0, 1]` bounding boxes:

Populate top-level defaults (`paper_id`, `file_path`, `source_type` in `{"pdf_table", "pdf_text"}`, `type`: `"text"`, `page_number` >= 1, `row_anchor`, `target_text`) AND populate `provenance.fields` for the numeric measurements (`effect_size`, plus `std_error` and `sample_size` when non-null) using verbatim `target_text` as printed in the PDF alongside `normalized` when sign-flipped or converted:

```json
"provenance": {
  "paper_id": "blau_kahn_2017",
  "file_path": "C:/projects/gender-pay-gap/literature/pdfs/downloads/blau_kahn_2017/main.pdf",
  "source_type": "pdf_table",
  "type": "text",
  "page_number": 74,
  "row_anchor": "Total Pay Gap",
  "target_text": "Total Pay Gap 0.4770 100.0% 0.2314 100.0%",
  "fields": {
    "effect_size": {
      "target_text": "0.4770",
      "normalized": -0.477,
      "row_anchor": "Total Pay Gap"
    },
    "sample_size": {
      "page_number": 71,
      "source_type": "pdf_table",
      "target_text": "2,282",
      "normalized": 3773,
      "row_anchor": "Number of observations"
    }
  }
}
```

- After running `verify_provenance.py`, inspect `<study_id>.json.verification_report.json`.
- If `rejected_records > 0`, fix any wrong `page_number`, truncated `target_text`, or wrong `row_anchor` in `<study_id>.raw.json` and re-run (at most 2 repair rounds; **never** fabricate quotes to force a record to pass — drop any record that cannot be verified against the local PDF!).
- Convert the verified JSON records from `<study_id>.json` (preserving the enriched `provenance` object with its `[0, 1]` `box` coordinates!) into your assigned `catalog/estimate_shards/<shard_id>.jsonl` file and validate with `gpg.catalog.read_jsonl(..., EstimateRecord)`.

## 3. Downloading Open-Access PDFs Safely in Wave 3

- NBER working paper URLs of the form `https://www.nber.org/papers/wNNNNN` resolve directly to open PDFs at `https://www.nber.org/system/files/working_papers/wNNNNN/wNNNNN.pdf`.
- IZA Discussion Paper URLs resolve directly to open PDFs at `https://docs.iza.org/dpNNNNN.pdf`.
- Save downloaded PDFs under `C:\projects\gender-pay-gap\literature\pdfs\downloads\<study_id>\main.pdf` (gitignored). Verify `%PDF-` magic bytes before decomposing text/pages with `pypdfium2` / `pdfplumber` or `paper-processing/scripts/process_paper.py`.
- **STRICT COMPLIANCE RULE:** Never solve, click through, wait out, or bypass any CAPTCHA, Cloudflare Turnstile, anti-bot challenge, paywall, or HTTP 401/403 gate. If a PDF is gated or unavailable, skip it cleanly and move to the next open-access study.
