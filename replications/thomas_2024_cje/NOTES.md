# Replication Notes: `thomas_2024_cje`

## Citation and source

- **Paper:** Jasmin Thomas (2024), "Free, full-day programming for four-year-old children in Nova Scotia and women's labour market outcomes", Canadian Journal of Economics
- **DOI:** 10.1111/caje.12704
- **Archive:** Borealis Dataverse (https://doi.org/10.5683/SP3/FG3V3R)
- **Licence:** CC BY-NC 4.0
- **Replication tier:** `tier3_code_audit_restricted_data`

## Program structure and dependencies

- **Total files inventoried:** 119 (4,117,746 bytes)
- **Languages detected:** stata
- **Probable entry-point scripts:** `01_merging lfs postal codes and lfs raw files.do`, `07_analysis.do`, `16_results for men.do`
- **Detected package dependencies:** stata (csdid, drdid)

## Audit log

- **Status:** `downloaded_and_inventoried`
- **Notes:** Complete 16-step Stata pipeline (including Callaway-Sant'Anna csdid and Goodman-Bacon bacondecomp) evaluating Nova Scotia's universal pre-primary rollout on maternal vs paternal labour supply, hours, and earnings; requires CRDCN LFS Master Files with 6-digit postal codes (PCCF).
