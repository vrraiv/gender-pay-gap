# Replication Notes: `morchio_moser_2026_aer`

## Citation and source

- **Paper:** Iacopo Morchio, Christian Moser (2026), "The Gender Pay Gap: Micro Sources and Macro Consequences", American Economic Review
- **DOI:** 10.1257/aer.20231107
- **Archive:** GitHub (https://github.com/economoser/MM2026)
- **Licence:** MIT
- **Replication tier:** `tier3_code_audit_restricted_data`

## Program structure and dependencies

- **Total files inventoried:** 693 (74,233,661 bytes)
- **Languages detected:** matlab, stata
- **Probable entry-point scripts:** `MM2026-main/code/cleaning_rais/RAIS_0_MASTER.do`, `MM2026-main/code/cleaning_orbis/ORBIS_0_MASTER.do`, `MM2026-main/code/data/MM_0_MASTER.do`
- **Detected package dependencies:** stata (avar, binscatter, chunky, confirmdir, egenmore, estout, esttab, ftools, group3hdfe, gtools, ivreghdfe, moremata, oaxaca, reghdfe, tuples)

## Audit log

- **Status:** `downloaded_and_inventoried`
- **Notes:** Full Stata and MATLAB replication repository (693 files, MIT License) including RAIS cleaning pipeline, AKM and leave-out variance decompositions, equilibrium search-and-amenities model estimation, and precomputed MATLAB calibration inputs. Requires confidential identified RAIS (1985-2018) and proprietary Orbis Historical firm financials for raw Part 1-2 rebuilds.
