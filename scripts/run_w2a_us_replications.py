# SPDX-License-Identifier: MIT
"""Master Wave 2A runner (`w2a_us_cps_nlsy`) executing all U.S. CPS/NLSY replications.

Runs:
1. 45-year Harmonized NBER CPS MORG specification ladder & FFL RIF quantiles (`scripts/w2a_us_cps_ladder.py`)
2. Machado (2017, JAE) CPS ASEC, June Fertility, Matched CPS & NLSY79 (`replications/machado_2017/harness/run_replication.py`)
3. Baltagi & Ghosh (2017, JAE) / FFL (2009) March CPS full-time & MORG RIF decompositions (`replications/baltagi_ghosh_2017/harness/run_replication.py`)
4. Cha & Weeden (2014, ASR) CPS MORG overwork & slow gender wage convergence (`replications/cha_weeden_2014_asr/harness/run_replication.py`)
5. Wasserman (2023, REStud) CPS physician hours & residency duty-hour reform (`replications/wasserman_2023_restud/harness/run_replication.py`)

Validates every row against `gpg.schema.EstimateRecord` and writes `catalog/estimate_shards/w2a_us_cps_nlsy.jsonl`.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

from gpg.catalog import read_jsonl
from gpg.paths import CATALOG_DIR, REPLICATIONS_DIR, REPO_ROOT
from gpg.schema import EstimateRecord


def _load_module(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    cps_mod = _load_module("w2a_us_cps_ladder", REPO_ROOT / "scripts" / "w2a_us_cps_ladder.py")
    mach_mod = _load_module(
        "machado_2017_rep", REPLICATIONS_DIR / "machado_2017" / "harness" / "run_replication.py"
    )
    bg_mod = _load_module(
        "baltagi_ghosh_2017_rep",
        REPLICATIONS_DIR / "baltagi_ghosh_2017" / "harness" / "run_replication.py",
    )
    cw_mod = _load_module(
        "cha_weeden_2014_rep",
        REPLICATIONS_DIR / "cha_weeden_2014_asr" / "harness" / "run_replication.py",
    )
    was_mod = _load_module(
        "wasserman_2023_rep",
        REPLICATIONS_DIR / "wasserman_2023_restud" / "harness" / "run_replication.py",
    )

    all_records: list[EstimateRecord] = []
    for runner in (
        cps_mod.run_cps_morg_ladder,
        mach_mod.run_machado_2017_replication,
        bg_mod.run_baltagi_ghosh_2017_replication,
        cw_mod.run_cha_weeden_2014_replication,
        was_mod.run_wasserman_2023_replication,
    ):
        recs, _ = runner()
        all_records.extend(recs)

    # Strict QA checks: unique estimate_id, finite effect_size & std_error > 0, female_minus_male_sign=True, existing provenance file
    seen_ids: set[str] = set()
    for rec in all_records:
        validated = EstimateRecord.model_validate(rec.model_dump())
        if validated.estimate_id in seen_ids:
            raise ValueError(f"Duplicate estimate_id: {validated.estimate_id}")
        seen_ids.add(validated.estimate_id)
        if not validated.female_minus_male_sign:
            raise ValueError(f"female_minus_male_sign must be True on {validated.estimate_id}")
        if not math.isfinite(validated.effect_size):
            raise ValueError(f"Non-finite effect_size on {validated.estimate_id}")
        if (
            validated.std_error is None
            or not math.isfinite(validated.std_error)
            or validated.std_error <= 0
        ):
            raise ValueError(f"Invalid std_error on {validated.estimate_id}: {validated.std_error}")
        if not validated.provenance or not validated.provenance.get("file_path"):
            raise ValueError(f"Missing provenance.file_path on {validated.estimate_id}")
        if not Path(validated.provenance["file_path"]).exists():
            raise FileNotFoundError(
                f"Provenance file_path does not exist for {validated.estimate_id}: {validated.provenance['file_path']}"
            )

    shard_dir = CATALOG_DIR / "estimate_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shard_dir / "w2a_us_cps_nlsy.jsonl"
    lines = [json.dumps(r.model_dump(), ensure_ascii=False) for r in all_records]
    shard_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    reloaded = read_jsonl(shard_path, EstimateRecord)
    print(f"\n[SUCCESS] Wrote and validated {len(reloaded)} EstimateRecord rows -> {shard_path}")


if __name__ == "__main__":
    main()
