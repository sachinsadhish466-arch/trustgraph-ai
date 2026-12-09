"""Inspect schemas, row counts, column types, and licences across acquired datasets."""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.download_datasets import DATASET_CATALOG


def inspect_directory_data(target_dir: Path, max_sample_files: int = 5) -> dict[str, Any]:
    if not target_dir.exists():
        return {"exists": False, "files": [], "tables": []}

    data_files = sorted(
        [p for p in target_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".csv", ".parquet")]
    )
    tables: list[dict[str, Any]] = []
    for f in data_files[:max_sample_files]:
        try:
            df = pd.read_parquet(f) if f.suffix.lower() == ".parquet" else pd.read_csv(f, nrows=50000)
            tables.append(
                {
                    "file": str(f.relative_to(target_dir)),
                    "rows_inspected": int(len(df)),
                    "columns": int(len(df.columns)),
                    "schema": {str(c): str(dt) for c, dt in df.dtypes.items()},
                }
            )
        except Exception as exc:
            tables.append({"file": str(f.relative_to(target_dir)), "error": str(exc)})
    return {
        "exists": True,
        "total_data_files": len(data_files),
        "tables": tables,
    }


def main() -> None:
    report = {}
    for ds_id, meta in DATASET_CATALOG.items():
        report[ds_id] = {
            "name": meta["name"],
            "licence": meta["licence"],
            **inspect_directory_data(Path(meta["target_dir"])),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
