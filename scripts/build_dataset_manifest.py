"""Build canonical dataset provenance manifest at data/manifests/datasets.json."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.download_datasets import DATASET_CATALOG, sha256_file


def build_manifest(output_path: str = "data/manifests/datasets.json") -> list[dict[str, Any]]:
    manifest_entries: list[dict[str, Any]] = []

    for ds_id, meta in DATASET_CATALOG.items():
        target = Path(meta["target_dir"])
        files = sorted([p for p in target.rglob("*") if p.is_file() and ".git" not in p.parts]) if target.exists() else []
        data_files = [p for p in files if p.suffix.lower() in (".csv", ".parquet")]

        file_names = [str(p.relative_to(target)) for p in data_files[:50]]
        file_sizes = {str(p.relative_to(target)): p.stat().st_size for p in data_files[:50]}
        checksums = {str(p.relative_to(target)): sha256_file(p) for p in data_files[:25]}

        row_count = 0
        col_count = 0
        schema: dict[str, str] = {}
        for p in data_files[:10]:
            try:
                df = pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)
                row_count += int(len(df))
                if not schema:
                    col_count = int(len(df.columns))
                    schema = {str(c): str(dt) for c, dt in df.dtypes.items()}
            except Exception:
                pass

        # Detect repository LICENSE file if present
        detected_licence = meta["licence"]
        for lic_candidate in ("LICENSE", "LICENSE.txt", "LICENSE.md"):
            lic_path = target / lic_candidate
            if lic_path.exists():
                first_line = lic_path.read_text(encoding="utf-8", errors="ignore").splitlines()[0:2]
                detected_licence = f"{meta['licence']} (Repo file: {' '.join(first_line)[:80]})"
                break

        status = "ACQUIRED" if files else "NOT_DOWNLOADED"
        manifest_entries.append(
            {
                "dataset_id": ds_id,
                "name": meta["name"],
                "domain": meta["domain"],
                "publisher": meta["publisher"],
                "source_url": meta["source_url"],
                "version": "1.0" if files else "N/A",
                "status": status,
                "download_date": datetime.now(timezone.utc).isoformat() if files else None,
                "licence": detected_licence if detected_licence else "UNKNOWN",
                "file_names": file_names,
                "file_sizes": file_sizes,
                "sha256": checksums,
                "row_count": row_count,
                "column_count": col_count,
                "schema": schema,
                "label_definition": meta["label_definition"],
                "limitations": meta["limitations"],
                "intended_usage": meta["intended_usage"],
                "commercial_usage_allowed": bool(meta["commercial_usage_allowed"]),
                "redistribution_allowed": bool(meta["redistribution_allowed"]),
            }
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest_entries, indent=2), encoding="utf-8")
    return manifest_entries


if __name__ == "__main__":
    entries = build_manifest()
    print(json.dumps([{"id": e["dataset_id"], "status": e["status"], "rows": e["row_count"]} for e in entries], indent=2))
