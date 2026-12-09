"""Phase 1C Dataset Materialisation, Disk Validation & Reproducibility Runner."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ml.evaluation.dataset_materialisation import (
    DATASET_SPECS,
    file_sha256,
    materialise_all,
    validate_persisted_dataset_from_disk,
    verify_reproducibility_in_tempdir,
)


def main() -> None:
    root = _ROOT
    mat_out = materialise_all(root, overwrite=False)
    print(f"MATERIALISED {len(mat_out['dataset_manifest'])} datasets, {mat_out['sha256_count']} SHA-256 checksums.")

    # Verify SHA256SUMS independently by reading every line and re-hashing
    sums_lines = (root / "data" / "manifests" / "SHA256SUMS").read_text(encoding="utf-8").strip().splitlines()
    sha_verification: list[dict[str, str | bool]] = []
    for line in sums_lines:
        expected_hash, relp = line.split("  ", 1)
        target = root / relp
        actual_hash = file_sha256(target) if target.exists() else "MISSING"
        match = actual_hash == expected_hash
        sha_verification.append(
            {"file_path": relp, "expected": expected_hash, "actual": actual_hash, "match": match}
        )
        if not match:
            raise AssertionError(f"SHA-256 mismatch for {relp}: {actual_hash} != {expected_hash}")

    disk_validation: dict[str, dict] = {}
    reproducibility_check: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        for name, spec in DATASET_SPECS.items():
            dv = validate_persisted_dataset_from_disk(spec, root)
            disk_validation[name] = dv
            rv = verify_reproducibility_in_tempdir(spec, root, tmp_path)
            reproducibility_check[name] = rv
            print(
                f"[{name}] disk_status={dv['status']} rows={dv['row_count']}x{dv['column_count']} "
                f"dups={dv['duplicate_records']} comp_viol={dv['component_split_violations']} "
                f"max_ov={dv['max_any_overlap']} regen={rv['status']} "
                f"content_hash_match={rv['canonical_content_identical']}"
            )

    summary = {
        "git_commit": mat_out["git_commit"],
        "generation_timestamp": mat_out["generation_timestamp"],
        "sha256_all_verified": all(bool(x["match"]) for x in sha_verification),
        "sha256_entries": sha_verification,
        "disk_validation": disk_validation,
        "reproducibility_verification": reproducibility_check,
    }
    out_path = root / "reports" / "leakage_audit" / "phase1c_verification_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"WROTE {out_path}")


if __name__ == "__main__":
    main()
