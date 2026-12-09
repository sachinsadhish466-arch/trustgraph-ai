"""Phase 1C Regression Tests: Dataset Materialisation, Manifests, SHA-256, and Reproducibility."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml.evaluation.dataset_materialisation import (
    DATASET_SPECS,
    canonicalize_dataframe,
    file_sha256,
    materialise_all,
    validate_persisted_dataset_from_disk,
    verify_reproducibility_in_tempdir,
)

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_1_2_all_datasets_and_partitions_exist_with_expected_rows():
    for name, spec in DATASET_SPECS.items():
        raw_path = REPO_ROOT / spec.raw_relpath
        assert raw_path.exists(), f"Missing frozen source Parquet: {raw_path}"
        df = pd.read_parquet(raw_path)
        assert len(df) == spec.expected_rows, f"{name} expected {spec.expected_rows}, got {len(df)}"

        split_dir = REPO_ROOT / spec.split_reldir
        for part in ("train", "validation", "test"):
            p_path = split_dir / f"{part}.parquet"
            assert p_path.exists(), f"Missing partition Parquet: {p_path}"


def test_3_schema_validation_against_dataset_manifest():
    manifest = json.loads((REPO_ROOT / "data" / "manifests" / "dataset_manifest.json").read_text(encoding="utf-8"))
    by_name = {entry["dataset_name"]: entry for entry in manifest}
    assert set(by_name.keys()) == set(DATASET_SPECS.keys())

    for name, spec in DATASET_SPECS.items():
        df = canonicalize_dataframe(pd.read_parquet(REPO_ROOT / spec.raw_relpath))
        entry = by_name[name]
        assert len(df.columns) == entry["column_count"]
        expected_cols = [c["name"] for c in entry["feature_schema"]]
        assert list(df.columns) == expected_cols
        for col_spec in entry["feature_schema"]:
            col = col_spec["name"]
            assert str(df[col].dtype) == col_spec["dtype"]
            if not col_spec["nullable"]:
                assert int(df[col].isna().sum()) == 0, f"{name}.{col} has unexpected nulls"


def test_4_5_6_7_8_independent_disk_validation_completeness_overlap_and_balance():
    for name, spec in DATASET_SPECS.items():
        res = validate_persisted_dataset_from_disk(spec, REPO_ROOT)
        assert res["status"] == "PASS", f"{name} failed independent disk validation: {res}"
        assert res["expected_row_count_match"] is True
        assert res["duplicate_records"] == 0
        assert res["id_completeness_ok"] is True
        assert res["component_split_violations"] == 0
        assert res["max_any_overlap"] == 0
        for part, stats in res["partition_class_distribution"].items():
            assert stats["total"] > 0 and stats["pos"] > 0 and stats["neg"] > 0, (
                f"{name}.{part} invalid class balance: {stats}"
            )


def test_9_10_sha256sums_and_manifests_match_disk_files():
    sums_path = REPO_ROOT / "data" / "manifests" / "SHA256SUMS"
    assert sums_path.exists()
    lines = sums_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 16  # 4 source datasets + 12 partitions

    disk_hashes: dict[str, str] = {}
    for line in lines:
        expected_digest, relp = line.split("  ", 1)
        full_p = REPO_ROOT / relp
        assert full_p.exists(), f"File listed in SHA256SUMS missing: {full_p}"
        actual_digest = file_sha256(full_p)
        assert actual_digest == expected_digest, f"SHA256 mismatch on {relp}"
        disk_hashes[relp] = actual_digest

    ds_manifest = json.loads((REPO_ROOT / "data" / "manifests" / "dataset_manifest.json").read_text(encoding="utf-8"))
    for entry in ds_manifest:
        p = REPO_ROOT / entry["file_path"]
        assert p.stat().st_size == entry["file_size"]
        assert disk_hashes[entry["file_path"]] == entry["sha256_checksum"]

    sp_manifest = json.loads((REPO_ROOT / "data" / "manifests" / "split_manifest.json").read_text(encoding="utf-8"))
    assert len(sp_manifest) == 4
    for entry in sp_manifest:
        assert entry["overlap_verification_status"]["status"] == "PASS"
        assert entry["overlap_verification_status"]["max_cross_partition_overlap"] == 0
        assert entry["component_counts"]["component_split_violations"] == 0
        sum_rows = (
            entry["training_row_count"]
            + entry["validation_row_count"]
            + entry["test_row_count"]
        )
        src_entry = next(d for d in ds_manifest if d["dataset_name"] == entry["source_dataset"])
        assert sum_rows == src_entry["row_count"]
        for pinfo in entry["partitions"].values():
            p_path = REPO_ROOT / pinfo["file_path"]
            assert p_path.stat().st_size == pinfo["file_size"]
            assert disk_hashes[pinfo["file_path"]] == pinfo["sha256"]


def test_11_deterministic_regeneration_in_tempdir(tmp_path):
    for name, spec in DATASET_SPECS.items():
        res = verify_reproducibility_in_tempdir(spec, REPO_ROOT, tmp_path)
        assert res["status"] == "PASS", f"{name} reproducibility check failed: {res}"
        assert res["rows_identical"] is True
        assert res["columns_identical"] is True
        assert res["dtypes_identical"] is True
        assert res["canonical_content_identical"] is True


def test_12_frozen_dataset_immutability_and_historical_reports_preserved():
    with pytest.raises(FileExistsError):
        materialise_all(REPO_ROOT, overwrite=False)

    historical_reports = [
        REPO_ROOT / "reports" / "JOINT_ENTITY_ISOLATION_REMEDIATION.md",
        REPO_ROOT / "reports" / "ENTITY_SPLIT_OVERLAP_MATRIX.json",
        REPO_ROOT / "reports" / "ENTITY_SPLIT_SAMPLE_DISTRIBUTION.json",
        REPO_ROOT / "reports" / "PHASE_1_VALIDATION_INTEGRITY_SUMMARY.md",
    ]
    for rep in historical_reports:
        assert rep.exists(), f"Historical Phase 1 report missing: {rep}"
