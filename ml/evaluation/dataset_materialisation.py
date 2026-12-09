"""Phase 1C Dataset Materialisation, Canonical Checksumming & Independent Disk Validation."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from database.seed.generators import (
    generate_banking_dataset,
    generate_insurance_claims_dataset,
    generate_lending_dataset,
)
from ml.evaluation.entity_isolation import (
    compute_joint_connected_components,
    compute_overlap_matrix,
    split_by_joint_entity_components,
)
from ml.evaluation.generator_and_validation_audit import generate_hard_overlapping_banking


@dataclass(frozen=True)
class SyntheticDatasetSpec:
    name: str
    version: str
    seed: int
    split_seed: int
    expected_rows: int
    id_col: str
    label_col: str
    ts_col: str
    entity_namespaces: list[tuple[str, str]]
    all_entity_cols: list[str]
    numeric_cols: list[str]
    generator_fn: Callable[[], pd.DataFrame]
    generator_qualname: str
    raw_relpath: str
    split_reldir: str


def _make_specs() -> dict[str, SyntheticDatasetSpec]:
    return {
        "banking": SyntheticDatasetSpec(
            name="banking",
            version="v1",
            seed=42,
            split_seed=42,
            expected_rows=5000,
            id_col="transaction_id",
            label_col="is_fraud_label",
            ts_col="timestamp",
            entity_namespaces=[
                ("account", "sender_account_token"),
                ("account", "receiver_account_token"),
                ("device", "device_token"),
                ("ip", "ip_token"),
            ],
            all_entity_cols=[
                "sender_account_token",
                "receiver_account_token",
                "device_token",
                "ip_token",
                "merchant_token",
            ],
            numeric_cols=["amount", "beneficiary_age"],
            generator_fn=lambda: generate_banking_dataset(n_transactions=5000, seed=42),
            generator_qualname="database.seed.generators.generate_banking_dataset(n_transactions=5000, seed=42)",
            raw_relpath="data/synthetic/banking/banking_v1.parquet",
            split_reldir="data/processed/banking",
        ),
        "insurance": SyntheticDatasetSpec(
            name="insurance",
            version="v1",
            seed=42,
            split_seed=42,
            expected_rows=2600,
            id_col="claim_id",
            label_col="is_fraud_label",
            ts_col="submission_date",
            entity_namespaces=[
                ("claimant", "claimant_token"),
                ("provider", "provider_token"),
                ("agent", "agent_token"),
                ("payment", "payment_account_token"),
            ],
            all_entity_cols=[
                "claimant_token",
                "policy_token",
                "provider_token",
                "agent_token",
                "payment_account_token",
                "supporting_document_hashes",
            ],
            numeric_cols=["claim_amount"],
            generator_fn=lambda: generate_insurance_claims_dataset(n_claims=2600, seed=42),
            generator_qualname="database.seed.generators.generate_insurance_claims_dataset(n_claims=2600, seed=42)",
            raw_relpath="data/synthetic/insurance/insurance_v1.parquet",
            split_reldir="data/processed/insurance",
        ),
        "lending": SyntheticDatasetSpec(
            name="lending",
            version="v1",
            seed=42,
            split_seed=42,
            expected_rows=2600,
            id_col="application_id",
            label_col="is_anomaly_label",
            ts_col="application_timestamp",
            entity_namespaces=[
                ("applicant", "applicant_token"),
                ("device", "device_token"),
                ("bank", "bank_account_token"),
                ("introducer", "introducer_token"),
            ],
            all_entity_cols=[
                "applicant_token",
                "device_token",
                "bank_account_token",
                "introducer_token",
                "document_hashes",
            ],
            numeric_cols=["requested_amount"],
            generator_fn=lambda: generate_lending_dataset(n_apps=2600, seed=42),
            generator_qualname="database.seed.generators.generate_lending_dataset(n_apps=2600, seed=42)",
            raw_relpath="data/synthetic/lending/lending_v1.parquet",
            split_reldir="data/processed/lending",
        ),
        "hard_banking": SyntheticDatasetSpec(
            name="hard_banking",
            version="v1",
            seed=101,
            split_seed=42,
            expected_rows=4000,
            id_col="transaction_id",
            label_col="is_fraud_label",
            ts_col="timestamp",
            entity_namespaces=[
                ("account", "sender_account_token"),
                ("account", "receiver_account_token"),
                ("device", "device_token"),
                ("ip", "ip_token"),
            ],
            all_entity_cols=[
                "sender_account_token",
                "receiver_account_token",
                "device_token",
                "ip_token",
            ],
            numeric_cols=["amount", "beneficiary_age"],
            generator_fn=lambda: generate_hard_overlapping_banking(n_transactions=4000, seed=101),
            generator_qualname="ml.evaluation.generator_and_validation_audit.generate_hard_overlapping_banking(n_transactions=4000, seed=101)",
            raw_relpath="data/synthetic/hard_banking/hard_banking_v1.parquet",
            split_reldir="data/processed/hard_banking",
        ),
    }


DATASET_SPECS: dict[str, SyntheticDatasetSpec] = _make_specs()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_cell(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, np.ndarray):
        return [_canonical_cell(x) for x in val.tolist()]
    if isinstance(val, (list, tuple)):
        return [_canonical_cell(x) for x in val]
    try:
        if pd.isna(val):
            return None
    except Exception:
        pass
    if isinstance(val, pd.Timestamp):
        return val.isoformat()
    if isinstance(val, datetime):
        return val.isoformat()
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return round(float(val), 8)
    return str(val)


def canonicalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy where ndarray cells (from Arrow list columns) become Python lists cleanly."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].map(
                lambda x: x.tolist() if isinstance(x, np.ndarray) else x
            )
    return out


def canonical_content_sha256(df: pd.DataFrame) -> str:
    """Deterministic SHA-256 over schema + canonical row values, independent of Parquet file metadata."""
    h = hashlib.sha256()
    header = {"columns": [str(c) for c in df.columns], "rows": len(df)}
    h.update((json.dumps(header, sort_keys=True) + "\n").encode("utf-8"))
    for row in df.itertuples(index=False, name=None):
        norm_row = [_canonical_cell(v) for v in row]
        h.update((json.dumps(norm_row, ensure_ascii=True) + "\n").encode("utf-8"))
    return h.hexdigest()


def _git_commit(root: Path) -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        return out
    except Exception:
        return "unknown"


def _flatten_hashable_col(series: pd.Series) -> pd.Series:
    return series.map(lambda x: json.dumps(_canonical_cell(x), sort_keys=True))


def _row_duplicate_count(df: pd.DataFrame) -> int:
    norm_df = pd.DataFrame({col: _flatten_hashable_col(df[col]) for col in df.columns})
    return int(norm_df.duplicated().sum())


def _token_set_for_col(series: pd.Series) -> set[str]:
    tokens: set[str] = set()
    for val in series.tolist():
        if val is None:
            continue
        if isinstance(val, np.ndarray):
            for item in val.tolist():
                if item is not None and str(item).strip():
                    tokens.add(str(item).strip())
            continue
        if isinstance(val, (list, tuple)):
            for item in val:
                if item is not None and str(item).strip():
                    tokens.add(str(item).strip())
            continue
        try:
            if pd.isna(val):
                continue
        except Exception:
            pass
        s = str(val).strip()
        if s:
            tokens.add(s)
    return tokens


def validate_persisted_dataset_from_disk(
    spec: SyntheticDatasetSpec,
    root: Path,
) -> dict[str, Any]:
    """Independently reload raw + train/validation/test Parquet files and run full integrity checks."""
    raw_path = root / spec.raw_relpath
    split_dir = root / spec.split_reldir
    split_paths = {
        "train": split_dir / "train.parquet",
        "validation": split_dir / "validation.parquet",
        "test": split_dir / "test.parquet",
    }

    if not raw_path.exists():
        return {"dataset": spec.name, "status": "BLOCKED", "reason": f"Missing source file {raw_path}"}
    for sp_name, sp_path in split_paths.items():
        if not sp_path.exists():
            return {"dataset": spec.name, "status": "BLOCKED", "reason": f"Missing partition {sp_name}: {sp_path}"}

    raw_df = canonicalize_dataframe(pd.read_parquet(raw_path))
    parts = {k: canonicalize_dataframe(pd.read_parquet(p)) for k, p in split_paths.items()}

    # Map to compute_overlap_matrix expected keys cleanly
    parts_for_ov = {"train": parts["train"], "val": parts["validation"], "test": parts["test"]}
    ov_primary = compute_overlap_matrix(
        parts_for_ov,
        [c for _, c in spec.entity_namespaces],
        spec.label_col,
        cross_role_namespaces=spec.entity_namespaces,
    )

    # Extra overlap check covering ALL entity columns (including policy_token, merchant_token, list document hashes)
    all_col_overlap: dict[str, int] = {}
    for col in spec.all_entity_cols:
        t_tr = _token_set_for_col(parts["train"][col])
        t_va = _token_set_for_col(parts["validation"][col])
        t_te = _token_set_for_col(parts["test"][col])
        all_col_overlap[col] = len(t_tr & t_va) + len(t_tr & t_te) + len(t_va & t_te)

    # Completeness & zero-duplication across splits using exact primary IDs
    raw_ids = raw_df[spec.id_col].astype(str).tolist()
    split_ids = (
        parts["train"][spec.id_col].astype(str).tolist()
        + parts["validation"][spec.id_col].astype(str).tolist()
        + parts["test"][spec.id_col].astype(str).tolist()
    )
    raw_id_set = set(raw_ids)
    split_id_set = set(split_ids)
    id_completeness_ok = (
        len(raw_ids) == spec.expected_rows
        and len(raw_id_set) == len(raw_ids)
        and len(split_ids) == len(raw_ids)
        and len(split_id_set) == len(split_ids)
        and raw_id_set == split_id_set
    )

    # Independent connected-component integrity from reloaded source + partition membership
    id_to_part: dict[str, str] = {}
    for pname, pdf in parts.items():
        for pid in pdf[spec.id_col].astype(str).tolist():
            id_to_part[pid] = pname

    _, comps, _ = compute_joint_connected_components(raw_df, spec.entity_namespaces)
    comp_split_violations = 0
    for idxs in comps.values():
        assigned = {id_to_part[str(raw_df.iloc[i][spec.id_col])] for i in idxs}
        if len(assigned) != 1:
            comp_split_violations += 1

    comp_sizes = sorted((len(v) for v in comps.values()), reverse=True)

    # Null counts, dtypes, duplicate records, positive/negative counts, numeric stats, entity uniqueness
    null_counts = {col: int(raw_df[col].isna().sum()) for col in raw_df.columns}
    dup_rows = _row_duplicate_count(raw_df)
    entity_uniqueness = {col: len(_token_set_for_col(raw_df[col])) for col in spec.all_entity_cols}
    feature_distributions = {
        col: {
            "min": round(float(pd.to_numeric(raw_df[col]).min()), 2),
            "median": round(float(pd.to_numeric(raw_df[col]).median()), 2),
            "mean": round(float(pd.to_numeric(raw_df[col]).mean()), 2),
            "max": round(float(pd.to_numeric(raw_df[col]).max()), 2),
        }
        for col in spec.numeric_cols
    }

    part_class_dist = {}
    for pname, pdf in parts.items():
        pos = int(pdf[spec.label_col].sum())
        tot = len(pdf)
        part_class_dist[pname] = {
            "total": tot,
            "pos": pos,
            "neg": tot - pos,
            "pos_pct": round((100.0 * pos / tot) if tot else 0.0, 2),
        }

    both_classes_all = all(d["pos"] > 0 and d["neg"] > 0 and d["total"] > 0 for d in part_class_dist.values())
    max_all_ov = max([ov_primary["max_cross_partition_overlap"], *all_col_overlap.values()])

    passed = (
        len(raw_df) == spec.expected_rows
        and id_completeness_ok
        and dup_rows == 0
        and comp_split_violations == 0
        and max_all_ov == 0
        and both_classes_all
    )

    return {
        "dataset": spec.name,
        "status": "PASS" if passed else "BLOCKED",
        "row_count": len(raw_df),
        "column_count": len(raw_df.columns),
        "expected_row_count_match": len(raw_df) == spec.expected_rows,
        "duplicate_records": dup_rows,
        "id_completeness_ok": id_completeness_ok,
        "positive_count": int(raw_df[spec.label_col].sum()),
        "negative_count": int((raw_df[spec.label_col] == 0).sum()),
        "null_counts": null_counts,
        "entity_uniqueness": entity_uniqueness,
        "feature_distributions": feature_distributions,
        "num_components": len(comps),
        "largest_component_size": comp_sizes[0] if comp_sizes else 0,
        "component_split_violations": comp_split_violations,
        "overlap_matrix": ov_primary,
        "all_entity_cols_overlap": all_col_overlap,
        "max_any_overlap": max_all_ov,
        "partition_class_distribution": part_class_dist,
        "source_content_sha256": canonical_content_sha256(raw_df),
    }


def verify_reproducibility_in_tempdir(
    spec: SyntheticDatasetSpec,
    root: Path,
    temp_dir: Path,
) -> dict[str, Any]:
    """Regenerate dataset into an isolated temporary Parquet file and compare against frozen file."""
    frozen_df = canonicalize_dataframe(pd.read_parquet(root / spec.raw_relpath))
    regen_df = canonicalize_dataframe(spec.generator_fn())

    tmp_file = temp_dir / f"{spec.name}_regen_verify.parquet"
    regen_df.to_parquet(tmp_file, index=False)
    regen_reloaded = canonicalize_dataframe(pd.read_parquet(tmp_file))

    frozen_content_hash = canonical_content_sha256(frozen_df)
    regen_content_hash = canonical_content_sha256(regen_reloaded)
    frozen_file_hash = file_sha256(root / spec.raw_relpath)
    regen_file_hash = file_sha256(tmp_file)

    cols_identical = list(frozen_df.columns) == list(regen_reloaded.columns)
    dtypes_identical = {c: str(frozen_df[c].dtype) for c in frozen_df.columns} == {
        c: str(regen_reloaded[c].dtype) for c in regen_reloaded.columns
    }
    rows_identical = len(frozen_df) == len(regen_reloaded)
    content_identical = frozen_content_hash == regen_content_hash

    return {
        "dataset": spec.name,
        "seed": spec.seed,
        "temp_verification_file": str(tmp_file),
        "rows_identical": rows_identical,
        "columns_identical": cols_identical,
        "dtypes_identical": dtypes_identical,
        "canonical_content_identical": content_identical,
        "parquet_bytes_identical": frozen_file_hash == regen_file_hash,
        "frozen_content_sha256": frozen_content_hash,
        "regenerated_content_sha256": regen_content_hash,
        "frozen_file_sha256": frozen_file_hash,
        "regenerated_file_sha256": regen_file_hash,
        "status": "PASS" if (rows_identical and cols_identical and dtypes_identical and content_identical) else "BLOCKED",
    }


def materialise_all(root: Path, *, overwrite: bool = False) -> dict[str, Any]:
    """Generate frozen synthetic datasets, Phase 1 isolated splits, manifests, and SHA256SUMS."""
    git_sha = _git_commit(root)
    gen_ts = datetime.now(timezone.utc).isoformat()

    dataset_manifest: list[dict[str, Any]] = []
    split_manifest: list[dict[str, Any]] = []
    sha_lines: list[tuple[str, str]] = []

    for name, spec in DATASET_SPECS.items():
        raw_path = root / spec.raw_relpath
        split_dir = root / spec.split_reldir
        split_paths = {
            "train": split_dir / "train.parquet",
            "validation": split_dir / "validation.parquet",
            "test": split_dir / "test.parquet",
        }
        if not overwrite and (raw_path.exists() or any(p.exists() for p in split_paths.values())):
            raise FileExistsError(
                f"Frozen artifact already exists for '{name}'. Refusing silent overwrite."
            )

        raw_path.parent.mkdir(parents=True, exist_ok=True)
        split_dir.mkdir(parents=True, exist_ok=True)

        df = canonicalize_dataframe(spec.generator_fn())
        df.to_parquet(raw_path, index=False)

        split_res = split_by_joint_entity_components(
            df,
            entity_namespaces=spec.entity_namespaces,
            label_col=spec.label_col,
            ts_col=spec.ts_col,
            train_frac=0.60,
            val_frac=0.20,
            test_frac=0.20,
            seed=spec.split_seed,
        )
        if split_res["status"] != "PASS":
            raise RuntimeError(f"Joint entity split failed for '{name}': {split_res['block_reasons']}")

        raw_sha = file_sha256(raw_path)
        sha_lines.append((raw_sha, spec.raw_relpath))

        part_meta: dict[str, Any] = {}
        part_map = {"train": "train", "val": "validation", "test": "test"}
        for src_k, dst_k in part_map.items():
            sub_df = canonicalize_dataframe(split_res["partitions"][src_k])
            p_path = split_paths[dst_k]
            sub_df.to_parquet(p_path, index=False)
            rel_p = f"{spec.split_reldir}/{dst_k}.parquet"
            p_sha = file_sha256(p_path)
            sha_lines.append((p_sha, rel_p))
            part_meta[dst_k] = {
                "file_path": rel_p,
                "file_size": p_path.stat().st_size,
                "row_count": len(sub_df),
                "sha256": p_sha,
            }

        dataset_manifest.append(
            {
                "dataset_name": spec.name,
                "dataset_version": spec.version,
                "file_path": spec.raw_relpath,
                "file_format": "parquet",
                "file_size": raw_path.stat().st_size,
                "row_count": len(df),
                "column_count": len(df.columns),
                "random_seed": spec.seed,
                "generator_function": spec.generator_qualname,
                "generator_version": f"{git_sha}:phase1b-cohort-v1",
                "generation_timestamp": gen_ts,
                "positive_count": int(df[spec.label_col].sum()),
                "negative_count": int((df[spec.label_col] == 0).sum()),
                "feature_schema": [
                    {
                        "name": str(col),
                        "dtype": str(df[col].dtype),
                        "nullable": bool(df[col].isna().any()),
                    }
                    for col in df.columns
                ],
                "sha256_checksum": raw_sha,
                "canonical_content_sha256": canonical_content_sha256(df),
            }
        )

        cd_src = split_res["class_distribution"]
        split_manifest.append(
            {
                "source_dataset": spec.name,
                "dataset_version": spec.version,
                "source_file_path": spec.raw_relpath,
                "source_sha256": raw_sha,
                "partitions": part_meta,
                "training_row_count": part_meta["train"]["row_count"],
                "validation_row_count": part_meta["validation"]["row_count"],
                "test_row_count": part_meta["test"]["row_count"],
                "split_algorithm": "ml.evaluation.entity_isolation.split_by_joint_entity_components",
                "split_seed": spec.split_seed,
                "entity_isolation_dimensions": [
                    {"namespace": ns, "column": col} for ns, col in spec.entity_namespaces
                ],
                "component_counts": {
                    "num_components": int(split_res["num_components"]),
                    "largest_component_size": int(split_res["largest_component_size"]),
                    "component_split_violations": int(split_res["component_split_violations"]),
                },
                "class_distributions": {
                    "train": cd_src["train"],
                    "validation": cd_src["val"],
                    "test": cd_src["test"],
                },
                "overlap_verification_status": {
                    "status": split_res["status"],
                    "max_cross_partition_overlap": int(
                        split_res["overlap_matrix"]["max_cross_partition_overlap"]
                    ),
                },
            }
        )

    manifests_dir = root / "data" / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    (manifests_dir / "dataset_manifest.json").write_text(
        json.dumps(dataset_manifest, indent=2), encoding="utf-8"
    )
    (manifests_dir / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2), encoding="utf-8"
    )
    sha_text = "\n".join(f"{digest}  {relp}" for digest, relp in sha_lines) + "\n"
    (manifests_dir / "SHA256SUMS").write_text(sha_text, encoding="utf-8")

    return {
        "generation_timestamp": gen_ts,
        "git_commit": git_sha,
        "dataset_manifest": dataset_manifest,
        "split_manifest": split_manifest,
        "sha256_count": len(sha_lines),
    }
