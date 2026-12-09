# TRUSTGRAPH AI — Phase 1C Reproducibility & Cryptographic Verification Report

## 1. Reproducibility Test Protocol
To verify strict determinism without overwriting frozen artifacts in `data/synthetic/` or `data/processed/`, each generator function was re-executed inside an isolated temporary directory (`tempfile.TemporaryDirectory`) using its recorded seed and written to a temporary Parquet file (`scripts/materialise_phase1c_datasets.py`, verified in `reports/leakage_audit/phase1c_verification_summary.json`).

Both **canonical record content checksums** (normalizing Arrow list columns and comparing schema, column ordering, dtypes, and every cell value) and **raw Parquet file SHA-256 checksums** were compared against the frozen source artifacts.

## 2. Reproducibility Verification Matrix

| Dataset | Seed | Rows Identical | Cols Identical | Dtypes Identical | Canonical Content SHA-256 Match | Raw Parquet Bytes Identical | Status |
|---|---:|---|---|---|---|---|---|
| **banking** | 42 | `True` | `True` | `True` | `True` (`0b9b308604357aac93848ea90a4ae8647c6dee38049b476db8fcf310ebee4078`) | `True` (`0db9d43fe25fbd4afcb3c5c0e7ee410fe9b69600fa060a1b5a82fbe942307d55`) | **PASS** |
| **insurance** | 42 | `True` | `True` | `True` | `True` (`d9fa8a767e23b43d9c9b1f15722f0713362225a1a3ab11d6c458d5e8fd0a2070`) | `True` (`faed69581b961a640f5954f65b980f49b75849f7c95aac95944baf8b13b63cff`) | **PASS** |
| **lending** | 42 | `True` | `True` | `True` | `True` (`c3e9c41e709f43797620f59e9b0c3cf53eca77f8362a0843faf7c61438bb8ff4`) | `True` (`aa6fcabc0b3585c06bb96601c28fcda8e5ce7276b7811666b3de73871d9e8018`) | **PASS** |
| **hard_banking** | 101 | `True` | `True` | `True` | `True` (`4b57be58249d527051042df42be7a2141591f12780b86fd1e3f2f213ec519917`) | `True` (`74fe2eb61cbc708a2128e65f1649667a938f499f4a647b7cb4a6c38dafc1d669`) | **PASS** |

## 3. Complete SHA-256 Manifest Verification (`data/manifests/SHA256SUMS`)
All **16/16** files verified independently (`sha256_all_verified = true`):

| File Path | Verified SHA-256 Digest | Match |
|---|---|---|
| `data/synthetic/banking/banking_v1.parquet` | `0db9d43fe25fbd4afcb3c5c0e7ee410fe9b69600fa060a1b5a82fbe942307d55` | `True` |
| `data/processed/banking/train.parquet` | `5fd5a08fa1193dd28b6f08a6300ebac9a00fe7704e3c0e4076856ee15508befb` | `True` |
| `data/processed/banking/validation.parquet` | `6090d513ea4b4f15c2fc5b4f514f5425a38414aa3ec04199ae36cc2650c24c2e` | `True` |
| `data/processed/banking/test.parquet` | `2f3388ac2b1c112a61549c04535aae6a30b0883a85c5c1e4efdc781fc55d4d65` | `True` |
| `data/synthetic/insurance/insurance_v1.parquet` | `faed69581b961a640f5954f65b980f49b75849f7c95aac95944baf8b13b63cff` | `True` |
| `data/processed/insurance/train.parquet` | `31f1c842dcba62ae3de4a37449d8f095e78dd6b71bf907e31fbce07912531400` | `True` |
| `data/processed/insurance/validation.parquet` | `03d7fc13ec417c4f12e8082541d5e23ff6e589dd296f380058437781336c3a0f` | `True` |
| `data/processed/insurance/test.parquet` | `703a48aaaff4b964517d62c8cae4a42c6061e50ceeec4a184b4a8161c63cc414` | `True` |
| `data/synthetic/lending/lending_v1.parquet` | `aa6fcabc0b3585c06bb96601c28fcda8e5ce7276b7811666b3de73871d9e8018` | `True` |
| `data/processed/lending/train.parquet` | `ee1e65a4f14220973aa4b76923d36c112daacc66f0e6f1a7884e2793c5a3d163` | `True` |
| `data/processed/lending/validation.parquet` | `49b318881d287319a89e43e22b65a01c58e66a3b7a05f6a994fc48bffeb72ff1` | `True` |
| `data/processed/lending/test.parquet` | `4c2c65b6a8d465b8f621ea598b15e52048a73a1a2dd19020bf9eaec15158ee80` | `True` |
| `data/synthetic/hard_banking/hard_banking_v1.parquet` | `74fe2eb61cbc708a2128e65f1649667a938f499f4a647b7cb4a6c38dafc1d669` | `True` |
| `data/processed/hard_banking/train.parquet` | `5f7d53791f961b4f74257a5646f3b45a3b937b2f3b57d15461333d397a8839a5` | `True` |
| `data/processed/hard_banking/validation.parquet` | `4375be6ee083bfe4acdfc94dec9b13b807fb0a9ac6f9ac7216fb498fb59eec60` | `True` |
| `data/processed/hard_banking/test.parquet` | `6b1aaf75a6cd8396f4aae179f36b9e911e4dde46ee765a1b6e26c50a54cb995d` | `True` |

## 4. Environment & Version Lock Note
Reproduced under Python `3.14.10` (`pyarrow` / `pandas` / `numpy` in `.venv`) at Git commit `eda7524b0b42e85b51ee73f45681fdc0466ffb45`. Future runtime environments upgrading PyArrow metadata versions should rely primarily on `canonical_content_sha256` in `data/manifests/dataset_manifest.json` if Parquet footer metadata changes.
