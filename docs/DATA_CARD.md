# Data Card — TRUSTGRAPH AI Synthetic Datasets

## Dataset Overview
All datasets in TRUSTGRAPH AI are deterministically generated synthetic records (`database/seed/generators.py`) spanning 60 chronological days (`2026-09-01` to `2026-10-31`).

## Verticals & Pattern Coverage
1. **Banking (`n=5,000` training / `1,200` seeded)**: ~84% legitimate baseline UPI/IMPS/NEFT/RTGS/Card traffic (including legitimate high-value transfers, occasional new beneficiaries, and travel device noise) and ~16% synthetic fraud across velocity bursts, money-mule fan-in/fan-out, 3-hop circular layering, dormant account reactivation, and shared device/IP rings.
2. **Insurance (`n=2,600` training / `600` seeded)**: ~82% legitimate claims (including occasional early/expensive valid claims) and ~18% synthetic anomalies across duplicate document hashes, suspiciously early claims, shared payment accounts, and collusive provider-agent clusters.
3. **Lending (`n=2,600` training / `600` seeded)**: ~84% legitimate applications and ~16% anomalies across repeated 48h applications, identity-bank mismatches, KYC document reuse, and introducer rings.

## Privacy & Ethical Safeguards
- Zero real PII, PAN, Aadhaar, or card numbers exist in the codebase or datasets.
- Schema validators explicitly reject raw card/PAN formats.
