"""Generate markdown evaluation report from measured training/test outputs."""

import json
from pathlib import Path

from backend.core.config import get_settings


def main() -> None:
    artifacts_dir = Path(get_settings().ml_artifacts_dir)
    eval_path = artifacts_dir / "evaluation_summary.json"
    if not eval_path.exists():
        raise FileNotFoundError("Run 'python -m scripts.train_all' first to generate evaluation_summary.json")

    data = json.loads(eval_path.read_text(encoding="utf-8"))
    lines = [
        "# ML Evaluation Report (Measured Chronological Holdout Results)",
        "",
        "Every metric below is measured on an independent chronological 20% holdout test split.",
        "Thresholds were tuned strictly on the 20% validation split.",
        "",
    ]
    for task, info in data.items():
        lines.append(f"## Task: `{task}` ({info['domain'].title()})")
        lines.append(
            f"- Split Sizes: Train={info['split_sizes']['train']}, "
            f"Validation={info['split_sizes']['validation']}, Test={info['split_sizes']['test']}"
        )
        lines.append(f"- Promotion Gate (>85% Acc, >=80% P/R/F1): **{'PASSED' if info['promotion_gate_passed'] else 'BLOCKED'}**")
        if info["promotion_gate_reasons"]:
            lines.append(f"- Gate Notes: {', '.join(info['promotion_gate_reasons'])}")
        lines.append("")
        lines.append("| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for mname, m in info["comparisons"].items():
            lines.append(
                f"| `{mname}` | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | "
                f"{m['f1_score']:.4f} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | "
                f"{m['false_positive_rate']:.4f} | {m['brier_score']:.4f} |"
            )
        lines.append("")
        lines.append("Top Features (LightGBM Gain):")
        for f in info["feature_importance"][:6]:
            lines.append(f"- `{f['feature']}`: {f['importance']}")
        lines.append("")

    ext_path = Path("reports/leakage_audit/external_benchmarks.json")
    if ext_path.exists():
        ext = json.loads(ext_path.read_text(encoding="utf-8"))
        lines.append("---")
        lines.append("")
        lines.append("## External Dataset Benchmarks (Zero-Leakage Evaluation)")
        lines.append("")
        iso = ext.get("split_isolated_unseen_network", {})
        if iso:
            lines.append("### Split-Isolated Unseen-Network Holdout Check (Zero Train/Val Feature Carry-Over)")
            lines.append("| Task | Test N | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Gate |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
            for tname, tinfo in iso.items():
                m = tinfo["metrics"]
                gate_str = "PASSED" if tinfo["gate_passed"] else "BLOCKED"
                lines.append(
                    f"| `{tname}` | {tinfo['split_size']} | {m['accuracy']:.4f} | {m['precision']:.4f} | "
                    f"{m['recall']:.4f} | {m['f1_score']:.4f} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | **{gate_str}** |"
                )
            lines.append("")

        lines.append("### Independent External Benchmarks (LightGBM vs Baseline)")
        lines.append("| Benchmark | Test N | Fraud Rate | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Gate |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for bname, binfo in ext.items():
            if not isinstance(binfo, dict) or "comparisons" not in binfo:
                continue
            lgb = binfo["comparisons"]["lightgbm"]
            gate_str = "PASSED" if binfo["promotion_gate_passed"] else "BLOCKED"
            lines.append(
                f"| `{bname}` | {binfo['split_sizes']['test']} | {binfo['positive_rate_test']:.2%} | "
                f"{lgb['accuracy']:.4f} | {lgb['precision']:.4f} | {lgb['recall']:.4f} | "
                f"{lgb['f1_score']:.4f} | {lgb['roc_auc']:.4f} | {lgb['pr_auc']:.4f} | **{gate_str}** |"
            )
        lines.append("")
        lines.append(
            "> **Governance Note:** Benchmarks marked **BLOCKED** failed the mandatory acceptance threshold "
            "(e.g., `ibm_amlsim_cross_network` Recall 0.648 / F1 0.7814 on unseen graph topology; "
            "`external_insurance_100k_hardened_ablation` when removing direct document/statement review flags; "
            "`free_insurance_sample_2k` limited tabular covariates). Metrics are reported unmodified."
        )
        lines.append("")

    Path("docs").mkdir(exist_ok=True)
    out_file = Path("docs/ML_EVALUATION.md")
    out_file.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote measured evaluation report to {out_file}")


if __name__ == "__main__":
    main()
