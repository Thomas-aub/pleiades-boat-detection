#!/usr/bin/env python3
"""
analyze_hpo_study.py
----------------------
Local analysis of the Optuna HPO study, run against a SQLite DB pulled via
FTP from the cluster (no SSH access, so the study can't be queried remotely).

Usage::

    pip install optuna pandas --break-system-packages
    python3 analyze_hpo_study.py pirogue_obb_hpo.db

Prints:
  1. Trial state counts (complete / pruned / failed) - pruning was expected
     behaviour (MedianPruner), not a sign anything broke.
  2. Best trial: params + F1.
  3. cls sanity check - job 21522's .err log showed Ultralytics receiving
     cls=0.5 (the train.yaml default) regardless of what Optuna sampled.
     If every trial's logged cls differs from what reached training, the
     whole cls axis of this study is not meaningful. This can't be verified
     from the Optuna DB alone (it only has what Optuna sampled, not what
     Ultralytics received) - flagged explicitly below rather than silently
     trusted.
  4. Per-parameter correlation with F1, to see which axes actually moved
     the outcome across trials.
  5. Full trials table exported to CSV for manual inspection.
"""

from __future__ import annotations

import sys
from pathlib import Path

import optuna
import pandas as pd


def analyze(db_path: Path) -> None:
    storage = f"sqlite:///{db_path}"
    study = optuna.load_study(study_name="pirogue_obb_hpo", storage=storage)

    df = study.trials_dataframe()
    print("=" * 70)
    print(f"Study: {study.study_name}  ({len(df)} trials total)")
    print("=" * 70)

    # ── 1. Trial states ──────────────────────────────────────────────────
    print("\nTrial states:")
    print(df["state"].value_counts().to_string())
    n_pruned = (df["state"] == "PRUNED").sum()
    if n_pruned > 0:
        print(f"\n{n_pruned} trial(s) pruned - this is MedianPruner working as")
        print("intended (cutting clearly-bad trials early), not a failure.")

    complete = df[df["state"] == "COMPLETE"]
    if complete.empty:
        print("\nNo completed trials yet - nothing to rank. Exiting.")
        return

    # ── 2. Best trial ────────────────────────────────────────────────────
    best = study.best_trial
    print("\n" + "=" * 70)
    print(f"BEST TRIAL: #{best.number}  F1={best.value:.4f}")
    print("=" * 70)
    for k, v in sorted(best.params.items()):
        print(f"  {k:20s} = {v}")

    # ── 3. cls sanity check ──────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("CLS AXIS - KNOWN ISSUE CHECK")
    print("=" * 70)
    if "params_cls" in df.columns:
        cls_values = df["params_cls"].dropna()
        print(f"Optuna sampled {cls_values.nunique()} distinct 'cls' values across trials")
        print(f"Range sampled: [{cls_values.min():.3f}, {cls_values.max():.3f}]")
        print(
            "\nWARNING: job 21522's Ultralytics log showed cls=0.5 (the "
            "train.yaml\ndefault) reaching training regardless of the sampled "
            "value above.\nThis DB only records what Optuna *sampled*, not what "
            "Ultralytics\nactually *received* - so this study may have "
            "optimized every axis\nexcept cls. Cross-check against a saved "
            "args.yaml or .err log from\none completed trial's run directory "
            "before trusting best_params['cls']."
        )
    else:
        print("No 'cls' column found in this study's trials - nothing to check.")

    # ── 4. Correlation of each param with F1 ────────────────────────────
    print("\n" + "=" * 70)
    print("PARAMETER CORRELATION WITH F1 (completed trials only)")
    print("=" * 70)
    param_cols = [c for c in complete.columns if c.startswith("params_")]
    corr = complete[param_cols + ["value"]].corr(numeric_only=True)["value"].drop("value")
    corr = corr.sort_values(key=abs, ascending=False)
    for name, val in corr.items():
        clean_name = name.replace("params_", "")
        direction = "higher F1" if val > 0 else "lower F1"
        print(f"  {clean_name:20s} r={val:+.3f}  (higher value -> {direction})")
    print(
        "\nNote: correlation, not causation - with a small number of trials "
        "these\ncan be noisy. Treat |r| > 0.3 as a candidate worth a targeted "
        "follow-up\nrun, not as a settled conclusion."
    )

    # ── 5. Export full table ─────────────────────────────────────────────
    out_path = db_path.with_name(f"{db_path.stem}_trials.csv")
    df.to_csv(out_path, index=False)
    print("\n" + "=" * 70)
    print(f"Full trials table exported to: {out_path}")
    print("=" * 70)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 analyze_hpo_study.py path/to/pirogue_obb_hpo.db")
        sys.exit(1)

    db_path = Path(sys.argv[1])
    if not db_path.exists():
        print(f"File not found: {db_path}")
        sys.exit(1)

    analyze(db_path)