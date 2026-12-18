# -*- coding: utf-8 -*-
"""
Train AESBT on a bundled TCGA cohort and evaluate it on a held-out test set.

Usage (from the repository root):

    python scripts/run_tcga.py                 # TCGA-BRCA
    python scripts/run_tcga.py --cohort luad   # TCGA-LUAD
    python scripts/run_tcga.py --cohort lusc   # TCGA-LUSC
"""

import argparse
import os
import sys

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aesbt import AESBTTrainer, harrell_c_index, load_tcga  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Train AESBT on a bundled TCGA cohort.")
    parser.add_argument("--cohort", default="brca", choices=["brca", "luad", "lusc"],
                        help="bundled cohort to use (default: brca)")
    args = parser.parse_args()
    cohort = args.cohort

    # ------------------------------------------------------------------
    # 1. Data and train/test split
    # ------------------------------------------------------------------
    X, age, time, event = load_tcga(cohort)
    print(f"TCGA-{cohort.upper()}: {X.shape[0]} samples, {X.shape[1]} genes, "
          f"{event.mean():.0%} events, age {age.min():.0f}-{age.max():.0f}")

    idx_tr, idx_te = train_test_split(
        np.arange(len(time)), test_size=0.3, random_state=0)

    # ------------------------------------------------------------------
    # 2. Train and evaluate
    # ------------------------------------------------------------------
    trainer = AESBTTrainer(seed=0)
    trainer.fit(X[idx_tr], age[idx_tr], time[idx_tr], event[idx_tr])
    risk = trainer.predict_risk(X[idx_te], age[idx_te])

    c_index = harrell_c_index(risk, time[idx_te], event[idx_te])
    print(f"Test C-index: {c_index:.3f}")


if __name__ == "__main__":
    main()
