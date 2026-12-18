# -*- coding: utf-8 -*-
"""Bundled dataset loading."""

from pathlib import Path

import numpy as np
import pandas as pd

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

_COHORT_FILES = {
    "brca": "BRCA_Tumor_Clinical_DEGs_Final.csv",
    "luad": "LUAD_Tumor_Clinical_DEGs_Final.csv",
    "lusc": "LUSC_200DEGs_Final.csv",
}

_CLINICAL_COLS = ("sampleID", "Age", "OS", "OS.time")


def load_tcga(cohort="brca"):
    """Load a bundled TCGA cohort.

    Parameters
    ----------
    cohort : {"brca", "luad", "lusc"}
        Breast invasive carcinoma, lung adenocarcinoma, or lung squamous
        cell carcinoma.

    Returns (X, age, time, event):
      X      (n, n_genes) log2-normalized expression matrix
      age    (n,) age at diagnosis (years)
      time   (n,) overall-survival follow-up time (days)
      event  (n,) 1 = death observed, 0 = censored

    The bundled matrices contain primary tumor samples from TCGA with age
    and overall-survival annotations in the first four columns
    (`sampleID`, `Age`, `OS`, `OS.time`); all remaining columns are gene
    expression measurements.
    """
    cohort = cohort.lower()
    if cohort not in _COHORT_FILES:
        raise ValueError(f"Unknown cohort {cohort!r}; choose from {sorted(_COHORT_FILES)}")
    df = pd.read_csv(_DATA_DIR / _COHORT_FILES[cohort])
    gene_cols = [c for c in df.columns if c not in _CLINICAL_COLS]
    X = df[gene_cols].to_numpy(dtype=np.float32)
    age = df["Age"].to_numpy(dtype=np.float32)
    time = df["OS.time"].to_numpy(dtype=np.float32)
    event = df["OS"].to_numpy(dtype=np.int64)
    return X, age, time, event


def load_any(expression_csv, clinical_csv):
    """Load a user-provided dataset.

    expression_csv: samples x genes matrix (index = sample id).
    clinical_csv:   sample id, age, time, event (index = sample id);
                    `time` in any consistent unit, `event` binary.
    """
    clin = pd.read_csv(clinical_csv, index_col=0)
    expr = pd.read_csv(expression_csv, index_col=0)
    common = expr.index.intersection(clin.index)
    X = expr.loc[common].to_numpy(dtype=np.float32)
    age = clin.loc[common, "age"].to_numpy(dtype=np.float32)
    time = clin.loc[common, "time"].to_numpy(dtype=np.float32)
    event = clin.loc[common, "event"].to_numpy(dtype=np.int64)
    return X, age, time, event
