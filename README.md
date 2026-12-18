# AESBT

**AESBT** is a mixture-of-experts framework for cancer survival analysis that
integrates patient age into expert routing, enabling age-dependent risk
specialization within a single end-to-end model.

## Key features

- **Age-aware expert routing** — a gating network combines each patient's
  molecular profile with their age, so individual experts can specialize on
  distinct patient subgroups.
- **Integrated risk scoring** — expert predictions are blended into a single
  prognostic risk score with an additive age main effect.
- **Cox-based training** — all components are trained jointly under a Cox
  partial-likelihood objective with standard right-censoring support.
- **Leak-free inference** — prediction requires only the expression profile
  and age of a patient; no outcome information is used at inference time.
- **Scikit-learn-style API** — `fit` / `predict_risk` / `predict_expert_weights`.

## Installation

Tested environment: Python 3.11, Linux x86_64 (CPU).

```bash
pip install -r requirements.txt
```

## Getting started

```bash
python scripts/run_tcga.py               # TCGA breast cancer (default)
python scripts/run_tcga.py --cohort luad # TCGA lung adenocarcinoma
python scripts/run_tcga.py --cohort lusc # TCGA lung squamous cell carcinoma
```

The script trains the model on a bundled TCGA cohort, evaluates it on a
held-out test set, and prints the concordance index.

## Usage

```python
import numpy as np
from aesbt import AESBTTrainer, harrell_c_index, load_tcga

X, age, time, event = load_tcga("brca")
trainer = AESBTTrainer(seed=0)
trainer.fit(X[:700], age[:700], time[:700], event[:700])

risk = trainer.predict_risk(X[700:], age[700:])              # higher = worse prognosis
weights = trainer.predict_expert_weights(X[700:], age[700:]) # per-expert gating weights
c_index = harrell_c_index(risk, time[700:], event[700:])
```

## Bundled datasets

Three TCGA cohort matrices ship with the repository (`data/`), each holding
primary tumor samples with age and overall-survival annotations:

| Cohort | Samples | Genes | Events | Age (years) |
|--------|---------|-------|--------|-------------|
| `brca` (breast cancer)                     | 816 | 700 | 15% | 26–90 |
| `luad` (lung adenocarcinoma)               | 632 | 150 | 38% | 38–88 |
| `lusc` (lung squamous cell carcinoma)      | 489 | 200 | 43% | 39–90 |

The first four columns of each matrix are `sampleID`, `Age`, `OS` (event
indicator) and `OS.time` (overall-survival follow-up time in days); all
remaining columns are log2-normalized gene expression measurements.
`load_tcga` reads them directly, and the CSV files can also be used with
`load_any` after re-indexing to the sample column.

## Using your own data

Any expression matrix with matching survival annotations can be passed via
`load_any(expression_csv, clinical_csv)`:

- `expression_csv`: samples × genes matrix (index = sample id);
- `clinical_csv`: `age`, `time`, `event` columns (index = sample id);
  `time` in any consistent unit, `event` binary (`1` = event observed,
  `0` = censored).

Features are standardized on the training fold only.

## Repository structure

```
├── aesbt/                 # package source
│   ├── model.py           # mixture-of-experts model and trainer
│   ├── metrics.py         # Harrell's C-index and time-dependent AUC
│   └── data.py            # bundled dataset loaders
├── data/                  # bundled TCGA-BRCA / TCGA-LUAD / TCGA-LUSC matrices
├── scripts/
│   └── run_tcga.py        # end-to-end run on a bundled cohort
├── requirements.txt       # pinned dependencies (tested environment)
└── LICENSE
```

## License

Released under the MIT License. See [LICENSE](LICENSE).
