# -*- coding: utf-8 -*-
"""Survival evaluation metrics."""

import numpy as np


def harrell_c_index(risk_scores, durations, events):
    """Harrell's concordance index.

    `risk_scores` follow the convention "higher = higher hazard". For every
    comparable pair (i dies before j), the pair is concordant when the
    earlier-death patient received the higher risk score.
    """
    risk_scores = np.asarray(risk_scores, dtype=float)
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=int)
    n = len(durations)
    order = np.argsort(durations, kind='mergesort')
    durations = durations[order]
    risk_scores = risk_scores[order]
    events = events[order]

    num = 0.0
    den = 0.0
    for i in range(n - 1):
        if events[i] == 0:
            continue
        # all patients with strictly longer follow-up form the comparable set
        later = np.nonzero(durations[i + 1:] > durations[i])[0] + i + 1
        if len(later) == 0:
            continue
        s_i = risk_scores[i]
        s_j = risk_scores[later]
        num += np.sum(s_i > s_j) + 0.5 * np.sum(s_i == s_j)
        den += len(later)
    return float(num / den) if den > 0 else float('nan')


def time_dependent_auc(risk_scores, durations, events, t):
    """Uno et al. time-dependent AUC at horizon `t` (higher = better)."""
    from sklearn.metrics import roc_auc_score
    y = ((durations <= t) & (events == 1)).astype(int)
    pos = risk_scores[y == 1]
    neg = risk_scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    return float(roc_auc_score(y, risk_scores))
