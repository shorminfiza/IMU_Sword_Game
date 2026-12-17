"""Train/test splitting and metrics.

Two ways to hold data out, as in the BioWave app:

  trials      whole gesture trials (repetitions). One recording is enough.
  recordings  whole recording files. Honest about a new session, needs 2 or more.

Overlapping windows of one trial are never on both sides.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

import config


def _indices(test):
    return np.where(~test)[0], np.where(test)[0]


def trial_split(y, trials, test_share=0.2, seed=42):
    """[(train_idx, test_idx)]: ``test_share`` of the trials of every gesture, at least one each."""
    by_label = {}
    for trial in np.unique(trials):
        labels = y[trials == trial]
        main = next((v for v in labels if v != config.REST), config.REST)
        by_label.setdefault(str(main), []).append(trial)
    if not set(by_label) - {config.REST}:
        raise ValueError("there are no gesture trials, only REST")
    short = [label for label, ids in by_label.items() if label != config.REST and len(ids) < 2]
    if short:
        raise ValueError(f"record at least 2 repetitions of: {', '.join(sorted(short))}. "
                         "One is needed for training and one for testing.")
    rng = np.random.default_rng(seed)
    test_ids = []
    for label, ids in sorted(by_label.items()):
        if len(ids) < 2:
            continue
        n = min(len(ids) - 1, max(1, int(round(test_share * len(ids)))))
        test_ids += list(rng.permutation(ids)[:n])
    return [_indices(np.isin(trials, test_ids))]


def recording_folds(y, files, requested=5, seed=42):
    """Folds that keep every recording entirely in train or test, or None when that is impossible."""
    ids = np.unique(files)
    if len(ids) < 2:
        return None
    kinds = {}                       # recordings holding the same gestures are dealt out evenly
    for f in ids:
        kinds.setdefault(tuple(sorted(set(y[files == f]) - {config.REST})), []).append(f)
    k = max(2, min(requested, len(ids)))
    rng = np.random.default_rng(seed)
    folds, position = [[] for _ in range(k)], 0
    for _, group in sorted(kinds.items()):
        for f in rng.permutation(group):
            folds[position % k].append(f)
            position += 1
    out = [_indices(np.isin(files, fold)) for fold in folds if fold]
    classes = set(y)
    if any(set(y[train]) != classes for train, _ in out):
        return None
    return out


def metrics(y_true, y_pred, classes):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1.mean()),
        "confusion": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
        "per_class": {c: {"precision": float(precision[i]), "recall": float(recall[i]),
                          "f1": float(f1[i]), "support": int(support[i])} for i, c in enumerate(classes)},
    }


def report_text(y_true, y_pred, classes):
    return classification_report(y_true, y_pred, labels=classes, zero_division=0, digits=3)
