"""Part 5: label cleaning and minority expansion.

find_label_issues   confident learning (Northcutt et al., JAIR 2021) on LLM labels.
                    Each labeled item gets an out-of-sample probability from a cross-validated
                    logistic regression on its embedding. An item is flagged when the model is
                    confident it belongs to the other class:
                        t_j = mean predicted P(j) over items labeled j        (per-class threshold)
                        flag i if some class j != y_i has P_i(j) >= t_j and is the most likely such class
                    This is cleanlab's filter_by="confident_learning". If the cleanlab package is
                    installed it is used directly; otherwise the same rule runs in numpy.

expansion_pick      minority expansion: pick unlabeled items most similar to the verified
                    positives (and to optional LLM-written seed examples) in embedding space.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def out_of_sample_proba(X, y, seed=0, folds=5):
    """Cross-validated P(class) for every item, or None if a class has fewer than 2 items."""
    y = np.asarray(y, int)
    k = min(folds, np.bincount(y, minlength=2).min())
    if k < 2:
        return None
    clf = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)
    return cross_val_predict(clf, X, y, cv=StratifiedKFold(k, shuffle=True, random_state=seed), method="predict_proba")


def confident_learning(labels, probs):
    labels = np.asarray(labels, int)
    k = probs.shape[1]
    thresholds = np.array([probs[labels == j, j].mean() if (labels == j).any() else 1.0 for j in range(k)])
    above = probs >= thresholds - 1e-6
    best = np.where(above, probs, -1).argmax(1)       # most likely class among those above threshold
    confident = above.any(1)
    return confident & (best != labels)


def find_label_issues(X, labels, seed=0, min_per_class=5):
    """Boolean mask of labels that are likely wrong. Returns all False when a class is too small to judge."""
    labels = np.asarray(labels, int)
    if np.bincount(labels, minlength=2).min() < min_per_class:
        return np.zeros(len(labels), bool)
    probs = out_of_sample_proba(X, labels, seed)
    if probs is None:
        return np.zeros(len(labels), bool)
    try:
        from cleanlab.filter import find_label_issues as cl_find
        return np.asarray(cl_find(labels, probs, filter_by="confident_learning"), bool)
    except ImportError:
        return confident_learning(labels, probs)


def expansion_pick(emb, candidates, seeds, k):
    """Indices of the k candidates closest (max cosine similarity) to any seed vector."""
    if k <= 0 or len(candidates) == 0 or len(seeds) == 0:
        return np.array([], int)
    seeds = seeds / np.linalg.norm(seeds, axis=1, keepdims=True).clip(1e-12)
    cand = emb[candidates]
    cand = cand / np.linalg.norm(cand, axis=1, keepdims=True).clip(1e-12)
    sim = np.full(len(candidates), -np.inf)
    for start in range(0, len(seeds), 256):             # chunked to bound memory
        sim = np.maximum(sim, (cand @ seeds[start:start + 256].T).max(1))
    return candidates[np.argsort(-sim, kind="stable")[:k]]
