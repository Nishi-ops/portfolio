"""Evaluation helpers: dominant-class mapping, metrics, baselines, plots."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)

from .agents import N_ACTIONS


# --------------------------------------------------------------------------- #
# Six-stage prediction -> binary CKD / not-CKD  (dominant-class mapping)
# --------------------------------------------------------------------------- #
def fit_dominant_mapping(pred_train: np.ndarray, y_train: np.ndarray, n_groups: int = N_ACTIONS) -> np.ndarray:
    """For every predicted stage/cluster, pick the majority binary label among
    TRAINING patients assigned to it (the mapping used for the K-Means / HAC
    baselines in the paper). Empty groups default to CKD if index >= 2 else not-CKD."""
    mapping = np.array([1 if g >= 2 else 0 for g in range(n_groups)])
    for g in range(n_groups):
        m = pred_train == g
        if m.any():
            mapping[g] = int(np.round(y_train[m].mean()))
    return mapping


def ckd_probability(q_values: np.ndarray, mapping: np.ndarray) -> np.ndarray:
    """Soft CKD score for AUC: softmax over Q-values, summed over CKD-mapped stages."""
    z = q_values - q_values.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return p[:, mapping == 1].sum(axis=1)


def binary_metrics(y_true, y_pred, score=None) -> Dict[str, float]:
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    s = score if score is not None else y_pred
    try:
        out["auc_roc"] = roc_auc_score(y_true, s)
    except ValueError:
        out["auc_roc"] = float("nan")
    return out


def stage_metrics(stage_true: np.ndarray, stage_pred: np.ndarray) -> Dict[str, float]:
    """Six-class metrics (these are NOT reported in the paper but matter more
    clinically than the binary accuracy)."""
    exact = float(np.mean(stage_true == stage_pred))
    within1 = float(np.mean(np.abs(stage_true - stage_pred) <= 1))
    macro_f1 = f1_score(stage_true, stage_pred, average="macro", labels=list(range(6)), zero_division=0)
    # "Stage 3" = G3a + G3b merged (indices 2, 3), as in the paper's Stage-3 F1
    s3_true, s3_pred = np.isin(stage_true, [2, 3]), np.isin(stage_pred, [2, 3])
    s3_f1 = f1_score(s3_true, s3_pred, zero_division=0)
    return {"stage_exact_acc": exact, "stage_within1_acc": within1, "stage_macro_f1": macro_f1, "stage3_f1": s3_f1}


def evaluate_agent(agent, ds, split: str) -> Dict[str, float]:
    """split: 'test' (held-out) or 'all' (paper protocol - includes training rows)."""
    mapping = fit_dominant_mapping(agent.predict(ds.X_train), ds.y_train)
    X = ds.X_test if split == "test" else ds.X_all
    y = ds.y_test if split == "test" else ds.y_all
    st = ds.stage_test if split == "test" else ds.stage_all
    q = agent.q_values(X)
    pred_stage = np.argmax(q, axis=1)
    pred_bin = mapping[pred_stage]
    res = binary_metrics(y, pred_bin, ckd_probability(q, mapping))
    res.update(stage_metrics(st, pred_stage))
    res["cm"] = confusion_matrix(y, pred_bin, labels=[0, 1])
    return res


# --------------------------------------------------------------------------- #
# Baselines (same features, same train/test indices, same dominant mapping)
# --------------------------------------------------------------------------- #
def run_baselines(ds, tr_idx: np.ndarray, te_idx: np.ndarray, seed: int = 0, n_clusters: int = 6) -> Dict[str, Dict]:
    res: Dict[str, Dict] = {}
    X, y = ds.X_all, ds.y_all

    # Unsupervised: cluster the whole cohort (transductive, as in the companion paper),
    # then map clusters -> CKD/not-CKD using TRAIN rows only.
    for name, model in {
        "KMeans": KMeans(n_clusters=n_clusters, n_init=10, random_state=seed),
        "HAC": AgglomerativeClustering(n_clusters=n_clusters, linkage="ward"),
    }.items():
        labels = model.fit_predict(X)
        mapping = fit_dominant_mapping(labels[tr_idx], y[tr_idx], n_clusters)
        res[name] = binary_metrics(y[te_idx], mapping[labels[te_idx]])

    # Supervised reference points (NOT in the paper) - essential for context.
    rf_bin = RandomForestClassifier(n_estimators=300, random_state=seed).fit(X[tr_idx], y[tr_idx])
    res["RF (binary, supervised)"] = binary_metrics(y[te_idx], rf_bin.predict(X[te_idx]), rf_bin.predict_proba(X[te_idx])[:, 1])

    rf_stage = RandomForestClassifier(n_estimators=300, random_state=seed).fit(X[tr_idx], ds.stage_all[tr_idx])
    st_pred_tr, st_pred_te = rf_stage.predict(X[tr_idx]), rf_stage.predict(X[te_idx])
    mapping = fit_dominant_mapping(st_pred_tr, y[tr_idx])
    r = binary_metrics(y[te_idx], mapping[st_pred_te])
    r.update(stage_metrics(ds.stage_all[te_idx], st_pred_te))
    res["RF (6-stage, supervised)"] = r
    return res


# --------------------------------------------------------------------------- #
# Convergence rule from the paper: <0.5% change over 20 consecutive episodes
# --------------------------------------------------------------------------- #
def convergence_episode(acc_history, window: int = 20, tol: float = 0.005) -> Optional[int]:
    a = np.asarray(acc_history, dtype=float)
    for e in range(0, len(a) - window + 1):
        w = a[e:e + window]
        if w.max() - w.min() < tol:
            return e + 1
    return None


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_convergence(histories: Dict[str, dict], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, h in histories.items():
        ax[0].plot(h["avg_reward"], label=name)
        ax[1].plot(h["train_stage_acc"], label=name)
    ax[0].set(title="Average reward per step (training, epsilon-greedy)", xlabel="Episode", ylabel="Reward")
    ax[1].set(title="Greedy six-stage accuracy on training set", xlabel="Episode", ylabel="Accuracy")
    for a in ax:
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusions(cms: Dict[str, np.ndarray], path: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(cms), figsize=(5 * len(cms), 4.2))
    axes = np.atleast_1d(axes)
    for ax, (name, cm) in zip(axes, cms.items()):
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, int(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black", fontsize=14)
        ax.set(title=name, xticks=[0, 1], yticks=[0, 1], xticklabels=["Not CKD", "CKD"], yticklabels=["Not CKD", "CKD"],
               xlabel="Predicted", ylabel="True")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
