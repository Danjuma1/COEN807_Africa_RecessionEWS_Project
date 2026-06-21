"""Classification metrics and figures."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from . import config as C

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.grid": True,
    "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
})

POS = "#bc4749"     # recession
NEG = "#1d6a96"     # growth
ACC = "#e09f3e"


def _save(fig, name):
    path = C.FIGURES_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return path


def metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
    }


# ---------- figures ----------
def fig_class_balance(meta_train, meta_test, y_train, y_test):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    # left: overall balance
    counts = [int((y_train == 0).sum() + (y_test == 0).sum()),
              int((y_train == 1).sum() + (y_test == 1).sum())]
    ax1.bar(C.CLASS_NAMES, counts, color=[NEG, POS])
    for i, c in enumerate(counts):
        ax1.text(i, c, str(c), ha="center", va="bottom", fontsize=10)
    ax1.set_title("Class balance (next-year label)")
    ax1.set_ylabel("Country-years")
    # right: recession rate over time
    allm = pd.concat([
        meta_train.assign(y=y_train), meta_test.assign(y=y_test)])
    rate = allm.groupby("Year")["y"].mean() * 100
    ax2.plot(rate.index, rate.values, color=POS, lw=1.8)
    ax2.axvline(C.TEST_START_YEAR - 0.5, ls="--", color="gray", lw=1)
    ax2.text(C.TEST_START_YEAR - 0.3, rate.max() * 0.9, "test \u2192",
             fontsize=9, color="gray")
    ax2.set_title("Share of countries entering recession next year")
    ax2.set_ylabel("%"); ax2.set_xlabel("Year")
    fig.tight_layout()
    return _save(fig, "01_class_balance.png")


def fig_feature_boxplots(X, y):
    keys = ["Real GDP growth (annual %)", "Gross capital formation (% of GDP)",
            "Current account balance (As % of GDP)",
            "Central government, Fiscal Balance (% of GDP)",
            "Inflation, consumer prices (annual %)", "twin_deficit_pct_gdp"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, k in zip(axes.ravel(), keys):
        data = [X.loc[y == 0, k].dropna(), X.loc[y == 1, k].dropna()]
        bp = ax.boxplot(data, labels=C.CLASS_NAMES, patch_artist=True,
                        showfliers=False, widths=0.6)
        for patch, col in zip(bp["boxes"], [NEG, POS]):
            patch.set_facecolor(col); patch.set_alpha(0.7)
        ax.set_title(C.SHORT[k], fontsize=10)
        ax.tick_params(labelsize=8)
    fig.suptitle("Feature distributions: growth vs recession (next year)",
                 fontsize=13, y=1.0)
    fig.tight_layout()
    return _save(fig, "02_feature_boxplots.png")


def fig_model_comparison(cv_table):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    order = cv_table.sort_values("roc_auc")
    y = np.arange(len(order))
    colors = [ACC if m == order["model"].iloc[-1] else NEG for m in order["model"]]
    ax.barh(y, order["roc_auc"], color=colors)
    ax.set_yticks(y); ax.set_yticklabels(order["model"])
    for i, v in enumerate(order["roc_auc"]):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0.5, max(0.85, order["roc_auc"].max() + 0.05))
    ax.set_xlabel("5-fold CV ROC-AUC (higher is better)")
    ax.set_title("Model comparison")
    return _save(fig, "03_model_comparison.png")


def fig_roc(curves):
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    for name, (fpr, tpr, auc) in curves.items():
        ax.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (test set)")
    ax.legend(fontsize=8, loc="lower right")
    return _save(fig, "04_roc_curves.png")


def fig_pr(y_true, y_proba, base_rate):
    prec, rec, _ = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot(rec, prec, color=POS, lw=2, label=f"Best model (AP {ap:.3f})")
    ax.axhline(base_rate, ls="--", color="gray", lw=1,
               label=f"No-skill ({base_rate:.2f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curve (test set)")
    ax.legend(fontsize=9, loc="upper right")
    return _save(fig, "05_pr_curve.png")


def fig_confusion(y_true, y_pred, title, fname):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(C.CLASS_NAMES); ax.set_yticklabels(C.CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=15, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.grid(False); ax.set_title(title)
    return _save(fig, fname)


def fig_importance(names, importances):
    order = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(8, 5.4))
    ax.barh(np.array(names)[order], np.array(importances)[order], color=NEG)
    ax.set_xlabel("Permutation importance (ROC-AUC drop)")
    ax.set_title("What drives the recession warning")
    return _save(fig, "07_feature_importance.png")


def fig_threshold(y_true, y_proba):
    ths = np.linspace(0.05, 0.95, 91)
    P, R, F = [], [], []
    for t in ths:
        pred = (y_proba >= t).astype(int)
        P.append(precision_score(y_true, pred, zero_division=0))
        R.append(recall_score(y_true, pred, zero_division=0))
        F.append(f1_score(y_true, pred, zero_division=0))
    best_t = ths[int(np.argmax(F))]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(ths, P, label="Precision", color=NEG, lw=1.8)
    ax.plot(ths, R, label="Recall", color=POS, lw=1.8)
    ax.plot(ths, F, label="F1", color=ACC, lw=2)
    ax.axvline(0.5, ls=":", color="gray", lw=1)
    ax.axvline(best_t, ls="--", color=ACC, lw=1.2)
    ax.text(best_t + 0.01, 0.05, f"best-F1 @ {best_t:.2f}", color=ACC, fontsize=9)
    ax.set_xlabel("Decision threshold"); ax.set_ylabel("Score")
    ax.set_title("Threshold trade-off (cross-validated training set)")
    ax.legend(fontsize=9)
    return _save(fig, "08_threshold.png"), float(best_t)


def write_json(obj, name):
    with open(C.RESULTS_DIR / name, "w") as f:
        json.dump(obj, f, indent=2)
