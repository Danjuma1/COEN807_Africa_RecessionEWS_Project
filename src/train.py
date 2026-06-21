"""End-to-end driver: python -m src.train

CV-compares classifiers on the training years, tunes the best ensemble, then
evaluates once on the temporal hold-out (>=2015). Writes metrics and figures.
"""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_val_score)
from sklearn.metrics import roc_auc_score, roc_curve

from . import config as C, data, evaluate as ev, models as M


def main():
    print("[1/6] Building dataset ...")
    Xtr, ytr, Xte, yte, mtr, mte = data.build_dataset()
    print(f"      train {Xtr.shape}  (recession {ytr.mean():.1%}) | "
          f"test {Xte.shape}  (recession {yte.mean():.1%})")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=C.RANDOM_STATE)

    print("[2/6] Cross-validating candidate models ...")
    rows, roc_curves = [], {}
    for name, mdl in M.candidate_models().items():
        p = M.pipe(mdl)
        auc = cross_val_score(p, Xtr, ytr, cv=cv, scoring="roc_auc", n_jobs=1)
        f1 = cross_val_score(p, Xtr, ytr, cv=cv, scoring="f1", n_jobs=1)
        rows.append({"model": name, "roc_auc": auc.mean(),
                     "roc_auc_std": auc.std(), "f1": f1.mean()})
        print(f"      {name:<20} ROC-AUC {auc.mean():.3f}  F1 {f1.mean():.3f}")
    cv_table = pd.DataFrame(rows)
    cv_table.to_csv(C.RESULTS_DIR / "cv_comparison.csv", index=False)
    best_name = cv_table.loc[cv_table["roc_auc"].idxmax(), "model"]
    print(f"      best (CV ROC-AUC): {best_name}")

    print("[3/6] Tuning the random forest ...")
    grid = GridSearchCV(M.pipe(M.candidate_models()["Random Forest"]),
                        M.rf_search_space(), scoring="roc_auc", cv=cv, n_jobs=1)
    grid.fit(Xtr, ytr)
    best = grid.best_estimator_
    print("      best params:", {k.replace("clf__", ""): v
                                 for k, v in grid.best_params_.items()})

    print("[4/6] Evaluating on the temporal hold-out ...")
    # fit all candidates for ROC overlay; evaluate tuned RF as final model
    for name, mdl in M.candidate_models().items():
        p = M.pipe(mdl).fit(Xtr, ytr)
        proba = p.predict_proba(Xte)[:, 1]
        fpr, tpr, _ = roc_curve(yte, proba)
        roc_curves[name] = (fpr, tpr, roc_auc_score(yte, proba))

    proba = best.predict_proba(Xte)[:, 1]
    pred_default = (proba >= 0.5).astype(int)
    m_default = ev.metrics(yte, pred_default, proba)

    # baseline: logistic regression
    lr = M.pipe(M.candidate_models()["Logistic Regression"]).fit(Xtr, ytr)
    lr_proba = lr.predict_proba(Xte)[:, 1]
    m_lr = ev.metrics(yte, (lr_proba >= 0.5).astype(int), lr_proba)

    print("      Tuned RF  :", {k: round(v, 3) for k, v in m_default.items()})
    print("      LogReg    :", {k: round(v, 3) for k, v in m_lr.items()})

    print("[5/6] Figures ...")
    ev.fig_class_balance(mtr, mte, ytr, yte)
    ev.fig_feature_boxplots(pd.concat([Xtr, Xte]),
                            np.concatenate([ytr, yte]))
    ev.fig_model_comparison(cv_table)
    ev.fig_roc(roc_curves)
    ev.fig_pr(yte, proba, yte.mean())
    ev.fig_confusion(yte, pred_default, "Confusion matrix (threshold 0.50)",
                     "06_confusion_default.png")
    # Operating threshold chosen on CROSS-VALIDATED TRAINING predictions (no
    # test leakage), then applied unchanged to the hold-out.
    oof = cross_val_predict(best, Xtr, ytr, cv=cv,
                            method="predict_proba", n_jobs=1)[:, 1]
    _, best_t = ev.fig_threshold(ytr, oof)
    pred_tuned = (proba >= best_t).astype(int)
    m_tuned = ev.metrics(yte, pred_tuned, proba)
    print(f"      operating threshold (from train CV): {best_t:.2f}")
    print("      Tuned RF @ that threshold (test):",
          {k: round(v, 3) for k, v in m_tuned.items()})
    ev.fig_confusion(yte, pred_tuned,
                     f"Confusion matrix (threshold {best_t:.2f})",
                     "09_confusion_tuned.png")

    # permutation importance on the tuned model
    pi = permutation_importance(best, Xte, yte, scoring="roc_auc",
                                n_repeats=20, random_state=C.RANDOM_STATE, n_jobs=1)
    names = [C.SHORT[f] for f in C.FEATURES]
    ev.fig_importance(names, pi.importances_mean)
    imp = (pd.DataFrame({"feature": names, "importance": pi.importances_mean})
           .sort_values("importance", ascending=False))
    imp.to_csv(C.RESULTS_DIR / "feature_importances.csv", index=False)

    print("[6/6] Writing metrics ...")
    ev.write_json({
        "best_model": best_name,
        "best_params": {k.replace("clf__", ""): v for k, v in grid.best_params_.items()},
        "best_cv_roc_auc": float(cv_table["roc_auc"].max()),
        "test_base_rate": float(yte.mean()),
        "tuned_rf_default_threshold": m_default,
        "tuned_rf_best_f1_threshold": {"threshold": best_t, **m_tuned},
        "logistic_baseline": m_lr,
    }, "test_metrics.json")

    print("\nDone. Top features:")
    print(imp.head(6).to_string(index=False))


if __name__ == "__main__":
    main()
