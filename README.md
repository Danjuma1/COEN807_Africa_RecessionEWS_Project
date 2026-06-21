# Early-Warning Classifier for Economic Contractions in Africa (1980–2022)

A supervised **classification** project: predict whether an African economy will
fall into recession (negative real GDP growth) **next year**, from its current-year
macroeconomic indicators.

**COEN807 Term Project — Supervised Learning (Binary Classification).**

## Headline result

Across 54 African countries (1980–2022), recessions are the minority class
(~17%). A random forest ranks recession risk best in cross-validation
(ROC-AUC 0.712). On a temporal hold-out (2015–2022):

| Operating point | Accuracy | Precision | Recall | F1 | Caught |
|---|---|---|---|---|---|
| Threshold 0.50 (default) | 80.7% | 0.00 | 0.00 | 0.00 | 0 / 71 recessions |
| Threshold 0.23 (tuned on train) | 71.7% | 0.30 | 0.37 | 0.33 | 26 / 71 recessions |

The default-threshold model is the classic **accuracy paradox**: high accuracy,
zero usefulness. Moving the decision threshold turns it into a usable early-warning
tool. ROC-AUC falls from 0.71 (CV) to ~0.59 (future hold-out) — an honest signal of
distribution shift.

## Project structure

```
africa_ews/
├── data/african_economy_1980_2022.csv     # 54 countries × 43 years (Kaggle)
├── src/
│   ├── config.py     # paths, seed, temporal split, feature list
│   ├── data.py       # label construction + temporal train/test split
│   ├── models.py     # preprocessor + 4 classifiers + RF grid
│   ├── evaluate.py   # metrics + 9 figures
│   └── train.py      # end-to-end driver
├── results/          # cv_comparison.csv, test_metrics.json, feature_importances.csv
├── reports/
│   ├── report.md / report.pdf
│   ├── COEN807_Africa_presentation.pptx
│   └── figures/                            # 9 generated figures
├── build_slides.js
├── requirements.txt
└── README.md
```

## Reproduce

```bash
pip install -r requirements.txt
python -m src.train          # writes results/ and reports/figures/
```

Rebuild the deck (optional, needs Node.js): `npm install pptxgenjs && node build_slides.js`.
The random seed is fixed at 42 throughout.

## Method (summary)

1. Build the next-year-recession label per country; keep 16 scale-free features
   (+ engineered trade balance and twin-deficit).
2. Temporal split: train ≤ 2014, test ≥ 2015.
3. Compare logistic regression, decision tree, random forest, gradient boosting by
   5-fold CV ROC-AUC; tune the random forest.
4. Handle the ~17% imbalance with class weights and decision-threshold tuning
   (threshold chosen on cross-validated training data, applied to the test set).
5. Evaluate once on the hold-out with precision, recall, F1, ROC-AUC, PR-AUC, and
   confusion matrices.

See `reports/report.md` for the full write-up, including limitations and ethics.

## Interactive demo

`recession_demo.html` is a self-contained webpage (no install, no server) that runs
the project's logistic-regression model live in the browser. Enter a country's
macro indicators (or load a real case) and it shows the estimated probability of
recession next year on a gauge, with an adjustable warning threshold and a
breakdown of which indicators raise or lower the risk. Open the file in any
browser. `reports/model_export.json` holds the exported model parameters it uses.
