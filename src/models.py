"""Preprocessing pipeline and candidate classifiers."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import config as C


def build_preprocessor():
    """Median-impute then standardise all (numeric) features."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([("num", numeric, C.FEATURES)], remainder="drop")


def candidate_models():
    """Five classifiers spanning linear, tree, and ensemble families.

    class_weight='balanced' counteracts the ~17% recession prevalence where the
    estimator supports it (gradient boosting does not, and is left unweighted).
    """
    rs = C.RANDOM_STATE
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=rs),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", max_depth=5, random_state=rs),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample",
            random_state=rs, n_jobs=1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=rs),
    }


def pipe(model):
    return Pipeline([("prep", build_preprocessor()), ("clf", model)])


def rf_search_space():
    """Compact grid for tuning the random forest (single-core friendly)."""
    return {
        "clf__n_estimators": [300],
        "clf__max_depth": [None, 8, 14],
        "clf__min_samples_leaf": [1, 3, 5],
        "clf__max_features": ["sqrt", 0.5],
    }
