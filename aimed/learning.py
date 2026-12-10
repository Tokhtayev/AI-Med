"""Reproducible model comparison with preprocessing isolated inside CV folds."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import (
    StratifiedGroupKFold, StratifiedKFold, cross_val_predict, cross_validate, train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
ACTIVITY = ["PAQ605", "PAQ620", "PAQ650"]


def feature_engineering(frame):
    if set(ACTIVITY) <= set(frame.columns):
        return frame.assign(activity_domains=frame[ACTIVITY].sum(axis=1, min_count=len(ACTIVITY)))
    return frame


def build_pipeline(estimator, features, categorical):
    numeric = [column for column in features if column not in categorical]
    if set(ACTIVITY) <= set(features):
        numeric.append("activity_domains")
    preprocess = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value=-1)),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    return Pipeline([
        ("features", FunctionTransformer(feature_engineering)),
        ("preprocess", preprocess),
        ("model", estimator),
    ])


def partitions(dataset):
    frame = dataset.frame
    target = frame["target"]
    if "cycle" in frame and frame["cycle"].nunique() > 1:
        train = np.flatnonzero(frame["cycle"].eq("2015–2016"))
        test = np.flatnonzero(frame["cycle"].eq("2017–2018"))
        groups = frame["stratum"]
        strategy = "nhanes"
    else:
        groups = (frame["stratum"] if "stratum" in frame
                  else pd.util.hash_pandas_object(frame[dataset.features], index=False))
        if groups.is_unique:
            train, test = train_test_split(np.arange(len(frame)), test_size=0.2, random_state=SEED, stratify=target)
            strategy = "stratified"
            groups = None
        else:
            splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
            train, test = next(splitter.split(frame, target, groups))
            strategy = "nhanes_strata" if "stratum" in frame else "grouped"
    if set(target.iloc[train]) != {0, 1} or set(target.iloc[test]) != {0, 1}:
        raise ValueError("Training and holdout must contain both target classes.")
    return train, test, None if groups is None else groups.iloc[train], strategy


def _candidates(features, size, seed):
    # k-NN and the unrestricted classroom tree fit the small teaching cohorts.
    # The full BRFSS holdout makes k-NN costly on Community Cloud-sized machines.
    models = {
        "baseline": DummyClassifier(strategy="prior"),
        "logistic": LogisticRegression(max_iter=1000, random_state=seed),
        "forest": RandomForestClassifier(
            n_estimators=64, max_depth=12, min_samples_leaf=3, random_state=seed, n_jobs=2
        ),
        "tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=3, random_state=seed),
    }
    if size < 10_000 and features:
        models["neighbors"] = KNeighborsClassifier(n_neighbors=5)
    return models


def _curve(x, y):
    # Retain endpoints and order while keeping release artifacts small.
    take = np.unique(np.linspace(0, len(x) - 1, min(220, len(x)), dtype=int))
    return [[float(x[index]), float(y[index])] for index in take]


def f1_threshold(target, scores):
    precision, recall, thresholds = precision_recall_curve(target, scores)
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(precision),
                   where=(precision + recall) > 0)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def evaluate(dataset, tune_threshold=False):
    frame = dataset.frame
    train, test, groups, strategy = partitions(dataset)
    x, y = frame[dataset.features], frame["target"]
    x_train, x_test, y_train, y_test = x.iloc[train], x.iloc[test], y.iloc[train], y.iloc[test]
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED) if groups is None else (
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    )
    folds = list(splitter.split(x_train, y_train, groups))
    if any(set(y_train.iloc[fit]) != {0, 1} or set(y_train.iloc[validation]) != {0, 1}
           for fit, validation in folds):
        raise ValueError("Every cross-validation partition must contain both classes.")

    comparisons = []
    candidates = {}
    for name, estimator in _candidates(dataset.features, len(frame), SEED).items():
        pipeline = build_pipeline(estimator, dataset.features, dataset.categorical)
        candidates[name] = pipeline
        scores = cross_validate(
            pipeline, x_train, y_train, cv=folds, scoring=["roc_auc", "accuracy", "f1", "average_precision"],
            error_score="raise",
        )
        comparisons.append({
            "model": name,
            **{metric: float(scores[f"test_{metric}"].mean())
               for metric in ("roc_auc", "accuracy", "f1", "average_precision")},
            "roc_auc_sd": float(scores["test_roc_auc"].std(ddof=1)),
        })
    # A tie goes to the earlier catalog entry, which starts with the simpler model.
    winner = max((row for row in comparisons if row["model"] != "baseline"), key=lambda row: row["roc_auc"])["model"]
    threshold = 0.5
    if tune_threshold:
        oof_scores = cross_val_predict(candidates[winner], x_train, y_train, cv=folds, method="predict_proba")[:, 1]
        threshold = f1_threshold(y_train, oof_scores)
    selected = candidates[winner].fit(x_train, y_train)
    score = selected.predict_proba(x_test)[:, 1]
    predicted = (score >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_test, score)
    pr_precision, pr_recall, _ = precision_recall_curve(y_test, score)
    importance = permutation_importance(
        selected, x_test, y_test, n_repeats=5, random_state=SEED, scoring="roc_auc",
    )
    report = {
        "winner": winner, "strategy": strategy, "seed": SEED, "train_size": len(train), "test_size": len(test),
        "threshold": threshold,
        "train_positive": int(y_train.sum()), "test_positive": int(y_test.sum()),
        "comparisons": comparisons,
        "holdout": {
            "accuracy": accuracy_score(y_test, predicted), "precision": precision_score(y_test, predicted, zero_division=0),
            "recall": recall_score(y_test, predicted, zero_division=0), "f1": f1_score(y_test, predicted, zero_division=0),
            "roc_auc": roc_auc_score(y_test, score), "average_precision": average_precision_score(y_test, score),
        },
        "confusion": confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
        "roc": _curve(fpr, tpr), "pr": _curve(pr_recall, pr_precision),
        "importance": sorted(
            [{"feature": key, "mean": float(mean), "sd": float(sd)}
             for key, mean, sd in zip(dataset.features, importance.importances_mean, importance.importances_std)],
            key=lambda item: item["mean"], reverse=True,
        ),
    }
    return selected, report, train, test
