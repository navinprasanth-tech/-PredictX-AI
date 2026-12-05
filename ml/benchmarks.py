"""Recording-grouped public dataset benchmarking for Paderborn and CWRU (kept strictly separate)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier

    _HAS_XGBOOST = True
except ImportError:  # pragma: no cover - optional dependency
    XGBClassifier = None
    _HAS_XGBOOST = False


@dataclass(frozen=True)
class BenchmarkModelResult:
    """Recording-grouped cross-validation metrics for one baseline classifier."""

    dataset_name: str
    model_name: str
    status: str
    n_splits: int
    n_recordings: int
    n_windows: int
    n_features: int
    class_order: tuple[str, ...]
    accuracy: float | None
    balanced_accuracy: float | None
    macro_f1: float | None
    confusion_matrix: list[list[int]] | None
    per_class_report: dict[str, dict[str, float]] | None
    disclosure: str


def available_baseline_estimators(
    class_count: int,
    random_state: int = 42,
) -> tuple[dict[str, object], list[str]]:
    """Return available baseline classifiers and any skipped optional classifiers."""
    estimators: dict[str, object] = {
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=1,
        ),
        "SVM_RBF": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("svc", SVC(kernel="rbf", class_weight="balanced", random_state=random_state)),
            ]
        ),
    }
    skipped: list[str] = []
    if _HAS_XGBOOST and XGBClassifier is not None:
        estimators["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="multi:softprob",
            num_class=class_count,
            eval_metric="mlogloss",
            random_state=random_state,
            n_jobs=1,
        )
    else:
        skipped.append("XGBoost (xgboost package not installed in current .venv)")
    return estimators, skipped


def run_recording_grouped_benchmark(
    feature_table: pd.DataFrame,
    *,
    feature_columns: Sequence[str],
    label_column: str,
    group_column: str,
    dataset_name: str,
    class_order: Sequence[str],
    disclosure: str,
    n_splits: int = 4,
    random_state: int = 42,
) -> list[BenchmarkModelResult]:
    """Run recording-grouped StratifiedGroupKFold validation without feature/label leakage."""
    feature_cols = list(feature_columns)
    if label_column in feature_cols or group_column in feature_cols:
        raise ValueError("Label or recording group column must NEVER be part of feature_columns")

    missing = [c for c in feature_cols + [label_column, group_column] if c not in feature_table.columns]
    if missing:
        raise ValueError(f"feature_table missing required columns: {missing}")

    x_all = feature_table[feature_cols]
    if not np.isfinite(x_all.to_numpy(dtype=float)).all():
        raise ValueError("feature_table contains NaN or non-finite feature values")

    y_str = feature_table[label_column].astype(str)
    groups = feature_table[group_column].astype(str).to_numpy()
    unique_groups = int(pd.Series(groups).nunique())
    if unique_groups < n_splits:
        raise ValueError(
            f"Need at least {n_splits} unique recordings for {n_splits}-fold grouped CV, got {unique_groups}"
        )

    label_to_id = {cls: i for i, cls in enumerate(class_order)}
    y_ids = y_str.map(label_to_id)
    if y_ids.isna().any():
        raise ValueError("feature_table contains labels outside class_order")
    y_arr = y_ids.to_numpy(dtype=int)

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(splitter.split(x_all, y_arr, groups=groups))

    # Strict recording-level leakage assertion before training any estimator
    for fold_idx, (train_idx, test_idx) in enumerate(splits, 1):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        overlap = train_groups & test_groups
        if overlap:
            raise ValueError(f"Recording leakage in fold {fold_idx}: {sorted(overlap)}")

    estimators, skipped_names = available_baseline_estimators(len(class_order), random_state=random_state)
    results: list[BenchmarkModelResult] = []

    for model_name, base_estimator in estimators.items():
        oof_pred = np.empty(len(y_arr), dtype=int)
        for train_idx, test_idx in splits:
            est = clone(base_estimator)
            est.fit(x_all.iloc[train_idx], y_arr[train_idx])
            oof_pred[test_idx] = np.asarray(est.predict(x_all.iloc[test_idx]), dtype=int)

        acc = float(accuracy_score(y_arr, oof_pred))
        bal_acc = float(balanced_accuracy_score(y_arr, oof_pred))
        macro_f1 = float(f1_score(y_arr, oof_pred, average="macro", zero_division=0))
        cm = confusion_matrix(y_arr, oof_pred, labels=list(range(len(class_order)))).tolist()
        report = classification_report(
            y_arr,
            oof_pred,
            labels=list(range(len(class_order))),
            target_names=list(class_order),
            output_dict=True,
            zero_division=0,
        )
        per_class = {
            cls: {
                "precision": float(report[cls]["precision"]),
                "recall": float(report[cls]["recall"]),
                "f1_score": float(report[cls]["f1-score"]),
                "support": int(report[cls]["support"]),
            }
            for cls in class_order
        }

        results.append(
            BenchmarkModelResult(
                dataset_name=dataset_name,
                model_name=model_name,
                status="EVALUATED",
                n_splits=n_splits,
                n_recordings=unique_groups,
                n_windows=len(feature_table),
                n_features=len(feature_cols),
                class_order=tuple(class_order),
                accuracy=acc,
                balanced_accuracy=bal_acc,
                macro_f1=macro_f1,
                confusion_matrix=cm,
                per_class_report=per_class,
                disclosure=disclosure,
            )
        )

    for skipped in skipped_names:
        results.append(
            BenchmarkModelResult(
                dataset_name=dataset_name,
                model_name=skipped.split(" ")[0],
                status=f"SKIPPED: {skipped}",
                n_splits=n_splits,
                n_recordings=unique_groups,
                n_windows=len(feature_table),
                n_features=len(feature_cols),
                class_order=tuple(class_order),
                accuracy=None,
                balanced_accuracy=None,
                macro_f1=None,
                confusion_matrix=None,
                per_class_report=None,
                disclosure=disclosure,
            )
        )

    return results
