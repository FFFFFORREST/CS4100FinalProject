"""Evaluate Phase 1 models. Use --full for all students."""

import sys
import time
from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from student_project.student_project import (  # noqa: E402
    load_data,
    train_gb_pipeline,
    RandomForest,
    _split_features_target,
    _build_preprocessor,
    _transform_to_frame,
)


def evaluate(data_path):
    start = time.time()
    df = load_data(data_path)
    X, y = _split_features_target(df)
    print(f"Dataset: {data_path}  rows={len(df)}  at_risk rate={y.mean():.2f}")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Fit on training data only.
    preprocessor = _build_preprocessor().fit(X_train)
    X_train_p = _transform_to_frame(preprocessor, X_train)
    X_val_p = _transform_to_frame(preprocessor, X_val)

    results = []

    dummy = DummyClassifier(strategy="most_frequent").fit(X_train_p, y_train)
    results.append((
        "Dummy (most frequent)",
        f1_score(y_val, dummy.predict(X_val_p), zero_division=0),
        roc_auc_score(y_val, dummy.predict_proba(X_val_p)[:, 1]),
    ))

    gb = train_gb_pipeline(X_train, y_train)
    results.append((
        "Gradient Boosting",
        f1_score(y_val, gb.predict(X_val), zero_division=0),
        roc_auc_score(y_val, gb.predict_proba(X_val)[:, 1]),
    ))

    for n_trees, depth in [(5, 4), (25, 5)]:
        rf = RandomForest(n_estimators=n_trees, max_depth=depth, random_state=42)
        rf.fit(X_train_p.values, y_train.values)
        results.append((
            f"Random Forest scratch ({n_trees} trees, depth {depth})",
            f1_score(y_val, rf.predict(X_val_p.values), zero_division=0),
            roc_auc_score(y_val, rf.predict_proba(X_val_p.values)[:, 1]),
        ))

    print(f"train={len(y_train)}  validation={len(y_val)}  (validation positives={int(y_val.sum())})")
    print(f"{'Model':<42}{'F1':>8}{'ROC-AUC':>10}")
    for name, f1, auc in results:
        print(f"{name:<42}{f1:>8.3f}{auc:>10.3f}")
    print(f"Runtime: {time.time() - start:.1f}s\n")


if __name__ == "__main__":
    if "--full" in sys.argv:
        evaluate("datasets/student-mat.csv")
    else:
        evaluate("datasets/student-mat-mini.csv")
