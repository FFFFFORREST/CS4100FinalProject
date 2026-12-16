# student_project/student_project.py
"""
CS4100/5100 Phase 1: Student Success Prediction.

Binary classification task: predict whether a student is at risk of failing,
where at_risk = 1 if the final grade G3 < 10, else 0.

Contents:
- Section A: data loading, summary statistics, correlations, preprocessing
- Section B: Gradient Boosting pipeline (sklearn)
- Section C: Decision Tree and Random Forest implemented from scratch (NumPy only)

The module is safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

# Repository root (the folder that contains student_project/ and datasets/).
# Using the location of this file means we do not depend on the current working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]

TARGET_COL = "at_risk"
GRADE_COLS = ["G1", "G2", "G3"]


# -------------------------
# Section A: Data Loading
# -------------------------
def _detect_separator(csv_path):
    """Return ';' or ',' depending on which one appears more often in the header line."""
    with open(csv_path, "r", encoding="utf-8") as f:
        header = f.readline()
    return ";" if header.count(";") > header.count(",") else ","


def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    The mini CSV is comma-separated, while the full UCI CSV uses ';'.
    The separator is detected from the header line, so both files work.
    """
    if path is not None:
        csv_path = Path(path)
        # A relative path that does not exist from the current directory
        # is also tried relative to the repository root.
        if not csv_path.is_absolute() and not csv_path.exists():
            csv_path = REPO_ROOT / csv_path
        if not csv_path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")
    else:
        candidates = [
            REPO_ROOT / "student-mat-mini.csv",
            REPO_ROOT / "datasets" / "student-mat-mini.csv",
            REPO_ROOT / "datasets" / "student-mat.csv",
            REPO_ROOT / "student-mat.csv",
        ]
        csv_path = None
        for candidate in candidates:
            if candidate.exists():
                csv_path = candidate
                break
        if csv_path is None:
            searched = "\n  ".join(str(c) for c in candidates)
            raise FileNotFoundError(
                "Could not find the student dataset. Searched:\n  " + searched
            )

    sep = _detect_separator(csv_path)
    return pd.read_csv(csv_path, sep=sep)


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics:
        {"mean_G3": ..., "median_absences": ...}
    """
    df = load_data()
    return {
        "mean_G3": float(df["G3"].mean()),
        "median_absences": float(df["absences"].median()),
    }


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.
    """
    df = load_data()
    return df.corr(numeric_only=True)


def _split_features_target(df):
    """
    Split a raw DataFrame into features X and target y.

    - The target is always recomputed from G3 (even if the CSV already has 'at_risk'),
      before any transformation or train/validation split.
    - G1, G2, G3 and at_risk are removed from X to prevent label leakage.
    - Infinite values are turned into NaN so the imputer can handle them.
    """
    df = df.copy()
    y = (df["G3"] < 10).astype(int)

    drop_cols = [c for c in GRADE_COLS + [TARGET_COL] if c in df.columns]
    X = df.drop(columns=drop_cols)
    X = X.replace([np.inf, -np.inf], np.nan)
    return X, y


def _build_preprocessor():
    """
    Build an (unfitted) ColumnTransformer:
    - numeric columns:     median imputation -> Min-Max scaling to [0, 1]
    - categorical columns: most-frequent imputation -> One-Hot Encoding

    Columns are selected by dtype, so the same preprocessor works on the raw
    data (mixed types) and on data that is already fully numeric.

    Call .fit() on training data only, then .transform() the validation data,
    to avoid validation leakage.
    """
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        # MinMaxScaler handles constant columns safely (they become 0, no division by zero).
        ("scaler", MinMaxScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        # Categories unseen during fit are encoded as all zeros instead of raising an error.
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, make_column_selector(dtype_include=np.number)),
            ("cat", categorical_pipeline, make_column_selector(dtype_exclude=np.number)),
        ],
        verbose_feature_names_out=False,  # keep readable names like "age", "school_GP"
    )


def _transform_to_frame(preprocessor, X):
    """Apply a fitted preprocessor and return a DataFrame with feature names and X's index."""
    values = preprocessor.transform(X)
    return pd.DataFrame(values, columns=preprocessor.get_feature_names_out(), index=X.index)


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    Note: this function fits the preprocessing on the whole DataFrame it receives.
    For a leakage-free evaluation, split the raw data first, then fit
    _build_preprocessor() on the training part only (see scripts/evaluate_phase1.py).
    """
    # 1-4) copy, create the label, and drop grade/target columns from the features
    X, y = _split_features_target(df)

    # 5-9) impute, one-hot encode, and scale
    preprocessor = _build_preprocessor()
    preprocessor.fit(X)
    processed = _transform_to_frame(preprocessor, X)

    # 11) add the label back (same index, so rows stay aligned)
    processed[TARGET_COL] = y
    return processed


# -------------------------
# Section B: Gradient Boosting Pipeline
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - X_train may be raw features (with categorical columns) or already preprocessed
      numeric features; the preprocessor selects columns by dtype, so both work.
    - If X_train / y_train are not given, the default dataset is loaded and used.
    - Returns the fitted Pipeline (supports predict() and predict_proba()).
    """
    from sklearn.ensemble import GradientBoostingClassifier

    if X_train is None or y_train is None:
        X_train, y_train = _split_features_target(load_data())

    # The column selectors need a DataFrame (they look at column dtypes).
    if not isinstance(X_train, pd.DataFrame):
        X_train = pd.DataFrame(X_train)

    model = Pipeline([
        ("preprocessor", _build_preprocessor()),
        ("classifier", GradientBoostingClassifier(random_state=42)),
    ])
    model.fit(X_train, y_train)
    return model


# -------------------------
# Section C: Random Forest (From Scratch)
# -------------------------
def _majority_vote(labels):
    """
    Return the most common label.
    Tie rule (explicit and reproducible): pick the larger label,
    i.e. for 0/1 labels a tie is resolved as 1 ("at risk").
    """
    counts = Counter(labels)
    best_label, _ = max(counts.items(), key=lambda item: (item[1], item[0]))
    return best_label


class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Binary classification tree using Gini impurity.

        The tree is stored in self.tree as nested dictionaries:
          - internal node: {"feature": j, "threshold": t, "left": ..., "right": ...}
            (rows with X[:, j] <= t go left, the others go right)
          - leaf: {"label": predicted_class}
        """
        self.max_depth = max_depth
        self.tree = None
        self.min_samples_split = 2  # a node needs at least 2 samples to be split

    def _gini(self, y):
        """Gini impurity: 1 - sum(p_i^2). Returns 0 for an empty or pure node."""
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return 1.0 - np.sum(probs ** 2)

    def _best_split(self, X, y):
        """
        Find the (feature, threshold) pair with the lowest weighted Gini impurity.
        Candidate thresholds are midpoints between adjacent sorted unique values.
        Returns (None, None) if no valid split exists.
        """
        n_samples, n_features = X.shape
        best_feature, best_threshold = None, None
        best_gini = np.inf

        for feature in range(n_features):
            values = np.unique(X[:, feature])  # sorted unique values
            if len(values) < 2:
                continue  # constant feature: cannot split on it

            thresholds = (values[:-1] + values[1:]) / 2.0
            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                y_left = y[left_mask]
                y_right = y[~left_mask]
                if len(y_left) == 0 or len(y_right) == 0:
                    continue  # skip splits that produce an empty child

                weighted_gini = (
                    (len(y_left) / n_samples) * self._gini(y_left)
                    + (len(y_right) / n_samples) * self._gini(y_right)
                )
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold

    def _build_tree(self, X, y, depth):
        """Recursively build the tree and return the root node of this subtree."""
        # Stopping conditions -> create a leaf with the majority class
        is_pure = len(np.unique(y)) == 1
        reached_max_depth = self.max_depth is not None and depth >= self.max_depth
        too_few_samples = len(y) < self.min_samples_split
        if is_pure or reached_max_depth or too_few_samples:
            return {"label": _majority_vote(y)}

        feature, threshold = self._best_split(X, y)
        if feature is None:
            return {"label": _majority_vote(y)}  # no valid split (e.g. identical rows)

        # Split the data and build both children one level deeper
        left_mask = X[:, feature] <= threshold
        return {
            "feature": feature,
            "threshold": float(threshold),
            "left": self._build_tree(X[left_mask], y[left_mask], depth + 1),
            "right": self._build_tree(X[~left_mask], y[~left_mask], depth + 1),
        }

    def fit(self, X, y):
        """Build the tree from training data and return self."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if len(y) == 0:
            raise ValueError("Cannot fit a DecisionTree on an empty dataset.")
        self.tree = self._build_tree(X, y, depth=0)
        return self

    def _predict_one(self, row, node):
        """Walk from the given node down to a leaf and return its label."""
        while "label" not in node:
            if row[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["label"]

    def predict(self, X):
        """Return a 1-D NumPy array with one predicted label per row of X."""
        if self.tree is None:
            raise ValueError("DecisionTree is not fitted yet. Call fit() first.")
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(row, self.tree) for row in X])


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        Random Forest built with bagging (bootstrap aggregating):
         - fit(X, y): trains n_estimators DecisionTrees, each on its own bootstrap sample,
           and stores them in self.trees
         - predict(X): majority vote over all trees (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        """Train each tree on a bootstrap sample (rows drawn with replacement)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n_samples = len(y)
        if n_samples == 0:
            raise ValueError("Cannot fit a RandomForest on an empty dataset.")

        sample_size = n_samples if self.sample_size is None else int(self.sample_size)
        rng = np.random.default_rng(self.random_state)  # same seed -> same forest

        self.trees = []  # reset, so calling fit twice does not keep old trees
        for _ in range(self.n_estimators):
            # Bootstrap: draw row indices with replacement
            indices = rng.choice(n_samples, size=sample_size, replace=True)
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X[indices], y[indices])
            self.trees.append(tree)
        return self

    def _all_tree_predictions(self, X):
        """Return a 2-D array of shape (n_estimators, n_samples)."""
        if len(self.trees) == 0:
            raise ValueError("RandomForest is not fitted yet. Call fit() first.")
        X = np.asarray(X, dtype=float)
        return np.array([tree.predict(X) for tree in self.trees])

    def predict(self, X):
        """Majority vote across trees for each sample; returns a 1-D NumPy array."""
        all_preds = self._all_tree_predictions(X)
        # Column i holds the votes of every tree for sample i
        return np.array([_majority_vote(all_preds[:, i]) for i in range(all_preds.shape[1])])

    def predict_proba(self, X):
        """
        Risk score for binary 0/1 labels: the fraction of trees that predict class 1.
        Returns shape (n_samples, 2) like sklearn: column 0 = P(class 0), column 1 = P(class 1).
        """
        all_preds = self._all_tree_predictions(X)
        p1 = np.mean(all_preds == 1, axis=0)
        return np.column_stack([1.0 - p1, p1])
