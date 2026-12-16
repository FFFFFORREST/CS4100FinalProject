import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from .student_project import RandomForest, train_gb_pipeline, _build_preprocessor

SEED = 42


class ScratchRFModel:
    """Preprocess features for the Phase 1 random forest."""
    def __init__(self, n_estimators=25, max_depth=5, random_state=SEED):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X, y):
        self.preprocessor = _build_preprocessor().fit(X)
        self.forest = RandomForest(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
        )
        self.forest.fit(self.preprocessor.transform(X), np.asarray(y))
        return self

    def predict(self, X):
        return self.forest.predict(self.preprocessor.transform(X))

    def predict_proba(self, X):
        return self.forest.predict_proba(self.preprocessor.transform(X))


def fit_gb(X, y):
    return train_gb_pipeline(X, y)


def fit_rf(X, y):
    return ScratchRFModel().fit(X, y)


def fit_lr(X, y):
    model = Pipeline([
        ("preprocessor", _build_preprocessor()),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])
    return model.fit(X, y)


BASE_MODELS = {"GB": fit_gb, "RF": fit_rf, "LR": fit_lr}


def best_f1_threshold(y_true, scores):
    """Find the threshold with the highest F1 score."""
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in np.unique(scores):
        predictions = (scores >= threshold).astype(int)
        f1 = f1_score(y_true, predictions, zero_division=0)
        if f1 > best_f1:
            best_threshold = threshold
            best_f1 = f1
    return best_threshold


class StackingModel:
    """Train logistic regression on out-of-fold probabilities."""
    def __init__(self, base_models=None, n_folds=5, random_state=SEED):
        self.base_models = BASE_MODELS if base_models is None else base_models
        self.n_folds = n_folds
        self.random_state = random_state

    def _meta_features(self, X):
        features = []
        for name in self.base_models:
            model = self.fitted_models[name]
            features.append(model.predict_proba(X)[:, 1])
        return np.column_stack(features)

    def fit(self, X, y):
        X = X.reset_index(drop=True)
        y = np.asarray(y)
        oof = np.zeros((len(y), len(self.base_models)))

        folds = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        # Each student gets predictions from models trained on other students.
        for train_idx, holdout_idx in folds.split(X, y):
            X_train = X.iloc[train_idx]
            X_holdout = X.iloc[holdout_idx]
            for j, fit_fn in enumerate(self.base_models.values()):
                model = fit_fn(X_train, y[train_idx])
                oof[holdout_idx, j] = model.predict_proba(X_holdout)[:, 1]

        self.meta_model = LogisticRegression().fit(oof, y)

        meta_probs = cross_val_predict(
            LogisticRegression(), oof, y, cv=folds, method="predict_proba"
        )
        self.threshold = best_f1_threshold(y, meta_probs[:, 1])
        self.base_thresholds = {}
        for j, name in enumerate(self.base_models):
            self.base_thresholds[name] = best_f1_threshold(y, oof[:, j])

        self.fitted_models = {}
        for name, fit_fn in self.base_models.items():
            self.fitted_models[name] = fit_fn(X, y)
        return self

    def predict_proba(self, X):
        return self.meta_model.predict_proba(self._meta_features(X))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)


class WeightedMajorityEnsemble:
    """Combine expert votes and reduce weights after mistakes."""
    def __init__(self, base_models=None, beta=0.9):
        self.base_models = BASE_MODELS if base_models is None else base_models
        self.beta = beta

    def _refit_experts(self):
        self.experts = {}
        for name, fit_fn in self.base_models.items():
            self.experts[name] = fit_fn(self.X_seen, self.y_seen)

    def fit(self, X, y):
        self.X_seen = X.copy()
        self.y_seen = np.asarray(y)
        self.weights = np.ones(len(self.base_models))
        self._refit_experts()
        return self

    def predict(self, X):
        votes = np.zeros(len(X))
        for weight, expert in zip(self.weights, self.experts.values()):
            votes += weight * expert.predict(X)
        return (votes >= self.weights.sum() / 2).astype(int)

    def predict_proba(self, X):
        # Use probabilities instead of hard votes for ROC-AUC.
        scores = np.zeros(len(X))
        for weight, expert in zip(self.weights, self.experts.values()):
            scores += weight * expert.predict_proba(X)[:, 1]
        scores /= self.weights.sum()
        return np.column_stack([1 - scores, scores])

    def update(self, X_new, y_new):
        y_new = np.asarray(y_new)
        for i, expert in enumerate(self.experts.values()):
            predictions = expert.predict(X_new)
            mistakes = np.sum(predictions != y_new)
            self.weights[i] *= self.beta ** mistakes
        self.weights /= self.weights.sum()

        self.X_seen = pd.concat([self.X_seen, X_new])
        self.y_seen = np.concatenate([self.y_seen, y_new])
        self._refit_experts()
        return self


def simulate_stream(X, y, seed, base_fraction=0.2, n_batches=10, beta=0.9):
    """Predict each batch before training on its labels."""
    y = np.asarray(y)
    X_base, X_stream, y_base, y_stream = train_test_split(
        X, y, train_size=base_fraction, stratify=y, random_state=seed
    )
    batches = np.array_split(np.arange(len(y_stream)), n_batches)

    static_models = {"Static GB": fit_gb(X_base, y_base), "Static RF": fit_rf(X_base, y_base)}
    online = WeightedMajorityEnsemble(beta=beta).fit(X_base, y_base)

    rows = []
    weight_history = []
    for batch_number, idx in enumerate(batches):
        X_batch, y_batch = X_stream.iloc[idx], y_stream[idx]

        models_now = dict(static_models)
        for name, expert in online.experts.items():
            models_now[f"Online {name}"] = expert
        models_now["Online WM"] = online

        for model_name, model in models_now.items():
            y_pred = model.predict(X_batch)
            score = model.predict_proba(X_batch)[:, 1]
            for actual, predicted, risk in zip(y_batch, y_pred, score):
                rows.append((batch_number, model_name, actual, predicted, risk))

        # Update only after all predictions are recorded.
        online.update(X_batch, y_batch)
        weight_history.append(online.weights.copy())

    predictions = pd.DataFrame(rows, columns=["batch", "model", "y_true", "y_pred", "score"])
    return predictions, weight_history
