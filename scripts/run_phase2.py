"""Run Phase 2 experiments and save results."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from student_project.student_project import load_data, _split_features_target  # noqa: E402
from student_project.phase2 import (  # noqa: E402
    BASE_MODELS,
    StackingModel,
    simulate_stream,
    SEED,
)

RESULTS_DIR = REPO_ROOT / "results"
DATA_PATH = REPO_ROOT / "datasets" / "student-mat.csv"


def mean_std(values):
    return f"{np.mean(values):.3f} ± {np.std(values):.3f}"


def wins_line(df, model, baseline, metric):
    """Run a two-sided sign test without ties."""
    diff = df[model] - df[baseline]
    wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
    p_value = binomtest(wins, wins + losses).pvalue if wins + losses > 0 else 1.0
    return (f"| {model} vs {baseline} | {metric} | {wins}/{len(diff)} | {losses}/{len(diff)} "
            f"| {diff.mean():+.3f} | {p_value:.3f} |")


def run_stacking_experiment(X, y):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    rows = []
    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx].values, y.iloc[test_idx].values

        dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y_tr), 1)), y_tr)
        stack = StackingModel().fit(X_tr, y_tr)

        # Compare default and tuned thresholds.
        candidates = [("Dummy", dummy.predict_proba(np.zeros((len(y_te), 1)))[:, 1], 0.5)]
        for name, model in stack.fitted_models.items():
            score = model.predict_proba(X_te)[:, 1]
            candidates.append((name, score, 0.5))
            candidates.append((f"{name} (tuned thr)", score, stack.base_thresholds[name]))
        stack_score = stack.predict_proba(X_te)[:, 1]
        candidates.append(("Stacking (thr 0.5)", stack_score, 0.5))
        candidates.append(("Stacking", stack_score, stack.threshold))

        for name, score, threshold in candidates:
            y_pred = (score >= threshold).astype(int)
            rows.append({
                "fold": fold,
                "model": name,
                "threshold": threshold,
                "f1": f1_score(y_te, y_pred, zero_division=0),
                "roc_auc": roc_auc_score(y_te, score),
            })
        print(f"  stacking fold {fold + 1}/15 done")
    return pd.DataFrame(rows)


def run_online_experiment(X, y, seeds=range(10)):
    run_rows, batch_frames, weights = [], [], []
    for seed in seeds:
        preds, weight_history = simulate_stream(X, y, seed=seed)
        for model_name, group in preds.groupby("model", sort=False):
            run_rows.append({
                "seed": seed,
                "model": model_name,
                "f1": f1_score(group["y_true"], group["y_pred"], zero_division=0),
                "roc_auc": roc_auc_score(group["y_true"], group["score"]),
            })
        per_batch = (preds.assign(correct=preds["y_true"] == preds["y_pred"])
                     .groupby(["model", "batch"])["correct"].mean().reset_index())
        per_batch["seed"] = seed
        batch_frames.append(per_batch)
        weights.append(weight_history[-1])
        print(f"  online stream seed {seed} done")
    return pd.DataFrame(run_rows), pd.concat(batch_frames), np.array(weights)


def plot_online_curve(batch_df, path):
    curve = batch_df.groupby(["model", "batch"])["correct"].mean().unstack(0)
    plt.figure(figsize=(7, 4))
    for model in ["Static GB", "Static RF", "Online WM"]:
        plt.plot(curve.index + 1, curve[model], marker="o", label=model)
    plt.xlabel("Stream batch (each batch predicted before its labels are revealed)")
    plt.ylabel("Accuracy (mean over 10 streams)")
    plt.title("Online learning: static Phase 1 models vs. Weighted Majority ensemble")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def summary_table(df, models):
    lines = ["| Model | F1 (mean ± std) | ROC-AUC (mean ± std) |", "|---|---|---|"]
    for m in models:
        part = df[df["model"] == m]
        lines.append(f"| {m} | {mean_std(part['f1'])} | {mean_std(part['roc_auc'])} |")
    return lines


def main():
    start = time.time()
    RESULTS_DIR.mkdir(exist_ok=True)

    df = load_data(DATA_PATH)
    X, y = _split_features_target(df)
    print(f"Full dataset: {len(df)} rows, at_risk rate {y.mean():.3f}")

    print("Experiment A: stacking (repeated stratified 5-fold CV)")
    cv_df = run_stacking_experiment(X, y)
    cv_df.to_csv(RESULTS_DIR / "stacking_cv_folds.csv", index=False)

    print("Experiment B: online learning (10 simulated streams)")
    online_df, batch_df, final_weights = run_online_experiment(X, y)
    online_df.to_csv(RESULTS_DIR / "online_runs.csv", index=False)
    batch_df.to_csv(RESULTS_DIR / "online_batch_accuracy.csv", index=False)
    plot_online_curve(batch_df, RESULTS_DIR / "online_learning_curve.png")

    cv_f1 = cv_df.pivot(index="fold", columns="model", values="f1")
    cv_auc = cv_df.pivot(index="fold", columns="model", values="roc_auc")
    on_f1 = online_df.pivot(index="seed", columns="model", values="f1")
    on_auc = online_df.pivot(index="seed", columns="model", values="roc_auc")
    paired_header = ["| Comparison | Metric | Wins | Losses | Mean diff | Sign test p |",
                     "|---|---|---|---|---|---|"]

    lines = [
        "# Phase 2 results (full dataset, generated by scripts/run_phase2.py)",
        "",
        f"Dataset: {len(df)} students, at_risk rate {y.mean():.3f}.",
        "",
        "## Experiment A: Stacking (5-fold CV x 3 repeats = 15 folds)",
        "",
        "Default threshold 0.5:",
        "",
        *summary_table(cv_df, ["Dummy", "GB", "RF", "LR", "Stacking (thr 0.5)"]),
        "",
        "F1-optimal threshold learned from out-of-fold predictions on the training fold "
        "(same rule for every model; ROC-AUC does not depend on the threshold):",
        "",
        *summary_table(cv_df, ["GB (tuned thr)", "RF (tuned thr)", "LR (tuned thr)", "Stacking"]),
        "",
        *paired_header,
        wins_line(cv_f1, "Stacking", "GB (tuned thr)", "F1"),
        wins_line(cv_f1, "Stacking", "RF (tuned thr)", "F1"),
        wins_line(cv_f1, "Stacking", "GB", "F1"),
        wins_line(cv_f1, "Stacking", "RF", "F1"),
        wins_line(cv_auc, "Stacking", "GB", "ROC-AUC"),
        wins_line(cv_auc, "Stacking", "RF", "ROC-AUC"),
        wins_line(cv_auc, "Stacking", "LR", "ROC-AUC"),
        "",
        "## Experiment B: Online learning (10 streams, 20% base + 10 batches, prequential)",
        "",
        *summary_table(online_df, ["Static GB", "Static RF", "Online GB", "Online RF",
                                   "Online LR", "Online WM"]),
        "",
        *paired_header,
        wins_line(on_f1, "Online WM", "Static GB", "F1"),
        wins_line(on_f1, "Online WM", "Static RF", "F1"),
        wins_line(on_auc, "Online WM", "Static GB", "ROC-AUC"),
        wins_line(on_auc, "Online WM", "Static RF", "ROC-AUC"),
        wins_line(on_f1, "Online WM", "Online GB", "F1"),
        wins_line(on_auc, "Online WM", "Online GB", "ROC-AUC"),
        "",
        "Final Weighted Majority weights (mean over streams): "
        + ", ".join(f"{name}={w:.3f}" for name, w in zip(BASE_MODELS, final_weights.mean(axis=0))),
        "",
        "Figure: results/online_learning_curve.png",
        "",
        f"Total runtime: {time.time() - start:.0f}s",
    ]
    (RESULTS_DIR / "phase2_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
