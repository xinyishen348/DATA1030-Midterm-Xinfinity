# Helper functions for the model evaluation notebook.
# The evaluation functions use results/modeling/test_predictions.csv.
# Only the feature importance and SHAP functions need the saved models.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    roc_curve,
)


# ---------- Predictions ----------

def get_predictions(pred_df, model_name, seed):
    # test_predictions.csv contains all 4 models x 3 seeds.
    # Filter to one model and one seed so each test sample is counted once.
    rows = pred_df[(pred_df["Model"] == model_name) & (pred_df["Random State"] == seed)]
    if len(rows) == 0:
        raise ValueError(f"No predictions for {model_name}, seed {seed}")
    return rows["y_true"].to_numpy(), rows["y_pred"].to_numpy(), rows["y_score"].to_numpy()


def get_scores(model, X):
    # LR and SVM: decision_function (same as the saved scores).
    # RF and XGBoost: predicted probability of class 1.
    # The SVM score is not a probability; only its ranking is used.
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]



# ---------- Metrics ----------

def calc_metrics(y_true, y_pred, y_score=None, beta=2):
    # beta = 2 gives more weight to recall, since missing a vehicle that
    # is later investigated is more costly than a false alarm.
    results = {
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        f"F{beta}": fbeta_score(y_true, y_pred, beta=beta, zero_division=0),
    }

    if y_score is not None:
        results["Average Precision"] = average_precision_score(y_true, y_score)
        # ROC AUC is undefined when only one class is present
        if len(np.unique(y_true)) == 2:
            results["ROC AUC"] = roc_auc_score(y_true, y_score)
        else:
            results["ROC AUC"] = np.nan

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    results["TN"] = int(tn)
    results["FP"] = int(fp)
    results["FN"] = int(fn)
    results["TP"] = int(tp)
    return results


def baseline_metrics(y_true):
    # Baseline: the same score for every sample and always predict 0,
    # equivalent to DummyClassifier(strategy="prior").
    # Its AP equals the positive rate and its ROC AUC is 0.5.
    y_true = np.asarray(y_true)
    constant_score = np.full(len(y_true), y_true.mean())
    all_zeros = np.zeros(len(y_true), dtype=int)
    return calc_metrics(y_true, all_zeros, constant_score)


# ---------- Bootstrap ----------

def bootstrap_ci(y_true, y_pred, y_score, n_boot=1000, beta=2, seed=42):
    # The test set has only 29 positives, so the test metrics are uncertain.
    # Resample test rows with replacement and recompute the metrics
    # to get 95% confidence intervals.
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_score = np.asarray(y_score)
    metric_names = ["Precision", "Recall", "F1", f"F{beta}", "Average Precision", "ROC AUC"]

    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot_rows = []

    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        # Skip resamples without positives (AP is undefined)
        if y_true[idx].sum() == 0:
            continue
        res = calc_metrics(y_true[idx], y_pred[idx], y_score[idx], beta=beta)
        boot_rows.append({m: res[m] for m in metric_names})

    boot_df = pd.DataFrame(boot_rows)
    point = calc_metrics(y_true, y_pred, y_score, beta=beta)

    summary = pd.DataFrame({
        "Point Estimate": pd.Series({m: point[m] for m in metric_names}),
        "CI Lower (2.5%)": boot_df.quantile(0.025),
        "CI Upper (97.5%)": boot_df.quantile(0.975),
    })
    summary["Valid Resamples"] = len(boot_df)
    return summary

# ---------- Plots ----------

def save_and_show(fig, save_path):
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_model_comparison(results_df, metric="Average Precision",
                          baseline_value=None, save_path=None):
    # Bars show the mean over the 3 seeds and error bars show the std.
    # A std of 0 is written on the plot, since no error bar is drawn.
    summary = (
        results_df.groupby("Model")[metric]
        .agg(["mean", "std"])
        .sort_values("mean", ascending=False)
    )
    summary["std"] = summary["std"].fillna(0)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(summary))
    ax.bar(x, summary["mean"], yerr=summary["std"], capsize=6,
           color="#4C78A8", edgecolor="black")

    for i, (name, row) in enumerate(summary.iterrows()):
        label = f"{row['mean']:.3f}"
        if row["std"] < 1e-8:
            label += "\n(std = 0)"
        ax.text(i, row["mean"] + row["std"], label, ha="center", va="bottom", fontsize=8)

    if baseline_value is not None:
        ax.axhline(baseline_value, color="red", linestyle="--",
                   label=f"Baseline = {baseline_value:.3f}")
        ax.legend()

    ax.set_xticks(x)
    ax.set_xticklabels(summary.index, rotation=15)
    ax.set_ylabel(f"Test {metric}")
    ax.set_title(f"Test {metric} by model (mean ± std over 3 random seeds)")
    top = max((summary["mean"] + summary["std"]).max(), baseline_value or 0)
    ax.set_ylim(0, top * 1.4 if top > 0 else 1)
    save_and_show(fig, save_path)
    return summary


def plot_pr_curves(curve_data, baseline_value, save_path=None):
    # curve_data: {model name: (y_true, y_score)}
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, (y_true, y_score) in curve_data.items():
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        ap = average_precision_score(y_true, y_score)
        ax.step(recall, precision, where="post", label=f"{name} (AP = {ap:.3f})")

    ax.axhline(baseline_value, color="gray", linestyle="--",
               label=f"Baseline (positive rate = {baseline_value:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves on the test set")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    save_and_show(fig, save_path)


def plot_roc_curves(curve_data, save_path=None):
    # curve_data: {model name: (y_true, y_score)}
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, (y_true, y_score) in curve_data.items():
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc = roc_auc_score(y_true, y_score)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random guess (AUC = 0.5)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves on the test set")
    ax.legend(fontsize=8)
    save_and_show(fig, save_path)


def plot_confusion_matrix(y_true, y_pred, title="", save_path=None):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=["No investigation", "Investigation"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title)
    save_and_show(fig, save_path)
    return cm


def plot_bootstrap_ci(ci_table, metric="Average Precision",
                      baseline_value=None, save_path=None):
    # Point estimate with its 95% bootstrap CI for each model
    table = ci_table.sort_values("Point Estimate", ascending=True)
    lower_err = table["Point Estimate"] - table["CI Lower (2.5%)"]
    upper_err = table["CI Upper (97.5%)"] - table["Point Estimate"]

    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.arange(len(table))
    ax.errorbar(table["Point Estimate"], y, xerr=[lower_err, upper_err],
                fmt="o", capsize=5, color="#4C78A8")
    if baseline_value is not None:
        ax.axvline(baseline_value, color="red", linestyle="--",
                   label=f"Baseline = {baseline_value:.3f}")
        ax.legend()

    ax.set_yticks(y)
    ax.set_yticklabels(table["Model"])
    ax.set_xlabel(f"Test {metric}")
    ax.set_title(f"Test {metric} with 95% bootstrap CI (seed 42)")
    save_and_show(fig, save_path)

# ---------- Feature importance ----------

def get_permutation_importance(model, X, y, n_repeats=10,
                               scoring="average_precision", seed=42):
    # Shuffle one feature at a time and measure the drop in AP.
    # The whole pipeline is used with the raw 19 features,
    # so imputation and scaling still happen inside the pipeline.
    result = permutation_importance(
        model, X, y,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=-1,
    )
    importance = pd.DataFrame({
        "Feature": X.columns,
        "Mean Drop": result.importances_mean,
        "Std": result.importances_std,
    })
    return importance.sort_values("Mean Drop", ascending=False).reset_index(drop=True)


def plot_importance_bars(importance, value_col, error_col=None, xlabel="",
                         title="", top_n=15, save_path=None):
    top = importance.sort_values(value_col, ascending=False).head(top_n).iloc[::-1]
    errors = top[error_col] if error_col is not None else None

    fig, ax = plt.subplots(figsize=(7, 0.35 * len(top) + 1.5))
    ax.barh(top["Feature"], top[value_col], xerr=errors, color="#4C78A8", capsize=3)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    save_and_show(fig, save_path)

# ---------- SHAP ----------

def get_shap_values(model, X_explain, X_background, n_background=50, seed=42):
    # Explain the whole pipeline (imputer + scaler + model) as a function of
    # the raw 19 features, so the SHAP values refer to the original features
    # rather than the 38 preprocessed columns.
    # This is slow for the SVM (about 1-2 seconds per row), so X_explain is kept small.
    import shap

    background = X_background.sample(min(n_background, len(X_background)), random_state=seed)

    def score_function(data):
        # SHAP passes a numpy array; convert it back to a DataFrame with the
        # original dtypes (otherwise the imputer raises a read-only array error)
        data = pd.DataFrame(data, columns=X_explain.columns)
        data = data.astype(X_explain.dtypes.to_dict())
        return get_scores(model, data)

    explainer = shap.Explainer(score_function, background, seed=seed)
    return explainer(X_explain)


def get_tree_shap_values(xgb_model, X_explain):
    # Exact and fast SHAP values for XGBoost (in log-odds units)
    import shap
    explainer = shap.TreeExplainer(xgb_model)
    return explainer(X_explain)


def plot_shap_global(shap_values, title_prefix="", save_prefix=None, max_display=15):
    import shap

    # Bar plot: mean |SHAP value| per feature
    shap.plots.bar(shap_values, max_display=max_display, show=False)
    plt.title(f"{title_prefix} mean |SHAP value|")
    plt.tight_layout()
    if save_prefix is not None:
        plt.savefig(f"{save_prefix}_bar.png", dpi=300, bbox_inches="tight")
    plt.show()

    # Beeswarm plot: one dot per sample, colored by feature value
    shap.plots.beeswarm(shap_values, max_display=max_display, show=False)
    plt.title(f"{title_prefix} SHAP values per sample")
    plt.tight_layout()
    if save_prefix is not None:
        plt.savefig(f"{save_prefix}_beeswarm.png", dpi=300, bbox_inches="tight")
    plt.show()


def plot_shap_local(shap_values, row_position, title="", save_path=None):
    # Force plot for a single sample, as used in lecture.
    # Red features push the score up, blue features push it down.
    # row_position is the position within X_explain, not the DataFrame index.
    import shap

    shap.plots.force(shap_values[row_position], matplotlib=True, show=False,
                     figsize=(16, 3.5), text_rotation=15)
    plt.title(title, pad=40)
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()