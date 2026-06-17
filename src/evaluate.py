"""
Evaluation and plotting helpers for the video game sales prediction project.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

FIGURES_DIR = Path(__file__).parent.parent / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def regression_metrics(y_true: pd.Series, y_pred: np.ndarray, log_scale: bool = True) -> dict:
    """
    Compute RMSE, MAE, R² on log-scale predictions (default), then also
    report back-transformed RMSE in original units if log_scale=True.
    """
    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }
    if log_scale:
        y_true_orig = np.expm1(y_true)
        y_pred_orig = np.expm1(y_pred)
        metrics["rmse_original_units"] = float(
            np.sqrt(mean_squared_error(y_true_orig, y_pred_orig))
        )
        metrics["mae_original_units"] = float(mean_absolute_error(y_true_orig, y_pred_orig))
    return metrics


def print_metrics(metrics: dict, label: str = "") -> None:
    prefix = f"[{label}] " if label else ""
    print(f"{prefix}RMSE:  {metrics['rmse']:.4f}")
    print(f"{prefix}MAE:   {metrics['mae']:.4f}")
    print(f"{prefix}R²:    {metrics['r2']:.4f}")
    if "rmse_original_units" in metrics:
        print(f"{prefix}RMSE (million units): {metrics['rmse_original_units']:.3f}M")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_sales_distribution(df: pd.DataFrame, sales_col: str = "Global_Sales", save: bool = True):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(df[sales_col].dropna(), bins=80, edgecolor="white", linewidth=0.3)
    axes[0].set_xlabel("Global Sales (millions)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Sales Distribution (raw)")

    axes[1].hist(np.log1p(df[sales_col].dropna()), bins=60, edgecolor="white", linewidth=0.3)
    axes[1].set_xlabel("log1p(Global Sales)")
    axes[1].set_title("Sales Distribution (log-transformed)")

    fig.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "01_sales_distribution.png", dpi=150)
    return fig


def plot_sales_by_year(df: pd.DataFrame, save: bool = True):
    yearly = (
        df.groupby("Year")["Global_Sales"]
        .agg(["sum", "count", "median"])
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    axes[0].bar(yearly["Year"], yearly["sum"], color="#4472C4")
    axes[0].set_title("Total Sales by Year")
    axes[0].set_ylabel("Global Sales (millions)")

    axes[1].plot(yearly["Year"], yearly["count"], marker="o", color="#ED7D31")
    axes[1].set_title("Number of Titles by Year")
    axes[1].set_ylabel("# Games")

    for ax in axes:
        ax.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "02_sales_by_year.png", dpi=150)
    return fig


def plot_metacritic_vs_sales(df: pd.DataFrame, save: bool = True):
    sub = df.dropna(subset=["metacritic", "Global_Sales"]).copy()
    sub["log_sales"] = np.log1p(sub["Global_Sales"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].scatter(sub["metacritic"], sub["log_sales"], alpha=0.3, s=12, color="#4472C4")
    axes[0].set_xlabel("Metacritic Score")
    axes[0].set_ylabel("log1p(Global Sales)")
    axes[0].set_title("Metacritic vs. Sales (scatter)")

    # Binned averages
    sub["mc_bin"] = pd.cut(sub["metacritic"], bins=range(40, 105, 5))
    binned = sub.groupby("mc_bin")["Global_Sales"].median()
    bin_labels = [str(b.mid) for b in binned.index]
    axes[1].bar(range(len(binned)), binned.values, color="#4472C4")
    axes[1].set_xticks(range(len(binned)))
    axes[1].set_xticklabels(bin_labels, rotation=45, ha="right")
    axes[1].set_xlabel("Metacritic Score (bin midpoint)")
    axes[1].set_ylabel("Median Global Sales (M)")
    axes[1].set_title("Median Sales by Metacritic Score Bin")

    corr = sub["metacritic"].corr(sub["log_sales"])
    fig.suptitle(f"Pearson r (Metacritic vs log-sales) = {corr:.3f}", fontsize=10, y=1.01)
    fig.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "03_metacritic_vs_sales.png", dpi=150, bbox_inches="tight")
    return fig, corr


def plot_top_platforms_genres(df: pd.DataFrame, save: bool = True):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    plat_med = (
        df.groupby("Platform")["Global_Sales"].median()
        .sort_values(ascending=False)
    )
    axes[0].barh(plat_med.index, plat_med.values, color="#4472C4")
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Median Global Sales (M)")
    axes[0].set_title("Median Sales by Platform")

    genre_med = (
        df.groupby("Genre")["Global_Sales"].median()
        .sort_values(ascending=False)
    )
    axes[1].barh(genre_med.index, genre_med.values, color="#ED7D31")
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Median Global Sales (M)")
    axes[1].set_title("Median Sales by Genre")

    fig.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "04_platform_genre_sales.png", dpi=150)
    return fig


def plot_predicted_vs_actual(
    y_true: pd.Series,
    y_pred: np.ndarray,
    log_scale: bool = True,
    label: str = "XGBoost",
    save: bool = True,
):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_true, y_pred, alpha=0.3, s=12, color="#4472C4")
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", linewidth=1, label="Perfect prediction")
    ax.set_xlabel("Actual" + (" (log scale)" if log_scale else ""))
    ax.set_ylabel("Predicted" + (" (log scale)" if log_scale else ""))
    ax.set_title(f"{label}: Predicted vs. Actual Sales")
    ax.legend()
    fig.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "05_predicted_vs_actual.png", dpi=150)
    return fig


def plot_shap_importance(importance_df: pd.DataFrame, top_n: int = 20, save: bool = True):
    top = importance_df.head(top_n).sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(8, top_n * 0.4 + 1))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#4472C4")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"Top {top_n} Features by SHAP Importance")
    fig.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "06_shap_importance.png", dpi=150)
    return fig


def find_interesting_mispredictions(
    df: pd.DataFrame,
    y_true: pd.Series,
    y_pred: np.ndarray,
    log_scale: bool = True,
    n: int = 10,
) -> pd.DataFrame:
    """
    Return the n most badly mispredicted games in both directions.
    These are the narrative gold for the article.
    """
    residuals = y_true.values - y_pred
    idx = y_true.index

    result = df.loc[idx, ["Name", "Platform", "Year", "Global_Sales"]].copy()
    result["log_actual"] = y_true.values
    result["log_predicted"] = y_pred
    result["residual"] = residuals
    result["abs_residual"] = np.abs(residuals)

    sleeper_hits = result.nlargest(n, "residual")   # model underestimated
    flops = result.nsmallest(n, "residual")          # model overestimated
    return sleeper_hits, flops
