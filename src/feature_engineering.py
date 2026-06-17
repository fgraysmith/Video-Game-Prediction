"""
Feature engineering for the video game sales prediction project.

Produces a model-ready DataFrame from the cleaned/merged dataset.
"""

import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# ---------------------------------------------------------------------------
# Console lifecycle metadata
# ---------------------------------------------------------------------------

# Approximate North American launch years for each platform
PLATFORM_LAUNCH_YEAR = {
    "PS3": 2006,
    "PS4": 2013,
    "PS5": 2020,
    "X360": 2005,
    "XOne": 2013,
    "XSeries": 2020,
    "NS": 2017,    # Nintendo Switch
    "WiiU": 2012,
    "3DS": 2011,
    "PC": None,    # PC has no meaningful launch year
}

# ---------------------------------------------------------------------------
# Known franchise keywords for the sequel/franchise heuristic
# ---------------------------------------------------------------------------

FRANCHISE_KEYWORDS = [
    "call of duty", "cod", "battlefield", "fifa", "nba 2k", "madden",
    "assassin's creed", "grand theft auto", "gta", "mario", "zelda",
    "pokemon", "pokémon", "final fantasy", "halo", "need for speed",
    "nfs", "far cry", "tom clancy", "dragon age", "mass effect",
    "resident evil", "devil may cry", "dark souls", "borderlands",
    "uncharted", "god of war", "forza", "gran turismo", "sims",
    "elder scrolls", "fallout", "persona", "yakuza", "monster hunter",
    "street fighter", "mortal kombat", "tekken", "souls",
]

SEQUEL_PATTERN = re.compile(
    r"""
    \b(
        [2-9]           |   # bare digit sequel number
        \d{1,2}         |   # two-digit numbers
        ii|iii|iv|v|vi|vii|viii|ix|x   # roman numerals
    )\b
    |
    (part|episode|chapter|vol\.?|volume)\s*\d+
    """,
    re.VERBOSE | re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Core feature functions
# ---------------------------------------------------------------------------

def add_console_lifecycle_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add years_since_launch and lifecycle_stage columns."""
    df = df.copy()

    def years_since(row):
        launch = PLATFORM_LAUNCH_YEAR.get(row["Platform"])
        if launch is None or pd.isna(row.get("Year")):
            return np.nan
        return max(0, int(row["Year"]) - launch)

    df["years_since_launch"] = df.apply(years_since, axis=1)

    def lifecycle_stage(ysl):
        if pd.isna(ysl):
            return "unknown"
        if ysl <= 1:
            return "launch"
        if ysl <= 4:
            return "growth"
        if ysl <= 7:
            return "mature"
        return "decline"

    df["lifecycle_stage"] = df["years_since_launch"].apply(lifecycle_stage)
    return df


def add_franchise_features(df: pd.DataFrame, title_col: str = "Name") -> pd.DataFrame:
    """
    Add two heuristic columns:
      is_franchise  — title contains a known franchise keyword
      is_sequel     — title contains a sequel indicator (numeral, roman numeral, etc.)

    These are heuristics, not ground truth. Flag them as such in the writeup.
    """
    df = df.copy()
    titles_lower = df[title_col].str.lower().fillna("")

    df["is_franchise"] = titles_lower.apply(
        lambda t: int(any(kw in t for kw in FRANCHISE_KEYWORDS))
    )
    df["is_sequel"] = titles_lower.apply(
        lambda t: int(bool(SEQUEL_PATTERN.search(t)))
    )
    return df


def add_publisher_track_record(df: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    """
    Publisher track record = median Global_Sales of that publisher's *prior* titles
    (computed only on the training rows to avoid leakage).

    Returns df with new column: publisher_median_sales.
    """
    df = df.copy()
    train_df = df[train_mask]
    publisher_medians = train_df.groupby("Publisher")["Global_Sales"].median()
    overall_median = train_df["Global_Sales"].median()

    df["publisher_median_sales"] = (
        df["Publisher"]
        .map(publisher_medians)
        .fillna(overall_median)
    )
    return df


def add_release_timing_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add release_quarter and is_holiday_release (Q4 = Oct–Dec)."""
    df = df.copy()
    # VGChartz dataset rarely has a month, so we derive this from RAWG when available.
    # If a "release_date" column exists, parse it; otherwise skip gracefully.
    if "release_date" in df.columns:
        dates = pd.to_datetime(df["release_date"], errors="coerce")
        df["release_month"] = dates.dt.month
        df["release_quarter"] = dates.dt.quarter
        df["is_holiday_release"] = (df["release_quarter"] == 4).astype(int)
    else:
        df["release_month"] = np.nan
        df["release_quarter"] = np.nan
        df["is_holiday_release"] = 0
    return df


def bucket_low_frequency_publishers(
    df: pd.DataFrame,
    train_mask: pd.Series,
    min_titles: int = 5,
    other_label: str = "Other",
) -> pd.DataFrame:
    """
    Group publishers with fewer than min_titles (in training set) into 'Other'.
    Prevents sparse one-hot columns from small publishers.
    """
    df = df.copy()
    train_counts = df[train_mask]["Publisher"].value_counts()
    keep = train_counts[train_counts >= min_titles].index
    df["Publisher_grouped"] = df["Publisher"].where(df["Publisher"].isin(keep), other_label)
    return df


def build_feature_matrix(
    df: pd.DataFrame,
    train_mask: pd.Series,
    target_col: str = "Global_Sales",
    log_transform_target: bool = True,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """
    Full pipeline: apply all feature engineering steps and return
    (X, y, feature_names).

    train_mask: boolean Series indicating which rows are training data
                (needed for leak-free publisher track record computation).
    """
    df = df.copy()

    df = add_console_lifecycle_features(df)
    df = add_franchise_features(df)
    df = add_release_timing_features(df)
    df = add_publisher_track_record(df, train_mask)
    df = bucket_low_frequency_publishers(df, train_mask)

    # Target
    y = df[target_col].copy()
    if log_transform_target:
        y = np.log1p(y)

    # Numeric features
    numeric_features = [
        "Year",
        "metacritic",
        "years_since_launch",
        "publisher_median_sales",
        "is_franchise",
        "is_sequel",
        "is_holiday_release",
        "playtime",
    ]

    # Categorical features to one-hot encode
    cat_features = ["Platform", "Genre", "Publisher_grouped", "lifecycle_stage"]

    # Fill missing numerics with median (computed on train to avoid leakage)
    for col in numeric_features:
        if col in df.columns:
            train_median = df.loc[train_mask, col].median() if col in df.columns else np.nan
            df[col] = df[col].fillna(train_median)
        else:
            df[col] = np.nan

    # One-hot encode categoricals
    cat_dummies = pd.get_dummies(df[cat_features], prefix=cat_features, drop_first=False)

    # Align dummy columns — fit on train, apply to all
    train_dummies = pd.get_dummies(df.loc[train_mask, cat_features], prefix=cat_features, drop_first=False)
    cat_dummies = cat_dummies.reindex(columns=train_dummies.columns, fill_value=0)

    # Assemble X
    X_numeric = df[[c for c in numeric_features if c in df.columns]]
    X = pd.concat([X_numeric.reset_index(drop=True), cat_dummies.reset_index(drop=True)], axis=1)

    feature_names = list(X.columns)
    return X, y, feature_names
