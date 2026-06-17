"""
Data loading and merging for the video game sales prediction project.

Two sources:
  - VGChartz-derived Kaggle dataset (sales figures)
  - RAWG API (Metacritic scores, rich metadata)

Merge strategy: fuzzy title match + platform + release year.
"""

import os
import json
import time
import hashlib
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
from rapidfuzz import fuzz, process

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAJOR_PLATFORMS = {
    "PS3", "PS4", "PS5",
    "X360", "XOne", "XSeries",
    "NS",   # Nintendo Switch
    "WiiU",
    "3DS",
    "PC",
}

# Map VGChartz platform names → RAWG platform slugs for cross-referencing
PLATFORM_SLUG_MAP = {
    "PS3": "playstation3",
    "PS4": "playstation4",
    "PS5": "playstation5",
    "X360": "xbox360",
    "XOne": "xbox-one",
    "XSeries": "xbox-series-x",
    "NS": "nintendo-switch",
    "WiiU": "wii-u",
    "3DS": "3ds",
    "PC": "pc",
}

RAWG_BASE_URL = "https://api.rawg.io/api"
CACHE_DIR = Path(__file__).parent.parent / ".cache" / "rawg"

# ---------------------------------------------------------------------------
# VGChartz / Kaggle sales data
# ---------------------------------------------------------------------------

def load_vgchartz(path: str) -> pd.DataFrame:
    """Load the VGChartz-derived CSV and apply initial filters."""
    df = pd.read_csv(path, encoding="latin-1")

    # Standardise column names
    df.columns = [c.strip() for c in df.columns]

    # Keep only major platforms
    df = df[df["Platform"].isin(MAJOR_PLATFORMS)].copy()

    # Parse year, drop rows without a valid year
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df = df.dropna(subset=["Year"])
    df["Year"] = df["Year"].astype(int)

    # 2010–2023 window
    df = df[(df["Year"] >= 2010) & (df["Year"] <= 2023)].copy()

    # Drop rows with no sales figure
    df = df.dropna(subset=["Global_Sales"])
    df = df[df["Global_Sales"] > 0]

    # Normalise title for matching
    df["title_norm"] = df["Name"].str.lower().str.strip()

    logger.info("VGChartz: %d rows after filtering", len(df))
    return df.reset_index(drop=True)


def merge_vgchartz_sources(primary_path: str, supplementary_path: Optional[str] = None) -> pd.DataFrame:
    """
    Merge primary VGChartz CSV with an optional supplementary/updated dataset.
    Deduplicates on (Name, Platform, Year), preferring the record with more sales info.
    """
    df_primary = load_vgchartz(primary_path)

    if supplementary_path and Path(supplementary_path).exists():
        df_supp = load_vgchartz(supplementary_path)
        df_combined = pd.concat([df_primary, df_supp], ignore_index=True)
        # Keep the row with the higher Global_Sales when duplicates exist
        df_combined = (
            df_combined
            .sort_values("Global_Sales", ascending=False)
            .drop_duplicates(subset=["Name", "Platform", "Year"], keep="first")
            .reset_index(drop=True)
        )
        logger.info("After merging sources: %d rows", len(df_combined))
        return df_combined

    return df_primary


# ---------------------------------------------------------------------------
# RAWG API
# ---------------------------------------------------------------------------

def _cache_path(key: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.md5(key.encode()).hexdigest()
    return CACHE_DIR / f"{h}.json"


def _rawg_get(endpoint: str, params: dict, api_key: str, retry: int = 3) -> Optional[dict]:
    """GET from RAWG with simple file-based caching and retry."""
    cache_key = endpoint + json.dumps(params, sort_keys=True)
    cp = _cache_path(cache_key)

    if cp.exists():
        with open(cp) as f:
            return json.load(f)

    params = {**params, "key": api_key}
    url = f"{RAWG_BASE_URL}/{endpoint}"

    for attempt in range(retry):
        try:
            r = requests.get(url, params=params, timeout=10)
            if r.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            data = r.json()
            with open(cp, "w") as f:
                json.dump(data, f)
            return data
        except requests.RequestException as e:
            logger.warning("RAWG request failed (attempt %d): %s", attempt + 1, e)
            time.sleep(1)

    return None


def search_rawg(title: str, api_key: str, year: Optional[int] = None) -> list[dict]:
    """Search RAWG for a game title and return top results."""
    params = {"search": title, "page_size": 5, "search_precise": "true"}
    if year:
        params["dates"] = f"{year - 1}-01-01,{year + 1}-12-31"

    data = _rawg_get("games", params, api_key)
    if data and "results" in data:
        return data["results"]
    return []


def get_rawg_details(rawg_id: int, api_key: str) -> Optional[dict]:
    """Fetch full game details from RAWG by game ID."""
    return _rawg_get(f"games/{rawg_id}", {}, api_key)


# ---------------------------------------------------------------------------
# Fuzzy matching
# ---------------------------------------------------------------------------

def _best_rawg_match(
    vg_title: str,
    vg_platform: str,
    vg_year: int,
    rawg_results: list[dict],
    score_cutoff: float = 80.0,
) -> Optional[dict]:
    """
    Pick the best RAWG result for a VGChartz row using fuzzy title similarity
    and a platform/year sanity check.
    """
    if not rawg_results:
        return None

    candidates = [(r["name"], i) for i, r in enumerate(rawg_results)]
    match = process.extractOne(
        vg_title,
        [c[0] for c in candidates],
        scorer=fuzz.token_sort_ratio,
        score_cutoff=score_cutoff,
    )
    if match is None:
        return None

    matched_name, score, idx = match
    result = rawg_results[idx]

    # Optional: check year proximity
    rawg_year = None
    if result.get("released"):
        try:
            rawg_year = int(result["released"][:4])
        except (ValueError, TypeError):
            pass

    if rawg_year and abs(rawg_year - vg_year) > 2:
        logger.debug(
            "Year mismatch for '%s': VGChartz=%d, RAWG=%d (score=%.1f)",
            vg_title, vg_year, rawg_year, score,
        )
        return None

    return {"rawg_result": result, "match_score": score, "matched_name": matched_name}


# ---------------------------------------------------------------------------
# Main enrichment pipeline
# ---------------------------------------------------------------------------

def enrich_with_rawg(
    df: pd.DataFrame,
    api_key: str,
    title_col: str = "Name",
    platform_col: str = "Platform",
    year_col: str = "Year",
    score_cutoff: float = 80.0,
    sample_n: Optional[int] = None,
) -> pd.DataFrame:
    """
    For each row in df, search RAWG and attach Metacritic score + extra metadata.
    Returns df with new columns: metacritic, rawg_id, rawg_match_score, esrb_rating,
    rawg_genres, rawg_developers, rawg_publishers, playtime.

    sample_n: if set, only enrich a random sample (useful for testing).
    """
    work = df.copy()
    if sample_n:
        work = work.sample(n=min(sample_n, len(work)), random_state=42)

    new_cols = {
        "metacritic": pd.NA,
        "rawg_id": pd.NA,
        "rawg_match_score": pd.NA,
        "rawg_matched_name": pd.NA,
        "esrb_rating": pd.NA,
        "rawg_genres": pd.NA,
        "rawg_developers": pd.NA,
        "rawg_publishers": pd.NA,
        "playtime": pd.NA,
    }
    for col, default in new_cols.items():
        work[col] = default

    total = len(work)
    for i, (idx, row) in enumerate(work.iterrows()):
        if i % 100 == 0:
            logger.info("RAWG enrichment: %d / %d", i, total)

        results = search_rawg(row[title_col], api_key, year=row.get(year_col))
        match = _best_rawg_match(
            row[title_col].lower(),
            row[platform_col],
            row.get(year_col, 0),
            results,
            score_cutoff=score_cutoff,
        )
        if match is None:
            continue

        rawg_result = match["rawg_result"]
        work.at[idx, "rawg_id"] = rawg_result.get("id")
        work.at[idx, "rawg_match_score"] = match["match_score"]
        work.at[idx, "rawg_matched_name"] = match["matched_name"]
        work.at[idx, "metacritic"] = rawg_result.get("metacritic")
        work.at[idx, "playtime"] = rawg_result.get("playtime")

        # Genres
        genres = rawg_result.get("genres", [])
        work.at[idx, "rawg_genres"] = "|".join(g["name"] for g in genres)

        # ESRB
        esrb = rawg_result.get("esrb_rating")
        if esrb:
            work.at[idx, "esrb_rating"] = esrb.get("name")

        # Developers / publishers — requires a detail call
        # Only fetch if the search result lacks them (saves API budget)
        if rawg_result.get("id") and not rawg_result.get("developers"):
            details = get_rawg_details(rawg_result["id"], api_key)
            if details:
                devs = details.get("developers", [])
                pubs = details.get("publishers", [])
                work.at[idx, "rawg_developers"] = "|".join(d["name"] for d in devs)
                work.at[idx, "rawg_publishers"] = "|".join(p["name"] for p in pubs)

        time.sleep(0.05)  # stay well within 20k/month rate limit

    return work


# ---------------------------------------------------------------------------
# Save / load processed data
# ---------------------------------------------------------------------------

def save_processed(df: pd.DataFrame, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved %d rows to %s", len(df), path)


def load_processed(path: str) -> pd.DataFrame:
    return pd.read_csv(path)
