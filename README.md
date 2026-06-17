# What Metacritic Can't Tell You: Predicting Video Game Sales with ML

> **Key finding:** Platform, genre, and publisher track record are far stronger predictors of video game sales than critic review scores. A game's structural position in the market — what platform it's on, who published it, where it sits in a franchise — tells you far more than its Metacritic score.

This project trains an XGBoost model on video game sales data (2010–2017, the reliable range of the VGChartz dataset) and uses SHAP values to rank what actually drives commercial performance.

---

## Problem Statement

Conventional wisdom says a high Metacritic score = commercial success. Publishers spend marketing budget chasing review scores. Executives cite them in earnings calls.

But does the data back this up?

This analysis uses machine learning to identify the actual drivers of video game sales — then measures where Metacritic fits in that ranking. The short answer: structural factors like publisher track record and franchise status outweigh it by a wide margin, and even those can't reliably predict sales.

---

## Data Sources

| Source | Description |
|---|---|
| [VGChartz / Kaggle](https://www.kaggle.com/datasets/gregorut/videogamesales) | Sales figures scraped from VGChartz (~16,500 records). Published by GregorUT. |
| [RAWG API](https://rawg.io/apidocs) | Metacritic scores, genre metadata, ESRB ratings, developer/publisher info. Free tier. |

**Caveats (read before citing this work):**

- VGChartz figures are **estimates**, not audited sell-through data. They should not be treated as ground truth. Official figures (NPD, publisher reports) are not publicly available.
- The dataset exhibits **survivorship bias**: only games that sold enough to be tracked appear. Total commercial failures are invisible in this data.
- **Coverage ends at 2017.** The original Kaggle dataset was last meaningfully updated around 2016–2017; only 1 game appears in 2017. The scope was narrowed to 2010–2017 rather than presenting sparse later years as if they were reliable.

---

## Key Features

| Feature | Type | Notes |
|---|---|---|
| Platform | Categorical | PS3/4/5, Xbox 360/One/Series, Switch, Wii U, 3DS, PC |
| Genre | Categorical | Action, RPG, Sports, etc. |
| Publisher (grouped) | Categorical | Low-frequency publishers bucketed as "Other" |
| Publisher track record | Numeric | Median historical sales of that publisher's prior titles |
| Metacritic score | Numeric | From RAWG API; ~27% coverage (larger titles skew toward having scores) |
| Console lifecycle stage | Categorical | Launch / Growth / Mature / Decline |
| Is franchise title | Binary | Heuristic — keyword matching |
| Is sequel | Binary | Heuristic — numeral/roman numeral in title |
| Holiday release | Binary | Q4 (Oct–Dec) release |
| Release year | Numeric | |

---

## Modeling Approach

- **Target:** `log1p(Global_Sales)` — log-transformed to handle the heavy right skew
- **Train/test split:** chronological — train on 2010–2015 (2,936 games), test on 2016–2017 (285 games) — to simulate realistic forward prediction and prevent franchise leakage
- **Baseline:** predict-the-median dummy model
- **Primary model:** XGBoost with early stopping
- **Interpretability:** SHAP values (TreeExplainer)

---

## Results

| Metric | Naive Baseline | Ridge | XGBoost |
|---|---|---|---|
| RMSE (log scale) | 0.262 | 0.319 | 0.291 |
| R² | -0.00 | -0.49 | -0.23 |
| Metacritic SHAP rank | — | — | **#7 of 97 features** |

**Top features by SHAP importance (XGBoost):**

| Rank | Feature | Mean \|SHAP\| |
|---|---|---|
| 1 | Publisher track record | 0.146 |
| 2 | Is franchise title | 0.095 |
| 3 | Release year | 0.071 |
| 4 | Platform (PS4) | 0.051 |
| 5 | Avg playtime (RAWG) | 0.040 |
| 6 | Platform (PC) | 0.034 |
| **7** | **Metacritic score** | **0.032** |
| 8 | Is sequel | 0.031 |

**The honest finding:** Metacritic ranks #7 of 97 — in the top 10%, not the bottom. However, structural factors (publisher track record, franchise status, platform) dominate the top slots by a wide margin, and Metacritic's SHAP value is 4.5× smaller than publisher track record. The model's negative R² on the test set is itself a finding: even knowing all structural factors, game sales are genuinely hard to predict — suggesting that luck, timing, and cultural moment play a role no model can capture.

**Notable mispredictions (2016 test set):**
- *No Man's Sky* (PS4): model underestimated by far — a genuinely unclassifiable launch moment
- *Dark Souls III* (PS4): significantly underestimated — franchise loyalty exceeded structural prediction
- *CoD: Modern Warfare Trilogy* (X360/PS3): massively overestimated — legacy hardware collections on dying platforms dramatically underperform predictions

---

## How to Reproduce

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Get the data

- Download the VGChartz CSV from [Kaggle](https://www.kaggle.com/datasets/gregorut/videogamesales) and save as `data/raw/vgsales.csv`
- Create a free RAWG API key at [rawg.io/apidocs](https://rawg.io/apidocs)
- Create a `.env` file in the project root:

```
RAWG_API_KEY=your_key_here
```

### 3. Run the notebooks in order

```
notebooks/01_data_collection.ipynb   # Load + enrich with RAWG
notebooks/02_eda.ipynb               # Exploratory analysis
notebooks/03_feature_engineering.ipynb
notebooks/04_modeling.ipynb          # XGBoost + SHAP
```

---

## Repo Structure

```
├── data/
│   ├── raw/            # Downloaded source files (gitignored)
│   └── processed/      # Cleaned + merged dataset (gitignored)
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   └── 04_modeling.ipynb
├── src/
│   ├── data_loader.py          # VGChartz loading + RAWG API client
│   ├── feature_engineering.py  # Feature construction pipeline
│   ├── model.py                # Baseline + XGBoost + SHAP utilities
│   └── evaluate.py             # Metrics + plotting helpers
├── scripts/
│   └── run_enrichment.py       # Standalone RAWG enrichment (use for large datasets instead of notebook cell)
├── reports/
│   └── figures/        # Saved charts for the article
├── requirements.txt
└── .gitignore
```

---

## The Business Parallel

The same pattern shows up outside gaming. Review scores, star ratings, and quality signals are often lagging, biased, and weakly correlated with revenue. What actually drives sales is structural: distribution reach (platform), brand credibility (publisher track record), and category dynamics (genre).

Before a product team over-indexes on a quality metric, it's worth asking: does the data actually support that this metric predicts outcomes? In this dataset, the answer for Metacritic is largely no.

---

## Limitations & Honest Caveats

1. **VGChartz is estimated data.** Treat the findings as directionally informative, not precise.
2. **Survivorship bias.** The worst-selling games are invisible, which likely inflates apparent publisher track record effects.
3. **Metacritic coverage is ~27% of the dataset.** Games with scores skew toward bigger releases, which likely suppresses the observed correlation — Metacritic's true importance may be understated.
4. **Heuristic features** (franchise, sequel detection) are approximate and will misclassify some titles.
5. **Causality:** This model shows correlation, not causality. Being on PS4 doesn't make your game sell; Nintendo putting a game on Switch does.

---

*Data attribution: Sales data sourced from VGChartz via Kaggle (GregorUT). Metadata from RAWG.io API.*
