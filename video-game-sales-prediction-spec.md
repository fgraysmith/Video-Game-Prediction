# Project Spec: Predicting Video Game Sales with ML (2010–2023)

## Project Goal

Build a machine learning model that predicts a video game's commercial sales performance using pre-release and early metadata (platform, genre, publisher, critic scores, etc.), then surface the counterintuitive insight that critic/review scores are weak predictors compared to structural factors like platform, genre, and publisher track record.

**End deliverable:** a clean, well-documented GitHub repo (code + writeup) that supports a LinkedIn article. Title direction: *"What Metacritic Can't Tell You: Predicting Video Game Sales with ML."*

**Constraints:**
- Personal project, fully decoupled from any employer work. No client data, no proprietary tooling.
- Scope: games released between 2010 and 2023, major platforms only (PS3/PS4/PS5, Xbox 360/One/Series, Nintendo Switch/Wii U/3DS, PC). Exclude mobile and obscure/retro platforms.
- This is a confidence/polish project — reuse familiar tools (XGBoost, standard sklearn pipeline) rather than learning new techniques. Time-box it.

---

## Step 1: Data Sourcing

Sales data for video games is messy and there's no single clean authoritative public source. Plan for a **two-source merge** rather than expecting one dataset to have everything.

### Source A: Sales data (VGChartz-derived)
- Primary candidate: the Kaggle "Video Game Sales" dataset (originally scraped from vgchartz.com by GregorUT), available at `kaggle.com/datasets/gregorut/videogamesales`. Has ~16,500 records with `Name, Platform, Year, Genre, Publisher, NA_Sales, EU_Sales, JP_Sales, Other_Sales, Global_Sales`.
- **Known limitation:** this dataset's coverage thins out considerably after ~2016–2017. It was last meaningfully updated years ago. We will likely need a supplementary/updated VGChartz scrape to get full 2017–2023 coverage.
- Secondary candidate: search Kaggle for more recent VGChartz-derived datasets (e.g. "Video Games Sales 2019/2020/2022" by other contributors) — several exist with more current data. Compare and reconcile.
- Fallback: if recent coverage is too thin, narrow the project window honestly (e.g. 2010–2019) rather than presenting sparse 2020–2023 data as if it's reliable. **This is a judgment call to make once the data is in hand — flag it for review, don't just silently truncate.**

### Source B: Metadata enrichment (RAWG API)
- RAWG (`rawg.io`) has a free public API with rich metadata: Metacritic score, genres, platforms, release dates, average playtime, ESRB ratings, developer/publisher.
- Free tier: 20,000 requests/month — plenty for this project's scope.
- Requires a free API key from `rawg.io/apidocs`.
- Use RAWG primarily to backfill **Metacritic scores**, which the VGChartz sales dataset doesn't reliably include, plus genre/platform cross-validation.

### Matching strategy
- Join on game title + platform + approximate release year. Expect messy matches (different naming conventions, regional title variants, re-releases).
- Use fuzzy string matching (Levenshtein or token-based similarity) for the title join, with a manual spot-check of a sample to validate match quality before trusting it at scale.
- Drop or flag records that can't be confidently matched rather than forcing bad joins.

---

## Step 2: Define Scope and Filtering Rules

Once data is loaded, apply these filters:
1. Release year between 2010 and 2023 inclusive.
2. Platform in the major-platform allowlist (define explicitly: PS3, PS4, PS5, X360, XOne, XSeries, Switch, WiiU, 3DS, PC). Exclude mobile, browser, and legacy/retro platforms.
3. Decide how to handle multi-platform releases (e.g. a game released on both PS4 and Xbox One) — recommend treating each platform-release as a separate row initially, then deciding during EDA whether to aggregate to one row per title.
4. Decide a minimum sales threshold to exclude extreme long-tail noise (the VGChartz dataset already filters to >100k copies sold, which is a reasonable floor).

---

## Step 3: Exploratory Data Analysis (EDA)

Before modeling, understand the data:
- Distribution of `Global_Sales` (likely heavily right-skewed — consider log-transforming the target).
- Sales trends by year (is the 2010–2023 window showing the expected console-generation cycles?).
- Sales by platform, genre, publisher — look for obvious structural patterns.
- Relationship between Metacritic score and sales — this is the key relationship the whole article hinges on, so look closely and visualize it (scatter plot, correlation, binned averages).
- Check for data quality issues: missing values, duplicate entries, obviously wrong values (e.g. impossible release dates — VGChartz has known issues with placeholder dates).
- Identify and handle outliers (blockbuster franchise titles like Call of Duty, GTA, Pokémon will dominate the right tail).

**Output of this step:** a short EDA notebook with 5–8 key charts, and written notes on what looks usable vs. what needs cleaning.

---

## Step 4: Feature Engineering

Candidate features to construct:
- **Platform** (categorical, one-hot or target-encoded)
- **Genre** (categorical)
- **Publisher** (categorical — consider grouping low-frequency publishers into "Other" to avoid sparse categories; also consider a "publisher track record" feature like average historical sales for that publisher's prior titles)
- **Release year** and **release month/quarter** (holiday season releases may perform differently)
- **Metacritic score** (numeric, with missing-value handling — RAWG-sourced)
- **Console generation / lifecycle stage** (e.g. was this released early or late in a console's lifecycle — early titles often underperform, late titles benefit from installed base)
- **Is this a sequel/franchise entry?** (can approximate via simple string matching on title patterns, e.g. detecting numerals or known franchise keywords — flag as a heuristic, not perfectly reliable)
- **Regional sales mix** (NA/EU/JP/Other proportions) — useful for EDA but be careful not to leak target-adjacent info into features if predicting Global_Sales

**Target variable:** `Global_Sales` (likely log-transformed: `log1p(Global_Sales)`), OR consider framing as a classification problem instead — e.g. "will this game be a hit?" (top X% of sales) — which may be a cleaner, more LinkedIn-friendly framing than a raw regression. Decide this once EDA is done.

---

## Step 5: Modeling

- Train/test split: since this is sales data over years, consider a **time-based split** (train on 2010–2020, test on 2021–2023) rather than random shuffling, to simulate realistic forward-looking prediction and avoid leakage from franchise familiarity.
- Baseline model: simple linear regression or a naive baseline (e.g. predict the genre/platform average) to establish a floor.
- Primary model: XGBoost (or LightGBM) regression/classification, consistent with prior project tooling.
- Hyperparameter tuning: keep it light — this isn't the point of the article. A reasonable grid search or even sane defaults are fine.
- **Feature importance analysis is the centerpiece of the article.** Use SHAP values or XGBoost's built-in feature importance to produce a clear, visual ranking of what actually predicts sales. This is where the "Metacritic barely matters" insight either gets validated or gets killed — be prepared for the data to surprise you and adjust the article's thesis accordingly rather than forcing a conclusion.

---

## Step 6: Evaluation

- Report standard regression metrics (RMSE, MAE, R²) if regression; precision/recall/AUC if framed as classification.
- Compare model performance against the naive baseline — the lift over baseline is itself a talking point.
- Plot predicted vs. actual sales, and specifically inspect where the model is most wrong (which games does it badly mispredict, and why? Often the most interesting narrative content for the article comes from the failure cases — e.g. a sleeper hit no one predicted, or a heavily-marketed flop).

---

## Step 7: The Business Narrative Layer (for the article, not just the repo)

This is the part that makes it a VP-relevant LinkedIn piece rather than just a Kaggle notebook. Explicitly draw the parallel between this finding and a business decision-making lesson:
- If critic scores are weak predictors, what does that say about over-indexing on "quality" metrics vs. structural/distribution factors in any product launch?
- Parallel to marketing: review scores are a vanity/lagging metric, similar to how brand sentiment scores often correlate poorly with actual revenue.
- Keep the tone consistent with the NHL draft article — technically rigorous underneath, but accessible and a little fun on the surface.

---

## Step 8: Repo Structure

```
video-game-sales-prediction/
├── README.md                  # Project overview, key finding, how to reproduce
├── data/
│   ├── raw/                   # Original downloaded data (gitignore if large)
│   └── processed/             # Cleaned, merged dataset
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   └── 04_modeling.ipynb
├── src/
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── model.py
│   └── evaluate.py
├── reports/
│   └── figures/                # Saved charts for the article
├── requirements.txt
└── .gitignore
```

- README should include: problem statement, data sources (with attribution to VGChartz/RAWG), key finding up front (don't bury the insight), how to reproduce, and limitations/caveats section (acknowledging VGChartz's known data reliability issues — be transparent about this, it builds credibility rather than undermining it).

---

## Step 9: Known Risks & Honest Caveats (include these in the writeup)

- VGChartz sales figures are **estimates**, not verified sell-through data (NPD/official publisher figures are not public). This should be explicitly disclosed in the article and README — don't present these as ground truth.
- Survivorship bias: the dataset only includes games that sold enough to be tracked (>100k units), so conclusions don't generalize to the full population of released games, including total commercial failures that never showed up in tracking.
- Sample size for recent years (2020–2023) may be thin depending on what data is actually available — confirm this in Step 1 before committing to it in the article framing.

---

## Suggested Build Order for Claude Code in VS Code

1. Set up repo structure and `requirements.txt` (pandas, numpy, scikit-learn, xgboost, shap, matplotlib/seaborn, requests, fuzzywuzzy or rapidfuzz).
2. Build `data_loader.py` to pull/load the Kaggle sales dataset and call the RAWG API for enrichment, with caching so repeated runs don't re-hit the API.
3. Build the fuzzy-match merge logic between the two sources, with a validation/spot-check step.
4. EDA notebook.
5. Feature engineering module.
6. Modeling notebook with baseline + XGBoost + SHAP.
7. Write the README with findings, figures, and caveats.
8. Final pass: clean up notebooks (clear outputs, add markdown commentary) so the repo looks polished for a recruiter skimming it.
