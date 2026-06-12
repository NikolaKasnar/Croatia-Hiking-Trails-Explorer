# 🥾 Croatia Hiking Trails Explorer

An interactive Streamlit app for exploring Croatian hiking trails, combining data from two national sources, enriched with real GPX elevation profiles and machine-learning difficulty estimates.

**Live data:** 2,150 trails · 625 from [planinarenje.hr](https://planinarenje.hr) · 1,525 from [hps.hr](https://info.hps.hr/putovi/putovi)

---

## Table of contents

1. [Features](#features)
2. [Tech stack](#tech-stack)
3. [Project structure](#project-structure)
4. [Setup](#setup)
5. [How we built it — full story](#how-we-built-it--full-story)
   - [Step 1 — Scraping planinarenje.hr](#step-1--scraping-planinarenjehr)
   - [Step 2 — Cleaning and standardising difficulty](#step-2--cleaning-and-standardising-difficulty)
   - [Step 3 — Training the difficulty classifier](#step-3--training-the-difficulty-classifier)
   - [Step 4 — GPX elevation profiles from planinarenje.hr](#step-4--gpx-elevation-profiles-from-planinarenjehr)
   - [Step 5 — Adding HPS trails](#step-5--adding-hps-trails)
   - [Step 6 — Predicting difficulty for HPS trails](#step-6--predicting-difficulty-for-hps-trails)
   - [Step 7 — Region normalisation](#step-7--region-normalisation)
   - [Step 8 — Computing elevation stats from GPX](#step-8--computing-elevation-stats-from-gpx)
   - [Step 9 — Predicting missing durations](#step-9--predicting-missing-durations)
   - [Step 10 — Data quality warnings](#step-10--data-quality-warnings)
6. [How the Random Forest classifier works](#how-the-random-forest-classifier-works)
7. [planinarenje.hr session cookies](#planinarenjehr-session-cookies)

---

## Features

- Filter by source, difficulty, region, distance, elevation gain, duration, trip type and season
- Search trails by name
- Real GPX elevation profile chart per trail
- Difficulty predictor — enter custom trail stats and get an ML-predicted difficulty
- Most-similar trail finder using normalised Euclidean distance
- Data quality warnings for statistical outliers
- Download filtered results as CSV
- About tab with full methodology and tech stack

---

## Tech stack

| Component | Technology |
|---|---|
| App framework | Streamlit |
| Data processing | Pandas, NumPy |
| Visualisation | Plotly Express / Graph Objects |
| ML models | scikit-learn (Random Forest, Gradient Boosting) |
| GPX parsing | xml.etree.ElementTree + haversine formula |
| Data storage | CSV + Parquet (PyArrow) |

---

## Project structure

```
HikeApp/
├── app.py                  # Streamlit app entry point
├── requirements.txt        # pinned dependencies
├── README.md
│
├── data/
│   ├── all_trails.csv              # merged final dataset (planinarenje + HPS)
│   ├── croatia_trails.csv          # planinarenje.hr trails
│   ├── hps_trails.csv              # hps.hr trails
│   ├── trail_warnings.csv          # data quality warnings
│   ├── trail_comments.csv          # scraped user comments
│   ├── trail_elevations.parquet    # GPX elevation profiles (not in git — regenerate)
│   └── difficulty_model.pkl        # trained Random Forest (not in git — regenerate)
│
└── scripts/
    ├── fetch_planinarenje.py   # scrape planinarenje.hr trails
    ├── fetch_hps.py            # fetch HPS API + GPX + predict difficulty
    ├── fetch_gpx.py            # batch-download planinarenje GPX profiles
    ├── fetch_comments.py       # scrape trail comments
    ├── analyze_warnings.py     # generate trail_warnings.csv
    ├── patch_hps_stats.py      # fill missing stats from GPX data
    └── train_model.py          # train difficulty classifier
```

---

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app runs directly on the CSV files in `data/` which are included in the repo.
Two large files are excluded from git and must be regenerated:

| File | How to regenerate |
|---|---|
| `data/trail_elevations.parquet` | `python scripts/fetch_gpx.py` (~6 min, needs cookies) + automatic in `fetch_hps.py` |
| `data/difficulty_model.pkl` | `python scripts/train_model.py` (a few seconds) |

The app works without the parquet (elevation profile charts will be unavailable) but requires `difficulty_model.pkl` for the Predict Difficulty tab.

---

## How we built it — full story

### Step 1 — Scraping planinarenje.hr

The starting point was [planinarenje.hr](https://planinarenje.hr), the most popular Croatian hiking website with a large catalogue of well-documented trails. We wrote `scripts/fetch_planinarenje.py` to scrape the site using `requests` and `BeautifulSoup`.

For each trail we collected:
- Name, region, destination
- Distance (km), duration (min), elevation gain (m), elevation loss (m)
- Start elevation (m), max elevation (m), average gradient (%)
- Difficulty label (in Croatian), trail marking, seasons, round-trip flag
- URL to the trail page

This produced `data/croatia_trails.csv` with **871 trails**.

---

### Step 2 — Cleaning and standardising difficulty

The raw difficulty labels from planinarenje.hr were in Croatian and used six categories. We remapped them to a cleaner four-category system in English:

| Original Croatian labels | Mapped to |
|---|---|
| lagana, laka | **easy** |
| teža, srednje laka, srednje teška | **medium** |
| teška, jako teška, vrlo teška | **hard** |
| ekstremno teška, iznimno teška | **expert** |

The original "very hard" category was deliberately mapped to **hard** (not expert), keeping expert reserved for genuinely extreme routes. This mapping was applied in `fetch_planinarenje.py` and also used to remap the already-scraped `croatia_trails.csv` in-place.

Final distribution in the planinarenje dataset:

| Difficulty | Count |
|---|---|
| Medium | 622 |
| Hard | 128 |
| Easy | 116 |
| Expert | 4 |

---

### Step 3 — Training the difficulty classifier

With a clean labelled dataset we trained a **Random Forest classifier** in `scripts/train_model.py` to predict trail difficulty from four numeric features:

- `distance_km`
- `elevation_gain_m`
- `avg_gradient_pct`
- `duration_min`

870 trails were used for training (the one trail with `difficulty = unknown` was excluded). The model was evaluated with 5-fold stratified cross-validation and achieved **~87% accuracy**. It was saved to `data/difficulty_model.pkl` along with the label encoder and feature list.

See [How the Random Forest classifier works](#how-the-random-forest-classifier-works) for a full explanation.

---

### Step 4 — GPX elevation profiles from planinarenje.hr

Trail pages on planinarenje.hr embed GPX files as base64-encoded data URIs inside `<a>` tags — but only for logged-in users. To access them we extracted session cookies (`keystone.uid` and `this.sid`) from a logged-in browser session and stored them in `.streamlit/secrets.toml` (excluded from git).

`scripts/fetch_gpx.py` uses these cookies to:
1. Fetch each trail page
2. Decode the base64 GPX
3. Parse all `<trkpt>` elements (track points) from the XML
4. Compute cumulative distances between points using the **haversine formula** (great-circle distance on a sphere)
5. Store the resulting `(distance_m[], elevation_m[])` arrays in `data/trail_elevations.parquet`

The haversine formula calculates the distance between two GPS coordinates:

```
a = sin²(Δlat/2) + cos(lat1) · cos(lat2) · sin²(Δlon/2)
distance = 2R · atan2(√a, √(1-a))
```

where R = 6,371,000 m (Earth's radius). This gives accurate distances without needing a flat-Earth approximation.

The parquet file maps each trail URL to its elevation profile, enabling instant chart rendering in the app without re-fetching.

---

### Step 5 — Adding HPS trails

[hps.hr](https://info.hps.hr/putovi/putovi) is the official Croatian Mountaineering Association (Hrvatski planinarski savez) trail registry with 1,617 trails not found on planinarenje.hr. These trails have no official difficulty rating.

We discovered the underlying API by reading the site's JavaScript source (`registar.js` and `detalji.js`). The API uses non-standard DataTables pagination parameters:

```
GET /kppapi/api.putovi_podrucja?page_=0&page_rows_=100&qry_=
```

`scripts/fetch_hps.py` paginates through all 17 pages to collect every trail, then for each one:
1. Fetches the detail endpoint to get duration, distance, elevation, and GPX filename
2. Downloads the GPX file from a separate HPS file API (no login required)
3. Parses the GPX the same way as planinarenje (haversine distances + elevation)
4. Computes elevation gain, loss, start elevation, max elevation, and average gradient
5. Predicts difficulty using the trained Random Forest model

Trails with no GPX file were excluded (92 removed total — no data to work with). The result was `data/hps_trails.csv` with **1,525 trails**.

---

### Step 6 — Predicting difficulty for HPS trails

Since HPS trails have no official difficulty rating, we used the Random Forest model trained on planinarenje.hr data to predict difficulty for all HPS trails. Each trail's four numeric features (distance, elevation gain, gradient, duration) are passed to the model, which returns one of: easy, medium, hard, expert.

The UI makes this transparent: the sidebar notes *"hps.hr difficulties are ML-estimated from trail stats"* and the About tab explains the model's training data and accuracy.

---

### Step 7 — Region normalisation

HPS stores region names differently from planinarenje.hr. For example, planinarenje uses the slug `jadranski-otoci-juzni-dio` while HPS uses strings like `JADRANSKI OTOCI JUG (BRAČ)`, `JADRANSKI OTOCI JUG (MLJET)`, `JADRANSKI OTOCI JUG (VIS)` — one entry per island.

We built a `normalize_region()` function in `app.py` that uses substring matching to map any HPS variant to the correct planinarenje-compatible slug:

```python
for pattern, slug in HPS_REGION_SLUGS:
    if pattern.upper() in region.upper():
        return slug
```

This means all 20 Croatian hiking regions are unified across both sources, enabling region filtering to work seamlessly regardless of data source.

---

### Step 8 — Computing elevation stats from GPX

Several trails (both HPS and planinarenje) were missing elevation gain, elevation loss, start elevation, or max elevation in the source data. Since we already had the full GPX track points stored, we computed these directly from the parsed elevation arrays:

```python
gain      = sum(max(0,  elevs[i] - elevs[i-1]) for i in range(1, len(elevs)))
loss      = sum(max(0, -elevs[i] + elevs[i-1]) for i in range(1, len(elevs)))
start_elev = elevs[0]
max_elev   = max(elevs)
distance_km = dists[-1] / 1000
```

Elevation **gain** sums only uphill segments; elevation **loss** sums only downhill segments. This approach correctly handles undulating terrain (e.g. a trail that goes up, down, and up again counts the ascent twice).

`scripts/patch_hps_stats.py` applied this to all trails with missing values, filling in stats for 1,525 HPS trails and 5 planinarenje trails.

---

### Step 9 — Predicting missing durations

27 trails (25 HPS + 2 planinarenje) had no duration data. Rather than leaving them blank, we trained a **Gradient Boosting regressor** on the 2,119 trails that did have durations, using distance, elevation gain, and gradient as features.

Cross-validated mean absolute error: **~24 minutes** — reasonable for an estimate.

Predicted durations are displayed as `~X.X h` (with a tilde prefix) throughout the app so users know these are estimates, not official values. The Trail Detail view also shows a tooltip "Estimated by ML model" on hover.

---

### Step 10 — Data quality warnings

`scripts/analyze_warnings.py` generates `data/trail_warnings.csv` by flagging trails that are statistical outliers within their difficulty category. Rules include:

- Distance, duration, elevation gain, or gradient that falls outside 3 standard deviations from the mean for that difficulty level
- Impossible combinations (e.g. very high gradient but very short distance)
- Trails with user comments mentioning route problems (scraped via `fetch_comments.py`)

Flagged trails show a ⚠️ badge in the Trail Table and a warning expander in Trail Detail. Users can also filter them out entirely with the "Hide flagged trails" checkbox in the sidebar.

---

## How the Random Forest classifier works

### The problem

We want to predict whether a trail is **easy, medium, hard, or expert** using only numeric stats — distance, elevation gain, average gradient, and duration. This is a **multi-class classification** problem.

### Decision trees — the building block

A single decision tree works by learning a series of yes/no questions about the input features:

```
Is elevation_gain_m > 800?
├── Yes → Is avg_gradient_pct > 15?
│         ├── Yes → Hard
│         └── No  → Medium
└── No  → Is distance_km > 12?
          ├── Yes → Medium
          └── No  → Easy
```

Each split is chosen to maximally separate the difficulty classes at that point. The tree is trained by trying every possible split value for every feature and picking whichever one produces the purest groups (measured by **Gini impurity** — how often a randomly chosen item from the group would be misclassified).

The problem with a single tree is that it **overfits** — it memorises the training data rather than learning general rules, so it performs poorly on new trails.

### Random Forest — many trees, better generalisation

A Random Forest fixes overfitting by training **200 decision trees** instead of one, where each tree is different:

1. **Bootstrap sampling** — each tree is trained on a random sample (with replacement) of the 870 training trails. Some trails appear multiple times; others not at all. This means each tree sees a slightly different picture of the data.

2. **Feature randomness** — at each split, the tree only considers a random subset of the 4 features (typically √4 = 2). This prevents all trees from learning the same dominant splits and forces them to explore different patterns.

3. **Majority vote** — to predict a new trail, all 200 trees vote and the most common prediction wins. Individual trees might be wrong, but 200 trees with different training data and different splits tend to be wrong in different ways — their errors cancel out.

### Class weighting

Our dataset is imbalanced: 622 medium trails but only 4 expert trails. Without correction, the model would simply predict "medium" for everything and still be 71% accurate.

We used `class_weight="balanced"` which automatically gives rarer classes higher importance during training. Expert trails get ~155× the weight of medium trails, forcing the model to actually learn what makes an expert trail different.

### Feature importance

After training, the model tells us how much each feature contributed to the splits across all 200 trees:

| Feature | Importance |
|---|---|
| elevation_gain_m | ~32% |
| duration_min | ~26% |
| avg_gradient_pct | ~26% |
| distance_km | ~16% |

Elevation gain is the strongest signal — a trail that climbs 2,000 m is hard regardless of its length. Duration and gradient are nearly equally important. Distance alone is the weakest predictor (a flat 20 km walk can be easier than a steep 5 km climb).

### Cross-validation

We use **5-fold stratified cross-validation** to estimate how well the model will perform on trails it has never seen:

1. Split the 870 trails into 5 equal groups (folds), keeping the difficulty ratio the same in each fold
2. Train on 4 folds, test on the remaining fold
3. Repeat 5 times, each time using a different fold as the test set
4. Average the 5 accuracy scores → **~87% ± 2%**

This gives a reliable estimate because the model is always tested on data it was not trained on.

### Prediction in the app

When the app predicts difficulty for an HPS trail or a user-entered set of stats, it:
1. Feeds the 4 features into all 200 trees
2. Each tree votes for a class
3. The class with the most votes is the prediction
4. The vote proportions become the **confidence percentages** shown in the bar chart

---

## planinarenje.hr session cookies

The elevation profile fetcher (`fetch_gpx.py`) and live profile loading in the app require login cookies from planinarenje.hr. Create `.streamlit/secrets.toml` — this file is listed in `.gitignore` and will never be committed:

```toml
[planinarenje]
keystone_uid = "your_cookie_here"
this_sid     = "your_cookie_here"
```

To get your cookies:
1. Log in to planinarenje.hr in Firefox
2. Open DevTools → Storage → Cookies → planinarenje.hr
3. Copy the values of `keystone.uid` and `this.sid`

The app caches fetched elevation profiles for 1 hour. For permanent offline access run `python scripts/fetch_gpx.py` once to download all profiles to `data/trail_elevations.parquet`.
