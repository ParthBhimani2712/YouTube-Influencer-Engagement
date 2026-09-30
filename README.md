# YouTube Influencer Engagement

This project turns raw YouTube video statistics and comment data into marketing-oriented insights about **which content niches engage their audiences most**. It then tries to **predict a video's engagement rate** from its niche, its publish date and the average sentiment of its comments. It has two notebooks: an exploratory market-trend analysis (EDA) that builds a merged per-video dataset with a custom engagement-rate metric, and a machine-learning notebook that benchmarks several regressors (Random Forest, XGBoost, SVR, linear and polynomial regression, and a stacking ensemble) on that dataset.

## Objectives

- **Niche identification:** find content categories (search keywords) with high views and high engagement for targeted influencer marketing.
- **Audience sentiment:** summarise how positively each niche's comment sections react.
- **Engagement forecasting:** estimate a video's engagement rate before a campaign, to help justify ROI.

## Datasets

| File | In repo? | Contents |
|---|---|---|
| `videos-stats.csv` | No | 1,881 videos: `Title`, `Video ID`, `Published At`, `Keyword`, `Likes`, `Comments`, `Views` (2 rows lack Likes/Comments/Views) |
| `comments.csv` | No | Comments per video: `Video ID`, `Comment`, `Likes`, `Sentiment` (0 = negative, 1 = neutral, 2 = positive), with 18,408 rows after de-duplication and NaN removal. The sentiment labels ship with the data and are not computed by this project. |
| `out.csv` | **Yes** | The merged per-video dataset used by the ML notebook: 1,881 rows × 11 columns |

`out.csv` columns: `Video ID`, `features` (list of `[comment, likes, sentiment]` per video), `Title`, `Published At`, `Keyword`, `Likes`, `Comments`, `Views`, `avg_sentiment`, `avg_comment_likes`, `eng_rate`.

The data spans 41 search keywords (for example tech, gaming, crypto, news, mukbang, music, mrbeast, chess and machine learning) and videos published from 2007 to 2022, most of them in 2021–2022.

### Engagement-rate metric

The EDA notebook defines:

```
eng_rate = (Likes + Comments + avg_sentiment² + avg_comment_likes) / Views × 100
```

`avg_sentiment` and `avg_comment_likes` are the per-video means over its comments in `comments.csv`. Across the 1,879 videos with complete stats, `eng_rate` has a mean of 3.84, a median of 3.09 and a range of 0.014 to 61.7.

## Approach

### 1. EDA: `YouTube_Influencer_Engagement.ipynb`

- Cleans both CSVs, groups the comments per video, merges them with the video stats and computes `avg_sentiment`, `avg_comment_likes` and `eng_rate`.
- Computes the mean sentiment and mean engagement rate per keyword, and draws histograms, correlation heatmaps, box plots, bar charts of average views and engagement by niche, and engagement-over-time line plots per keyword.

### 2. Modelling: `YIE_ML.ipynb`

- **Features:** `avg_sentiment`, `year`, `days_since_start`, cyclical month and day-of-month encodings (sin/cos), and `Keyword`, which is **target-encoded** with `category_encoders.TargetEncoder`. Day-of-week features were created but dropped.
- **Target:** `eng_rate`, rounded to 1 decimal place.
- **Split:** 80/20 train/test (`random_state=42`), which gives 1,503 training and 376 test videos.
- **Models:** Random Forest, XGBoost (both with and without `GridSearchCV`, 3-fold), SVR (default and a grid-searched `StandardScaler` + SVR pipeline), bagged SVR, Linear Regression, degree-2 polynomial regression, and a `StackingRegressor` (tuned RF + LR + tuned XGB, with a Ridge meta-model).

## Key results

### EDA insights (from the notebook)

- **Top niches by engagement rate:** crypto (9.04), reaction (7.69), gaming (7.02), game development (6.97), asmr (5.62), trolling (5.43), nintendo (5.35), minecraft (5.19), xbox (5.01) and data science (4.28).
- **Top niches by average comment sentiment:** lofi (1.83), asmr (1.74), music (1.74), machine learning (1.74) and tutorial (1.72). The lowest are cnn (0.60) and news (0.78).
- **Top niches by raw views:** google, animals and mrbeast lead on average views. google (2.67) and animals (1.05) have below-average engagement rates.
- **Correlations:** Likes and Comments correlate at 0.89 with each other, and at 0.75 and 0.66 respectively with Views. Average comment sentiment is almost uncorrelated with views, likes or comments (0.01 to 0.03).

### Engagement-rate prediction (test set, 376 videos)

| Model | RMSE | R² |
|---|---|---|
| **Stacking (tuned RF + LR + tuned XGB → Ridge)** | **2.178** | **0.448** |
| Random Forest (GridSearchCV) | 2.191 | 0.441 |
| Linear Regression | 2.270 | 0.400 |
| Polynomial Regression (degree 2) | 2.274 | 0.398 |
| SVR pipeline (GridSearchCV; best CV R² 0.282) | 2.293 | 0.388 |
| XGBoost (GridSearchCV) | 2.340 | 0.363 |
| Random Forest (default, 100 trees) | 2.468 | 0.291 |
| XGBoost (default, 100 trees) | 2.632 | 0.194 |
| SVR (default) | 2.881 | 0.034 |

Best grid-search parameters:
- XGBoost: `colsample_bytree=1.0, learning_rate=0.01, max_depth=5, n_estimators=100, subsample=0.6`
- Random Forest: `max_depth=10, max_features=None, min_samples_leaf=4, min_samples_split=10, n_estimators=500`

The best model explains only about 45% of the variance. The notebook's own conclusion is that engagement depends heavily on factors missing from this data, such as thumbnails, pacing and editing, creator charisma, and algorithmic promotion.

## How to run

```bash
git clone https://github.com/ParthBhimani2712/YouTube-Influencer-Engagement.git
cd YouTube-Influencer-Engagement

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook
```

- `YIE_ML.ipynb` runs directly on the included `out.csv`.
- `YouTube_Influencer_Engagement.ipynb` needs `comments.csv` and `videos-stats.csv` (not included) in the repo folder. The notebook does not contain the step that writes `out.csv`. To regenerate it, save the merged `df` after `eng_rate` is computed (for example `df.to_csv('out.csv', index=False)`).

## Repository structure

```
YouTube-Influencer-Engagement/
├── YouTube_Influencer_Engagement.ipynb   # EDA / market-trend analysis, builds the merged dataset and eng_rate
├── YIE_ML.ipynb                          # feature engineering + regression model benchmark
├── out.csv                               # merged per-video dataset (1,881 × 11)
├── requirements.txt
└── README.md
```

## Notes and limitations

- **No transformer or BERT model is used.** Earlier versions of this README described BERT title embeddings, a fine-tuned sentiment engine and subscriber or upload-frequency features. None of these exist in the code. Sentiment comes from the precomputed `Sentiment` labels in `comments.csv`, and titles are not used as model features.
- The notebooks were run out of order, so some cells will fail if you run them top to bottom:
  - The EDA notebook's `eng_rate` cell references `df['views']` (lowercase), but the column is `Views`.
  - The EDA notebook's "top 10 by sentiment" cell prints `top_10_Keywords`, but the variable defined is `top_10_Keywords1`.
  - In `YIE_ML.ipynb`, the scaled time-feature heatmap cell references `dow_sin`/`dow_cos` after they were dropped.
- In `YIE_ML.ipynb`, the "bagged SVR" evaluation calls `svm.predict` instead of `bagging_svm.predict`, so its reported score is just the default SVR's score and is omitted from the table above.
- `eng_rate` mixes interaction counts with `avg_sentiment²` and average comment likes. It is a custom heuristic, not a standard YouTube metric.
- The comment data covers only about 10 comments per video, so per-video sentiment estimates are noisy.

## About the author

**Parth Bhimani**
A B.Tech graduate from IIT Roorkee with a focus on Biosciences and Bioengineering. This project draws on his experience in the influencer marketing industry at CollabKart and applies data-analysis methods to influencer marketing.
