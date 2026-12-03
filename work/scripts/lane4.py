"""Lane 4 (CTR opportunity) helpers shared by my ML-08 to ML-11 notebooks.

One row per page for a given month. The decision moment is the end of day 15.
Features only use data up to that moment (days 1-15 of the month, plus the month before).
Days 16 to the end of the month are only used to build the label and to grade rankings.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

REL = "hf://datasets/FlyRank/internship-warehouse"
MIN_IMPR = 150      # impressions needed in a half-month to trust its CTR
POS_MAX = 20        # baseline rule: average position 20 or better
GAP_MAX = 0.5       # baseline rule: CTR below half of the tier peer CTR
CTR_PLAUSIBLE_MAX = 20.0   # %: pages above this are left out of every peer CTR (data check, see ML-09)
TIERS = ["top_3", "page_1", "striking", "page_3_5", "deep"]
CACHE = Path("work/outputs/cache")   # *.parquet is git-ignored, never committed


def connect():
    """DuckDB connection with the HF token from env, Colab Secrets or the local login. Never printed."""
    import duckdb
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from google.colab import userdata
            token = userdata.get("HF_TOKEN")
        except Exception:
            pass
    if not token:
        from huggingface_hub import get_token
        token = get_token()
    assert token, "No HF token found - add a Colab Secret named HF_TOKEN (or run huggingface_hub.login() locally)."
    con = duckdb.connect()
    con.execute(f"CREATE OR REPLACE SECRET hf (TYPE huggingface, TOKEN '{token}')")
    return con


def _tier(pos_col):
    return f"""CASE WHEN {pos_col} <= 3 THEN 'top_3' WHEN {pos_col} <= 10 THEN 'page_1'
                    WHEN {pos_col} <= 20 THEN 'striking' WHEN {pos_col} <= 50 THEN 'page_3_5' ELSE 'deep' END"""


def _src(month):
    return f"read_parquet('{REL}/fact_content_daily_performance/month={month}/*.parquet')"


def load_month(month, prev_month):
    """Feature frame + label for one month. Reads the local cache, or queries the warehouse once."""
    return add_columns(build_frame(None, month, prev_month))


def build_frame(con, month, prev_month, refresh=False):
    """Page frame for one month. Cached locally so the warehouse is scanned once per month."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"lane4_frame_{month}.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    if con is None:
        con = connect()

    split = f"{month}-15"
    d8 = f"{month}-08"
    df = con.sql(f"""
    WITH cur AS (
        SELECT client_hash_id, content_hash_id,
          -- feature window: days 1-15
          SUM(gsc_impressions)  FILTER (WHERE report_date <= DATE '{split}') AS impr_h1,
          SUM(gsc_clicks)       FILTER (WHERE report_date <= DATE '{split}') AS clicks_h1,
          SUM(gsc_sum_position) FILTER (WHERE report_date <= DATE '{split}') AS sumpos_h1,
          COUNT(*)  FILTER (WHERE report_date <= DATE '{split}' AND gsc_impressions > 0) AS active_days_h1,
          COUNT(*)  FILTER (WHERE report_date <= DATE '{split}' AND gsc_clicks > 0)      AS click_days_h1,
          SUM(gsc_impressions)  FILTER (WHERE report_date <= DATE '{d8}') AS impr_w1,
          SUM(gsc_impressions)  FILTER (WHERE report_date >  DATE '{d8}' AND report_date <= DATE '{split}') AS impr_w2,
          SUM(gsc_clicks)       FILTER (WHERE report_date >  DATE '{d8}' AND report_date <= DATE '{split}') AS clicks_w2,
          STDDEV_SAMP(gsc_avg_position) FILTER (WHERE report_date <= DATE '{split}' AND gsc_impressions > 0) AS pos_std_h1,
          MAX(gsc_impressions)  FILTER (WHERE report_date <= DATE '{split}') AS impr_maxday_h1,
          -- outcome window: day 16 to month end (label + grading only)
          SUM(gsc_impressions)  FILTER (WHERE report_date >  DATE '{split}') AS impr_h2,
          SUM(gsc_clicks)       FILTER (WHERE report_date >  DATE '{split}') AS clicks_h2
        FROM {_src(month)}
        WHERE gsc_data_available IS TRUE
        GROUP BY 1, 2
    ),
    ga AS (
        SELECT content_hash_id,
          SUM(ga4_sessions)         AS sessions_h1,
          SUM(ga4_engaged_sessions) AS engaged_h1,
          SUM(sessions_organic)     AS organic_h1
        FROM {_src(month)}
        WHERE ga4_data_available IS TRUE AND report_date <= DATE '{split}'
        GROUP BY 1
    ),
    prev AS (
        SELECT content_hash_id,
          SUM(gsc_impressions) AS impr_prev, SUM(gsc_clicks) AS clicks_prev, SUM(gsc_sum_position) AS sumpos_prev
        FROM {_src(prev_month)}
        WHERE gsc_data_available IS TRUE
        GROUP BY 1
    )
    SELECT cur.*, ga.sessions_h1, ga.engaged_h1, ga.organic_h1,
           prev.impr_prev, prev.clicks_prev, prev.sumpos_prev,
           dc.content_type, dc.main_intent, dc.keyword_token_count, dc.url_char_count,
           dc.word_count, dc.search_volume, dc.content_created_date
    FROM cur
    LEFT JOIN ga   USING (content_hash_id)
    LEFT JOIN prev USING (content_hash_id)
    LEFT JOIN read_parquet('{REL}/dim_content.parquet') dc USING (content_hash_id)
    WHERE cur.impr_h1 >= {MIN_IMPR}
    """).df()
    assert df["content_hash_id"].is_unique, "grain broken"
    df["month"] = month
    df.to_parquet(path, index=False)
    return df


def add_columns(df):
    """Derived features, the ML-07 baseline score, and the label. Pure pandas, no warehouse calls."""
    df = df.copy()
    split = pd.Timestamp(f"{df['month'].iloc[0]}-15")

    # --- features (days 1-15 + previous month + static page facts) ---
    df["pos_h1"] = df["sumpos_h1"] / df["impr_h1"]
    df["tier_h1"] = pd.cut(df["pos_h1"], [-np.inf, 3, 10, 20, 50, np.inf], labels=TIERS).astype(str)
    df["ctr_h1"] = 100.0 * df["clicks_h1"] / df["impr_h1"]
    df["implausible_ctr_h1"] = (df["ctr_h1"] > CTR_PLAUSIBLE_MAX).astype(int)
    ok = df["ctr_h1"] <= CTR_PLAUSIBLE_MAX
    t = df[ok].groupby("tier_h1")[["clicks_h1", "impr_h1"]].sum()
    df["peer_ctr_h1"] = df["tier_h1"].map(100.0 * t["clicks_h1"] / t["impr_h1"])
    df["ctr_gap_ratio_h1"] = df["ctr_h1"] / df["peer_ctr_h1"]
    df["missed_clicks_h1"] = (df["impr_h1"] * (df["peer_ctr_h1"] - df["ctr_h1"]) / 100).clip(lower=0)
    df["log_impr_h1"] = np.log1p(df["impr_h1"])
    df["impr_trend_h1"] = np.log1p(df["impr_w2"].fillna(0) / 7) - np.log1p(df["impr_w1"].fillna(0) / 8)
    df["ctr_w2"] = 100.0 * df["clicks_w2"].fillna(0) / df["impr_w2"].where(df["impr_w2"] > 0)
    df["click_day_share_h1"] = df["click_days_h1"] / df["active_days_h1"].clip(lower=1)
    df["spike_share_h1"] = df["impr_maxday_h1"] / df["impr_h1"]
    df["pos_under_1"] = (df["pos_h1"] < 1).astype(int)
    df["engaged_rate_h1"] = df["engaged_h1"] / df["sessions_h1"].where(df["sessions_h1"] > 0)
    df["has_ga4_h1"] = df["sessions_h1"].notna().astype(int)

    has_prev = df["impr_prev"].fillna(0) >= MIN_IMPR
    df["pos_prev"] = (df["sumpos_prev"] / df["impr_prev"]).where(has_prev)
    df["ctr_prev"] = (100.0 * df["clicks_prev"] / df["impr_prev"]).where(has_prev)
    tier_prev = pd.cut(df["pos_prev"], [-np.inf, 3, 10, 20, 50, np.inf], labels=TIERS).astype(str)
    okp = has_prev & (df["ctr_prev"] <= CTR_PLAUSIBLE_MAX)
    p = df[okp].groupby(tier_prev[okp])[["clicks_prev", "impr_prev"]].sum()
    peer_prev = 100.0 * p["clicks_prev"] / p["impr_prev"]
    df["ctr_gap_ratio_prev"] = df["ctr_prev"] / tier_prev.map(peer_prev)
    df["has_prev"] = has_prev.astype(int)
    df["pos_change"] = df["pos_h1"] - df["pos_prev"]

    created = pd.to_datetime(df["content_created_date"])
    df["age_days"] = (split - created).dt.days.where(created <= split)
    df["log_search_volume"] = np.log1p(df["search_volume"])
    df["has_word_count"] = df["word_count"].notna().astype(int)

    # --- baseline rule from ML-07 (frozen) ---
    df["in_reach"] = df["pos_h1"] <= POS_MAX
    df["baseline_flag"] = df["in_reach"] & (df["ctr_gap_ratio_h1"] < GAP_MAX) & (df["implausible_ctr_h1"] == 0)
    df["baseline_score"] = np.where(df["baseline_flag"], df["missed_clicks_h1"], 0.0)

    # --- outcome side: label + grading only, NEVER a feature ---
    df["gradable"] = df["impr_h2"].fillna(0) >= MIN_IMPR
    df["ctr_h2"] = np.where(df["gradable"], 100.0 * df["clicks_h2"] / df["impr_h2"], np.nan)
    ok2 = df["gradable"] & (df["ctr_h2"] <= CTR_PLAUSIBLE_MAX)
    g = df[ok2].groupby("tier_h1")[["clicks_h2", "impr_h2"]].sum()
    df["peer_ctr_h2"] = df["tier_h1"].map(100.0 * g["clicks_h2"] / g["impr_h2"])
    df["ctr_gap_ratio_h2"] = df["ctr_h2"] / df["peer_ctr_h2"]
    df["gap_persists"] = np.where(df["gradable"], (df["ctr_gap_ratio_h2"] < GAP_MAX).astype(float), np.nan)
    df["missed_clicks_h2"] = np.where(
        df["gradable"], (df["impr_h2"] * (df["peer_ctr_h2"] - df["ctr_h2"]) / 100).clip(lower=0), np.nan)
    df[NUM_FEATURES] = df[NUM_FEATURES].astype("float64")   # pandas NA -> NaN for sklearn
    return df


NUM_FEATURES = [
    "pos_h1", "log_impr_h1", "ctr_h1", "peer_ctr_h1", "ctr_gap_ratio_h1", "active_days_h1",
    "click_day_share_h1", "impr_trend_h1", "ctr_w2", "pos_std_h1", "spike_share_h1", "pos_under_1",
    "engaged_rate_h1", "has_ga4_h1",
    "ctr_gap_ratio_prev", "pos_change", "has_prev",
    "keyword_token_count", "url_char_count", "word_count", "has_word_count", "log_search_volume", "age_days",
]
CAT_FEATURES = ["content_type", "main_intent"]
FEATURES = NUM_FEATURES + CAT_FEATURES
FUTURE_COLS = ["impr_h2", "clicks_h2", "peer_ctr_h2", "ctr_h2", "ctr_gap_ratio_h2", "gap_persists",
               "missed_clicks_h2", "gradable"]
ID_COLS = ["client_hash_id", "content_hash_id"]


def make_models(seed=7):
    """The two models I compare: a readable logistic regression and a gradient-boosted tree model."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

    lr_prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM_FEATURES),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                              OneHotEncoder(handle_unknown="ignore")), CAT_FEATURES)])
    gb_prep = ColumnTransformer([
        ("num", "passthrough", NUM_FEATURES),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                              OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)), CAT_FEATURES)])
    n_num = len(NUM_FEATURES)
    return {
        "logistic": make_pipeline(lr_prep, LogisticRegression(C=0.5, max_iter=2000)),
        "boosted_trees": make_pipeline(gb_prep, HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100,
            l2_regularization=1.0, random_state=seed,
            categorical_features=list(range(n_num, n_num + len(CAT_FEATURES))))),
    }


def rank_metrics(df, score_col, ks=(50, 100, 500, 1000)):
    """Precision@K on gap_persists and the 16-31 missed clicks caught in the top K (gradable pages only)."""
    g = df[df["gradable"]].sort_values(score_col, ascending=False, kind="mergesort")
    out = {}
    for k in ks:
        top = g.head(k)
        out[f"precision@{k}"] = round(float(top["gap_persists"].mean()), 3)
        out[f"missed_clicks_h2@{k}"] = int(round(top["missed_clicks_h2"].sum()))
    return out
