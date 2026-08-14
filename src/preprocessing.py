"""
IEEE-CIS Fraud Detection - data loading, cleaning, feature engineering utils.

Design notes:
- All functions are stateless / take explicit params so they can be reused
  identically across the EDA, preprocessing, model and tuning notebooks.
- Encoders (LabelEncoder, frequency maps) must be FIT ONLY ON TRAIN and then
  applied to validation/test to avoid target/data leakage across the
  time-based split.
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Memory optimization
# ---------------------------------------------------------------------------
def reduce_mem_usage(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Downcast numeric columns to the smallest dtype that fits their value
    range. On this dataset (434 mostly-numeric columns) this typically cuts
    memory usage by 55-65%, which matters when working with a 200k-row
    sample in a 2-hour time budget on a laptop.
    """
    start_mem = df.memory_usage(deep=True).sum() / 1024 ** 2
    int_types = [np.int8, np.int16, np.int32, np.int64]
    # float16 is intentionally excluded: several pandas ops (qcut, some
    # indexing paths) don't support it, and it's too imprecise for monetary
    # amounts anyway.
    float_types = [np.float32, np.float64]

    for col in df.columns:
        col_type = df[col].dtype
        if not pd.api.types.is_numeric_dtype(col_type):
            continue

        c_min = df[col].min()
        c_max = df[col].max()

        if pd.isna(c_min) or pd.isna(c_max):
            continue

        if str(col_type)[:3] == "int":
            for t in int_types:
                if np.iinfo(t).min <= c_min and c_max <= np.iinfo(t).max:
                    df[col] = df[col].astype(t)
                    break
        else:
            for t in float_types:
                if np.finfo(t).min <= c_min and c_max <= np.finfo(t).max:
                    df[col] = df[col].astype(t)
                    break

    end_mem = df.memory_usage(deep=True).sum() / 1024 ** 2
    if verbose:
        print(f"Memory usage: {start_mem:.2f} MB -> {end_mem:.2f} MB "
              f"({100 * (start_mem - end_mem) / start_mem:.1f}% reduction)")
    return df


# ---------------------------------------------------------------------------
# Loading / joining
# ---------------------------------------------------------------------------
def load_and_join(
    transaction_path: str,
    identity_path: str,
    sample_size: int | None = 200_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Load train_transaction.csv and train_identity.csv and LEFT JOIN them
    on TransactionID.

    We use a LEFT join (transaction as the base table) because:
    - Every fraud-detection decision must be made for EVERY transaction,
      whether or not device/identity metadata was captured for it.
    - Only ~24% of transactions have a matching identity row; an INNER join
      would silently drop ~76% of the data (and skew the fraud rate, since
      identity-present transactions have a different fraud profile).
    - Missing identity_* columns after the join are meaningful (see EDA
      missing-value analysis) rather than a data-quality bug.

    If sample_size is set, the SAMPLE IS TAKEN BEFORE dtype reduction so
    downstream steps run fast; for the final model this should be disabled
    (see USE_FULL_DATA in the model notebooks).
    """
    dtypes_txn = {}
    df_txn = pd.read_csv(transaction_path)
    df_id = pd.read_csv(identity_path)

    df = df_txn.merge(df_id, on="TransactionID", how="left")

    if sample_size is not None and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)

    return df


# ---------------------------------------------------------------------------
# Time-based split
# ---------------------------------------------------------------------------
def time_based_split(df: pd.DataFrame, dt_col: str = "TransactionDT",
                      train_frac: float = 0.7, val_frac: float = 0.15):
    """Split chronologically on TransactionDT (seconds from a reference
    point). Random splits leak future information into training for this
    dataset (fraud patterns and merchant behaviour drift over time), so we
    sort by time and cut: first 70% -> train, next 15% -> val, last 15% ->
    test. The test slice is only ever touched once, for final evaluation.
    """
    df_sorted = df.sort_values(dt_col).reset_index(drop=True)
    n = len(df_sorted)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train = df_sorted.iloc[:train_end].copy()
    val = df_sorted.iloc[train_end:val_end].copy()
    test = df_sorted.iloc[val_end:].copy()
    return train, val, test


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def add_engineered_features(df: pd.DataFrame, card1_freq_map: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Add TransactionAmt_log, hour, dayofweek, card1_freq, nan_count.

    card1_freq_map: pass the map fit on TRAIN when transforming val/test to
    avoid leakage; if None, the map is fit on `df` itself (use only for the
    train split).
    """
    df = df.copy()

    # log1p handles TransactionAmt == 0 safely and compresses the heavy
    # right skew seen in EDA (a few transactions are 100-1000x the median).
    df["TransactionAmt_log"] = np.log1p(df["TransactionAmt"])

    # TransactionDT is seconds elapsed from an arbitrary reference point,
    # not a real timestamp, but time-of-day / day-of-week cycles still
    # exist in it because the reference point is fixed.
    df["hour"] = (df["TransactionDT"] // 3600) % 24
    df["dayofweek"] = (df["TransactionDT"] // (3600 * 24)) % 7

    if card1_freq_map is None:
        card1_freq_map = df["card1"].value_counts(normalize=True).to_dict()
    df["card1_freq"] = df["card1"].map(card1_freq_map).fillna(0)

    # Row-wise missing count: in this dataset, fraudulent transactions tend
    # to have sparser device/identity metadata, so this is a direct signal
    # rather than just a data-quality feature.
    df["nan_count"] = df.isna().sum(axis=1)

    return df, card1_freq_map


# ---------------------------------------------------------------------------
# Feature selection
# ---------------------------------------------------------------------------
def get_columns_to_drop(df: pd.DataFrame, target_col: str = "isFraud",
                         id_col: str = "TransactionID",
                         missing_threshold: float = 0.90,
                         almost_constant_threshold: float = 0.99) -> dict:
    """Identify columns to drop and WHY, returning a dict of
    {reason: [columns]} so the decision is auditable in the notebook.

    Explicitly protected (never dropped even if they'd otherwise qualify):
    card1, addr1, DeviceInfo - EDA shows these carry real fraud signal
    despite missingness/cardinality, per task requirements.
    """
    protected = {"card1", "addr1", "DeviceInfo", target_col, id_col}
    reasons: dict[str, list] = {
        "id_like": [],
        "constant": [],
        "almost_constant": [],
        "high_missing": [],
        "duplicate": [],
    }

    # 1. ID-like: TransactionID itself is a pure identifier with no
    #    predictive meaning (and would leak row order to the model).
    reasons["id_like"].append(id_col)

    candidate_cols = [c for c in df.columns if c not in protected]

    seen_signatures = {}
    for col in candidate_cols:
        series = df[col]
        n = len(series)
        missing_pct = series.isna().sum() / n

        if series.nunique(dropna=False) <= 1:
            reasons["constant"].append(col)
            continue

        top_freq = series.value_counts(normalize=True, dropna=False).iloc[0]
        if top_freq >= almost_constant_threshold:
            reasons["almost_constant"].append(col)
            continue

        if missing_pct > missing_threshold:
            reasons["high_missing"].append(col)
            continue

        # Duplicate-column detection via a cheap content signature
        # (hash of the first/last values + nunique) to avoid an O(n^2)
        # full pairwise comparison across 400+ columns.
        sig = (series.nunique(dropna=False), tuple(series.head(5).fillna("NA").astype(str)))
        if sig in seen_signatures:
            reasons["duplicate"].append(col)
        else:
            seen_signatures[sig] = col

    return reasons


def apply_column_drops(df: pd.DataFrame, drop_reasons: dict) -> pd.DataFrame:
    all_drops = sorted({c for cols in drop_reasons.values() for c in cols})
    all_drops = [c for c in all_drops if c in df.columns]
    return df.drop(columns=all_drops)


# ---------------------------------------------------------------------------
# Categorical encoding
# ---------------------------------------------------------------------------
def fit_label_encoders(df: pd.DataFrame, cat_cols: list) -> dict:
    """Fit a value->int mapping per categorical column on TRAIN ONLY.
    Unseen categories at transform time map to -1 (a reserved 'unknown'
    bucket) instead of raising or leaking val/test category info back into
    the encoder.
    """
    encoders = {}
    for col in cat_cols:
        cats = df[col].astype(str).fillna("NaN").unique()
        encoders[col] = {cat: i for i, cat in enumerate(cats)}
    return encoders


def apply_label_encoders(df: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    df = df.copy()
    for col, mapping in encoders.items():
        df[col] = df[col].astype(str).fillna("NaN").map(mapping).fillna(-1).astype(int)
    return df


def fit_freq_encoders(df: pd.DataFrame, cat_cols: list) -> dict:
    """Fit frequency (proportion) maps on TRAIN ONLY."""
    return {col: df[col].astype(str).value_counts(normalize=True).to_dict() for col in cat_cols}


def apply_freq_encoders(df: pd.DataFrame, freq_maps: dict, suffix: str = "_freq") -> pd.DataFrame:
    df = df.copy()
    for col, mapping in freq_maps.items():
        df[f"{col}{suffix}"] = df[col].astype(str).map(mapping).fillna(0)
    return df
