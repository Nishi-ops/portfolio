"""Data loading, KDIGO stage derivation and preprocessing.

IMPORTANT NOTES ON LABELS
-------------------------
The public CKD dataset has *no* GFR column, *no* CKD-stage column and *no* sex
column. To obtain six-stage KDIGO labels (G1, G2, G3a, G3b, G4, G5) we estimate
GFR from serum creatinine and age with the CKD-EPI 2021 (race-free) equation.
Because sex is unavailable, the sex term must be assumed (``assumed_sex``).
These derived labels are therefore *proxy* labels, not clinician-assigned stages.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

STAGE_NAMES = ["G1", "G2", "G3a", "G3b", "G4", "G5"]

# Eight features used in the paper (Section 3.2 / Table 3).
NUMERIC_FEATURES = ["sc", "bu", "hemo", "pcv", "wc"]
CATEGORICAL_FEATURES = ["htn", "dm", "al_abnormal"]


# --------------------------------------------------------------------------- #
# Loading / cleaning
# --------------------------------------------------------------------------- #
def load_raw(path: str) -> pd.DataFrame:
    """Load the CKD csv and fix the usual formatting problems.

    * strips stray whitespace / tabs from strings (e.g. ``'\\tno'``, ``'ckd\\t'``)
    * turns ``'?'`` and empty strings into NaN
    * coerces ``pcv``, ``wc``, ``rc`` (stored as strings) to numeric
    * normalises the label column to ``class`` in {``ckd``, ``notckd``}
    """
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    if "classification" in df.columns:
        df = df.rename(columns={"classification": "class"})
    if "class" not in df.columns:
        raise ValueError("Could not find label column ('classification' or 'class').")
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].astype("string").str.strip().replace({"?": pd.NA, "": pd.NA})

    for col in ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["class"] = df["class"].astype("string").str.strip().str.lower()
    df = df[df["class"].isin(["ckd", "notckd"])].reset_index(drop=True)

    # Binary urinary-albumin flag (dipstick grade > 0 -> abnormal)
    flag = pd.Series(np.where(df["al"] > 0, "abnormal", "normal"), index=df.index, dtype=object)
    flag[df["al"].isna()] = np.nan
    df["al_abnormal"] = flag
    for col in ["htn", "dm"]:
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    return df


# --------------------------------------------------------------------------- #
# eGFR + KDIGO staging
# --------------------------------------------------------------------------- #
def egfr_ckdepi2021(scr_mg_dl, age, assumed_sex: str = "mean") -> np.ndarray:
    """CKD-EPI 2021 race-free eGFR (mL/min/1.73 m^2).

    ``assumed_sex`` in {"male", "female", "mean"}; "mean" averages the male and
    female estimates because the dataset has no sex variable.
    """
    scr = np.asarray(scr_mg_dl, dtype=float)
    age = np.asarray(age, dtype=float)

    def _calc(female: bool) -> np.ndarray:
        kappa, alpha = (0.7, -0.241) if female else (0.9, -0.302)
        ratio = scr / kappa
        val = 142.0 * np.minimum(ratio, 1.0) ** alpha * np.maximum(ratio, 1.0) ** -1.200 * 0.9938 ** age
        return val * 1.012 if female else val

    if assumed_sex == "male":
        return _calc(False)
    if assumed_sex == "female":
        return _calc(True)
    if assumed_sex == "mean":
        return 0.5 * (_calc(False) + _calc(True))
    raise ValueError("assumed_sex must be 'male', 'female' or 'mean'")


def egfr_to_stage(egfr: np.ndarray) -> np.ndarray:
    """Map eGFR to KDIGO G-stage index 0..5 (G1, G2, G3a, G3b, G4, G5)."""
    egfr = np.asarray(egfr)
    bins = [15, 30, 45, 60, 90]  # right-open thresholds, ascending
    # np.digitize -> 0: <15 ... 5: >=90 ; invert so that G1 (>=90) -> 0
    return 5 - np.digitize(egfr, bins)


# --------------------------------------------------------------------------- #
# Splits + preprocessing
# --------------------------------------------------------------------------- #
@dataclass
class Dataset:
    X_train: np.ndarray          # standardised / one-hot, float32
    X_test: np.ndarray
    stage_train: np.ndarray      # proxy KDIGO stage index 0..5
    stage_test: np.ndarray
    y_train: np.ndarray          # binary ckd label (1 = ckd)
    y_test: np.ndarray
    X_all: np.ndarray            # transformed full cohort (original row order)
    stage_all: np.ndarray
    y_all: np.ndarray
    tr_idx: np.ndarray           # row indices (into the *_all arrays) of the training set
    te_idx: np.ndarray
    n_numeric: int               # first n_numeric columns of X are continuous
    feature_names: list
    egfr_all: np.ndarray


def build_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 0,
    assumed_sex: str = "mean",
    include_age: bool = False,
) -> Dataset:
    """Split first, then impute / scale using *training* statistics only."""
    y = (df["class"] == "ckd").astype(int).to_numpy()
    idx = np.arange(len(df))
    if test_size and test_size > 0:
        tr_idx, te_idx = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
    else:  # paper protocol: train and evaluate on the same 400 patients
        tr_idx, te_idx = idx, idx

    # --- eGFR / stage labels (creatinine & age imputed with TRAIN medians) ---
    med_sc = df.loc[tr_idx, "sc"].median()
    med_age = df.loc[tr_idx, "age"].median()
    scr = df["sc"].fillna(med_sc).to_numpy()
    age = df["age"].fillna(med_age).to_numpy()
    egfr = egfr_ckdepi2021(scr, age, assumed_sex)
    stage = egfr_to_stage(egfr)

    num_cols = NUMERIC_FEATURES + (["age"] if include_age else [])
    cat_cols = CATEGORICAL_FEATURES

    pre = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )
    feats = df[num_cols + cat_cols]
    pre.fit(feats.iloc[tr_idx])
    X_all = pre.transform(feats).astype(np.float32)

    return Dataset(
        X_train=X_all[tr_idx], X_test=X_all[te_idx],
        stage_train=stage[tr_idx], stage_test=stage[te_idx],
        y_train=y[tr_idx], y_test=y[te_idx],
        X_all=X_all, stage_all=stage, y_all=y,
        tr_idx=tr_idx, te_idx=te_idx,
        n_numeric=len(num_cols),
        feature_names=list(pre.get_feature_names_out()),
        egfr_all=egfr,
    )
