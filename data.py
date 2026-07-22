"""
data.py — Hillstrom / MineThatData email RCT.

Design decisions (defend these in the README):
  - Binary treatment: Men's E-Mail (1) vs No E-Mail (0). Women's arm dropped
    from the main line, revisited as an extension.
  - Propensity is KNOWN by design (randomized). We do not estimate it.
  - history_segment is a binned version of history -> collinear. Keep history.
"""

from __future__ import annotations

import pathlib
import pandas as pd

URL = (
    "http://www.minethatdata.com/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)
CACHE = pathlib.Path("data/hillstrom_raw.csv")

TREATED_ARM = "Mens E-Mail"
CONTROL_ARM = "No E-Mail"

# Known randomization probability. This is an RCT: do NOT learn this from data.
P_TREAT = 0.5    # conditional on being in {Mens, No E-Mail}; unconditionally 1/3 each

NUMERIC = ["recency", "history"]
BINARY = ["mens", "womens", "newbie"]
CATEGORICAL = ["zip_code", "channel"]  # zip_code contains the typo "Surburban"


def load_raw(url: str = URL, cache: pathlib.Path = CACHE) -> pd.DataFrame:
    """Download once, then read from disk."""
    if cache.exists():
        return pd.read_csv(cache)
    df = pd.read_csv(url)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def load_binary(url: str = URL) -> pd.DataFrame:
    """Two-arm frame: Men's E-Mail vs No E-Mail, with a 0/1 treatment column."""
    df = load_raw(url)
    df = df[df["segment"].isin([TREATED_ARM, CONTROL_ARM])].copy()
    df["T"] = (df["segment"] == TREATED_ARM).astype(int)
    df = df.drop(columns=["history_segment"])  # collinear with `history`
    return df.reset_index(drop=True)


def make_design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """X only. visit/conversion/spend are OUTCOMES, never features."""
    X = df[NUMERIC + BINARY].copy()
    X = pd.concat(
        [X, pd.get_dummies(df[CATEGORICAL], drop_first=True, dtype=int)], axis=1
    )
    return X