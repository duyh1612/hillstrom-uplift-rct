"""
02_propensity.py — Day 2.
Build a propensity model: P(visit) from covariates only. NO treatment here.
Output: a `p_hat` column = "how likely is this person to visit, regardless of email".
This is the x-axis of Day 3's propensity-vs-uplift scatter.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

from data import load_raw

NUMERIC = ["recency", "history"]
BINARY = ["mens", "womens", "newbie"]
CATEGORICAL = ["zip_code", "channel"]
SEED = 42


def make_X(df: pd.DataFrame) -> pd.DataFrame:
    """Covariates only. Outcomes (visit/conversion/spend) NEVER enter X."""
    X = df[NUMERIC + BINARY].copy()
    X = pd.concat([X, pd.get_dummies(df[CATEGORICAL], drop_first=True, dtype=int)],
                  axis=1)
    return X


def main() -> None:
    df = load_raw()

    X = make_X(df)
    y = df["visit"]                      

    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X, y, df.index, test_size=0.30, random_state=SEED, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=50, random_state=SEED, n_jobs=-1
    )
    clf.fit(X_tr, y_tr)

    # predict_proba -> column 1 is P(visit=1). A ranking signal, not a 0/1 label.
    p_te = clf.predict_proba(X_te)[:, 1]

    auc = roc_auc_score(y_te, p_te)
    print(f"Test AUC (predicting visit): {auc:.3f}")
    print("AUC is valid HERE because `visit` is observed for every row.")
    print("It will NOT be valid for uplift on Day 4 — no per-person ground truth.\n")

    # attach p_hat back to the full frame for Day 3 (predict on all rows)
    df = df.copy()
    df["p_hat"] = clf.predict_proba(X)[:, 1]
    df.to_csv("data/with_phat.csv", index=False)
    print("Saved data/with_phat.csv with a p_hat column.")
    print(df[["visit", "p_hat"]].describe().round(3))


if __name__ == "__main__":
    main()