"""
03_causal_forest.py — Day 4.
Reuse the loader + design matrix from data.py and, on a single train/test split,
produce three ranking scores:
  p_ctrl (propensity baseline) / tau_hat (T-learner) / tau_hat_cf (CausalForest)
Writes data/uplift_test.csv with columns: visit, T, p_ctrl, tau_hat, tau_hat_cf
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from econml.dml import CausalForestDML

from data import load_binary, make_design_matrix

SEED = 42


def main():
    os.makedirs("data", exist_ok=True)

    df = load_binary()
    X = make_design_matrix(df)
    y = df["visit"].astype(int).to_numpy()
    T = df["T"].to_numpy()
    spend = df["spend"].to_numpy()

    # sanity check: spend ATE should be ~ the $0.77 you reproduced on Day 1
    print(f"[check] spend ATE = {spend[T==1].mean() - spend[T==0].mean():.3f}   (expect ~ 0.77)")
    print(f"[check] visit ATE = {y[T==1].mean() - y[T==0].mean():.4f}")

    # stratify=T keeps the treated/control proportion in both splits
    Xtr, Xte, ytr, yte, Ttr, Tte = train_test_split(
        X, y, T, test_size=0.30, random_state=SEED, stratify=T
    )

    rf = dict(n_estimators=300, min_samples_leaf=50, random_state=SEED, n_jobs=-1)

    # ---------- T-learner: mu0 doubles as p_ctrl ----------
    m1 = RandomForestClassifier(**rf).fit(Xtr[Ttr == 1], ytr[Ttr == 1])
    m0 = RandomForestClassifier(**rf).fit(Xtr[Ttr == 0], ytr[Ttr == 0])
    mu1 = m1.predict_proba(Xte)[:, 1]
    mu0 = m0.predict_proba(Xte)[:, 1]
    p_ctrl = mu0
    tau_tlearner = mu1 - mu0

    # ---------- CausalForestDML ----------
    est = CausalForestDML(
        model_y=RandomForestClassifier(**rf),
        model_t=DummyClassifier(strategy="prior"),  # propensity is known (RCT)
        discrete_treatment=True,
        discrete_outcome=True,
        n_estimators=2000,
        min_samples_leaf=40,
        cv=5,
        random_state=SEED,
    )
    est.fit(ytr, Ttr, X=Xtr, W=None)
    tau_cf = est.effect(Xte).ravel()
    lb, ub = est.effect_interval(Xte, alpha=0.10)

    # ---------- heterogeneity diagnostic ----------
    excl0 = float(np.mean((lb > 0) | (ub < 0)))
    print("\n[CF heterogeneity diagnostic]")
    print(f"  CATE mean / std         : {tau_cf.mean():.4f} / {tau_cf.std():.4f}")
    print(f"  share of 90% CIs excl. 0: {excl0:.1%}  (near 0 -> effect ~constant, nobody beats baseline)")
    print(est.ate_inference(Xte))

    # ---------- persist for 04_qini.py / 05_gate_decile.py ----------
    pd.DataFrame({
        "visit": yte, "T": Tte,
        "p_ctrl": p_ctrl, "tau_hat": tau_tlearner, "tau_hat_cf": tau_cf,
    }).to_csv("data/uplift_test.csv", index=False)
    print(f"\nSaved data/uplift_test.csv  (n={len(yte)}, {X.shape[1]} features)")


if __name__ == "__main__":
    main()
