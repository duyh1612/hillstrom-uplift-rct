"""
01_sanity.py — Day 1. Two jobs, nothing else.

  (a) Verify randomization: covariates should be balanced across arms.
      If they are not, everything downstream is worthless.
  (b) Recover arm-level ATEs and check against the published benchmark
      (Radcliffe 2008): Men's ~ +$0.77/head spend, Women's ~ +$0.42/head.
      Miss it, and you have a bug.
"""

import numpy as np
import pandas as pd

from data import load_raw, NUMERIC, BINARY, CATEGORICAL

BENCHMARK = {"Mens E-Mail": 0.77, "Womens E-Mail": 0.42}  # spend uplift $/head


def diff_in_means(y_t: pd.Series, y_c: pd.Series) -> tuple[float, float]:
    """ATE and its standard error. Neyman, unequal variances."""
    ate = y_t.mean() - y_c.mean()
    se = np.sqrt(y_t.var(ddof=1) / len(y_t) + y_c.var(ddof=1) / len(y_c))
    return ate, se


def main() -> None:
    df = load_raw()
    print(f"rows={len(df):,}  cols={list(df.columns)}\n")
    print(df["segment"].value_counts(), "\n")

    # ---- (a) balance ------------------------------------------------------
    print("=== Balance across arms (should look boring) ===")
    cols = NUMERIC + BINARY
    print(df.groupby("segment")[cols].mean().round(3), "\n")
    for c in CATEGORICAL:
        print(pd.crosstab(df[c], df["segment"], normalize="columns").round(3), "\n")

    # ---- (b) ATEs ---------------------------------------------------------
    print("=== Arm-level ATE vs No E-Mail ===")
    control = df[df["segment"] == "No E-Mail"]
    rows = []
    for arm in ["Mens E-Mail", "Womens E-Mail"]:
        treated = df[df["segment"] == arm]
        for outcome in ["visit", "conversion", "spend"]:
            ate, se = diff_in_means(treated[outcome], control[outcome])
            rows.append({
                "arm": arm,
                "outcome": outcome,
                "ate": round(ate, 4),
                "se": round(se, 4),
                "t": round(ate / se, 2),
                "ci95": f"[{ate - 1.96 * se:.3f}, {ate + 1.96 * se:.3f}]",
            })
    out = pd.DataFrame(rows)
    print(out.to_string(index=False), "\n")

    print("=== Benchmark check (spend) ===")
    for arm, target in BENCHMARK.items():
        got = out.query("arm == @arm and outcome == 'spend'")["ate"].iloc[0]
        flag = "OK" if abs(got - target) < 0.15 else "*** OFF — debug before continuing"
        print(f"{arm:15s} got {got:+.3f}  expected ~{target:+.2f}   {flag}")

    # ---- the thing that motivates the whole project ----------------------
    print("\n=== Why an average is not a policy ===")
    print("spend is ~99% zeros; the ATE above averages a very heterogeneous population.")
    print("Zero fraction:", round((df["spend"] == 0).mean(), 4))
    print("If uplift were constant, targeting could not beat random. It is not.")


if __name__ == "__main__":
    main()