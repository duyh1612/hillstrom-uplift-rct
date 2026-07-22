"""
05_gate_decile.py — Day 4 wrap-up diagnostic.
Sort the test set into ten bins by predicted tau_hat_cf and, inside each bin,
compute the *real* group lift (treated visit rate - control visit rate), with a
difference-in-proportions standard error for the error bars.
- Exploitable heterogeneity: bars climb monotonically left -> right and the
  spread exceeds the error bars.
- Homogeneous effect: bars sit around the ATE line, wiggling within noise ->
  nothing for targeting to grab onto.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

N_BINS = 10


def decile_lift(df, score_col="tau_hat_cf"):
    d = df.copy()
    # bin by predicted uplift, ascending: decile 0 = lowest, decile 9 = highest
    d["decile"] = pd.qcut(d[score_col], N_BINS, labels=False, duplicates="drop")

    rows = []
    for k, g in d.groupby("decile"):
        t, c = g[g["T"] == 1], g[g["T"] == 0]
        pt, pc = t["visit"].mean(), c["visit"].mean()
        nt, nc = len(t), len(c)
        # SE of a difference in proportions: sqrt(p_t(1-p_t)/n_t + p_c(1-p_c)/n_c)
        se = np.sqrt(pt * (1 - pt) / nt + pc * (1 - pc) / nc)
        rows.append({"decile": int(k), "lift": pt - pc, "se": se,
                     "pred": g[score_col].mean(), "n": len(g)})
    return pd.DataFrame(rows)


def main():
    os.makedirs("figures", exist_ok=True)
    df = pd.read_csv("data/uplift_test.csv")
    tab = decile_lift(df)

    ate = df.loc[df["T"] == 1, "visit"].mean() - df.loc[df["T"] == 0, "visit"].mean()

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.bar(tab["decile"], tab["lift"], yerr=1.96 * tab["se"], capsize=3,
           color="#4C72B0", alpha=0.85, label="Real lift per decile (treated - control)")
    # overlay model prediction: it should climb along the diagonal. Whether the
    # real bars follow it is the calibration check.
    ax.plot(tab["decile"], tab["pred"], "o--", color="#C44E52",
            lw=1.5, label="Model prediction tau_hat_cf (decile mean)")
    ax.axhline(ate, ls=":", color="gray", label=f"Overall ATE = {ate:.3f}")
    ax.set_xlabel("Predicted-uplift decile (0 = lowest, 9 = highest)")
    ax.set_ylabel("Visit-rate lift (treated - control)")
    ax.set_title("GATE by decile: real heterogeneity vs model prediction")
    ax.legend()
    plt.tight_layout()
    plt.savefig("figures/gate_decile.png", dpi=150)
    print("Saved figures/gate_decile.png\n")

    print(tab.to_string(index=False, formatters={
        "lift": "{:.4f}".format, "se": "{:.4f}".format, "pred": "{:.4f}".format}))

    spread = tab["lift"].std()      # between-decile spread of the real lift
    noise = tab["se"].mean()        # average within-decile noise
    print(f"\nbetween-decile std of real lift = {spread:.4f}")
    print(f"average within-decile SE        = {noise:.4f}")
    print("-> spread <= noise means essentially homogeneous: the bar-to-bar")
    print("   differences are sampling noise, not a real targeting signal.")


if __name__ == "__main__":
    main()
