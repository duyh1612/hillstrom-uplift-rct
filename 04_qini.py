"""
04_qini.py — Day 4.
Qini curves on the held-out test set. Rank customers by a score, walk down the
list, and track cumulative *incremental* visits captured:

    Qini(k) = R_t(k) - R_c(k) * N_t(k) / N_c(k)

where, among the top-k ranked customers, R_t/R_c are treated/control responders
and N_t/N_c are treated/control counts. Reweighting the control response by the
treated/control ratio makes the two comparable at every prefix (Radcliffe 2007).

We compare three rankings:
  - by uplift (tau_hat, the T-learner CATE) — the thing targeting is supposed to use
  - by propensity (p_ctrl, baseline response) — "just email the likely visitors"
  - random — the straight diagonal to the total incremental effect

A ranking beats random only if its curve bows above the diagonal.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def qini_curve(df, score_col):
    """Return (x, y): fraction targeted and cumulative incremental visits."""
    d = df.sort_values(score_col, ascending=False).reset_index(drop=True)
    t = (d["T"] == 1).to_numpy()
    v = d["visit"].to_numpy()

    n_t = np.cumsum(t)                    # treated count in top-k
    n_c = np.cumsum(~t)                   # control count in top-k
    r_t = np.cumsum(v * t)               # treated responders in top-k
    r_c = np.cumsum(v * (~t))            # control responders in top-k

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(n_c > 0, n_t / n_c, 0.0)
    qini = r_t - r_c * ratio

    x = np.arange(1, len(d) + 1) / len(d)
    return x, qini


def main():
    os.makedirs("figures", exist_ok=True)
    df = pd.read_csv("data/uplift_test.csv")

    x_u, q_u = qini_curve(df, "tau_hat")     # rank by uplift
    x_p, q_p = qini_curve(df, "p_ctrl")      # rank by propensity
    total = q_u[-1]                            # both rankings end at the same total

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(x_u, q_u, color="#1f77b4", lw=1.6, label="Rank by uplift (tau_hat)")
    ax.plot(x_p, q_p, color="#ff7f0e", lw=1.6, label="Rank by propensity (p_ctrl)")
    ax.plot([0, 1], [0, total], "--", color="gray", label="Random")
    ax.set_xlabel("Fraction of customers targeted")
    ax.set_ylabel("Cumulative incremental visits")
    ax.set_title("Qini curves: uplift vs propensity vs random")
    ax.legend()
    plt.tight_layout()
    plt.savefig("figures/qini.png", dpi=150)
    print("Saved figures/qini.png\n")

    # Qini coefficient: area between the curve and the random diagonal,
    # normalized so "random" scores 0. Positive means the ranking helps.
    def qini_coeff(x, q):
        rand = x * total
        return float(np.trapezoid(q - rand, x))

    print(f"total incremental visits (whole test set): {total:.1f}")
    print(f"Qini coeff, rank by uplift    : {qini_coeff(x_u, q_u):+.2f}")
    print(f"Qini coeff, rank by propensity: {qini_coeff(x_p, q_p):+.2f}")
    print("-> if uplift ~ 0 and propensity > 0, plain propensity targeting wins here.")


if __name__ == "__main__":
    main()
