# Uplift modeling on the Hillstrom email RCT — an honest negative result

A small, rigorous causal-inference study on Kevin Hillstrom's classic
[MineThatData E-Mail Analytics challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html)
(a real 64,000-customer randomized experiment). It asks the question that actually
matters for marketing spend — **not** "does the email work on average?" (it does),
but **"can we identify *who* to email so that targeting beats sending to everyone?"**

**TL;DR — the answer here is no.** The average treatment effect is real and
reproduces the published benchmark, but the effect is essentially *homogeneous*:
neither a T-learner nor a Causal Forest finds uplift heterogeneity that survives
honest validation. Ranking customers by predicted uplift does no better than
random. If anything, plain response-propensity targeting does better. The value
of this repo is the discipline of the pipeline and the willingness to report a
null result instead of a fake 0.99 AUC.

---

## The dataset

64,000 customers who last purchased within 12 months, randomized 1/3 each into:

- **Men's E-Mail** — email featuring men's merchandise
- **Women's E-Mail** — email featuring women's merchandise
- **No E-Mail** — holdout control

Pre-treatment covariates: `recency`, `history` ($ spent last year), `mens`/`womens`
(bought in that dept.), `zip_code`, `newbie`, `channel`. Outcomes observed over the
next two weeks: `visit`, `conversion`, `spend`.

The main analysis restricts to a **binary** comparison — *Men's E-Mail (T=1)* vs
*No E-Mail (T=0)* — and treats `visit` as the primary outcome (`spend` is ~99%
zeros, too sparse for stable per-person modeling).

## Why an average is not a policy

The overall ATE averages a wildly heterogeneous population (99.1% of `spend` values
are exactly \$0). A single average tells you the campaign was profitable; it does
**not** tell you whether you could have done better by mailing a subset. That only
works if the *treatment effect* varies across people in a way you can predict from
covariates. This project tries to find that variation — and reports what it actually
finds.

## Pipeline

Run the scripts in order. Each is standalone and prints its own diagnostics.

| Script | What it does |
|---|---|
| `data.py` | Loader + design matrix. Enforces the load-bearing decisions (see below). |
| `01_sanity.py` | **Randomization check** (covariate balance across arms) + **ATE reproduction** vs the published benchmark. |
| `02_propensity.py` | Response propensity `P(visit)` from covariates only (no treatment). A ranking baseline. |
| `03_causal_forest.py` | The three uplift scores on one held-out split: `p_ctrl` (baseline), `tau_hat` (T-learner CATE), `tau_hat_cf` (Causal Forest CATE). Writes `data/uplift_test.csv`. |
| `04_qini.py` | **Qini curves** — does ranking by uplift capture incremental visits faster than random? |
| `05_gate_decile.py` | **GATE by decile** — bin the test set by predicted uplift and measure the *real* treated−control lift per bin, with error bars. The calibration/honesty check. |

## Results

### 1. The experiment is sound and the ATE reproduces the benchmark

`01_sanity.py` confirms covariates are balanced across all three arms (as they must
be under randomization) and recovers the arm-level spend uplift to the cent:

| Arm | Spend uplift $/head (this repo) | Published (Radcliffe 2008) |
|---|---|---|
| Men's E-Mail | **+\$0.770** | ~+\$0.77 |
| Women's E-Mail | **+\$0.424** | ~+\$0.42 |

Men's-email visit-rate lift: **+7.66 pp** (t ≈ 22.6). The effect is unambiguously real.

### 2. But the effect barely varies across people

`03_causal_forest.py` fits a Causal Forest and reports the distribution of the
per-person effect (CATE): **mean 0.078, std 0.022**. The spread is small relative to
the mean — a hint that the effect is close to constant.

### 3. The honest validation confirms it — targeting can't beat random

**GATE by decile** (`figures/gate_decile.png`): sort the test set into ten bins by
*predicted* uplift and plot the *real* treated−control lift in each bin. The model's
prediction (red) climbs nicely — but the real bars (blue) are flat within noise and
hug the overall ATE line. Quantitatively, the **between-decile spread (0.018) is
smaller than the average within-decile standard error (0.020)** — i.e. the bar-to-bar
differences are sampling noise, not a real targeting signal.

![GATE by decile](figures/gate_decile.png)

**Qini curves** (`figures/qini.png`): ranking by uplift (blue) sits right on the
random diagonal — no lift. Interestingly, ranking by plain response **propensity**
(orange) bows *above* random: "just email the people likely to visit anyway" captures
incremental visits faster than the fancy uplift model does here.

![Qini curves](figures/qini.png)

**Conclusion.** On the Hillstrom data the Men's-email effect is real but essentially
homogeneous. T-learner and Causal Forest CATEs do not yield robustly exploitable
heterogeneity, uplift-based targeting does not beat random, and simple propensity
targeting is at least as good. This is a well-known property of this dataset — the
point of the repo is to *demonstrate it correctly*.

## Load-bearing methodological decisions

These are deliberate; they're what separates a valid causal analysis from a leaky one.

- **Propensity is known, not estimated.** This is an RCT: P(treat) = 0.5 by design.
  The Causal Forest uses a `DummyClassifier(strategy="prior")` for the treatment model
  rather than learning propensity from data.
- **Outcomes are never features.** `visit`/`conversion`/`spend` never enter the design
  matrix. Only pre-treatment covariates predict anything.
- **`history_segment` is dropped** — it's a binned version of `history` and therefore
  collinear.
- **AUC is used only where it's valid.** `02_propensity.py` reports AUC for `P(visit)`
  because `visit` is observed for everyone. Uplift has *no* per-person ground truth, so
  it is validated with Qini and GATE instead of a classification metric.
- **One split, evaluated out-of-sample.** All scores are produced on a held-out 30%
  test set; the GATE/Qini diagnostics use only that test set.

## Running it

```bash
pip install -r requirements.txt        # Python 3.12; pinned versions inside

python 01_sanity.py                    # balance + ATE benchmark
python 02_propensity.py                # -> data/with_phat.csv
python 03_causal_forest.py             # -> data/uplift_test.csv  (~20s)
python 04_qini.py                      # -> figures/qini.png
python 05_gate_decile.py               # -> figures/gate_decile.png
```

The raw dataset (`data/hillstrom_raw.csv`) is committed, so the repo is self-contained
and does not depend on the source URL staying up. Derived CSVs are git-ignored and
regenerate from the scripts above.

## What this is not

- Not a claim that uplift modeling never works — it's a demonstration that *this*
  dataset has little exploitable heterogeneity, shown with honest validation.
- Not a spend-optimization model. `spend` is too sparse (99% zeros) for reliable
  per-person effects; `visit` is the modeled outcome.
- The Women's-email arm is set aside from the main binary analysis (a natural extension).

## References

- Kevin Hillstrom, *The MineThatData E-Mail Analytics and Data Mining Challenge* (2008).
- N. Radcliffe, *Using Control Groups to Target on Predicted Lift* (2007) — Qini curves.

## License

MIT — see [LICENSE](LICENSE).
