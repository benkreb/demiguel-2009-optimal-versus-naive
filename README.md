# Optimal Versus Naive Diversification — DeMiguel, Garlappi & Uppal (2009)

Victor DeMiguel, Lorenzo Garlappi and Raman Uppal, "Optimal Versus Naive Diversification: How Inefficient Is the 1/N Portfolio Strategy?", _The Review of Financial Studies_ 22(5), May 2009, pp. 1915–1953.
[doi:10.1093/rfs/hhm075](https://doi.org/10.1093/rfs/hhm075)

**The finding is not that 1/N is better. It is that none of fourteen optimised methods beats 1/N consistently.** The best of them in Sharpe ratio, minimum variance with a short-sale constraint, is significantly ahead of 1/N in one of seven data sets. Every bar in this repository's comparison carries a confidence interval and a p-value against 1/N for that reason.

## What the paper says

Mean-variance optimisation is optimal if its inputs are known. They are not, and the paper asks whether the machinery built to cope with that (Bayesian adjustments, moment restrictions, constraints, combinations of portfolios) does better than holding `1/N` of each asset. It evaluates fourteen methods out of sample on seven data sets of monthly returns with a rolling 120-month window: each method sees only the last `M` months, builds a portfolio, and is scored on the month that follows. None of them is consistently better than 1/N in Sharpe ratio, certainty-equivalent return or turnover. The unconstrained methods do much worse.

It then explains why, analytically (Proposition 1). For normal returns the expected loss of the sample mean-variance policy against the true optimum has a closed form, and so does the loss of 1/N levered optimally. Mean-variance wins only if

```
k S*^2 - S_ew^2 - h > 0
k = (M / (M - N - 2)) (2 - M (M - 2) / ((M - N - 1)(M - N - 4)))
h = N M (M - 2) / ((M - N - 1)(M - N - 2)(M - N - 4))
```

where `S*` and `S_ew` are the monthly Sharpe ratios of the tangency portfolio and of 1/N. Calibrated to the US stock market (`S* = 0.15`, `S_ew = 0.12`), the window needed is more than 3,000 months for 25 assets and more than 6,000 for 50; in practice these models are estimated on 60 to 120 months. Most of that comes from estimating the means. A simulation (section 5) with one factor and no mispricing agrees: with 10 assets mean-variance beats 1/N only with a 6,000-month window, with 25 or 50 not even then. The paper says it does not advocate 1/N, only uses it as the benchmark any new method should be held to.

## What is implemented

All of it in TypeScript, with no runtime dependencies.

- `strategies.ts` — the benchmark, three of the paper's fourteen methods and one it does not test, behind a single interface: **a strategy receives only the past window** and returns weights.

  | id | method | in the paper |
  | --- | --- | --- |
  | `ew` | 1/N | §1.1 |
  | `mv` | tangency portfolio from the sample mean and covariance | §1.2 |
  | `min` | minimum variance from the sample covariance | §1.4.1 |
  | `bs` | Bayes-Stein (Jorion 1986): means shrunk towards the minimum-variance portfolio's mean, Jorion's predictive covariance | §1.3.2 |
  | `lw` | tangency portfolio with the Ledoit-Wolf covariance | no |

  Weights follow the paper's equation (1), `w = x / |1'x|`: the absolute value keeps the direction of the position when the raw weights sum to a negative number. The paper does not test covariance shrinkage; it relies on Jagannathan and Ma's finding that a short-sale constraint on the sample covariance does as well. The shrinkage method is here because this series has a Ledoit-Wolf implementation to test.
- `backtest.ts` — the rolling, out-of-sample evaluation, and turnover as the paper defines it: `sum |w_t - w_{t-1}+|`, where `w+` are last month's weights after they drift with returns. 1/N's turnover comes from drift alone.
- `metrics.ts` — the annualised Sharpe ratio; its 95 per cent interval for iid returns (Lo 2002); the Jobson-Korkie test of the difference from 1/N with Memmel's (2003) correction, the test the paper uses.
- `critical.ts` — Proposition 1 in the paper's three cases (only the means estimated, only the covariance, both), the critical window as the smallest `M` that satisfies it, and the same condition in utility form, `E[U] = (1/gamma)[c1 S*^2 - (c2/2)(S*^2 + N/M)]` with `k = 2 c1 - c2` and `h = c2 N / M`, derived from the moments of the inverse Wishart distribution.
- `sampling.ts`, `experiment.ts` — the paper's simulation setup (section 5.1, after MacKinlay and Pastor 2000). One factor, itself one of the `N` assets, with an annual excess return of 8 per cent and volatility of 16 per cent (both scaled by the chosen Sharpe ratio); the other assets load on it with betas spread evenly over 0.5 to 1.5, no mispricing, and independent idiosyncratic noise with annual volatility drawn from 0.10 to 0.30 (scaled by a chosen average). With no mispricing the tangency portfolio is the factor itself. The paper also draws a random risk-free rate; returns here are excess returns and no strategy uses the rate, so it is not generated. **The universe is nested in N**: betas come from a van der Corput sequence and each asset's volatility and shock stream depend on its index alone, so the `N`-asset universe is the first `N` assets of any larger one.
- `shrinkage.ts`, `sample.ts`, `target.ts` — the Ledoit-Wolf estimator from this series' Ledoit-Wolf (2004) implementation; `linalg.ts`, `random.ts` — the solver, PRNG and Cholesky factorisation from its Markowitz (1952) implementation. Copied in so this repository stands alone.

**Why generated data.** Running the paper's seven data sets would repeat its result; nobody could change the inputs. With the paper's own simulation setup the number of assets, the window, the true Sharpe ratio and the idiosyncratic volatility are parameters, and the true values are known. The paper notes that this setup favours the optimising methods: returns are normal and constant, the assumptions under which those methods are derived.

### What the measurements say

Against the paper's Table 6 (12,000 months out of sample, monthly Sharpe, 10 assets, window 120): 1/N 0.1433 (paper 0.1356), mean-variance −0.0076 (−0.0019), Bayes-Stein −0.0064 (−0.0021), minimum variance 0.1234 (0.1113); with 25 assets minimum variance 0.0839 (0.0804).

Ten assets, idiosyncratic volatility 0.20, Sharpe 0.5 (1/N's true Sharpe is 0.47, average correlation 0.42), window 120 months, 480 months out of sample (`pnpm example:backtest`):

| | 1/N | mean-variance | min. variance | shrinkage | Bayes-Stein |
| --- | --- | --- | --- | --- | --- |
| Sharpe | 0.36 | −0.05 | 0.23 | −0.01 | −0.05 |
| p vs 1/N | — | 0.06 | 0.19 | 0.08 | 0.06 |

- With three assets minimum variance is significantly ahead of 1/N (0.39 against 0.22, p = 0.03); in this universe its true Sharpe ratio is 0.50 against 1/N's 0.41, the paper's point that small `N` favours optimisation. With 50 assets and a 60-month window every estimation-based method falls behind. With a 60-month window mean-variance and Bayes-Stein are significantly behind. With 360 months no difference is significant.
- With idiosyncratic volatility at 0.75 (the paper's footnote 23) 1/N's true Sharpe ratio falls to 0.28 and the critical window for 10 assets from 3,713 to 753 months; mean-variance catches up with 1/N and minimum variance moves ahead, not significantly over 480 months.
- **Mean-variance returns have fat tails.** When the sum of the raw weights nears zero the normalised positions explode: in the default setting the largest weight is 1.9 times capital in a typical month, above 10 in 38 of 480 months and 657 at the extreme. A short series can miss those months. Averaged over six seeds with 480 months each (`pnpm example:assets`), mean-variance stays near 0.1 for every `N` from 5 to 40, as in the paper's Table 6, and minimum variance falls from 0.51 to 0.21. Shrinkage is ahead of sample mean-variance in 9 of 18 cases with 20 or more assets: correcting the covariance does little when the loss comes from the means.
- **The critical window** (`pnpm example:critical`). Panel B of the paper's Figure 1 is the only one with exact values in its text: 270, 530 and 1,060 months for 25, 50 and 100 assets; this implementation gives 270, 534 and 1,061. The other five panels' bounds hold. For the US calibration it gives 3,239 months at 25 assets and 6,470 at 50, of which 3,087 and 6,173 remain if only the means are estimated, and 152 and 294 if only the covariance is.

## What is deliberately left out

- **Eleven of the paper's fourteen methods** (1/N is its benchmark, not one of the fourteen): the diffuse-prior and multi-prior portfolios, which the paper itself does not report; the data-and-model Bayesian portfolio; the value-weighted market; MacKinlay and Pastor's missing-factor model; the four short-sale-constrained versions; and the two mixtures. The constrained versions are the ones that come closest to 1/N in the paper.
- **The paper's seven real data sets**; see "Why generated data".
- **Transaction costs.** Turnover is measured, not priced; the paper also reports the return needed to match 1/N at 50 basis points per trade.
- **The certainty-equivalent measure out of sample**; it appears only inside the critical window.

## Verification

- **No look-ahead.** The repository's basic guarantee. Property-based: replace everything after period `k` with a different series, and every out-of-sample return before `k` is unchanged. A second test catches a window that includes its own period: double the returns of period `k` and that period's out-of-sample return doubles exactly. The first test alone missed that mistake; a deliberate mutation showed it.
- **1/N** holds `1/N` in every window, and its turnover equals a hand computation of price drift.
- **The Sharpe ratio** is right on a known series; the **95 per cent interval covers** the true value in 95 per cent of 2,000 simulations, to within 1.5 points.
- **The difference test** gives `z = 0` for identical series and rejects about 5 per cent of the time when two independent series share a Sharpe ratio.
- **The critical window** reproduces panel B of the paper's Figure 1 to within 1 per cent and the bounds the text gives for panels A and C–F; the three cases show that the means carry most of the window. The utility form matches a Monte Carlo of the same policy to within three of its standard errors, and Proposition 1 and the utility form agree to 12 digits.
- **Weights** have `|sum| = 1` for every strategy, property-based, and keep their direction when the raw sum is negative; Bayes-Stein shrinks visibly in short windows and hardly at all in long ones.
- **The universe** is the paper's: the factor has 16 per cent volatility and the requested Sharpe ratio, betas lie in [0.5, 1.5], idiosyncratic volatilities in [0.10, 0.30], means are proportional to beta, the tangency portfolio's Sharpe ratio equals the factor's, and the universe is nested in `N`.

The first version of this repository was written without access to the paper's full text and calibrated the critical window to the abstract alone; this version follows the paper.

```
pnpm install
pnpm test                 # 16 tests
pnpm typecheck
pnpm lint
pnpm example:backtest
pnpm example:critical
pnpm example:assets       # a few minutes
```

Source comments cite this project's own requirement and plan documents by number, in Turkish; those are not part of this repository.

The interactive version, where the number of assets, the window, the sample length, the true Sharpe ratio and the idiosyncratic volatility can be dragged, is at
[berkgunberk.me/en/work/quant-papers/demiguel-2009](https://berkgunberk.me/en/work/quant-papers/demiguel-2009).
