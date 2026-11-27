# Optimal Versus Naive Diversification — DeMiguel, Garlappi & Uppal (2009)

Victor DeMiguel, Lorenzo Garlappi and Raman Uppal, "Optimal Versus Naive Diversification: How Inefficient Is the 1/N Portfolio Strategy?", _The Review of Financial Studies_ 22(5), May 2009, pp. 1915–1953.
[doi:10.1093/rfs/hhm075](https://doi.org/10.1093/rfs/hhm075)

**The finding is not that 1/N is better. It is that no optimised method beats 1/N by a statistically significant margin.** Every bar in this repository's comparison carries a confidence interval and a p-value against 1/N for that reason. Some methods fall significantly behind 1/N; none gets significantly ahead.

## What the paper says

Mean-variance optimisation is optimal if its inputs are known. They are not, and the paper asks whether all the machinery built to cope with that — Bayesian adjustments, shrinkage, constraints, minimum variance — does better than doing nothing: holding `1/N` of each asset. It evaluates fourteen methods out of sample with a rolling window: each method sees only the last `M` months, builds a portfolio, and is scored on the month that follows. None of them consistently beats 1/N in Sharpe ratio, certainty-equivalent return or turnover.

It also explains why, analytically. The sample mean-variance policy loses, in expectation, more to estimation error than it gains over 1/N in theory, unless the estimation window is very long. Calibrated to US equities, the window needed is about 3,000 months for 25 assets and about 6,000 for 50. The paper's point is not that optimisation is wrong. It is that the data it needs, centuries of returns with constant means, does not exist.

## What is implemented

All of it in TypeScript, with no runtime dependencies.

- `strategies.ts` — one representative per family, behind a single interface: **a strategy receives only the past window** and returns weights that sum to one.

  | id | method | family |
  | --- | --- | --- |
  | `ew` | 1/N | naive |
  | `mv` | tangency portfolio from the sample mean and covariance | sample-based |
  | `min` | minimum variance from the sample covariance | ignores the means |
  | `lw` | tangency portfolio with the Ledoit-Wolf covariance | shrinkage |
  | `bs` | tangency portfolio with Bayes-Stein means (Jorion 1986) | prior mixture |

  Tangency weights are relative, `Sigma^-1 mu / 1'Sigma^-1 mu`, as in the paper. The paper's other methods are variants of these families (short-sale-constrained versions, other priors, combinations with 1/N or the minimum-variance portfolio) and are not implemented. The shrinkage representative uses this series' Ledoit-Wolf estimator.
- `backtest.ts` — the rolling, out-of-sample evaluation, and turnover as the paper defines it: `sum |w_t - w_{t-1}+|`, where `w+` are last month's weights after they drift with returns. 1/N's turnover comes from drift alone.
- `metrics.ts` — the annualised Sharpe ratio; its 95 per cent interval for iid returns (Lo 2002); the Jobson-Korkie test of the difference from 1/N with Memmel's (2003) correction, the test the paper uses.
- `critical.ts` — the critical window. The expected certainty equivalent of the sample mean-variance policy `w = Sigma_hat^-1 mu_hat / gamma`, with both inputs estimated from `M` periods, follows from the moments of the inverse Wishart distribution:

  ```
  E[U] = (1/gamma) [ c1 theta^2 - (c2/2)(theta^2 + N/M) ]
  c1 = M / (M - N - 2)
  c2 = M^2 (M - 2) / ((M - N - 1)(M - N - 2)(M - N - 4))
  ```

  `theta` is the Sharpe ratio of the tangency portfolio. 1/N, levered optimally, has `S_ew^2 / (2 gamma)`. The critical window is the smallest `M` for which the first reaches the second; `gamma` drops out.
- `sampling.ts`, `experiment.ts` — the data and the experiments. Volatilities 15–35 per cent a year, one correlation for all pairs, means proportional to volatility with a seeded tilt, scaled to a chosen tangency Sharpe ratio. **The universe is nested in N**: asset `i`'s traits and its shock stream depend on `i` alone, so the `N`-asset universe is the first `N` assets of any larger one. A sweep over `N` then changes nothing but the number of assets.
- `shrinkage.ts`, `sample.ts`, `target.ts` — the Ledoit-Wolf estimator from this series' Ledoit-Wolf (2004) implementation; `linalg.ts`, `random.ts` — the solver, PRNG and Cholesky factorisation from its Markowitz (1952) implementation. Copied in so this repository stands alone.

**Why generated data.** Running the paper's seven data sets would repeat its result; nobody could change the inputs. With a known `mu` and `Sigma`, the number of assets, the window and the true Sharpe ratio are parameters, and the true values are known, so the gap between what the methods achieve and what was achievable is visible.

### What the measurements say

Ten assets, correlation 0.3, tangency Sharpe 0.6 (1/N's true Sharpe is then 0.52), window 120 months, 480 months out of sample:

| | 1/N | mean-variance | min. variance | shrinkage | Bayes-Stein |
| --- | --- | --- | --- | --- | --- |
| Sharpe | 0.30 | −0.41 | 0.34 | 0.18 | −0.36 |
| p vs 1/N | — | 0.00 | 0.64 | 0.58 | 0.00 |
| turnover | 0.04 | 9.82 | 0.07 | 3.47 | 4.52 |

- With three assets every method is close and no difference is significant. With 50 assets and a 60-month window every estimation-based method falls behind 1/N, though not significantly, and turnover runs to the hundreds.
- With a 360-month window the gap closes; mean-variance ends slightly above 1/N, not significantly.
- Across `N` from 5 to 40, 1/N stays flat while the estimation-based methods decay. With 20 or more assets the shrinkage version beats the sample version in 11 of 12 cases over three seeds; with few assets there is no consistent order.
- **The critical window.** The paper's own Sharpe values could not be obtained (its full text was not reachable), so the gap between the tangency and 1/N Sharpe ratios was calibrated to the abstract: 3,000 months for 25 assets. The same expression then gives **5,993 months for 50 assets**; the paper says about 6,000. The result hardly depends on the assumed 1/N Sharpe ratio: for large `M` the condition is close to `M > N / (theta^2 - S_ew^2)`.

## What is deliberately left out

- **The rest of the paper's fourteen methods**; each family has its representative here.
- **The paper's seven real data sets**; see "Why generated data".
- **Transaction costs.** Turnover is measured, not priced.
- **Short-sale constraints, factor models.**

## Verification

- **No look-ahead.** The repository's basic guarantee. Property-based: replace everything after period `k` with a different series, and every out-of-sample return before `k` is unchanged. A second test catches a window that includes its own period: double the returns of period `k` and that period's out-of-sample return doubles exactly, the weights staying the same. The first test alone missed that mistake; a deliberate mutation showed it.
- **1/N** holds `1/N` in every window, and its turnover equals a hand computation of price drift.
- **The Sharpe ratio** is right on a known series; the **95 per cent interval covers** the true value in 95 per cent of 2,000 simulations, to within 1.5 points.
- **The difference test** gives `z = 0` for identical series and rejects about 5 per cent of the time when two independent series share a Sharpe ratio. An earlier version used the plain difference of Sharpe ratios as the numerator and returned `p = 0` for everything; the test series now use monthly-scale volatility, where the two forms differ.
- **The critical-window expression** matches a Monte Carlo of the same policy to within 2 per cent; with 80,000 samples the gap is below 1 per cent in four settings, all within two standard errors. Calibrated at 25 assets, it gives 6,000 months at 50 to within 2 per cent.
- **Weights sum to one** for every strategy, property-based; Bayes-Stein shrinks visibly in short windows and hardly at all in long ones; the universe hits its Sharpe ratio and is nested in `N`.

Every check was confirmed to fail when the code it protects is broken on purpose: twelve deliberate mutations, twelve failures.

```
pnpm install
pnpm test                 # 13 tests
pnpm typecheck
pnpm lint
pnpm example:backtest
pnpm example:critical
pnpm example:assets
```

Source comments cite this project's own requirement and plan documents by number, in Turkish; those are not part of this repository.

The interactive version, where the number of assets, the window, the sample length, the true Sharpe ratio and the correlation can be dragged, is at
[berkgunberk.me/en/work/quant-papers/demiguel-2009](https://berkgunberk.me/en/work/quant-papers/demiguel-2009).
