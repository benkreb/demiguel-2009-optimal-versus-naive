/**
 * The out-of-sample comparison.
 *
 * A return series is generated from a known mu and Sigma; each method builds
 * its portfolio from the last M months only and is scored on the next month.
 * Printed per method: annual Sharpe ratio with its 95% interval (Lo 2002),
 * the p-value of the difference from 1/N (Jobson-Korkie with Memmel's
 * correction) and the mean monthly turnover.
 */
import { STRATEGY_IDS, lastOf, runExperiment } from '../src/index';

const base = { assets: 10, correlation: 0.3, sharpe: 0.6, window: 120, periods: 600, seed: 2009 };
const settings = [
  ['default: N 10, window 120, 480 months out of sample', base],
  ['small N: 3 assets', { ...base, assets: 3 }],
  ['large N: 50 assets, window 60', { ...base, assets: 50, window: 60, periods: 540 }],
  ['short window: 60 months', { ...base, window: 60, periods: 540 }],
  ['long window: 360 months', { ...base, window: 360, periods: 840 }],
] as const;

for (const [title, params] of settings) {
  const result = lastOf(runExperiment({ ...params, ids: STRATEGY_IDS }));
  console.log(`${title}  (true Sharpe: tangency ${result.trueTangency.toFixed(2)}, 1/N ${result.trueEqual.toFixed(2)})`);
  console.log(['method', 'Sharpe', '95% interval', 'p vs 1/N', 'turnover'].map((c) => c.padStart(16)).join(''));
  for (const s of result.summaries) {
    console.log(
      [
        s.id,
        s.sharpe.toFixed(2),
        `[${s.low.toFixed(2)}, ${s.high.toFixed(2)}]`,
        s.id === 'ew' ? '-' : s.p.toFixed(2),
        s.turnover.toFixed(2),
      ]
        .map((c) => c.padStart(16))
        .join(''),
    );
  }
  console.log();
}
