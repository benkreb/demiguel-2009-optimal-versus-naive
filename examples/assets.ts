/**
 * As the number of assets grows. The universe is nested in N and the shocks
 * are shared, so only the number of assets changes between rows. Window 120
 * months, 240 months out of sample.
 */
import { STRATEGY_IDS, lastOf, runAssetSweep } from '../src/index';

for (const seed of [2009, 1, 2]) {
  const result = lastOf(
    runAssetSweep({ correlation: 0.3, sharpe: 0.6, window: 120, periods: 360, ids: STRATEGY_IDS, seed, sizes: [5, 10, 20, 30, 40] }),
  );
  console.log(`seed ${String(seed)}: annual out-of-sample Sharpe`);
  console.log(['N', ...STRATEGY_IDS].map((c) => c.padStart(8)).join(''));
  for (const p of result.points) {
    console.log([String(p.assets), ...p.summaries.map((s) => s.sharpe.toFixed(2))].map((c) => c.padStart(8)).join(''));
  }
  console.log();
}
