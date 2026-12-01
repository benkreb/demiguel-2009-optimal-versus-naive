/**
 * As the number of assets grows. The universe is nested in N and the shocks
 * are shared, so only the number of assets changes between columns. Window
 * 120 months, 480 months out of sample, averaged over six seeds: a single
 * short series can be lucky, because mean-variance returns have fat tails
 * (when the sum of the raw weights nears zero the normalised positions
 * explode). Takes a few minutes.
 */
import { STRATEGY_IDS, lastOf, runAssetSweep } from '../src/index';

const sizes = [5, 10, 20, 30, 40];
const seeds = [2009, 2010, 2011, 2012, 2013, 2014];
const sum = Object.fromEntries(STRATEGY_IDS.map((id) => [id, sizes.map(() => 0)])) as Record<string, number[]>;
let shrinkageAhead = 0;
let cases = 0;
for (const seed of seeds) {
  const result = lastOf(
    runAssetSweep({ idiosyncratic: 0.2, sharpe: 0.5, window: 120, periods: 600, ids: STRATEGY_IDS, seed, sizes }),
  );
  result.points.forEach((p, k) => {
    for (const s of p.summaries) (sum[s.id] as number[])[k] = ((sum[s.id] as number[])[k] ?? 0) + s.sharpe / seeds.length;
    if (p.assets >= 20) {
      cases += 1;
      const mv = p.summaries.find((s) => s.id === 'mv')?.sharpe ?? 0;
      const lw = p.summaries.find((s) => s.id === 'lw')?.sharpe ?? 0;
      if (lw > mv) shrinkageAhead += 1;
    }
  });
}
console.log('annual out-of-sample Sharpe, mean of six seeds');
console.log(['', ...sizes.map((n) => `N ${String(n)}`)].map((c) => c.padStart(8)).join(''));
for (const id of STRATEGY_IDS) {
  console.log([id, ...(sum[id] ?? []).map((v) => v.toFixed(2))].map((c) => c.padStart(8)).join(''));
}
console.log(`\nshrinkage ahead of sample mean-variance for N >= 20: ${String(shrinkageAhead)} of ${String(cases)}`);
