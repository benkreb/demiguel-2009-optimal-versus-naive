/**
 * The critical estimation window: the smallest M for which the expected
 * certainty equivalent of sample mean-variance reaches that of 1/N. The
 * paper's own Sharpe values were not available; the gap is calibrated so
 * that 25 assets need 3,000 months, the figure in the paper's abstract, and
 * 50 assets are an independent check against its "about 6,000".
 */
import { buildUniverse, criticalWindow } from '../src/index';

const equal = 0.4 / Math.sqrt(12);
const tangency = 0.5148774831345239 / Math.sqrt(12);
console.log('Calibrated to the abstract (1/N 0.40, tangency 0.515, annual)');
for (const n of [5, 10, 25, 50, 100]) {
  const m = criticalWindow(tangency, equal, n);
  console.log(`  N = ${String(n).padStart(3)}: ${String(m).padStart(6)} months, ${(m / 12).toFixed(0)} years`);
}
console.log('\nThe generated universe (tangency Sharpe 0.6, correlation 0.3)');
for (const n of [5, 10, 25, 50, 100]) {
  const u = buildUniverse({ assets: n, correlation: 0.3, sharpe: 0.6, seed: 2009 });
  const m = criticalWindow(u.tangencySharpe, u.equalSharpe, n);
  console.log(
    `  N = ${String(n).padStart(3)}: 1/N Sharpe ${(u.equalSharpe * Math.sqrt(12)).toFixed(2)}, ${String(m).padStart(6)} months, ${(m / 12).toFixed(0)} years`,
  );
}
