/**
 * The critical estimation window: the smallest M for which sample
 * mean-variance beats 1/N in expected certainty equivalent (Proposition 1).
 * Sharpe ratios are MONTHLY, as in the paper.
 *
 * First the six panels of the paper's Figure 1 against the numbers its text
 * quotes (pp. 1939-1941); panel B is the only one with exact values. Then
 * panel E, the US calibration, split into the paper's three cases. Last, the
 * generated universe.
 */
import { buildUniverse, criticalWindow } from '../src/index';

const panels: [string, number, number, [number, string][]][] = [
  ['A', 0.4, 0.2, [[25, '> 200'], [50, 'about 600'], [100, '> 1,200']]],
  ['B', 0.4, 0.1, [[25, '270'], [50, '530'], [100, '1,060']]],
  ['C', 0.2, 0.1, [[25, 'about 1,000'], [50, 'about 2,000']]],
  ['D', 0.2, 0.05, [[50, '> 1,500']]],
  ['E', 0.15, 0.12, [[25, '> 3,000'], [50, '> 6,000']]],
  ['F', 0.15, 0.08, [[25, '> 1,600'], [50, '> 3,200']]],
];
console.log('The paper\'s Figure 1: months needed, paper / this implementation');
for (const [panel, tangency, equal, quoted] of panels) {
  const cells = quoted.map(([n, q]) => `N ${String(n)}: ${q} / ${String(criticalWindow(tangency, equal, n))}`);
  console.log(`  panel ${panel} (S* ${tangency.toFixed(2)}, S_ew ${equal.toFixed(2)})  ${cells.join('   ')}`);
}

console.log('\nPanel E, US calibration: which input is estimated');
for (const estimated of ['both', 'mean', 'covariance'] as const) {
  const row = [10, 25, 50, 100].map((n) => `N ${String(n)}: ${String(criticalWindow(0.15, 0.12, n, estimated)).padStart(6)}`);
  console.log(`  ${estimated.padEnd(10)} ${row.join('  ')}`);
}

console.log('\nThe generated universe (tangency Sharpe 0.5 a year)');
for (const idiosyncratic of [0.2, 0.75]) {
  for (const n of [3, 10, 25, 50]) {
    const u = buildUniverse({ assets: n, idiosyncratic, sharpe: 0.5, seed: 2009 });
    const m = criticalWindow(u.tangencySharpe, u.equalSharpe, n);
    console.log(
      `  idiosyncratic ${idiosyncratic.toFixed(2)}, N = ${String(n).padStart(3)}: 1/N Sharpe ${(u.equalSharpe * Math.sqrt(12)).toFixed(2)}, ${String(m).padStart(6)} months, ${(m / 12).toFixed(0)} years`,
    );
  }
}
