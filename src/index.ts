/**
 * PRD 12 §4 — public API.
 *
 * Dogrusal sistem cozucu, PRNG ve Cholesky `markowitz-1952`'den, shrinkage
 * `ledoit-wolf-2004`'ten PAYLASILIYOR (plan 12 D7); o klasorler okunuyor,
 * degistirilmiyor. Repo cikarildiginda kopyalanacak.
 */
export { buildUniverse, drawReturns } from './sampling';
export {
  STRATEGIES,
  STRATEGY_IDS,
  bayesStein,
  equalWeight,
  meanVariance,
  minimumVariance,
  shrunkMeanVariance,
} from './strategies';
export { lastOf, runBacktest, type BacktestProgress } from './backtest';
export { compareSharpe, monthlySharpe, normalCdf, sharpeEstimate } from './metrics';
export {
  ceqEqualWeight,
  criticalWindow,
  expectedCeqMeanVariance,
  proposition1,
  type Estimated,
} from './critical';
export {
  runAssetSweep,
  runExperiment,
  summarise,
  type AssetSweepParams,
  type AssetSweepResult,
  type ExperimentParams,
  type ExperimentResult,
  type Summary,
} from './experiment';
export type {
  Comparison,
  Matrix,
  SharpeEstimate,
  Strategy,
  StrategyId,
  StrategyResult,
  Universe,
  UniverseParams,
} from './types';
