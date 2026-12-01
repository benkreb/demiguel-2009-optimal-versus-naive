import { runBacktest } from './backtest';
import { compareSharpe, sharpeEstimate } from './metrics';
import { buildUniverse, drawReturns } from './sampling';
import type { StrategyId, StrategyResult } from './types';

/**
 * PRD 12 §3 — figurlerin deneyleri, worker'a ozet olarak.
 *
 * Ham getiri dizileri yerine her strateji icin ozet gonderiliyor: yillik
 * Sharpe ve %95 araligi, 1/N ile fark testinin p degeri, turnover. Mesaj
 * boyutu N ve donem sayisindan bagimsiz kaliyor.
 */

export interface ExperimentParams {
  assets: number;
  /** Ortalama yillik idiyosenkratik volatilite (makalede 0,20). */
  idiosyncratic: number;
  /** Faktorun, dolayisiyla teget portfoyun gercek yillik Sharpe orani. */
  sharpe: number;
  /** Tahmin penceresi M, ay. */
  window: number;
  /** Toplam donem sayisi T, ay; ornek disi donem T − M. */
  periods: number;
  ids: readonly StrategyId[];
  seed: number;
}

export interface Summary {
  id: StrategyId;
  sharpe: number;
  low: number;
  high: number;
  /** 1/N ile farkin p degeri; 1/N'in kendisinde 1. */
  p: number;
  turnover: number;
  failures: number;
}

export interface ExperimentResult {
  summaries: Summary[];
  /** Gercek evrende teget ve 1/N portfoylerinin yillik Sharpe oranlari. */
  trueTangency: number;
  trueEqual: number;
  /** Evrendeki varlik ciftlerinin ortalama korelasyonu. */
  averageCorrelation: number;
  completed: number;
  total: number;
}

export function summarise(results: readonly StrategyResult[]): Summary[] {
  const benchmark = results.find((r) => r.id === 'ew')?.returns ?? [];
  return results.map((r) => {
    if (r.returns.length < 3) {
      return {
        id: r.id,
        sharpe: Number.NaN,
        low: Number.NaN,
        high: Number.NaN,
        p: Number.NaN,
        turnover: r.turnover,
        failures: r.failures,
      };
    }
    const estimate = sharpeEstimate(r.returns);
    return {
      id: r.id,
      ...estimate,
      p: r.id === 'ew' || benchmark.length < 3 ? 1 : compareSharpe(r.returns, benchmark).p,
      turnover: r.turnover,
      failures: r.failures,
    };
  });
}

export function* runExperiment(params: ExperimentParams): Generator<ExperimentResult> {
  const universe = buildUniverse({
    assets: params.assets,
    idiosyncratic: params.idiosyncratic,
    sharpe: params.sharpe,
    seed: params.seed,
  });
  const returns = drawReturns(universe.means, universe.covariance, params.periods, params.seed);
  const annual = Math.sqrt(12);
  for (const step of runBacktest(returns, params.window, params.ids)) {
    yield {
      summaries: summarise(step.results),
      trueTangency: universe.tangencySharpe * annual,
      trueEqual: universe.equalSharpe * annual,
      averageCorrelation: universe.averageCorrelation,
      completed: step.completed,
      total: step.total,
    };
  }
}

export interface AssetSweepParams extends Omit<ExperimentParams, 'assets'> {
  sizes: readonly number[];
}

export interface AssetSweepResult {
  /** `points[k]`, `sizes[k]` icin ozetler; henuz kosulmadiysa yok. */
  points: { assets: number; summaries: Summary[] }[];
  completed: number;
  total: number;
}

/**
 * PRD 12 §3.3 — N arttikca. Her N icin ayri evren ve seri; pencere
 * `max(M, N + 10)`, ornek disi donem sayisi sabit.
 */
export function* runAssetSweep(params: AssetSweepParams): Generator<AssetSweepResult> {
  const points: AssetSweepResult['points'] = [];
  const total = params.sizes.length;
  yield { points: [], completed: 0, total };
  for (const [index, assets] of params.sizes.entries()) {
    const window = Math.max(params.window, assets + 10);
    let last: ExperimentResult | undefined;
    for (const step of runExperiment({
      ...params,
      assets,
      window,
      periods: window + (params.periods - params.window),
    })) {
      last = step;
    }
    if (last !== undefined) points.push({ assets, summaries: last.summaries });
    yield { points: [...points], completed: index + 1, total };
  }
}
