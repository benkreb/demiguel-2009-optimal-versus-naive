import { STRATEGIES } from './strategies';
import type { Matrix, StrategyId, StrategyResult } from './types';

/**
 * PRD 12 §2, §4.1 — kayan pencereyle ornek disi degerlendirme.
 *
 * t = M, M+1, ..., T−1 icin: strateji `returns[t−M .. t)` penceresini
 * gorur ve agirlik uretir; `returns[t]` ile gerceklesen getiri kaydedilir.
 * Pencere bir KOPYA: strateji `returns`'e ve t'ye erisemez. Look-ahead
 * yoklugu testle sabitleniyor (§5 birincil).
 *
 * Turnover makaledeki gibi: `Σⱼ |w_{j,t} − w_{j,t−1}⁺|`; `w⁺` bir onceki
 * donemin agirliklarinin getiriyle surukelenmis hali. 1/N'in turnover'i
 * yalnizca bu suruklenmeden geliyor.
 *
 * Generator: her `chunk` pencerede o ana kadarki sonucu veriyor; worker
 * kademeli gosteriyor.
 */
export interface BacktestProgress {
  results: StrategyResult[];
  completed: number;
  total: number;
}

export function* runBacktest(
  returns: Matrix,
  window: number,
  ids: readonly StrategyId[],
  chunk = 24,
): Generator<BacktestProgress> {
  const periods = returns.length;
  const total = Math.max(0, periods - window);
  const state = ids.map((id) => ({
    id,
    returns: [] as number[],
    turnoverSum: 0,
    turnoverCount: 0,
    failures: 0,
    previous: null as number[] | null,
  }));
  const snapshot = (completed: number): BacktestProgress => ({
    results: state.map((s) => ({
      id: s.id,
      returns: [...s.returns],
      turnover: s.turnoverCount === 0 ? 0 : s.turnoverSum / s.turnoverCount,
      failures: s.failures,
    })),
    completed,
    total,
  });

  yield snapshot(0);
  for (let t = window; t < periods; t += 1) {
    const past = returns.slice(t - window, t).map((row) => [...row]);
    const realised = returns[t] ?? [];
    const last = returns[t - 1] ?? [];
    for (const s of state) {
      // Tanimsiz pencerede onceki agirlik korunuyor ve sayiliyor.
      const fresh = STRATEGIES[s.id](past);
      if (fresh === null) s.failures += 1;
      const weights = fresh ?? s.previous;
      if (weights === null) continue;
      if (s.previous !== null) {
        const prev = s.previous;
        const gross = prev.reduce((sum, w, j) => sum + w * (1 + (last[j] ?? 0)), 0);
        let turnover = 0;
        for (let j = 0; j < weights.length; j += 1) {
          const drifted = ((prev[j] ?? 0) * (1 + (last[j] ?? 0))) / gross;
          turnover += Math.abs((weights[j] ?? 0) - drifted);
        }
        s.turnoverSum += turnover;
        s.turnoverCount += 1;
      }
      s.returns.push(weights.reduce((sum, w, j) => sum + w * (realised[j] ?? 0), 0));
      s.previous = weights;
    }
    const done = t - window + 1;
    if (done % chunk === 0 || done === total) yield snapshot(done);
  }
}

export function lastOf<T>(generator: Generator<T>): T {
  let value: T | undefined;
  for (const item of generator) value = item;
  if (value === undefined) throw new Error('bos generator');
  return value;
}

export type { StrategyId };
