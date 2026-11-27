import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import { solve } from '../src/linalg';
import { makeNormal, makeRandom } from '../src/random';
import {
  STRATEGIES,
  STRATEGY_IDS,
  bayesStein,
  buildUniverse,
  compareSharpe,
  criticalWindow,
  drawReturns,
  equalWeight,
  expectedCeqMeanVariance,
  lastOf,
  monthlySharpe,
  runBacktest,
  sharpeEstimate,
} from '../src/index';

/**
 * PRD 12 §5 — DOGRULAMA.
 *
 *   1. Look-ahead yok: gelecek veri degisince gecmis kararlar degismiyor.
 *   2. 1/N agirliklari 1/N; turnover'i yalnizca suruklenmeden.
 *   3. Sharpe bilinen seride dogru.
 *   4. Guven araligi kapsama orani nominale yakin.
 *   5. Kritik pencere makalenin sayilariyla uyumlu; ifade Monte Carlo'yla ayni.
 *   6. Her stratejinin agirlik toplami 1.
 */

const universe = (assets: number, seed = 7) =>
  buildUniverse({ assets, correlation: 0.3, sharpe: 0.6, seed });

describe('§5 birincil — look-ahead yok', () => {
  it('k. donemden sonrasi degisince ilk k − M ornek disi getiri ayni (property)', () => {
    fc.assert(
      fc.property(
        fc.integer({ min: 3, max: 8 }),
        fc.integer({ min: 20, max: 40 }),
        fc.integer({ min: 1, max: 30 }),
        fc.integer({ min: 1, max: 1_000_000 }),
        (assets, window, after, seed) => {
          const u = universe(assets);
          const periods = window + 40;
          const original = drawReturns(u.means, u.covariance, periods, seed);
          const k = window + after;
          // k'dan sonrasini tamamen baska bir seriyle degistir.
          const other = drawReturns(u.means, u.covariance, periods, seed + 1);
          const altered = original.map((row, t) => (t >= k ? (other[t] ?? row) : row));
          const a = lastOf(runBacktest(original, window, STRATEGY_IDS));
          const b = lastOf(runBacktest(altered, window, STRATEGY_IDS));
          for (const [index, result] of a.results.entries()) {
            const before = result.returns.slice(0, k - window);
            expect(before).toEqual(b.results[index]?.returns.slice(0, k - window));
            // Degisiklik gercekten bir sey degistiriyor: sonraki getiriler farkli.
            expect(result.returns[k - window]).not.toBe(b.results[index]?.returns[k - window]);
          }
        },
      ),
      { numRuns: 30 },
    );
  });

  it('ayni donemin getirisi de gorulmuyor: k. satir iki katina cikinca yalnizca o donemin getirisi iki katina cikiyor', () => {
    // Yukaridaki test k'dan SONRASINI degistiriyor; pencerenin k. donemi (gerceklesen
    // getiri) icermesini yakalamiyordu. Mutasyon testi bunu buldu (plan 12 §2.7).
    for (const assets of [3, 6]) {
      const u = universe(assets);
      const window = 24;
      const original = drawReturns(u.means, u.covariance, window + 20, 4);
      const k = window + 7;
      const altered = original.map((row, t) => (t === k ? row.map((v) => 2 * v) : row));
      const a = lastOf(runBacktest(original, window, STRATEGY_IDS));
      const b = lastOf(runBacktest(altered, window, STRATEGY_IDS));
      for (const [index, result] of a.results.entries()) {
        const other = b.results[index]?.returns ?? [];
        expect(other.slice(0, k - window)).toEqual(result.returns.slice(0, k - window));
        expect(other[k - window]).toBeCloseTo(2 * (result.returns[k - window] ?? NaN), 14);
      }
    }
  });

  it('strateji pencerenin kendisinden baska bir sey gormuyor: ayni pencere, ayni agirlik', () => {
    const u = universe(5);
    const x = drawReturns(u.means, u.covariance, 80, 3);
    const window = x.slice(10, 70);
    for (const id of STRATEGY_IDS) {
      expect(STRATEGIES[id](window.map((r) => [...r]))).toEqual(
        STRATEGIES[id](window.map((r) => [...r])),
      );
    }
  });
});

describe('§5 ikincil — 1/N', () => {
  it('her pencerede 1/N; turnover suruklenmenin elle hesabina esit', () => {
    const returns = [
      [0.1, 0],
      [0, 0.1],
      [0.05, -0.05],
      [0, 0],
      [0.2, 0.1],
    ];
    const window = 2;
    expect(equalWeight(returns.slice(0, 2))).toEqual([0.5, 0.5]);
    const result = lastOf(runBacktest(returns, window, ['ew'])).results[0];
    // t = 3: onceki agirlik (½, ½), son getiri (0,05; −0,05) → surukleme (0,525; 0,475)
    // t = 4: son getiri (0, 0) → surukleme yok. Ortalama turnover (0,05 + 0) / 2.
    expect(result?.turnover).toBeCloseTo(0.025, 14);
    expect(result?.returns).toEqual([0, 0, 0.15000000000000002]);
  });
});

describe('§5 ucuncu ve dorduncu — Sharpe ve guven araligi', () => {
  it('bilinen seri', () => {
    const series = [0.01, 0.03, -0.01, 0.05];
    // ortalama 0,02; σ (n − 1) = √(0,00080/3)
    const sd = Math.sqrt((0.01 ** 2 + 0.01 ** 2 + 0.03 ** 2 + 0.03 ** 2) / 3);
    expect(monthlySharpe(series)).toBeCloseTo(0.02 / sd, 14);
    const e = sharpeEstimate(series);
    expect(e.sharpe).toBeCloseTo((0.02 / sd) * Math.sqrt(12), 12);
    expect((e.high - e.low) / 2).toBeCloseTo(
      1.959963984540054 * Math.sqrt((1 + (0.02 / sd) ** 2 / 2) / 4) * Math.sqrt(12),
      12,
    );
  });

  it('%95 araligin kapsama orani nominale yakin (2.000 simulasyon)', () => {
    const normal = makeNormal(makeRandom(11));
    const trueMonthly = 0.15;
    let covered = 0;
    const reps = 2000;
    for (let r = 0; r < reps; r += 1) {
      const series = Array.from({ length: 240 }, () => 0.04 * (trueMonthly + normal()));
      const e = sharpeEstimate(series);
      const annual = trueMonthly * Math.sqrt(12);
      if (e.low <= annual && annual <= e.high) covered += 1;
    }
    // Binom standart hatasi √(0,95·0,05/2000) ≈ 0,005.
    expect(Math.abs(covered / reps - 0.95)).toBeLessThan(0.015);
  });

  it('fark testi: ayni seri z = 0; ayni Sharpe iki bagimsiz seride reddetme orani ~%5', () => {
    // Aylik getiri olceginde (σ = 0,04): istatistigin σ ile carpimi atlanirsa z sisiyor.
    const normal = makeNormal(makeRandom(5));
    const series = Array.from({ length: 200 }, () => 0.04 * (0.1 + normal()));
    expect(compareSharpe(series, series).z).toBe(0);
    let rejected = 0;
    for (let r = 0; r < 600; r += 1) {
      const a = Array.from({ length: 240 }, () => 0.04 * (0.1 + normal()));
      const b = Array.from({ length: 240 }, () => 0.04 * (0.1 + normal()));
      if (compareSharpe(a, b).p < 0.05) rejected += 1;
    }
    expect(rejected / 600).toBeGreaterThan(0.02);
    expect(rejected / 600).toBeLessThan(0.09);
  });
});

describe('§5 besinci — kritik pencere', () => {
  it('beklenen kesinlik esdegeri Monte Carlo ile ayni (%2 icinde)', () => {
    const u = buildUniverse({ assets: 4, correlation: 0.3, sharpe: 0.8, seed: 1 });
    const theta2 = u.tangencySharpe ** 2;
    const window = 30;
    let total = 0;
    const reps = 6000;
    for (let r = 0; r < reps; r += 1) {
      const x = drawReturns(u.means, u.covariance, window, 1000 + r);
      const mu = u.means.map((_, i) => x.reduce((s, row) => s + (row[i] ?? 0), 0) / window);
      const s = mu.map((_, i) =>
        mu.map(
          (_, j) =>
            x.reduce(
              (acc, row) => acc + ((row[i] ?? 0) - (mu[i] ?? 0)) * ((row[j] ?? 0) - (mu[j] ?? 0)),
              0,
            ) / window,
        ),
      );
      const w = solve(s, mu) ?? [];
      const wm = w.reduce((acc, v, i) => acc + v * (u.means[i] ?? 0), 0);
      const wsw = w.reduce(
        (acc, v, i) =>
          acc + v * (u.covariance[i] ?? []).reduce((t, c, j) => t + c * (w[j] ?? 0), 0),
        0,
      );
      total += wm - wsw / 2;
    }
    const formula = expectedCeqMeanVariance(theta2, 4, window);
    expect(Math.abs(total / reps / formula - 1)).toBeLessThan(0.02);
  });

  it('makalenin sayilari: 25 varlikta 3.000 ayla kalibre edilince 50 varlikta ~6.000', () => {
    const equal = 0.4 / Math.sqrt(12);
    const tangency = 0.5148774831345239 / Math.sqrt(12);
    expect(criticalWindow(tangency, equal, 25)).toBe(3000);
    // Makale: "yaklasik 6.000 ay". Kalibrasyon yalnizca 25 varliktan; 50 bagimsiz kontrol.
    expect(Math.abs(criticalWindow(tangency, equal, 50) / 6000 - 1)).toBeLessThan(0.02);
  });

  it('1/N tegetle ayni Sharpe’i tasiyorsa hicbir pencere yetmiyor', () => {
    expect(criticalWindow(0.1, 0.1, 10)).toBe(Number.POSITIVE_INFINITY);
  });
});

describe('§5 altinci — agirlik toplami ve evren', () => {
  it('her stratejinin agirliklari toplami 1 (property)', () => {
    fc.assert(
      fc.property(
        fc.integer({ min: 2, max: 10 }),
        fc.integer({ min: 1, max: 1_000_000 }),
        (assets, seed) => {
          const u = universe(assets, seed);
          const window = drawReturns(u.means, u.covariance, assets + 30, seed);
          for (const id of STRATEGY_IDS) {
            const w = STRATEGIES[id](window);
            if (w === null) continue;
            expect(w.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 9);
          }
        },
      ),
      { numRuns: 60 },
    );
  });

  it('Bayes-Stein: pencere uzadikca ornek ortalamaya yaklasiyor', () => {
    const u = universe(5);
    const long = drawReturns(u.means, u.covariance, 6000, 9);
    const short = long.slice(0, 40);
    const sample = STRATEGIES.mv(long) ?? [];
    const bsLong = bayesStein(long) ?? [];
    const bsShort = bayesStein(short) ?? [];
    const gap = (a: readonly number[], b: readonly number[]) =>
      Math.max(...a.map((v, i) => Math.abs(v - (b[i] ?? 0))));
    const shortGap = gap(bsShort, STRATEGIES.mv(short) ?? []);
    // Kisa pencerede cekme gorunur; uzun pencerede neredeyse yok.
    expect(shortGap).toBeGreaterThan(0.01);
    expect(gap(bsLong, sample)).toBeLessThan(shortGap / 5);
  });

  it('evren: teget Sharpe istenen deger; N’de ic ice', () => {
    const small = buildUniverse({ assets: 4, correlation: 0.2, sharpe: 0.7, seed: 3 });
    const large = buildUniverse({ assets: 9, correlation: 0.2, sharpe: 0.7, seed: 3 });
    const x = solve(small.covariance, small.means) ?? [];
    expect(
      Math.sqrt(x.reduce((s, v, i) => s + v * (small.means[i] ?? 0), 0)) * Math.sqrt(12),
    ).toBeCloseTo(0.7, 12);
    for (let i = 0; i < 4; i += 1) {
      for (let j = 0; j < 4; j += 1)
        expect(large.covariance[i]?.[j]).toBe(small.covariance[i]?.[j]);
    }
    const a = drawReturns(small.means, small.covariance, 20, 8);
    const b = drawReturns(large.means, large.covariance, 20, 8);
    for (let t = 0; t < 20; t += 1) {
      for (let i = 0; i < 4; i += 1) {
        expect((a[t]?.[i] ?? 0) - (small.means[i] ?? 0)).toBeCloseTo(
          (b[t]?.[i] ?? 0) - (large.means[i] ?? 0),
          12,
        );
      }
    }
  });
});
