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
  meanVariance,
  monthlySharpe,
  proposition1,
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
 *   6. Her stratejinin agirlik toplaminin mutlak degeri 1 (makalenin (1).
 *      denklemi; PRD "toplam 1" diyor, plan 12 D10).
 */

const universe = (assets: number, seed = 7) =>
  buildUniverse({ assets, idiosyncratic: 0.2, sharpe: 0.5, seed });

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
  it('beklenen kesinlik esdegeri Monte Carlo ile ayni (uc standart hata icinde)', () => {
    // Sabit %2 tolerans istatistiksel degildi: Σ̂⁻¹'in kuyrugu kalin ve evren
    // degisince sapma %2,6'ya cikti. Simdi Monte Carlo'nun kendi standart hatasi.
    const u = buildUniverse({ assets: 4, idiosyncratic: 0.2, sharpe: 0.8, seed: 1 });
    const theta2 = u.tangencySharpe ** 2;
    const window = 30;
    let total = 0;
    let squares = 0;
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
      const utility = wm - wsw / 2;
      total += utility;
      squares += utility * utility;
    }
    const formula = expectedCeqMeanVariance(theta2, 4, window);
    const mean = total / reps;
    const se = Math.sqrt((squares / reps - mean * mean) / reps);
    expect(Math.abs(mean - formula)).toBeLessThan(3 * se);
    // Standart hata anlamli bir test birakacak kadar kucuk.
    expect(se / Math.abs(formula)).toBeLessThan(0.03);
  });

  it('makalenin Figur 1 metnindeki sayilar (s. 1939–1941), aylik Sharpe', () => {
    // Panel B, metindeki tek kesin sayilar: 270, 530, 1060 ay.
    for (const [assets, months] of [
      [25, 270],
      [50, 530],
      [100, 1060],
    ] as const) {
      expect(Math.abs(criticalWindow(0.4, 0.1, assets) / months - 1)).toBeLessThan(0.01);
    }
    // Obur paneller "en az" ya da "yaklasik".
    expect(criticalWindow(0.4, 0.2, 25)).toBeGreaterThan(200);
    expect(Math.abs(criticalWindow(0.4, 0.2, 50) / 600 - 1)).toBeLessThan(0.1);
    expect(criticalWindow(0.4, 0.2, 100)).toBeGreaterThan(1200);
    expect(Math.abs(criticalWindow(0.2, 0.1, 25) / 1000 - 1)).toBeLessThan(0.1);
    expect(Math.abs(criticalWindow(0.2, 0.1, 50) / 2000 - 1)).toBeLessThan(0.1);
    expect(criticalWindow(0.2, 0.05, 50)).toBeGreaterThan(1500);
    // Panel E, ABD kalibrasyonu; ozetteki sayilar.
    expect(criticalWindow(0.15, 0.12, 25)).toBeGreaterThan(3000);
    expect(criticalWindow(0.15, 0.12, 50)).toBeGreaterThan(6000);
    expect(criticalWindow(0.15, 0.08, 25)).toBeGreaterThan(1600);
    expect(criticalWindow(0.15, 0.08, 50)).toBeGreaterThan(3200);
  });

  it('Onerme 1 ile fayda bicimi ayni kosul; μ kritik pencerenin cogunu tasiyor', () => {
    for (const [assets, window] of [
      [5, 40],
      [25, 300],
      [50, 2000],
    ] as const) {
      const theta2 = 0.15 ** 2;
      const equal2 = 0.12 ** 2;
      const viaUtility = 2 * (expectedCeqMeanVariance(theta2, assets, window) - equal2 / 2);
      expect(proposition1(theta2, equal2, assets, window)).toBeCloseTo(viaUtility, 12);
    }
    // Makale s. 1939: "a large part of the effect of estimation error is
    // attributable to estimation of the mean".
    const both = criticalWindow(0.15, 0.12, 25);
    expect(criticalWindow(0.15, 0.12, 25, 'mean') / both).toBeGreaterThan(0.9);
    expect(criticalWindow(0.15, 0.12, 25, 'covariance') / both).toBeLessThan(0.1);
  });

  it('1/N tegetle ayni Sharpe’i tasiyorsa hicbir pencere yetmiyor', () => {
    expect(criticalWindow(0.1, 0.1, 10)).toBe(Number.POSITIVE_INFINITY);
  });
});

describe('§5 altinci — agirlik toplami ve evren', () => {
  it('her stratejinin agirlik toplaminin mutlak degeri 1 (property)', () => {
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
            expect(Math.abs(w.reduce((a, b) => a + b, 0))).toBeCloseTo(1, 9);
          }
        },
      ),
      { numRuns: 60 },
    );
  });

  it('toplam negatifken pozisyonlarin yonu korunuyor (makalenin (1). denklemi)', () => {
    // Iki ilisiksiz varlik, ornek ortalamalari negatif: Σ̂⁻¹μ̂'nin iki bileseni de
    // negatif. Isaretli toplama bolmek ikisini pozitife cevirirdi.
    const window = [
      [-0.02, -0.01],
      [-0.04, -0.03],
      [0, -0.02],
      [-0.02, 0],
    ];
    const w = meanVariance(window) ?? [];
    expect(w[0]).toBeLessThan(0);
    expect(w[1]).toBeLessThan(0);
    expect(w.reduce((a, b) => a + b, 0)).toBeCloseTo(-1, 12);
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

  it('evren makalenin §5.1i: faktor varlik 0, β 0,5–1,5, idiyosenkratik 0,10–0,30', () => {
    const u = buildUniverse({ assets: 40, idiosyncratic: 0.2, sharpe: 0.5, seed: 3 });
    const annual = Math.sqrt(12);
    const factorVar = (u.covariance[0]?.[0] ?? 0) * 12;
    expect(Math.sqrt(factorVar)).toBeCloseTo(0.16, 12);
    expect((u.means[0] ?? 0) * 12).toBeCloseTo(0.08, 12);
    for (let i = 1; i < 40; i += 1) {
      const beta = (u.covariance[0]?.[i] ?? 0) / (u.covariance[0]?.[0] ?? 1);
      expect(beta).toBeGreaterThanOrEqual(0.5);
      expect(beta).toBeLessThan(1.5);
      // α = 0: beklenen getiri β ile orantili.
      expect(u.means[i]).toBeCloseTo(beta * (u.means[0] ?? 0), 14);
      const idio = Math.sqrt(((u.covariance[i]?.[i] ?? 0) - beta * beta * (u.covariance[0]?.[0] ?? 0)) * 12);
      expect(idio).toBeGreaterThanOrEqual(0.1 - 1e-12);
      expect(idio).toBeLessThanOrEqual(0.3 + 1e-12);
    }
    // α = 0 oldugu icin teget portfoy faktorun kendisi.
    const x = solve(u.covariance, u.means) ?? [];
    expect(Math.sqrt(x.reduce((s, v, i) => s + v * (u.means[i] ?? 0), 0)) * annual).toBeCloseTo(
      0.5,
      10,
    );
    expect(u.tangencySharpe * annual).toBeCloseTo(0.5, 12);
    expect(u.equalSharpe).toBeLessThan(u.tangencySharpe);
  });

  it('evren N’de ic ice', () => {
    const small = buildUniverse({ assets: 4, idiosyncratic: 0.3, sharpe: 0.7, seed: 3 });
    const large = buildUniverse({ assets: 9, idiosyncratic: 0.3, sharpe: 0.7, seed: 3 });
    for (let i = 0; i < 4; i += 1) {
      expect(large.means[i]).toBe(small.means[i]);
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
