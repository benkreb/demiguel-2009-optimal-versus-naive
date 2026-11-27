import { solve } from './linalg';
import { shrinkage } from './shrinkage';
import type { Matrix, Strategy, StrategyId } from './types';

/**
 * PRD 12 §3.1, §8 — her yontem ailesinden bir temsilci (PRD 00 karar 4):
 *
 *   ew   1/N                                  naif
 *   mv   ornek μ ve Σ ile teget portfoy        ornek tabanli
 *   min  ornek Σ ile en kucuk varyans          μ'yu hic tahmin etmeyen
 *   lw   Ledoit-Wolf Σ ile teget portfoy       shrinkage'li
 *   bs   Bayes-Stein μ ile teget portfoy       prior karisimli
 *
 * PRD "Black-Litterman benzeri bir prior karisimi" diyor. Makalenin o
 * ailedeki yontemi Bayes-Stein (Jorion 1986): ornek ortalamayi en kucuk
 * varyansli portfoyun ortalamasina dogru, verinin belirledigi bir oranla
 * cekiyor. Black-Litterman'in prior'u piyasa agirliklarina dayaniyor ve
 * uretilmis seride piyasa agirligi yok; makalenin kendi temsilcisi
 * kullanildi (plan 12 D3).
 *
 * Teget agirliklari makaledeki gibi GORELI: `Σ⁻¹μ / 1ᵀΣ⁻¹μ`. Sharpe orani
 * kaldiracla degismedigi icin bu, risksiz varlik + teget portfoyla ayni
 * Sharpe'i veriyor.
 *
 * Her fonksiyon YALNIZCA pencereyi gorur (PRD §4.1).
 */

/*
  Ayni pencere bes stratejiye ayni nesne olarak geliyor; ortalama ve
  kovaryans her pencerede bir kez hesaplaniyor. Onbellek pencerenin
  KENDISINE bagli (WeakMap): baska bir pencere ayni sonucu alamaz.
*/
const meanCache = new WeakMap<Matrix, number[]>();
const covarianceCache = new WeakMap<Matrix, number[][]>();

function means(window: Matrix): number[] {
  const cached = meanCache.get(window);
  if (cached !== undefined) return cached;
  const result = rawMeans(window);
  meanCache.set(window, result);
  return result;
}

function covariance(window: Matrix, mu: readonly number[]): number[][] {
  const cached = covarianceCache.get(window);
  if (cached !== undefined) return cached;
  const result = rawCovariance(window, mu);
  covarianceCache.set(window, result);
  return result;
}

function rawMeans(window: Matrix): number[] {
  const n = window[0]?.length ?? 0;
  const m = new Array<number>(n).fill(0);
  for (const row of window)
    for (let i = 0; i < n; i += 1) m[i] = (m[i] ?? 0) + (row[i] ?? 0) / window.length;
  return m;
}

/** Yansiz ornek kovaryans, bolen M − 1. */
function rawCovariance(window: Matrix, mu: readonly number[]): number[][] {
  const n = mu.length;
  const s = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (const row of window) {
    for (let i = 0; i < n; i += 1) {
      const di = (row[i] ?? 0) - (mu[i] ?? 0);
      const si = s[i];
      if (si === undefined) continue;
      for (let j = i; j < n; j += 1)
        si[j] = (si[j] ?? 0) + (di * ((row[j] ?? 0) - (mu[j] ?? 0))) / (window.length - 1);
    }
  }
  for (let i = 0; i < n; i += 1)
    for (let j = 0; j < i; j += 1) {
      const row = s[i];
      if (row !== undefined) row[j] = s[j]?.[i] ?? 0;
    }
  return s;
}

function normalise(x: readonly number[] | null): number[] | null {
  if (x === null) return null;
  const total = x.reduce((sum, value) => sum + value, 0);
  if (!Number.isFinite(total) || Math.abs(total) < 1e-12) return null;
  return x.map((value) => value / total);
}

export const equalWeight: Strategy = (window) => {
  const n = window[0]?.length ?? 0;
  return n === 0 ? null : new Array<number>(n).fill(1 / n);
};

export const meanVariance: Strategy = (window) => {
  const mu = means(window);
  return normalise(solve(covariance(window, mu), mu));
};

export const minimumVariance: Strategy = (window) => {
  const mu = means(window);
  return normalise(
    solve(
      covariance(window, mu),
      mu.map(() => 1),
    ),
  );
};

export const shrunkMeanVariance: Strategy = (window) => {
  const mu = means(window);
  return normalise(solve(shrinkage(window).shrunk, mu));
};

/**
 * Bayes-Stein (Jorion 1986), makaledeki haliyle:
 *   μ_BS = (1 − φ) μ̂ + φ μ_min 1
 *   φ    = (N + 2) / ((N + 2) + M (μ̂ − μ_min 1)ᵀ Σ̃⁻¹ (μ̂ − μ_min 1))
 *   Σ̃    = (M − 1) / (M − N − 2) · Σ̂
 * μ_min en kucuk varyansli portfoyun ornek ortalamasi.
 */
export const bayesStein: Strategy = (window) => {
  const m = window.length;
  const mu = means(window);
  const n = mu.length;
  if (m - n - 2 <= 0) return null;
  const sample = covariance(window, mu);
  const adjusted = sample.map((row) => row.map((value) => (value * (m - 1)) / (m - n - 2)));
  const gmv = solve(
    adjusted,
    mu.map(() => 1),
  );
  if (gmv === null) return null;
  const gmvTotal = gmv.reduce((sum, value) => sum + value, 0);
  const muMin = gmv.reduce((sum, value, i) => sum + value * (mu[i] ?? 0), 0) / gmvTotal;
  const gap = mu.map((value) => value - muMin);
  const solved = solve(adjusted, gap);
  if (solved === null) return null;
  const quad = gap.reduce((sum, value, i) => sum + value * (solved[i] ?? 0), 0);
  const phi = (n + 2) / (n + 2 + m * quad);
  const shrunk = mu.map((value) => (1 - phi) * value + phi * muMin);
  return normalise(solve(adjusted, shrunk));
};

export const STRATEGIES: Record<StrategyId, Strategy> = {
  ew: equalWeight,
  mv: meanVariance,
  min: minimumVariance,
  lw: shrunkMeanVariance,
  bs: bayesStein,
};

export const STRATEGY_IDS: readonly StrategyId[] = ['ew', 'mv', 'min', 'lw', 'bs'];
