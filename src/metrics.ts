import type { Comparison, SharpeEstimate } from './types';

/**
 * PRD 12 §2 — ornek disi Sharpe orani, guven araligi ve 1/N ile fark testi.
 *
 * Sharpe aylik getirilerden: `SR = μ̂ / σ̂` (fazla getiri, σ̂ bolen n − 1),
 * yilliga ×√12.
 *
 * Guven araligi Lo (2002), getiriler iid iken: `se(SR) ≈ √((1 + SR²/2) / n)`.
 * Kapsama orani testte olculuyor (PRD §5 dorduncu).
 *
 * Fark testi makalenin kullandigi Jobson-Korkie, Memmel (2003) duzeltmesiyle:
 *   z = (σₙμᵢ − σᵢμₙ) / √θ
 * (Istatistik Sharpe farkinin kendisi degil, onun σᵢσₙ ile carpilmis hali;
 * ilk uygulama farki dogrudan θ'ya bolmustu ve her p degeri 0 cikti.)
 *   θ = (1/T)[2σᵢ²σₙ² − 2σᵢσₙσᵢₙ + ½μᵢ²σₙ² + ½μₙ²σᵢ² − (μᵢμₙ / σᵢσₙ) σᵢₙ²]
 * Bayrak cubuklarin degil FARKIN anlamli olup olmadigi; sayfanin "1/N daha
 * iyi" degil "ayirt edilemiyor" ayrimi buna dayaniyor (PRD §6.1).
 */

const Z95 = 1.959963984540054;

function moments(series: readonly number[]): { mean: number; sd: number } {
  const n = series.length;
  const mean = series.reduce((sum, value) => sum + value, 0) / n;
  const variance = series.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (n - 1);
  return { mean, sd: Math.sqrt(variance) };
}

/** Aylik Sharpe orani. */
export function monthlySharpe(series: readonly number[]): number {
  const { mean, sd } = moments(series);
  return sd === 0 ? 0 : mean / sd;
}

export function sharpeEstimate(series: readonly number[]): SharpeEstimate {
  const n = series.length;
  const sr = monthlySharpe(series);
  const se = Math.sqrt((1 + (sr * sr) / 2) / n);
  const annual = Math.sqrt(12);
  return { sharpe: sr * annual, low: (sr - Z95 * se) * annual, high: (sr + Z95 * se) * annual };
}

/** Standart normal dagilimin kumulatif fonksiyonu (Abramowitz-Stegun 7.1.26, |hata| < 1,5·10⁻⁷). */
export function normalCdf(x: number): number {
  const t = 1 / (1 + 0.3275911 * (Math.abs(x) / Math.SQRT2));
  const poly =
    t *
    (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const erf = 1 - poly * Math.exp(-(x * x) / 2);
  return x >= 0 ? (1 + erf) / 2 : (1 - erf) / 2;
}

export function compareSharpe(series: readonly number[], benchmark: readonly number[]): Comparison {
  const t = Math.min(series.length, benchmark.length);
  const a = moments(series.slice(0, t));
  const b = moments(benchmark.slice(0, t));
  let cov = 0;
  for (let k = 0; k < t; k += 1)
    cov += ((series[k] ?? 0) - a.mean) * ((benchmark[k] ?? 0) - b.mean);
  cov /= t - 1;
  const theta =
    (2 * a.sd ** 2 * b.sd ** 2 -
      2 * a.sd * b.sd * cov +
      0.5 * a.mean ** 2 * b.sd ** 2 +
      0.5 * b.mean ** 2 * a.sd ** 2 -
      ((a.mean * b.mean) / (a.sd * b.sd)) * cov ** 2) /
    t;
  const diff = b.sd * a.mean - a.sd * b.mean;
  const z = theta <= 0 ? 0 : diff / Math.sqrt(theta);
  return { z, p: 2 * (1 - normalCdf(Math.abs(z))) };
}
