import { solve } from './linalg';
import { cholesky, makeNormal, makeRandom } from './random';
import type { Matrix, Universe, UniverseParams } from './types';

/**
 * PRD 12 §3.1 — bilinen gercek μ ve Σ, ve ondan uretilen getiri serisi.
 *
 * Her varligin yillik volatilitesi %15–35 araliginda, butun ciftler arasinda
 * ayni korelasyon. Beklenen getiri volatiliteyle orantili, tohumdan gelen
 * bir sapmayla: `μᵢ ∝ σᵢ (1 + 0,5 zᵢ)`, `zᵢ ∈ [−1, 1]`. Olcek, teget
 * portfoyun yillik Sharpe orani istenen degere esit olacak sekilde.
 *
 * Sapma olmasaydi teget portfoy her varliga ayni riski veren portfoy olurdu
 * ve 1/N'e cok yakin dururdu; karsilastirma bir sey olcmezdi.
 *
 * EVREN N'DE IC ICE (plan 12 §2.4). Varlik i'nin volatilitesi ve sapmasi
 * i'ye bagli, N'ye degil; seri de her varligin kendi tohumlu akisindan. N
 * varlikli evren, daha buyuk evrenin ilk N varligi; Cholesky'nin onde gelen
 * blogu da ayni. Figur 3'te N degistikce yalnizca varlik sayisi degisiyor,
 * sans degil. Ilk surumde her N ayri bir evren ve seriydi ve 1/N'in kendi
 * Sharpe'i N'ye gore 0,08 ile 0,81 arasinda ziplayordu.
 */
export function buildUniverse(params: UniverseParams): Universe {
  const { assets, correlation, sharpe, seed } = params;
  if (!Number.isInteger(assets) || assets < 2) {
    throw new Error(`buildUniverse: varlik sayisi en az 2 olmali (${String(assets)})`);
  }
  if (correlation < 0 || correlation >= 1) {
    throw new Error('buildUniverse: korelasyon [0, 1) araliginda olmali');
  }
  const random = makeRandom(seed);
  const traits = Array.from({ length: assets }, () => ({ u: random(), v: random() }));
  const vols = traits.map(({ u }) => (0.15 + 0.2 * u) / Math.sqrt(12));
  const covariance = vols.map((si, i) =>
    vols.map((sj, j) => (i === j ? 1 : correlation) * si * sj),
  );
  const raw = vols.map((sigma, i) => sigma * (1 + 0.5 * (2 * (traits[i]?.v ?? 0.5) - 1)));
  const solved = solve(covariance, raw);
  if (solved === null) throw new Error('buildUniverse: Σ tekil');
  const theta = Math.sqrt(raw.reduce((sum, value, i) => sum + value * (solved[i] ?? 0), 0));
  const scale = sharpe / Math.sqrt(12) / theta;
  const means = raw.map((value) => value * scale);

  const n = assets;
  const ewMean = means.reduce((sum, value) => sum + value, 0) / n;
  let ewVariance = 0;
  for (const row of covariance) for (const value of row) ewVariance += value / (n * n);

  return {
    params,
    means,
    covariance,
    tangencySharpe: sharpe / Math.sqrt(12),
    equalSharpe: ewMean / Math.sqrt(ewVariance),
  };
}

/**
 * Cok degiskenli normal getiri serisi; `T` satir. Her varligin soku kendi
 * tohumlu akisindan (`seed + 7919·i`): serinin ilk N sutunu N'den bagimsiz.
 * `Math.random` yok.
 */
export function drawReturns(
  means: readonly number[],
  covariance: Matrix,
  periods: number,
  seed: number,
): number[][] {
  const lower = cholesky(covariance);
  if (lower === null) throw new Error('drawReturns: Σ pozitif tanimli degil');
  const n = means.length;
  const shocks = Array.from({ length: n }, (_, i) => {
    const normal = makeNormal(makeRandom(seed + 7919 * (i + 1)));
    return Array.from({ length: periods }, () => normal());
  });
  return Array.from({ length: periods }, (_, t) =>
    Array.from({ length: n }, (_, i) => {
      let total = means[i] ?? 0;
      const li = lower[i];
      for (let k = 0; k <= i; k += 1) total += (li?.[k] ?? 0) * (shocks[k]?.[t] ?? 0);
      return total;
    }),
  );
}
