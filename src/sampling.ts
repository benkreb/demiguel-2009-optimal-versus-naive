import { cholesky, makeNormal, makeRandom } from './random';
import type { Matrix, Universe, UniverseParams } from './types';

/**
 * PRD 12 §3.1 — bilinen gercek μ ve Σ. Kurulum makalenin §5.1'i (MacKinlay
 * ve Pastor 2000'deki gibi), plan 12 D11:
 *
 *   - Tek faktor (K = 1); faktor portfoyu N varliktan BIRI (varlik 0).
 *     Yillik fazla getirisinin oynakligi %16; ortalamasi `sharpe × 0,16`
 *     (makalede %8, yani Sharpe 0,5).
 *   - Geri kalan N − 1 varlik `Rᵢ = βᵢ R_f + εᵢ`; α = 0.
 *   - β'lar 0,5 ile 1,5 arasina esit yayilmis.
 *   - εᵢ bagimsiz; yillik oynakliklar [0,5a; 1,5a] araligindan, a ortalama
 *     idiyosenkratik volatilite (makalede a = 0,20, yani [0,10; 0,30]).
 *
 * α = 0 oldugu icin teget portfoy faktorun kendisi; gercek teget Sharpe
 * tam olarak faktorun Sharpe'i. 1/N faktoru β ortalamasiyla tasiyor ama
 * idiyosenkratik gurultuyu de; N buyudukce gurultu azaliyor ve 1/N tegete
 * yaklasiyor. Idiyosenkratik volatilite yukseldikce 1/N ile teget arasindaki
 * fark aciliyor; makalenin dipnot 23'u optimizasyonun ancak orada (%75)
 * 1/N'i gectigini soyluyor.
 *
 * Makale risksiz faizi de rastgele uretiyor (ortalama %2, oynaklik %2).
 * Burada butun getiriler zaten risksiz faizin USTUNDEKI fazla getiri;
 * stratejilerin hicbiri faizi kullanmiyor, uretilmedi.
 *
 * EVREN N'DE IC ICE (plan 12 §2.4). β'lar van der Corput dizisinden: her
 * on ek [0,5; 1,5)'e esit yayiliyor ve varlik i'nin β'si N'ye bagli degil.
 * Oynakliklar tohumlu akistan varlik sirasiyla. N varlikli evren, daha buyuk
 * evrenin ilk N varligi; Figur 3'te N degistikce yalnizca varlik sayisi
 * degisiyor.
 */
const FACTOR_VOL = 0.16;

/** van der Corput dizisinin i. elemani, [0, 1). */
function vanDerCorput(i: number): number {
  let x = 0;
  let f = 0.5;
  for (let k = i; k > 0; k = Math.floor(k / 2)) {
    x += f * (k % 2);
    f /= 2;
  }
  return x;
}

export function buildUniverse(params: UniverseParams): Universe {
  const { assets, idiosyncratic, sharpe, seed } = params;
  if (!Number.isInteger(assets) || assets < 2) {
    throw new Error(`buildUniverse: varlik sayisi en az 2 olmali (${String(assets)})`);
  }
  if (!(idiosyncratic > 0)) {
    throw new Error('buildUniverse: idiyosenkratik volatilite pozitif olmali');
  }
  const random = makeRandom(seed);
  const idio = Array.from({ length: assets }, (_, i) => {
    const u = random();
    return i === 0 ? 0 : (idiosyncratic * (0.5 + u)) / Math.sqrt(12);
  });
  const betas = Array.from({ length: assets }, (_, i) => (i === 0 ? 1 : 0.5 + vanDerCorput(i)));
  const factorVol = FACTOR_VOL / Math.sqrt(12);
  const factorMean = (sharpe * FACTOR_VOL) / 12;
  const covariance = betas.map((bi, i) =>
    betas.map((bj, j) => bi * bj * factorVol * factorVol + (i === j ? (idio[i] ?? 0) ** 2 : 0)),
  );
  const means = betas.map((beta) => beta * factorMean);

  const n = assets;
  const ewMean = means.reduce((sum, value) => sum + value, 0) / n;
  let ewVariance = 0;
  for (const row of covariance) for (const value of row) ewVariance += value / (n * n);
  let correlationSum = 0;
  for (let i = 0; i < n; i += 1)
    for (let j = i + 1; j < n; j += 1)
      correlationSum +=
        (covariance[i]?.[j] ?? 0) /
        Math.sqrt((covariance[i]?.[i] ?? 1) * (covariance[j]?.[j] ?? 1));

  return {
    params,
    means,
    covariance,
    tangencySharpe: sharpe / Math.sqrt(12),
    equalSharpe: ewMean / Math.sqrt(ewVariance),
    averageCorrelation: correlationSum / ((n * (n - 1)) / 2),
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
