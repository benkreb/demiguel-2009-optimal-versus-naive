/**
 * PRD 12 §2, §3.2 — kritik orneklem uzunlugu; makalenin Onerme 1'i.
 *
 * Ornek tabanli ortalama-varyans politikasi `x̂ = Σ̂⁻¹μ̂ / γ` (μ̂ ve Σ̂ M
 * donemlik pencereden; Σ̂ bolen M) bir sonraki donemde
 *   U(x) = xᵀμ − (γ/2) xᵀΣx
 * faydasini aliyor. Getiriler normal; Kan ve Zhou (2007) kurulumu.
 *
 * Makalenin beklenen kayiplari (Ek B, B1–B3, B6), hepsi 1/(2γ) carpaniyla:
 *   μ bilinmiyor, Σ biliniyor:   N / M
 *   μ biliniyor, Σ bilinmiyor:   (1 − k) S*²
 *   ikisi de bilinmiyor:         (1 − k) S*² + h
 *   1/N, optimal kaldiracla:     S*² − S_ew²
 *   k = (M / (M − N − 2)) (2 − M(M − 2) / ((M − N − 1)(M − N − 4)))
 *   h = N M (M − 2) / ((M − N − 1)(M − N − 2)(M − N − 4))
 * S*² = μᵀΣ⁻¹μ teget portfoyun, S_ew² 1/N'in Sharpe oraninin karesi; ikisi de
 * AYLIK. Ortalama-varyansin kaybi 1/N'inkinden kucukse (Onerme 1, (23),
 * (24), (26)):
 *   S*² − S_ew² − N/M > 0,   k S*² − S_ew² > 0,   k S*² − S_ew² − h > 0.
 *
 * Kritik M (makalenin (22). denklemi), kosulu saglayan en kucuk M. Iki taraf
 * da 1/γ ile olceklendigi icin γ'dan bagimsiz (plan 12 D5).
 *
 * Makalenin metninde kesin sayi verdigi tek panel B (S* = 0,40, S_ew = 0,10):
 * 25, 50 ve 100 varlikta 270, 530 ve 1060 ay. Bu dosya 270, 534 ve 1061
 * veriyor; obur panellerin "en az" ve "yaklasik" degerleriyle de tutarli
 * (test, plan 12 §2.2).
 *
 * `expectedCeqMeanVariance` ayni ifadenin fayda bicimi:
 *   E[U(x̂)] = (1/γ) [c₁ S*² − (c₂/2)(S*² + N/M)],  k = 2c₁ − c₂,  h = c₂ N/M
 *   c₁ = M / (M − N − 2),  c₂ = M² (M − 2) / ((M − N − 1)(M − N − 2)(M − N − 4))
 * Ters Wishart momentlerinden turetildi ve dogrulama artefaktinda Monte
 * Carlo ile karsilastiriliyor.
 */

/** Hangi momentin tahmin edildigi; makalenin uc durumu. */
export type Estimated = 'both' | 'mean' | 'covariance';

export function expectedCeqMeanVariance(theta2: number, assets: number, window: number): number {
  const m = window;
  const n = assets;
  if (m - n - 4 <= 0) return Number.NEGATIVE_INFINITY;
  const c1 = m / (m - n - 2);
  const c2 = (m * m * (m - 2)) / ((m - n - 1) * (m - n - 2) * (m - n - 4));
  return c1 * theta2 - (c2 / 2) * (theta2 + n / m);
}

export function ceqEqualWeight(equalSharpe: number): number {
  return (equalSharpe * equalSharpe) / 2;
}

/** Onerme 1'in sol tarafi; pozitifse ortalama-varyans 1/N'den iyi. */
export function proposition1(
  theta2: number,
  equal2: number,
  assets: number,
  window: number,
  estimated: Estimated = 'both',
): number {
  const m = window;
  const n = assets;
  if (estimated === 'mean') return theta2 - equal2 - n / m;
  if (m - n - 4 <= 0) return Number.NEGATIVE_INFINITY;
  const k = (m / (m - n - 2)) * (2 - (m * (m - 2)) / ((m - n - 1) * (m - n - 4)));
  if (estimated === 'covariance') return k * theta2 - equal2;
  const h = (n * m * (m - 2)) / ((m - n - 1) * (m - n - 2) * (m - n - 4));
  return k * theta2 - equal2 - h;
}

/**
 * En kucuk tamsayi M; θ ≤ S_ew ise `Infinity`. Sharpe oranlari AYLIK.
 * Kosul M'de tek yonlu degisiyor (buyuk M'de artan); once ust sinir ikiye
 * katlanarak bulunuyor, sonra ikiye bolme.
 */
export function criticalWindow(
  theta: number,
  equalSharpe: number,
  assets: number,
  estimated: Estimated = 'both',
): number {
  if (theta <= equalSharpe) return Number.POSITIVE_INFINITY;
  const holds = (m: number) =>
    proposition1(theta * theta, equalSharpe * equalSharpe, assets, m, estimated) > 0;
  let low = assets + 5;
  if (holds(low)) return low;
  let high = low * 2;
  while (!holds(high)) {
    high *= 2;
    if (high > 1e9) return Number.POSITIVE_INFINITY;
  }
  while (high - low > 1) {
    const mid = Math.floor((low + high) / 2);
    if (holds(mid)) high = mid;
    else low = mid;
  }
  return high;
}
