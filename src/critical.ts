/**
 * PRD 12 §2, §3.2 — kritik orneklem uzunlugu.
 *
 * Ornek tabanli ortalama-varyans politikasi `ŵ = Σ̂⁻¹μ̂ / γ` (μ̂ ve Σ̂ M
 * donemlik pencereden; Σ̂ bolen M) bir sonraki donemde
 *   U(w) = wᵀμ − (γ/2) wᵀΣw
 * faydasini aliyor. Beklenen deger kapali formda (Kan ve Zhou 2007'nin
 * kurulumu; normal getiriler):
 *
 *   E[U(ŵ)] = (1/γ) [c₁ θ² − (c₂/2)(θ² + N/M)]
 *   c₁ = M / (M − N − 2)
 *   c₂ = M² (M − 2) / ((M − N − 1)(M − N − 2)(M − N − 4))
 *
 * θ² = μᵀΣ⁻¹μ, teget portfoyun Sharpe oraninin karesi. Turetme: μ̂ ile Σ̂
 * bagimsiz; E[Σ̂⁻¹] = c₁Σ⁻¹ ve E[Σ̂⁻¹ΣΣ̂⁻¹] = c₂Σ⁻¹ (ters Wishart momentleri),
 * E[μ̂ᵀΣ⁻¹μ̂] = θ² + N/M. Ifade bu dosyadan bagimsiz bir Monte Carlo ile
 * dogrulaniyor (test ve dogrulama artefakti).
 *
 * 1/N'in kesinlik esdegeri, optimal kaldiracla: `S_ew² / (2γ)`. Iki taraf da
 * 1/γ ile olceklendigi icin karsilastirma γ'dan bagimsiz (plan 12 D5).
 *
 * Kritik M, `E[U(ŵ)] ≥ S_ew²/(2γ)` olan en kucuk M. M buyudukce kosul
 * yaklasik `M > N / (θ² − S_ew²)`'ye iniyor; θ ≤ S_ew ise hic saglanmiyor.
 */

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

/**
 * En kucuk tamsayi M; θ ≤ S_ew ise `Infinity`. Kosul M'de tek yonlu
 * degisiyor (buyuk M'de artan); once ust sinir ikiye katlanarak bulunuyor,
 * sonra ikiye bolme.
 */
export function criticalWindow(theta: number, equalSharpe: number, assets: number): number {
  if (theta <= equalSharpe) return Number.POSITIVE_INFINITY;
  const target = ceqEqualWeight(equalSharpe);
  const holds = (m: number) => expectedCeqMeanVariance(theta * theta, assets, m) >= target;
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
