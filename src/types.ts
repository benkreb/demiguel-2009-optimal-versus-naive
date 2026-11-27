/**
 * PRD 12 §4 — DeMiguel, Garlappi & Uppal (2009) hesap katmaninin ortak
 * tipleri.
 *
 * SAF TypeScript; React, DOM ve worker kablolamasi yok. Is bittiginde bu
 * klasor repo'ya kopyalanacak (PRD 03 §9). Getiriler AYLIK ve risksiz faizin
 * ustundeki fazla getiri; Sharpe oranlari aylik hesaplanip yilliga
 * cevriliyor (×√12).
 */

export type Matrix = readonly (readonly number[])[];

export interface UniverseParams {
  /** Varlik sayisi N. */
  assets: number;
  /** Butun ciftler arasindaki korelasyon. */
  correlation: number;
  /** Teget portfoyun gercek Sharpe orani, YILLIK. */
  sharpe: number;
  seed: number;
}

export interface Universe {
  params: UniverseParams;
  /** Aylik fazla getiriler μ. */
  means: number[];
  covariance: number[][];
  /** Teget portfoyun aylik Sharpe orani θ = √(μᵀΣ⁻¹μ). */
  tangencySharpe: number;
  /** 1/N portfoyunun aylik Sharpe orani. */
  equalSharpe: number;
}

/**
 * PRD 12 §4.1 — strateji arayuzu. YALNIZCA gecmis pencereyi aliyor:
 * `window[k]` pencerenin k. donemindeki getiri vektoru. Tam seriye erisimi
 * yok; gelecek veriyi goremez. Agirliklarin toplami 1; tanimsizsa `null`.
 */
export type Strategy = (window: Matrix) => number[] | null;

export type StrategyId = 'ew' | 'mv' | 'min' | 'lw' | 'bs';

export interface StrategyResult {
  id: StrategyId;
  /** Ornek disi aylik getiriler, sirayla. */
  returns: number[];
  /** Ortalama turnover: donem basina Σ|w_t − w_{t−1}⁺|. */
  turnover: number;
  /** Strateji tanimsiz donduyse kac pencerede. */
  failures: number;
}

export interface SharpeEstimate {
  /** Yillik Sharpe orani. */
  sharpe: number;
  /** %95 guven araligi, yillik (Lo 2002, iid). */
  low: number;
  high: number;
}

export interface Comparison {
  /** 1/N'e gore fark testi (Jobson-Korkie, Memmel duzeltmesi). */
  z: number;
  /** Iki yonlu p degeri. */
  p: number;
}
