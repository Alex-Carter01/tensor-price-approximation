import Mathlib

/-! The rank-two trace inequality used when a group ends. -/

namespace ChainRankTwo

open Finset

lemma psd_two {a b c d e f : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : c ^ 2 ≤ a * b)
    (hd : 0 ≤ d) (he : 0 ≤ e) (hf : f ^ 2 ≤ d * e) : 0 ≤ a * d + b * e + 2 * (c * f) := by
  have h1 : (2 * (c * f)) ^ 2 ≤ (a * d + b * e) ^ 2 := by
    have : c ^ 2 * f ^ 2 ≤ (a * b) * (d * e) :=
      mul_le_mul hc hf (sq_nonneg _) (mul_nonneg ha hb)
    nlinarith [sq_nonneg (a * d - b * e)]
  have h2 := (abs_le.1 (abs_le_of_sq_le_sq h1 (by positivity))).1
  linarith

/-- A nonnegative binary quadratic form has nonnegative diagonal and discriminant condition. -/
lemma form_two {a b c : ℝ} (h : ∀ v w : ℝ, 0 ≤ a * v ^ 2 + b * w ^ 2 + 2 * c * v * w) :
    0 ≤ a ∧ 0 ≤ b ∧ c ^ 2 ≤ a * b := by
  have ha : 0 ≤ a := by simpa using h 1 0
  have hb : 0 ≤ b := by simpa using h 0 1
  refine ⟨ha, hb, ?_⟩
  rcases ha.eq_or_lt with h0 | h0
  · subst h0
    have h1 := h (-(b + 1) * c) (c ^ 2)
    have h2 := h (-c * (b + 1)) 1
    nlinarith [sq_nonneg c, mul_nonneg hb (sq_nonneg c)]
  · have h1 := h (-c) a
    have : 0 ≤ a * (a * b - c ^ 2) := by nlinarith
    nlinarith [nonneg_of_mul_nonneg_right this h0]

lemma scalar_bound {r s o p q u p' q' u' N x : ℝ}
    (hr : 0 ≤ r) (hs : 0 ≤ s) (ho : o ^ 2 ≤ r * s)
    (hr' : 0 ≤ N - r) (hs' : 0 ≤ N - s) (ho' : o ^ 2 ≤ (N - r) * (N - s))
    (hp : 0 ≤ p) (hq : 0 ≤ q) (hu : u ^ 2 ≤ p * q)
    (hp1 : 0 ≤ 1 - p) (hq1 : 0 ≤ 1 - q) (hu1 : u ^ 2 ≤ (1 - p) * (1 - q))
    (hp' : 0 ≤ p') (hq' : 0 ≤ q') (hu' : u' ^ 2 ≤ p' * q')
    (hp1' : 0 ≤ 1 - p') (hq1' : 0 ≤ 1 - q') (hu1' : u' ^ 2 ≤ (1 - p') * (1 - q'))
    (ht : p + q + (p' + q') ≤ 2) (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    (p * r + q * s + 2 * (u * o)) + x * (p' * r + q' * s + 2 * (u' * o))
      ≤ max (r + s) ((1 + x) * N) := by
  have hN : 0 ≤ N := by linarith
  have F1 := psd_two hp1 hq1 (c := -u) (by simpa using hu1) hs' hr' (f := o) (by linarith)
  have F2 := psd_two hp' hq' (c := -u') (by simpa using hu') hr' hs' ho'
  have F3 := psd_two hp hq (c := -u) (by simpa using hu) hr' hs' ho'
  have F4 := psd_two hp1 hq1 (c := -u) (by simpa using hu1) hr hs ho
  have F5 := psd_two hp1' hq1' (c := -u') (by simpa using hu1') hr hs ho
  set P := p * r + q * s + 2 * (u * o) with hP
  set P' := p' * r + q' * s + 2 * (u' * o) with hP'
  set b := p' + q' with hb
  have hb0 : 0 ≤ b := by positivity
  have G1 : P ≤ (r + s) - (r + s - N) * (2 - (p + q)) := by simp only [hP]; nlinarith
  have G2 : P' ≤ N * b := by simp only [hP', hb]; nlinarith
  have G3 : P ≤ N * (p + q) := by simp only [hP]; nlinarith
  have G4 : P ≤ r + s := by simp only [hP]; nlinarith
  have G5 : P' ≤ r + s := by simp only [hP']; nlinarith
  rcases le_total (r + s) N with hK | hK
  · apply le_max_of_le_right
    nlinarith [mul_le_mul_of_nonneg_left (G5.trans hK) hx0]
  · have hxP := mul_le_mul_of_nonneg_left G2 hx0
    rcases le_total b 1 with h1 | h1
    · have h2 : (r + s - N) * b ≤ (r + s - N) * (2 - (p + q)) :=
        mul_le_mul_of_nonneg_left (by linarith) (by linarith)
      have h3 : P + x * P' ≤ (1 - b) * (r + s) + b * ((1 + x) * N) := by nlinarith
      refine h3.trans ?_
      have m1 := mul_le_mul_of_nonneg_left (le_max_left (r + s) ((1 + x) * N))
        (show 0 ≤ 1 - b by linarith)
      have m2 := mul_le_mul_of_nonneg_left (le_max_right (r + s) ((1 + x) * N)) hb0
      nlinarith
    · apply le_max_of_le_right
      have h2 : N * (p + q) ≤ N * (2 - b) := mul_le_mul_of_nonneg_left (by linarith) hN
      nlinarith [mul_nonneg (mul_nonneg hN (show 0 ≤ 1 - x by linarith))
        (show 0 ≤ b - 1 by linarith)]

/-- `C` maps coefficients on (bit, right frame) to coefficients on the left frame, contractively. -/
def IsContr (C : Fin 2 → Bool → Fin 2 → ℝ) : Prop :=
  ∀ h : Bool → Fin 2 → ℝ,
    ∑ a, (∑ t, ∑ b, C a t b * h t b) ^ 2 ≤ ∑ t, ∑ b, h t b ^ 2

/-- `Σ C² ≤ 2`: the contraction lands in two dimensions. -/
lemma IsContr.transpose {C : Fin 2 → Bool → Fin 2 → ℝ} (hC : IsContr C) (a : Fin 2) :
    ∑ t, ∑ b, C a t b ^ 2 ≤ 1 := by
  have h := hC (C a)
  have h1 : (∑ t, ∑ b, C a t b * C a t b) ^ 2 ≤ ∑ a', (∑ t, ∑ b, C a' t b * C a t b) ^ 2 :=
    single_le_sum (f := fun a' => (∑ t, ∑ b, C a' t b * C a t b) ^ 2)
      (fun _ _ => sq_nonneg _) (mem_univ a)
  have h2 : ∑ t, ∑ b, C a t b * C a t b = ∑ t, ∑ b, C a t b ^ 2 := by simp only [sq]
  rw [h2] at h1
  have h3 := h1.trans h
  have h4 : 0 ≤ ∑ t, ∑ b, C a t b ^ 2 := by positivity
  nlinarith

/-- Rank-two trace bound. `u` lists the weighted overlaps before the group's last site.
Either the whole trace survives, or one direction survives in both states of the group. -/
theorem trace_bound {S : Type*} (A : Finset S) (u : S → Fin 2 → ℝ) (N x : ℝ)
    (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (C : Fin 2 → Bool → Fin 2 → ℝ) (hC : IsContr C)
    (hN : ∀ φ : S → ℝ, ∑ s ∈ A, φ s ^ 2 ≤ 1 → ∑ b, (∑ s ∈ A, φ s * u s b) ^ 2 ≤ N) :
    ∑ s ∈ A, ∑ t : Bool, (if t then x else 1) * ∑ a, (∑ b, C a t b * u s b) ^ 2
      ≤ max (∑ s ∈ A, ∑ b, u s b ^ 2) ((1 + x) * N) := by
  have hN0 : 0 ≤ N := by simpa using hN (fun _ => 0) (by simp)
  -- homogeneous version of `hN`
  have hNh : ∀ φ : S → ℝ, ∑ b, (∑ s ∈ A, φ s * u s b) ^ 2 ≤ N * ∑ s ∈ A, φ s ^ 2 := by
    intro φ
    set n := ∑ s ∈ A, φ s ^ 2 with hn
    have hn0 : 0 ≤ n := sum_nonneg fun _ _ => sq_nonneg _
    rcases hn0.eq_or_lt with h | h
    · have hz : ∀ s ∈ A, φ s = 0 := by
        intro s hs
        have := (sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg (φ i))).1 (hn ▸ h.symm) s hs
        simpa using this
      have : ∀ b, ∑ s ∈ A, φ s * u s b = 0 := fun b =>
        sum_eq_zero fun s hs => by rw [hz s hs, zero_mul]
      simp [this, ← h]
    · have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 h
      have h1 := hN (fun s => φ s / Real.sqrt n) (by
        simp only [div_pow, Real.sq_sqrt hn0, ← sum_div]
        rw [← hn, div_self h.ne'])
      have h2 : ∀ b, (∑ s ∈ A, φ s / Real.sqrt n * u s b) ^ 2
          = (∑ s ∈ A, φ s * u s b) ^ 2 / n := by
        intro b
        have : ∑ s ∈ A, φ s / Real.sqrt n * u s b = (∑ s ∈ A, φ s * u s b) / Real.sqrt n := by
          rw [sum_div]; exact sum_congr rfl fun s _ => by ring
        rw [this, div_pow, Real.sq_sqrt hn0]
      simp only [h2, ← sum_div] at h1
      rwa [div_le_iff₀ h] at h1
  -- the Gram matrix
  set r := ∑ s ∈ A, u s 0 ^ 2 with hr
  set s' := ∑ s ∈ A, u s 1 ^ 2 with hs'
  set o := ∑ s ∈ A, u s 0 * u s 1 with ho
  have quad : ∀ v w : ℝ, ∑ s ∈ A, (v * u s 0 + w * u s 1) ^ 2
      = r * v ^ 2 + s' * w ^ 2 + 2 * o * v * w := by
    intro v w
    simp only [hr, hs', ho, sum_mul, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun s _ => by ring
  have low := form_two (a := r) (b := s') (c := o) (fun v w => by
    rw [← quad]; exact sum_nonneg fun _ _ => sq_nonneg _)
  have up := form_two (a := N - r) (b := N - s') (c := -o) (fun v w => by
    have h1 := hNh (fun s => v * u s 0 + w * u s 1)
    rw [quad, Fin.sum_univ_two] at h1
    set Q := r * v ^ 2 + s' * w ^ 2 + 2 * o * v * w with hQ
    have e0 : ∑ s ∈ A, (v * u s 0 + w * u s 1) * u s 0 = v * r + w * o := by
      simp only [hr, ho, mul_sum, ← sum_add_distrib]
      exact sum_congr rfl fun s _ => by ring
    have e1 : ∑ s ∈ A, (v * u s 0 + w * u s 1) * u s 1 = v * o + w * s' := by
      simp only [hs', ho, mul_sum, ← sum_add_distrib]
      exact sum_congr rfl fun s _ => by ring
    rw [e0, e1] at h1
    have hQ0 : 0 ≤ Q := by rw [hQ, ← quad]; exact sum_nonneg fun _ _ => sq_nonneg _
    have h2 : Q ^ 2 ≤ (v ^ 2 + w ^ 2) * (N * Q) := by
      have : Q = v * (v * r + w * o) + w * (v * o + w * s') := by rw [hQ]; ring
      have cs : Q ^ 2 ≤ (v ^ 2 + w ^ 2) * ((v * r + w * o) ^ 2 + (v * o + w * s') ^ 2) := by
        rw [this]
        nlinarith [sq_nonneg (v * (v * o + w * s') - w * (v * r + w * o))]
      exact cs.trans (mul_le_mul_of_nonneg_left h1 (by positivity))
    have h3 : Q ≤ N * (v ^ 2 + w ^ 2) := by
      rcases hQ0.eq_or_lt with h | h
      · rw [← h]; positivity
      · nlinarith
    nlinarith)
  -- the two compressed projectors
  have contr1 : ∀ t : Bool, ∀ v w : ℝ,
      ∑ a, (C a t 0 * v + C a t 1 * w) ^ 2 ≤ v ^ 2 + w ^ 2 := by
    intro t v w
    have h := hC (fun t' b => if t' = t then (if b = 0 then v else w) else 0)
    cases t <;> simpa [Fin.sum_univ_two] using h
  have pquad : ∀ t : Bool, ∀ v w : ℝ, ∑ a, (C a t 0 * v + C a t 1 * w) ^ 2
      = (∑ a, C a t 0 ^ 2) * v ^ 2 + (∑ a, C a t 1 ^ 2) * w ^ 2
        + 2 * (∑ a, C a t 0 * C a t 1) * v * w := by
    intro t v w; simp only [Fin.sum_univ_two]; ring
  have plow : ∀ t : Bool, _ := fun t => form_two (a := ∑ a, C a t 0 ^ 2)
    (b := ∑ a, C a t 1 ^ 2) (c := ∑ a, C a t 0 * C a t 1) (fun v w => by
      rw [← pquad]; exact sum_nonneg fun _ _ => sq_nonneg _)
  have pup : ∀ t : Bool, _ := fun t => form_two (a := 1 - ∑ a, C a t 0 ^ 2)
    (b := 1 - ∑ a, C a t 1 ^ 2) (c := -∑ a, C a t 0 * C a t 1) (fun v w => by
      have h1 := contr1 t v w
      rw [pquad] at h1; nlinarith)
  have tr2 : (∑ a, C a false 0 ^ 2) + (∑ a, C a false 1 ^ 2)
      + ((∑ a, C a true 0 ^ 2) + ∑ a, C a true 1 ^ 2) ≤ 2 := by
    have h0 := hC.transpose 0
    have h1 := hC.transpose 1
    simp only [Fintype.sum_bool, Fin.sum_univ_two] at h0 h1 ⊢
    linarith
  have main := scalar_bound low.1 low.2.1 low.2.2 up.1 up.2.1 (by simpa using up.2.2)
    (plow false).1 (plow false).2.1 (plow false).2.2 (pup false).1 (pup false).2.1
    (by have h := (pup false).2.2; rwa [neg_sq] at h)
    (plow true).1 (plow true).2.1 (plow true).2.2 (pup true).1 (pup true).2.1
    (by have h := (pup true).2.2; rwa [neg_sq] at h) tr2 hx0 hx1
  have lhs : ∑ s ∈ A, ∑ t : Bool, (if t then x else 1) * ∑ a, (∑ b, C a t b * u s b) ^ 2
      = ((∑ a, C a false 0 ^ 2) * r + (∑ a, C a false 1 ^ 2) * s'
          + 2 * ((∑ a, C a false 0 * C a false 1) * o))
        + x * ((∑ a, C a true 0 ^ 2) * r + (∑ a, C a true 1 ^ 2) * s'
          + 2 * ((∑ a, C a true 0 * C a true 1) * o)) := by
    simp only [hr, hs', ho, mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun s _ => ?_
    simp only [Fintype.sum_bool, Fin.sum_univ_two]
    simp; ring
  have rhs : ∑ s ∈ A, ∑ b, u s b ^ 2 = r + s' := by
    simp only [hr, hs', Fin.sum_univ_two, sum_add_distrib]
  rw [lhs, rhs]; exact main

end ChainRankTwo
