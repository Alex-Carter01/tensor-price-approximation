import ChainRankTwo.Coherent

/-! The induction along the chain. -/

namespace ChainRankTwo

open Finset

variable {ι : Type*} [DecidableEq ι]

lemma mu_nonneg (x : ι → ℝ) (hx : ∀ e, 0 ≤ x e) : ∀ (n : ℕ) (g : Fin n → ι) (O D : Finset ι),
    0 ≤ mu x n g O D := by
  intro n
  induction n with
  | zero => intros; simp [mu]
  | succ n ih =>
    intro g O D
    unfold mu
    have := hx (g 0)
    split_ifs
    · exact ih _ _ _
    · exact ih _ _ _
    · exact le_max_of_le_left (ih _ _ _)
    · exact ih _ _ _
    · exact mul_nonneg (by linarith) (ih _ _ _)

/-- Weighted squared overlap of a frame with a coherent family. -/
def Q (x : ι → ℝ) {n : ℕ} (f : Fin 2 → Tensor n) (O : Finset ι) (y : Finset ι → Tensor n) : ℝ :=
  ∑ s ∈ O.powerset, (∏ e ∈ s, x e) * ∑ a, dot (f a) (y s) ^ 2

lemma dot_step {n : ℕ} {f : Fin 2 → Tensor (n + 1)} {f' : Fin 2 → Tensor n}
    {C : Fin 2 → Bool → Fin 2 → ℝ}
    (h : ∀ a t q, f a (Fin.cons t q) = ∑ b, C a t b * f' b q) (a : Fin 2) (y : Tensor (n + 1)) :
    dot (f a) y = ∑ t, ∑ b, C a t b * dot (f' b) (fun q => y (Fin.cons t q)) := by
  rw [dot, sum_cons]
  refine sum_congr rfl fun t _ => ?_
  simp only [h, dot, sum_mul, mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

lemma dot_smul' {Z : Type*} [Fintype Z] (f y : Z → ℝ) (c : ℝ) :
    dot f (fun z => c * y z) = c * dot f y := by
  simp only [dot, mul_sum]; exact sum_congr rfl fun _ _ => by ring

lemma dot_zero' {Z : Type*} [Fintype Z] (f : Z → ℝ) : dot f (fun _ => 0) = 0 := by simp [dot]

theorem sweep (x : ι → ℝ) (hx0 : ∀ e, 0 ≤ x e) (hx1 : ∀ e, x e ≤ 1) :
    ∀ (n : ℕ) (g : Fin n → ι) (O D : Finset ι) (f : Fin 2 → Tensor n) (y : Finset ι → Tensor n),
      Good n f → (∀ e ∈ O, Live g e) → Disjoint D O → Coh x n g O D y →
      Q x f O y ≤ mu x n g O D := by
  intro n
  induction n with
  | zero =>
    intro g O D f y hf hl _ hy
    have hO : O = ∅ := eq_empty_of_forall_notMem fun e he => by
      obtain ⟨i, _⟩ := hl e he; exact i.elim0
    subst hO
    have h1 := hf default
    have h2 := hy default
    have e : ∀ a, dot (f a) (y ∅) = f a default * y ∅ default := fun a => by
      rw [dot, Fintype.sum_eq_single default fun z hz => absurd (Subsingleton.elim z _) hz]
    simp only [Q, powerset_empty, sum_singleton, prod_empty, one_mul, mu, e, mul_pow, ← sum_mul]
    have h0 : 0 ≤ ∑ a, f a default ^ 2 := by positivity
    nlinarith [sq_nonneg (y ∅ default)]
  | succ n ih =>
    intro g O D f y hf hl hd hy
    obtain ⟨f', hf', C, hC, hstep⟩ := hf
    have w0 : ∀ s : Finset ι, 0 ≤ ∏ e ∈ s, x e := fun s => prod_nonneg fun e _ => hx0 e
    have drop : ∀ {f}, f ≠ g 0 → Live g f → Live (Fin.tail g) f := by
      rintro f hf ⟨i, hi⟩
      rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨j, rfl⟩
      · exact absurd hi.symm hf
      · exact ⟨j, hi⟩
    have le1 : ∀ v : Tensor (n + 1), ∑ a, dot (f a) v ^ 2
        ≤ ∑ t, ∑ b, dot (f' b) (fun q => v (Fin.cons t q)) ^ 2 := by
      intro v
      simp only [dot_step hstep]
      exact hC fun t b => dot (f' b) (fun q => v (Fin.cons t q))
    have ps : ∀ {s}, s ∈ O.powerset → s ⊆ O := fun h => mem_powerset.1 h
    by_cases hD : g 0 ∈ D
    · simp only [Coh, hD, ite_true] at hy
      obtain ⟨y', l, hl1, hy', he⟩ := hy
      have hn : ∀ e ∈ O, e ≠ g 0 := fun e h h' => disjoint_left.1 hd hD (h' ▸ h)
      have hmu : mu x (n + 1) g O D = mu x n (Fin.tail g) O D := by simp [mu, hD]
      rw [hmu]
      have m0 := mu_nonneg x hx0 n (Fin.tail g) O D
      calc Q x f O y ≤ ∑ t, l t ^ 2 * Q x f' O (y' t) := by
            simp only [Q, mul_sum (s := O.powerset)]
            rw [sum_comm]
            refine sum_le_sum fun s hs => ?_
            refine (mul_le_mul_of_nonneg_left (le1 (y s)) (w0 s)).trans (le_of_eq ?_)
            rw [mul_sum]
            refine sum_congr rfl fun t _ => ?_
            simp only [he s (ps hs), dot_smul', mul_pow, ← mul_sum]; ring
        _ ≤ ∑ t, l t ^ 2 * mu x n (Fin.tail g) O D := sum_le_sum fun t _ =>
            mul_le_mul_of_nonneg_left (ih _ O D f' (y' t) hf'
              (fun e h => drop (hn e h) (hl e h)) hd (hy' t)) (sq_nonneg _)
        _ ≤ _ := by rw [← sum_mul]; nlinarith
    by_cases hO : g 0 ∈ O
    · simp only [Coh, hD, hO, ite_true, ite_false] at hy
      by_cases hL : Live (Fin.tail g) (g 0)
      · rw [ite_eq_left hL] at hy
        obtain ⟨y', hy', he⟩ := hy
        have hmu : mu x (n + 1) g O D = mu x n (Fin.tail g) O D := by simp [mu, hD, hO, hL]
        rw [hmu]
        refine le_trans (sum_le_sum fun s hs => mul_le_mul_of_nonneg_left ?_ (w0 s))
          (ih _ O D f' y' hf' (fun e h => by
            by_cases h' : e = g 0
            · exact h' ▸ hL
            · exact drop h' (hl e h)) hd hy')
        refine (le1 (y s)).trans (le_of_eq ?_)
        simp only [he s (ps hs)]
        by_cases h : g 0 ∈ s <;> simp [h, dot_zero']
      · rw [ite_eq_right hL] at hy
        obtain ⟨y', hy', he⟩ := hy
        set O' := O.erase (g 0) with hO'
        have hmu : mu x (n + 1) g O D = max (mu x n (Fin.tail g) O' D)
            ((1 + x (g 0)) * mu x n (Fin.tail g) ∅ (D ∪ O')) := by
          simp only [mu, hD, hO, ite_true, ite_false]; rw [ite_eq_right hL]
        have hl' : ∀ e ∈ O', Live (Fin.tail g) e := fun e h =>
          drop (ne_of_mem_erase h) (hl e (mem_of_mem_erase h))
        have hd' : Disjoint D O' := hd.mono_right (erase_subset _ _)
        have n0 : g 0 ∉ O' := notMem_erase _ _
        let u : Finset ι → Fin 2 → ℝ := fun s b => √(∏ e ∈ s, x e) * dot (f' b) (y' s)
        have tb := trace_bound O'.powerset u (mu x n (Fin.tail g) ∅ (D ∪ O')) (x (g 0))
          (hx0 _) (hx1 _) C hC (by
            intro φ hφ
            have hc : Coh x n (Fin.tail g) (∅ ∪ O') D y' := by rwa [empty_union]
            have h1 := Coh.superpose x n (Fin.tail g) ∅ O' D y'
              (fun s => φ s * √(∏ e ∈ s, x e)) (by simpa using hl') (disjoint_empty_left _)
              (by rwa [empty_union]) hc (by
                refine (sum_le_sum fun s _ => ?_).trans hφ
                rw [mul_pow, Real.sq_sqrt (w0 s)]
                have : ∏ e ∈ s, x e ≤ 1 := Finset.prod_induction _ (fun r => 0 ≤ r ∧ r ≤ 1)
                  (fun a b ha hb => ⟨mul_nonneg ha.1 hb.1, mul_le_one₀ ha.2 hb.1 hb.2⟩)
                  ⟨zero_le_one, le_rfl⟩ (fun e _ => ⟨hx0 e, hx1 e⟩) |>.2
                nlinarith [sq_nonneg (φ s)])
            have h2 := ih _ ∅ (D ∪ O') f' _ hf' (by simp) (disjoint_empty_right _) h1
            simp only [Q, powerset_empty, sum_singleton, prod_empty, one_mul, empty_union] at h2
            refine le_trans (le_of_eq (sum_congr rfl fun b _ => ?_)) h2
            congr 1
            simp only [dot, u, mul_sum]
            rw [sum_comm]
            exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring)
        rw [hmu]
        refine le_trans (le_of_eq ?_) (tb.trans (max_le_max ?_ le_rfl))
        · have split : Q x f O y = ∑ s ∈ O'.powerset, ((∏ e ∈ s, x e) * ∑ a, dot (f a) (y s) ^ 2
              + (∏ e ∈ insert (g 0) s, x e) * ∑ a, dot (f a) (y (insert (g 0) s)) ^ 2) := by
            rw [sum_add_distrib, ← sum_powerset_insert n0
              (fun s => (∏ e ∈ s, x e) * ∑ a, dot (f a) (y s) ^ 2), hO', insert_erase hO]; rfl
          rw [split]
          refine sum_congr rfl fun s hs => ?_
          have hsO' : s ⊆ O' := mem_powerset.1 hs
          have hsO : s ⊆ O := hsO'.trans (erase_subset _ _)
          have h0 : g 0 ∉ s := fun h => n0 (hsO' h)
          have ef : ∀ a, dot (f a) (y s) = ∑ b, C a false b * dot (f' b) (y' s) := by
            intro a
            rw [dot_step hstep, Fintype.sum_bool]
            simp only [he s hsO, h0, erase_eq_of_notMem h0]
            simp [dot_zero']
          have et : ∀ a, dot (f a) (y (insert (g 0) s))
              = ∑ b, C a true b * dot (f' b) (y' s) := by
            intro a
            rw [dot_step hstep, Fintype.sum_bool]
            simp only [he _ (insert_subset hO hsO), mem_insert_self, erase_insert h0]
            simp [dot_zero']
          have pull : ∀ t, ∑ a, (∑ b, C a t b * u s b) ^ 2
              = (∏ e ∈ s, x e) * ∑ a, (∑ b, C a t b * dot (f' b) (y' s)) ^ 2 := by
            intro t
            rw [mul_sum]
            refine sum_congr rfl fun a _ => ?_
            have : ∑ b, C a t b * u s b
                = √(∏ e ∈ s, x e) * ∑ b, C a t b * dot (f' b) (y' s) := by
              rw [mul_sum]; exact sum_congr rfl fun _ _ => by simp only [u]; ring
            rw [this, mul_pow, Real.sq_sqrt (w0 s)]
          simp only [ef, et, pull, Fintype.sum_bool, prod_insert h0]
          simp only [ite_true, Bool.false_eq_true, ite_false]
          ring
        · refine le_trans (le_of_eq ?_) (ih _ O' D f' y' hf' hl' hd' hy')
          refine sum_congr rfl fun s _ => ?_
          rw [mul_sum]
          exact sum_congr rfl fun b _ => by
            simp only [u]; rw [mul_pow, Real.sq_sqrt (w0 s)]
    · simp only [Coh, hD, hO, ite_false] at hy
      have hn : ∀ e ∈ O, e ≠ g 0 := fun e h h' => hO (h' ▸ h)
      have sx : √(x (g 0)) ^ 2 = x (g 0) := Real.sq_sqrt (hx0 _)
      by_cases hL : Live (Fin.tail g) (g 0)
      · rw [ite_eq_left hL] at hy
        obtain ⟨y', hy', he⟩ := hy
        have hmu : mu x (n + 1) g O D = mu x n (Fin.tail g) (insert (g 0) O) D := by
          simp [mu, hD, hO, hL]
        rw [hmu]
        refine le_trans ?_ (ih _ (insert (g 0) O) D f' y' hf' (fun e h => by
            rcases mem_insert.1 h with rfl | h
            · exact hL
            · exact drop (hn e h) (hl e h)) (disjoint_insert_right.2 ⟨hD, hd⟩) hy')
        unfold Q
        rw [sum_powerset_insert hO, ← sum_add_distrib]
        refine sum_le_sum fun s hs => ?_
        have h0 : g 0 ∉ s := fun h => hO (ps hs h)
        refine (mul_le_mul_of_nonneg_left (le1 (y s)) (w0 s)).trans (le_of_eq ?_)
        rw [prod_insert h0, Fintype.sum_bool]
        simp only [he s (ps hs), ite_true, Bool.false_eq_true, ite_false, dot_smul', mul_pow, sx,
          ← mul_sum]
        ring
      · rw [ite_eq_right hL] at hy
        obtain ⟨y', hy', he⟩ := hy
        have hmu : mu x (n + 1) g O D = (1 + x (g 0)) * mu x n (Fin.tail g) O D := by
          simp only [mu, hD, hO, ite_false]; rw [ite_eq_right hL]
        rw [hmu]
        refine le_trans ?_ (mul_le_mul_of_nonneg_left (ih _ O D f' y' hf'
          (fun e h => drop (hn e h) (hl e h)) hd hy') (by linarith [hx0 (g 0)]))
        unfold Q
        rw [mul_sum]
        refine sum_le_sum fun s hs => ?_
        refine (mul_le_mul_of_nonneg_left (le1 (y s)) (w0 s)).trans (le_of_eq ?_)
        rw [Fintype.sum_bool]
        simp only [he s (ps hs), ite_true, Bool.false_eq_true, ite_false, dot_smul', mul_pow, sx,
          ← mul_sum]
        ring

end ChainRankTwo
