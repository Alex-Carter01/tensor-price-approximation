import ChainRankTwo.Frame
import ChainRankTwo.Weight

/-! Families of coherent vectors, and moving groups from "open" to "given up". -/

namespace ChainRankTwo

open Finset

variable {ι : Type*} [DecidableEq ι]

/-- `Coh x n g O D y`: `y s` is the target's tail once the open groups `O` are fixed to the
bit pattern `s ⊆ O`, with arbitrary contractive amplitudes on the sites of `D`. -/
def Coh (x : ι → ℝ) : (n : ℕ) → (Fin n → ι) → Finset ι → Finset ι → (Finset ι → Tensor n) → Prop
  | 0, _, _, _, y => ∀ q, y ∅ q ^ 2 ≤ 1
  | n + 1, g, O, D, y =>
    if g 0 ∈ D then
      ∃ (y' : Bool → Finset ι → Tensor n) (l : Bool → ℝ), ∑ t, l t ^ 2 ≤ 1 ∧
        (∀ t, Coh x n (Fin.tail g) O D (y' t)) ∧
        ∀ s ⊆ O, ∀ t q, y s (Fin.cons t q) = l t * y' t s q
    else if g 0 ∈ O then
      if Live (Fin.tail g) (g 0) then
        ∃ y', Coh x n (Fin.tail g) O D y' ∧
          ∀ s ⊆ O, ∀ t q, y s (Fin.cons t q) = if (g 0 ∈ s ↔ t = true) then y' s q else 0
      else
        ∃ y', Coh x n (Fin.tail g) (O.erase (g 0)) D y' ∧
          ∀ s ⊆ O, ∀ t q, y s (Fin.cons t q)
            = if (g 0 ∈ s ↔ t = true) then y' (s.erase (g 0)) q else 0
    else
      if Live (Fin.tail g) (g 0) then
        ∃ y', Coh x n (Fin.tail g) (insert (g 0) O) D y' ∧
          ∀ s ⊆ O, ∀ t q, y s (Fin.cons t q)
            = if t then √(x (g 0)) * y' (insert (g 0) s) q else y' s q
      else
        ∃ y', Coh x n (Fin.tail g) O D y' ∧
          ∀ s ⊆ O, ∀ t q, y s (Fin.cons t q) = (if t then √(x (g 0)) else 1) * y' s q

/-- Only live groups of `D` matter. -/
lemma Coh.congr (x : ι → ℝ) : ∀ (n : ℕ) (g : Fin n → ι) (O D D' : Finset ι)
    (y : Finset ι → Tensor n), (∀ e, Live g e → (e ∈ D ↔ e ∈ D')) →
    Coh x n g O D y → Coh x n g O D' y := by
  intro n
  induction n with
  | zero => intro g O D D' y _ h; exact h
  | succ n ih =>
    intro g O D D' y hD h
    have h0 : g 0 ∈ D ↔ g 0 ∈ D' := hD _ ⟨0, rfl⟩
    have ht : ∀ e, Live (Fin.tail g) e → (e ∈ D ↔ e ∈ D') := fun e ⟨i, hi⟩ => hD e ⟨i.succ, hi⟩
    unfold Coh at h ⊢
    simp only [← h0]
    split_ifs at h ⊢
    · obtain ⟨y', l, a, b, c⟩ := h
      exact ⟨y', l, a, fun t => ih _ _ _ _ _ ht (b t), c⟩
    all_goals
      obtain ⟨y', b, c⟩ := h
      exact ⟨y', ih _ _ _ _ _ ht b, c⟩

/-- Slicing: superposing the patterns of `K` with unit amplitudes gives up the groups of `K`. -/
theorem Coh.superpose (x : ι → ℝ) : ∀ (n : ℕ) (g : Fin n → ι) (O K D : Finset ι)
    (y : Finset ι → Tensor n) (φ : Finset ι → ℝ), (∀ e ∈ O ∪ K, Live g e) → Disjoint O K → Disjoint D (O ∪ K) →
    Coh x n g (O ∪ K) D y → ∑ r ∈ K.powerset, φ r ^ 2 ≤ 1 →
    Coh x n g O (D ∪ K) (fun s q => ∑ r ∈ K.powerset, φ r * y (s ∪ r) q) := by
  intro n
  induction n with
  | zero =>
    intro g O K D y φ hl _ _ hy hφ q
    have hK : K = ∅ := eq_empty_of_forall_notMem fun e he => by
      obtain ⟨i, _⟩ := hl e (mem_union_right _ he); exact i.elim0
    subst hK
    simp only [powerset_empty, sum_singleton, union_empty] at hφ ⊢
    have := hy q
    rw [mul_pow]
    nlinarith [sq_nonneg (φ ∅), sq_nonneg (y ∅ q)]
  | succ n ih =>
    intro g O K D y φ hl hd hdD hy hφ
    have drop : ∀ {f}, f ≠ g 0 → Live g f → Live (Fin.tail g) f := by
      rintro f hf ⟨i, hi⟩
      rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨j, rfl⟩
      · exact absurd hi.symm hf
      · exact ⟨j, hi⟩
    have sub : ∀ {s r : Finset ι}, s ⊆ O → r ∈ K.powerset → s ∪ r ⊆ O ∪ K :=
      fun hs hr => union_subset_union hs (mem_powerset.1 hr)
    -- normalised halves of the amplitudes
    have scale : ∀ ψ : Finset ι → ℝ, ∀ A : Finset (Finset ι),
        ∑ r ∈ A, (ψ r / √(∑ r ∈ A, ψ r ^ 2)) ^ 2 ≤ 1 ∧
        ∀ r ∈ A, √(∑ r ∈ A, ψ r ^ 2) * (ψ r / √(∑ r ∈ A, ψ r ^ 2)) = ψ r := by
      intro ψ A
      have h0 : 0 ≤ ∑ r ∈ A, ψ r ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
      constructor
      · simp only [div_pow, Real.sq_sqrt h0, ← sum_div]; exact div_self_le_one _
      · intro r hr
        rcases h0.eq_or_lt with h | h
        · have := (sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg (ψ i))).1 h.symm r hr
          have : ψ r = 0 := by simpa using this
          simp [this]
        · have := (Real.sqrt_pos.2 h).ne'
          field_simp
    by_cases hD : g 0 ∈ D
    · simp only [Coh, hD, ite_true] at hy
      obtain ⟨y', l, hl1, hy', he⟩ := hy
      have hD' : g 0 ∈ D ∪ K := mem_union_left _ hD
      simp only [Coh, hD', ite_true]
      have hn : ∀ e ∈ O ∪ K, e ≠ g 0 := fun e h h' => disjoint_left.1 hdD hD (h' ▸ h)
      refine ⟨fun t s q => ∑ r ∈ K.powerset, φ r * y' t (s ∪ r) q, l, hl1, fun t =>
        ih _ O K D _ φ (fun e h => drop (hn e h) (hl e h)) hd hdD (hy' t) hφ, ?_⟩
      intro s hs t q
      rw [mul_sum]
      exact sum_congr rfl fun r hr => by rw [he _ (sub hs hr)]; ring
    by_cases hK : g 0 ∈ K
    · have hO : g 0 ∉ O := fun h => disjoint_left.1 hd h hK
      have hOK : g 0 ∈ O ∪ K := mem_union_right _ hK
      have hDK : g 0 ∈ D ∪ K := mem_union_right _ hK
      have hs0 : ∀ {s : Finset ι}, s ⊆ O → g 0 ∉ s := fun hs h => hO (hs h)
      simp only [Coh, hD, hOK, ite_true, ite_false] at hy
      simp only [Coh, hDK, ite_true]
      by_cases hL : Live (Fin.tail g) (g 0)
      · rw [ite_eq_left hL] at hy
        obtain ⟨y', hy', he⟩ := hy
        let ψ : Bool → Finset ι → ℝ := fun t r => if (g 0 ∈ r ↔ t = true) then φ r else 0
        refine ⟨fun t s q => ∑ r ∈ K.powerset,
            (ψ t r / √(∑ r ∈ K.powerset, ψ t r ^ 2)) * y' (s ∪ r) q,
          fun t => √(∑ r ∈ K.powerset, ψ t r ^ 2), ?_, fun t => ?_, ?_⟩
        · have : ∀ t, √(∑ r ∈ K.powerset, ψ t r ^ 2) ^ 2 = ∑ r ∈ K.powerset, ψ t r ^ 2 :=
            fun t => Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)
          simp only [this]
          rw [sum_comm]
          refine le_trans (le_of_eq (sum_congr rfl fun r _ => ?_)) hφ
          by_cases h : g 0 ∈ r <;> simp [ψ, h]
        · exact ih _ O K D _ _ (fun e h => by
            by_cases h' : e = g 0
            · exact h' ▸ hL
            · exact drop h' (hl e h)) hd hdD hy' (scale (ψ t) _).1
        · intro s hs t q
          rw [mul_sum]
          refine sum_congr rfl fun r hr => ?_
          rw [he _ (sub hs hr), ← mul_assoc, (scale (ψ t) _).2 r hr]
          simp only [ψ, mem_union, hs0 hs, false_or]
          split_ifs <;> simp
      · rw [ite_eq_right hL] at hy
        obtain ⟨y', hy', he⟩ := hy
        have hE : (O ∪ K).erase (g 0) = O ∪ K.erase (g 0) := by
          rw [erase_union_distrib, erase_eq_of_notMem hO]
        rw [hE] at hy'
        have hsplit : ∀ F : Finset ι → ℝ, ∑ r ∈ K.powerset, F r
            = ∑ r ∈ (K.erase (g 0)).powerset, F r
              + ∑ r ∈ (K.erase (g 0)).powerset, F (insert (g 0) r) := by
          intro F
          conv_lhs => rw [← insert_erase hK]
          exact sum_powerset_insert (notMem_erase _ _) F
        let ψ : Bool → Finset ι → ℝ := fun t r => if t then φ (insert (g 0) r) else φ r
        let A := (K.erase (g 0)).powerset
        refine ⟨fun t s q => ∑ r ∈ A, (ψ t r / √(∑ r ∈ A, ψ t r ^ 2)) * y' (s ∪ r) q,
          fun t => √(∑ r ∈ A, ψ t r ^ 2), ?_, fun t => ?_, ?_⟩
        · have : ∀ t, √(∑ r ∈ A, ψ t r ^ 2) ^ 2 = ∑ r ∈ A, ψ t r ^ 2 :=
            fun t => Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)
          simp only [this]
          rw [hsplit] at hφ
          simp only [Fintype.sum_bool, ψ, A]
          simp only [ite_true, Bool.false_eq_true, ite_false]
          linarith
        · refine Coh.congr x n _ O (D ∪ K.erase (g 0)) (D ∪ K) _ ?_
            (ih _ O (K.erase (g 0)) D _ _ ?_ ?_ ?_ hy' (scale (ψ t) _).1)
          · intro e h
            have : e ≠ g 0 := fun h' => hL (h' ▸ h)
            simp [this]
          · intro e h
            rw [← hE] at h
            exact drop (ne_of_mem_erase h) (hl e (mem_of_mem_erase h))
          · exact hd.mono_right (erase_subset _ _)
          · exact hdD.mono_right (union_subset_union_right (erase_subset _ _))
        · intro s hs t q
          have hr0 : ∀ r ∈ A, g 0 ∉ r := fun r hr h =>
            notMem_erase _ _ (mem_powerset.1 hr h)
          have hrK : ∀ r ∈ A, r ⊆ K := fun r hr => (mem_powerset.1 hr).trans (erase_subset _ _)
          rw [mul_sum, hsplit, ← sum_add_distrib]
          refine sum_congr rfl fun r hr => ?_
          rw [← mul_assoc, (scale (ψ t) _).2 r hr,
            he _ (union_subset_union hs (hrK r hr)),
            he _ (union_subset_union hs (insert_subset hK (hrK r hr)))]
          have e1 : (s ∪ r).erase (g 0) = s ∪ r :=
            erase_eq_of_notMem (by simp [hs0 hs, hr0 r hr])
          have e2 : (s ∪ insert (g 0) r).erase (g 0) = s ∪ r := by
            rw [union_insert, erase_insert (by simp [hs0 hs, hr0 r hr])]
          rw [e1, e2]
          cases t <;> simp [ψ, hs0 hs, hr0 r hr]
    have hDK : g 0 ∉ D ∪ K := by simp [hD, hK]
    have hr0 : ∀ r ∈ K.powerset, g 0 ∉ r := fun r hr h => hK (mem_powerset.1 hr h)
    by_cases hO : g 0 ∈ O
    · have hOK : g 0 ∈ O ∪ K := mem_union_left _ hO
      simp only [Coh, hD, hOK, ite_true, ite_false] at hy
      simp only [Coh, hDK, hO, ite_true, ite_false]
      by_cases hL : Live (Fin.tail g) (g 0)
      · rw [ite_eq_left hL] at hy ⊢
        obtain ⟨y', hy', he⟩ := hy
        refine ⟨_, ih _ O K D _ φ (fun e h => by
            by_cases h' : e = g 0
            · exact h' ▸ hL
            · exact drop h' (hl e h)) hd hdD hy' hφ, ?_⟩
        intro s hs t q
        by_cases hc : (g 0 ∈ s ↔ t = true)
        · rw [ite_eq_left hc]
          refine sum_congr rfl fun r hr => ?_
          rw [he _ (sub hs hr), ite_eq_left (by simpa [hr0 r hr] using hc)]
        · rw [ite_eq_right hc]
          refine sum_eq_zero fun r hr => ?_
          rw [he _ (sub hs hr), ite_eq_right (by simpa [hr0 r hr] using hc), mul_zero]
      · rw [ite_eq_right hL] at hy ⊢
        obtain ⟨y', hy', he⟩ := hy
        have hE : (O ∪ K).erase (g 0) = O.erase (g 0) ∪ K := by
          rw [erase_union_distrib, erase_eq_of_notMem hK]
        rw [hE] at hy'
        refine ⟨_, ih _ (O.erase (g 0)) K D _ φ (fun e h => by
            rw [← hE] at h
            exact drop (ne_of_mem_erase h) (hl e (mem_of_mem_erase h)))
          (hd.mono_left (erase_subset _ _))
          (hdD.mono_right (union_subset_union_left (erase_subset _ _))) hy' hφ, ?_⟩
        intro s hs t q
        have e1 : ∀ r ∈ K.powerset, (s ∪ r).erase (g 0) = s.erase (g 0) ∪ r := fun r hr => by
          rw [erase_union_distrib, erase_eq_of_notMem (hr0 r hr)]
        by_cases hc : (g 0 ∈ s ↔ t = true)
        · rw [ite_eq_left hc]
          refine sum_congr rfl fun r hr => ?_
          rw [he _ (sub hs hr), ite_eq_left (by simpa [hr0 r hr] using hc), e1 r hr]
        · rw [ite_eq_right hc]
          refine sum_eq_zero fun r hr => ?_
          rw [he _ (sub hs hr), ite_eq_right (by simpa [hr0 r hr] using hc), mul_zero]
    · have hOK : g 0 ∉ O ∪ K := by simp [hO, hK]
      have hn : ∀ e ∈ O ∪ K, e ≠ g 0 := fun e h h' => hOK (h' ▸ h)
      simp only [Coh, hD, hOK, ite_false] at hy
      simp only [Coh, hDK, hO, ite_false]
      by_cases hL : Live (Fin.tail g) (g 0)
      · rw [ite_eq_left hL] at hy ⊢
        obtain ⟨y', hy', he⟩ := hy
        rw [← insert_union] at hy'
        refine ⟨_, ih _ (insert (g 0) O) K D _ φ (fun e h => by
            rw [insert_union] at h
            rcases mem_insert.1 h with rfl | h
            · exact hL
            · exact drop (hn e h) (hl e h))
          (disjoint_insert_left.2 ⟨hK, hd⟩)
          (by rw [insert_union]; exact disjoint_insert_right.2 ⟨hD, hdD⟩) hy' hφ, ?_⟩
        intro s hs t q
        cases t
        · simp only [Bool.false_eq_true, ite_false]
          exact sum_congr rfl fun r hr => by rw [he _ (sub hs hr)]; simp
        · simp only [ite_true]
          rw [mul_sum]
          exact sum_congr rfl fun r hr => by
            rw [he _ (sub hs hr), insert_union]; simp only [ite_true]; ring
      · rw [ite_eq_right hL] at hy ⊢
        obtain ⟨y', hy', he⟩ := hy
        refine ⟨_, ih _ O K D _ φ (fun e h => drop (hn e h) (hl e h)) hd hdD hy' hφ, ?_⟩
        intro s hs t q
        rw [mul_sum]
        exact sum_congr rfl fun r hr => by rw [he _ (sub hs hr)]; ring

end ChainRankTwo
