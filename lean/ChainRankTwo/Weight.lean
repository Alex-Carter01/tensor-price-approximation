import Mathlib

/-! The recursion for the best set of groups to keep. -/

namespace ChainRankTwo

open Finset

variable {ι : Type*} [DecidableEq ι]

/-- Group `e` has a site in the layout `g`. -/
abbrev Live {n : ℕ} (g : Fin n → ι) (e : ι) : Prop := ∃ i, g i = e

/-- Sweep value: `O` holds open groups that may still be kept, `D` holds groups already given up. -/
def mu (x : ι → ℝ) : (n : ℕ) → (Fin n → ι) → Finset ι → Finset ι → ℝ
  | 0, _, _, _ => 1
  | n + 1, g, O, D =>
    if g 0 ∈ D then mu x n (Fin.tail g) O D
    else if g 0 ∈ O then
      if Live (Fin.tail g) (g 0) then mu x n (Fin.tail g) O D
      else max (mu x n (Fin.tail g) (O.erase (g 0)) D)
        ((1 + x (g 0)) * mu x n (Fin.tail g) ∅ (D ∪ O.erase (g 0)))
    else
      if Live (Fin.tail g) (g 0) then mu x n (Fin.tail g) (insert (g 0) O) D
      else (1 + x (g 0)) * mu x n (Fin.tail g) O D

/-- `e` crosses the cut before position `k`, counting groups of `O` as already begun. -/
def Spans {n : ℕ} (g : Fin n → ι) (O : Finset ι) (k : ℕ) (e : ι) : Prop :=
  (e ∈ O ∨ ∃ i, i.val < k ∧ g i = e) ∧ ∃ i, k ≤ i.val ∧ g i = e

lemma spans_succ {n : ℕ} (g : Fin (n + 1) → ι) (O : Finset ι) (k : ℕ) (e : ι) :
    Spans g O (k + 1) e ↔ Spans (Fin.tail g) (insert (g 0) O) k e := by
  unfold Spans
  simp only [Fin.exists_fin_succ, Fin.tail, Fin.val_zero, Fin.val_succ, mem_insert]
  constructor
  · rintro ⟨h1, h2⟩
    refine ⟨?_, by simpa using h2⟩
    rcases h1 with h | ⟨_, h⟩ | ⟨i, hi, h⟩
    · exact Or.inl (Or.inr h)
    · exact Or.inl (Or.inl h.symm)
    · exact Or.inr ⟨i, by omega, h⟩
  · rintro ⟨h1, h2⟩
    refine ⟨?_, by simpa using h2⟩
    rcases h1 with (h | h) | ⟨i, hi, h⟩
    · exact Or.inr (Or.inl ⟨by omega, h.symm⟩)
    · exact Or.inl h
    · exact Or.inr (Or.inr ⟨i, by omega, h⟩)

omit [DecidableEq ι] in
lemma spans_zero {n : ℕ} (g : Fin n → ι) (O : Finset ι) (e : ι) :
    Spans g O 0 e ↔ e ∈ O ∧ Live g e := by simp [Spans, Live]

lemma spans_insert_ne {n : ℕ} {g : Fin n → ι} {O : Finset ι} {k : ℕ} {e f : ι} (h : f ≠ e) :
    Spans g (insert e O) k f ↔ Spans g O k f := by simp [Spans, h]

/-- At most one group of `S` crosses each cut. -/
def Indep {n : ℕ} (g : Fin n → ι) (O S : Finset ι) : Prop :=
  ∀ k, ∀ e ∈ S, ∀ f ∈ S, Spans g O k e → Spans g O k f → e = f

theorem mu_le (x : ι → ℝ) (hx : ∀ e, 0 ≤ x e) : ∀ (n : ℕ) (g : Fin n → ι) (O D : Finset ι),
    ∃ S : Finset ι, (∀ e ∈ S, Live g e ∧ e ∉ D) ∧ Indep g O S ∧
      mu x n g O D ≤ ∏ e ∈ S, (1 + x e) := by
  intro n
  induction n with
  | zero => intro g O D; exact ⟨∅, by simp, by simp [Indep], by simp [mu]⟩
  | succ n ih =>
    intro g O D
    have lift : ∀ {f}, Live (Fin.tail g) f → Live g f := fun ⟨i, hi⟩ => ⟨i.succ, hi⟩
    have drop : ∀ {f}, f ≠ g 0 → Live g f → Live (Fin.tail g) f := by
      rintro f hf ⟨i, hi⟩
      rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨j, rfl⟩
      · exact absurd hi.symm hf
      · exact ⟨j, hi⟩
    -- transfer of independence when every relevant span in `g` is a span in the tail
    have trans : ∀ {O' S : Finset ι}, Indep (Fin.tail g) O' S →
        (∀ k, ∀ f ∈ S, Spans g O k f → ∃ k', k' = k - 1 ∧ Spans (Fin.tail g) O' k' f) →
        Indep g O S := by
      intro O' S hS h k e he f hf h1 h2
      obtain ⟨_, rfl, h1'⟩ := h k e he h1
      obtain ⟨_, rfl, h2'⟩ := h k f hf h2
      exact hS _ e he f hf h1' h2'
    by_cases hD : g 0 ∈ D
    · obtain ⟨S, h1, h2, h3⟩ := ih (Fin.tail g) O D
      refine ⟨S, fun e he => ⟨lift (h1 e he).1, (h1 e he).2⟩, ?_, by simpa [mu, hD] using h3⟩
      refine trans h2 fun k f hf hs => ⟨k - 1, rfl, ?_⟩
      have hne : f ≠ g 0 := fun h => (h1 f hf).2 (h ▸ hD)
      rcases k with _ | k
      · rw [spans_zero] at hs ⊢; exact ⟨hs.1, (h1 f hf).1⟩
      · simpa [spans_succ, spans_insert_ne hne] using hs
    · by_cases hO : g 0 ∈ O
      · by_cases hL : Live (Fin.tail g) (g 0)
        · obtain ⟨S, h1, h2, h3⟩ := ih (Fin.tail g) O D
          refine ⟨S, fun e he => ⟨lift (h1 e he).1, (h1 e he).2⟩, ?_,
            by simpa [mu, hD, hO, hL] using h3⟩
          refine trans h2 fun k f hf hs => ⟨k - 1, rfl, ?_⟩
          rcases k with _ | k
          · rw [spans_zero] at hs ⊢; exact ⟨hs.1, (h1 f hf).1⟩
          · simpa [spans_succ, insert_eq_of_mem hO] using hs
        · have hmu : mu x (n + 1) g O D = max (mu x n (Fin.tail g) (O.erase (g 0)) D)
              ((1 + x (g 0)) * mu x n (Fin.tail g) ∅ (D ∪ O.erase (g 0))) := by
            simp only [mu, hD, hO, ite_true, ite_false]; rw [ite_eq_right hL]
          rcases le_total ((1 + x (g 0)) * mu x n (Fin.tail g) ∅ (D ∪ O.erase (g 0)))
              (mu x n (Fin.tail g) (O.erase (g 0)) D) with hm | hm
          · obtain ⟨S, h1, h2, h3⟩ := ih (Fin.tail g) (O.erase (g 0)) D
            refine ⟨S, fun e he => ⟨lift (h1 e he).1, (h1 e he).2⟩, ?_,
              by rw [hmu, max_eq_left hm]; exact h3⟩
            refine trans h2 fun k f hf hs => ⟨k - 1, rfl, ?_⟩
            have hne : f ≠ g 0 := fun h => hL (h ▸ (h1 f hf).1)
            rcases k with _ | k
            · rw [spans_zero] at hs ⊢; exact ⟨mem_erase.2 ⟨hne, hs.1⟩, (h1 f hf).1⟩
            · rw [spans_succ, spans_insert_ne hne] at hs
              simpa [Spans, hne] using hs
          · obtain ⟨S, h1, h2, h3⟩ := ih (Fin.tail g) ∅ (D ∪ O.erase (g 0))
            have hnS : g 0 ∉ S := fun h => hL (h1 _ h).1
            have hSO : ∀ f ∈ S, f ∉ O := fun f hf h => (h1 f hf).2
              (mem_union_right _ (mem_erase.2 ⟨fun h' => hnS (h' ▸ hf), h⟩))
            refine ⟨insert (g 0) S, ?_, ?_, ?_⟩
            · intro e he
              rcases mem_insert.1 he with rfl | he
              · exact ⟨⟨0, rfl⟩, hD⟩
              · exact ⟨lift (h1 e he).1, fun h => (h1 e he).2 (mem_union_left _ h)⟩
            · intro k e he f hf hse hsf
              rcases k with _ | k
              · rw [spans_zero] at hse hsf
                have : ∀ e ∈ insert (g 0) S, e ∈ O → e = g 0 := fun e he h =>
                  (mem_insert.1 he).resolve_right fun h' => hSO e h' h
                rw [this e he hse.1, this f hf hsf.1]
              · have key : ∀ e ∈ insert (g 0) S, Spans g O (k + 1) e →
                    e ∈ S ∧ Spans (Fin.tail g) ∅ k e := by
                  intro e he hs
                  rw [spans_succ] at hs
                  have hne : e ≠ g 0 := by
                    rintro rfl; obtain ⟨_, i, _, hi⟩ := hs; exact hL ⟨i, hi⟩
                  have heS := (mem_insert.1 he).resolve_left hne
                  refine ⟨heS, ?_⟩
                  simpa [Spans, hne, hSO e heS] using hs
                exact h2 k e (key e he hse).1 f (key f hf hsf).1 (key e he hse).2 (key f hf hsf).2
            · rw [hmu, max_eq_right hm, prod_insert hnS]
              exact mul_le_mul_of_nonneg_left h3 (by linarith [hx (g 0)])
      · by_cases hL : Live (Fin.tail g) (g 0)
        · obtain ⟨S, h1, h2, h3⟩ := ih (Fin.tail g) (insert (g 0) O) D
          refine ⟨S, fun e he => ⟨lift (h1 e he).1, (h1 e he).2⟩, ?_,
            by simpa [mu, hD, hO, hL] using h3⟩
          refine trans h2 fun k f hf hs => ⟨k - 1, rfl, ?_⟩
          rcases k with _ | k
          · rw [spans_zero] at hs ⊢; exact ⟨mem_insert_of_mem hs.1, (h1 f hf).1⟩
          · simpa [spans_succ] using hs
        · obtain ⟨S, h1, h2, h3⟩ := ih (Fin.tail g) O D
          have hnS : g 0 ∉ S := fun h => hL (h1 _ h).1
          have hmu : mu x (n + 1) g O D = (1 + x (g 0)) * mu x n (Fin.tail g) O D := by
            simp only [mu, hD, hO, ite_false]; rw [ite_eq_right hL]
          refine ⟨insert (g 0) S, ?_, ?_, ?_⟩
          · intro e he
            rcases mem_insert.1 he with rfl | he
            · exact ⟨⟨0, rfl⟩, hD⟩
            · exact ⟨lift (h1 e he).1, (h1 e he).2⟩
          · have key : ∀ k, ∀ e ∈ insert (g 0) S, Spans g O k e →
                e ∈ S ∧ Spans (Fin.tail g) O (k - 1) e := by
              intro k e he hs
              rcases k with _ | k
              · rw [spans_zero] at hs
                have hne : e ≠ g 0 := fun h => hO (h ▸ hs.1)
                exact ⟨(mem_insert.1 he).resolve_left hne,
                  (spans_zero _ _ _).2 ⟨hs.1, drop hne hs.2⟩⟩
              · rw [spans_succ] at hs
                have hne : e ≠ g 0 := by
                  rintro rfl; obtain ⟨_, i, _, hi⟩ := hs; exact hL ⟨i, hi⟩
                exact ⟨(mem_insert.1 he).resolve_left hne, (spans_insert_ne hne).1 hs⟩
            intro k e he f hf hse hsf
            exact h2 _ e (key k e he hse).1 f (key k f hf hsf).1 (key k e he hse).2
              (key k f hf hsf).2
          · rw [hmu, prod_insert hnS]
            exact mul_le_mul_of_nonneg_left h3 (by linarith [hx (g 0)])

end ChainRankTwo
