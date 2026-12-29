import ChainRankTwo.Sweep

/-!
# Dropping whole groups is optimal for tensor trains of bond dimension two

`target p g` is a product of shared bits placed on a chain of `n` binary sites. Site `i` belongs
to group `g i`, and group `e` is `√(1 - p e) |0…0⟩ + √(p e) |1…1⟩`.
A tensor is `Feasible` when every prefix unfolding has rank at most two.
`isLeast_error` states that the smallest squared Frobenius error over feasible tensors equals the
smallest `1 - ∏ e ∉ S, (1 - p e)` over sets `S` of groups with at most one member crossing each cut.
-/

namespace ChainRankTwo

open Finset

variable {ι : Type*} [DecidableEq ι] {n : ℕ}

/-- The configuration in which exactly the groups of `σ` are in state one. -/
def bits (g : Fin n → ι) (σ : Finset ι) : Fin n → Bool := fun i => decide (g i ∈ σ)

/-- Unnormalised tail of the target with the open groups fixed to the pattern `s`. -/
noncomputable def tail' (x : ι → ℝ) (g : Fin n → ι) (O s : Finset ι) : Tensor n := fun z =>
  ∑ σ ∈ (univ.image g \ O).powerset, if z = bits g (s ∪ σ) then ∏ e ∈ σ, √(x e) else 0

lemma image_succ (g : Fin (n + 1) → ι) :
    univ.image g = insert (g 0) (univ.image (Fin.tail g)) := by
  ext e; simp [Fin.exists_fin_succ, Fin.tail, eq_comm]

lemma cons_eq_bits (g : Fin (n + 1) → ι) (σ : Finset ι) (t : Bool) (q : Fin n → Bool) :
    (Fin.cons t q : Fin (n + 1) → Bool) = bits g σ ↔
      (g 0 ∈ σ ↔ t = true) ∧ q = bits (Fin.tail g) σ := by
  have : bits g σ = Fin.cons (decide (g 0 ∈ σ)) (bits (Fin.tail g) σ) := by
    funext i; refine Fin.cases ?_ (fun i => ?_) i
    · simp [bits]
    · simp only [Fin.cons_succ]; rfl
  rw [this, Fin.cons_inj]
  refine and_congr_left fun _ => ?_
  cases t <;> simp

lemma bits_congr (g : Fin n → ι) {σ τ : Finset ι} (h : ∀ e, Live g e → (e ∈ σ ↔ e ∈ τ)) :
    bits g σ = bits g τ := by
  funext i; simp only [bits, h _ ⟨i, rfl⟩]

theorem tail'_coh (x : ι → ℝ) : ∀ (n : ℕ) (g : Fin n → ι) (O : Finset ι),
    Coh x n g O ∅ (tail' x g O) := by
  intro n
  induction n with
  | zero =>
    intro g O q
    have : ∀ σ, q = bits g σ := fun _ => Subsingleton.elim _ _
    have h : univ.image g \ O = ∅ := by simp
    simp only [tail', h, powerset_empty, sum_singleton, prod_empty, ite_eq_left (this _)]
    norm_num
  | succ n ih =>
    intro g O
    have mem_im : ∀ e, e ∈ univ.image (Fin.tail g) ↔ Live (Fin.tail g) e := by simp
    by_cases hO : g 0 ∈ O
    · have hS : ∀ O', O' = O ∨ O' = O.erase (g 0) →
          (g 0 ∈ O' ∨ ¬ Live (Fin.tail g) (g 0)) →
          univ.image g \ O = univ.image (Fin.tail g) \ O' := by
        intro O' h1 h2
        rw [image_succ]; ext e
        by_cases h : e = g 0
        · subst h
          rcases h2 with h2 | h2
          · simp [hO, h2]
          · simp only [mem_sdiff, mem_im, h2, hO]; simp
        · rcases h1 with rfl | rfl <;> simp [h]
      have nσ : ∀ σ ∈ (univ.image g \ O).powerset, g 0 ∉ σ := fun σ hσ h =>
        (mem_sdiff.1 (mem_powerset.1 hσ h)).2 hO
      by_cases hL : Live (Fin.tail g) (g 0)
      · simp only [Coh, notMem_empty, hO, ite_true, ite_false]
        rw [ite_eq_left hL]
        refine ⟨_, ih _ O, fun s hs t q => ?_⟩
        simp only [tail', cons_eq_bits]
        rw [← hS O (Or.inl rfl) (Or.inl hO)]
        by_cases hc : (g 0 ∈ s ↔ t = true)
        · rw [ite_eq_left hc]
          refine sum_congr rfl fun σ hσ => ?_
          have : (g 0 ∈ s ∪ σ ↔ t = true) := by simpa [nσ σ hσ] using hc
          simp [this]
        · rw [ite_eq_right hc]
          refine sum_eq_zero fun σ hσ => ?_
          have : ¬ (g 0 ∈ s ∪ σ ↔ t = true) := by simpa [nσ σ hσ] using hc
          simp only [this, false_and, ite_false]
      · simp only [Coh, notMem_empty, hO, ite_true, ite_false]
        rw [ite_eq_right hL]
        refine ⟨_, ih _ (O.erase (g 0)), fun s hs t q => ?_⟩
        simp only [tail', cons_eq_bits]
        rw [← hS _ (Or.inr rfl) (Or.inr hL)]
        by_cases hc : (g 0 ∈ s ↔ t = true)
        · rw [ite_eq_left hc]
          refine sum_congr rfl fun σ hσ => ?_
          have h1 : (g 0 ∈ s ∪ σ ↔ t = true) := by simpa [nσ σ hσ] using hc
          have h2 : bits (Fin.tail g) (s ∪ σ) = bits (Fin.tail g) (s.erase (g 0) ∪ σ) :=
            bits_congr _ fun e he => by
              have : e ≠ g 0 := fun h => hL (h ▸ he)
              simp [this]
          simp only [h1, h2, true_and]
        · rw [ite_eq_right hc]
          refine sum_eq_zero fun σ hσ => ?_
          have : ¬ (g 0 ∈ s ∪ σ ↔ t = true) := by simpa [nσ σ hσ] using hc
          simp only [this, false_and, ite_false]
    · have hS : ∀ O', O' = insert (g 0) O ∨ (O' = O ∧ ¬ Live (Fin.tail g) (g 0)) →
          univ.image g \ O = insert (g 0) (univ.image (Fin.tail g) \ O') := by
        intro O' h1
        rw [image_succ]; ext e
        by_cases h : e = g 0
        · subst h; simp [hO]
        · rcases h1 with rfl | ⟨rfl, _⟩ <;> simp [h]
      have h0s : ∀ {s : Finset ι}, s ⊆ O → g 0 ∉ s := fun hs h => hO (hs h)
      by_cases hL : Live (Fin.tail g) (g 0)
      · simp only [Coh, notMem_empty, hO, ite_false]
        rw [ite_eq_left hL]
        refine ⟨_, ih _ (insert (g 0) O), fun s hs t q => ?_⟩
        have n0 : g 0 ∉ univ.image (Fin.tail g) \ insert (g 0) O := by simp
        have nσ : ∀ σ ∈ (univ.image (Fin.tail g) \ insert (g 0) O).powerset, g 0 ∉ σ :=
          fun σ hσ h => n0 (mem_powerset.1 hσ h)
        simp only [tail', cons_eq_bits]
        rw [hS _ (Or.inl rfl), sum_powerset_insert n0]
        cases t
        · simp only [Bool.false_eq_true, ite_false]
          rw [← sum_add_distrib]
          refine sum_congr rfl fun σ hσ => ?_
          have h1 : g 0 ∉ s ∪ σ := by simp [h0s hs, nσ σ hσ]
          simp [h1]
        · simp only [ite_true]
          rw [sum_eq_zero fun σ hσ => ?_, zero_add, mul_sum]
          · refine sum_congr rfl fun σ hσ => ?_
            rw [prod_insert (nσ σ hσ), union_insert, insert_union]
            simp
          · simp [h0s hs, nσ σ hσ]
      · simp only [Coh, notMem_empty, hO, ite_false]
        rw [ite_eq_right hL]
        refine ⟨_, ih _ O, fun s hs t q => ?_⟩
        have n0 : g 0 ∉ univ.image (Fin.tail g) \ O := by
          simp only [mem_sdiff, mem_im, hL, false_and, not_false_eq_true]
        have nσ : ∀ σ ∈ (univ.image (Fin.tail g) \ O).powerset, g 0 ∉ σ :=
          fun σ hσ h => n0 (mem_powerset.1 hσ h)
        have hb : ∀ σ, bits (Fin.tail g) (s ∪ insert (g 0) σ) = bits (Fin.tail g) (s ∪ σ) :=
          fun σ => bits_congr _ fun e he => by
            have : e ≠ g 0 := fun h => hL (h ▸ he)
            simp [this]
        simp only [tail', cons_eq_bits]
        rw [hS _ (Or.inr ⟨rfl, hL⟩), sum_powerset_insert n0]
        cases t
        · simp only [Bool.false_eq_true, ite_false, one_mul]
          rw [← sum_add_distrib]
          refine sum_congr rfl fun σ hσ => ?_
          have h1 : g 0 ∉ s ∪ σ := by simp [h0s hs, nσ σ hσ]
          simp [h1]
        · simp only [ite_true]
          rw [sum_eq_zero fun σ hσ => ?_, zero_add, mul_sum]
          · refine sum_congr rfl fun σ hσ => ?_
            rw [prod_insert (nσ σ hσ), hb]
            simp
          · simp [h0s hs, nσ σ hσ]

section target
variable [Fintype ι]

/-- Amplitude of the label pattern `σ`. -/
noncomputable def amp (p : ι → ℝ) (σ : Finset ι) : ℝ :=
  (∏ e ∈ σ, √(p e)) * ∏ e ∈ σᶜ, √(1 - p e)

/-- The product of shared bits, written as a sum over label patterns. -/
noncomputable def target (p : ι → ℝ) (g : Fin n → ι) : Tensor n := fun z =>
  ∑ σ : Finset ι, if z = bits g σ then amp p σ else 0

/-- Every prefix unfolding has rank at most two. -/
def Feasible (X : Tensor n) : Prop := ∀ k, (unfold k X).rank ≤ 2

/-- Group `e` has sites on both sides of cut `k`. -/
def Splits (g : Fin n → ι) (k : ℕ) (e : ι) : Prop :=
  (∃ i, i.val < k ∧ g i = e) ∧ ∃ i, k ≤ i.val ∧ g i = e

/-- `S` can be kept: at most one of its groups crosses each cut. -/
def Keepable (g : Fin n → ι) (S : Finset ι) : Prop :=
  ∀ k, ∀ e ∈ S, ∀ f ∈ S, Splits g k e → Splits g k f → e = f

/-- Error from keeping `S` and projecting the other groups on `|0…0⟩`. -/
def loss (p : ι → ℝ) (S : Finset ι) : ℝ := 1 - ∏ e ∈ Sᶜ, (1 - p e)

/-- Squared Frobenius distance. -/
def err (T X : Tensor n) : ℝ := ∑ z, (T z - X z) ^ 2

variable {p : ι → ℝ} {g : Fin n → ι}

lemma target_eq (hp1 : ∀ e, p e ≤ 1 / 2) (hg : Function.Surjective g) :
    target p g = fun z => (∏ e, √(1 - p e)) * tail' (fun e => p e / (1 - p e)) g ∅ ∅ z := by
  funext z
  have hu : univ.image g \ ∅ = (univ : Finset ι) := by simp [image_univ_of_surjective hg]
  simp only [target, tail', hu, powerset_univ, empty_union, mul_sum]
  refine sum_congr rfl fun σ _ => ?_
  split_ifs
  · rw [← prod_mul_prod_compl σ (fun e => √(1 - p e)), amp, mul_right_comm, ← prod_mul_distrib]
    congr 1
    refine prod_congr rfl fun e _ => ?_
    have h : 0 < 1 - p e := by linarith [hp1 e]
    rw [← Real.sqrt_mul h.le, mul_div_cancel₀ _ h.ne']
  · simp

omit [Fintype ι] in
lemma bits_inj (hg : Function.Surjective g) : Function.Injective (bits g) := by
  intro σ τ h
  ext e
  obtain ⟨i, rfl⟩ := hg e
  have := congrFun h i
  simpa [bits] using this

lemma amp_sq (hp0 : ∀ e, 0 ≤ p e) (hp1 : ∀ e, p e ≤ 1 / 2) (σ : Finset ι) :
    amp p σ ^ 2 = (∏ e ∈ σ, p e) * ∏ e ∈ σᶜ, (1 - p e) := by
  rw [amp, mul_pow, ← prod_pow, ← prod_pow]
  congr 1
  · exact prod_congr rfl fun e _ => Real.sq_sqrt (hp0 e)
  · exact prod_congr rfl fun e _ => Real.sq_sqrt (by linarith [hp1 e])

/-- Sanity check: on a configuration that is constant on groups, the target is the product of the
group amplitudes. -/
theorem target_bits (hg : Function.Surjective g) (σ : Finset ι) :
    target p g (bits g σ) = (∏ e ∈ σ, √(p e)) * ∏ e ∈ σᶜ, √(1 - p e) := by
  simp [target, (bits_inj hg).eq_iff, amp]

/-- Sanity check: the target vanishes on configurations that are not constant on some group. -/
theorem target_eq_zero {z : Fin n → Bool} {i j : Fin n} (h : g i = g j) (hz : z i ≠ z j) :
    target p g z = 0 := by
  refine sum_eq_zero fun σ _ => ite_eq_right fun hb => hz ?_
  rw [hb]; simp only [bits, h]

/-- Total mass of the patterns inside `S`. -/
lemma mass (hp0 : ∀ e, 0 ≤ p e) (hp1 : ∀ e, p e ≤ 1 / 2) (S : Finset ι) :
    ∑ σ ∈ S.powerset, amp p σ ^ 2 = ∏ e ∈ Sᶜ, (1 - p e) := by
  have h : ∀ σ ∈ S.powerset, amp p σ ^ 2
      = ((∏ e ∈ σ, p e) * ∏ e ∈ S \ σ, (1 - p e)) * ∏ e ∈ Sᶜ, (1 - p e) := by
    intro σ hσ
    have hσ := mem_powerset.1 hσ
    have e : σᶜ = (S \ σ) ∪ Sᶜ := by
      ext a; have := @hσ a; simp only [mem_compl, mem_union, mem_sdiff]; tauto
    have hd : Disjoint (S \ σ) Sᶜ := disjoint_left.2 fun a h h' =>
      (mem_compl.1 h') (mem_sdiff.1 h).1
    rw [amp_sq hp0 hp1, e, prod_union hd, mul_assoc]
  rw [sum_congr rfl h, ← sum_mul, ← prod_add]
  simp

omit [Fintype ι] in
lemma sum_bits (hg : Function.Surjective g) (A : Finset (Finset ι)) (w : Finset ι → ℝ) :
    ∑ z, (∑ σ ∈ A, if z = bits g σ then w σ else 0) ^ 2 = ∑ σ ∈ A, w σ ^ 2 := by
  have h : ∀ z, (∑ σ ∈ A, if z = bits g σ then w σ else 0) ^ 2
      = ∑ σ ∈ A, if z = bits g σ then w σ ^ 2 else 0 := by
    intro z
    by_cases hz : ∃ τ ∈ A, z = bits g τ
    · obtain ⟨τ, hτ, rfl⟩ := hz
      have e : ∀ σ, bits g τ = bits g σ ↔ τ = σ := fun σ => (bits_inj hg).eq_iff
      simp [e, hτ]
    · push Not at hz
      rw [sum_eq_zero fun σ hσ => ite_eq_right (hz σ hσ),
        sum_eq_zero fun σ hσ => ite_eq_right (hz σ hσ)]
      simp
  simp only [h]
  rw [sum_comm]
  simp

/-- Sanity check: the target has unit norm. -/
theorem target_norm (hp0 : ∀ e, 0 ≤ p e) (hp1 : ∀ e, p e ≤ 1 / 2) (hg : Function.Surjective g) :
    ∑ z, target p g z ^ 2 = 1 := by
  have h2 := mass hp0 hp1 univ
  rw [powerset_univ, compl_univ, prod_empty] at h2
  rw [← h2]; exact sum_bits hg univ (amp p)

/-- Lower bound: no feasible tensor beats the best kept set. -/
theorem lower_bound (hp0 : ∀ e, 0 ≤ p e) (hp1 : ∀ e, p e ≤ 1 / 2) (hg : Function.Surjective g)
    (X : Tensor n) (hX : Feasible X) :
    ∃ S, Keepable g S ∧ loss p S ≤ err (target p g) X := by
  set x : ι → ℝ := fun e => p e / (1 - p e) with hx
  have hq : ∀ e, 0 < 1 - p e := fun e => by linarith [hp1 e]
  have hx0 : ∀ e, 0 ≤ x e := fun e => div_nonneg (hp0 e) (hq e).le
  have hx1 : ∀ e, x e ≤ 1 := fun e => (div_le_one (hq e)).2 (by linarith [hp1 e])
  obtain ⟨f, hf, hgood, hrep⟩ := exists_good_of_rank X hX
  obtain ⟨S, _, hS, hmu⟩ := mu_le x hx0 n g ∅ ∅
  refine ⟨S, ?_, ?_⟩
  · intro k e he f' hf' h1 h2
    exact hS k e he f' hf' (by simpa [Spans, Splits] using h1) (by simpa [Spans, Splits] using h2)
  have hs := sweep x hx0 hx1 n g ∅ ∅ f _ hgood (by simp) (disjoint_empty_left _) (tail'_coh x n g ∅)
  simp only [Q, powerset_empty, sum_singleton, prod_empty, one_mul] at hs
  set G := tail' x g ∅ ∅ with hG
  set P := ∏ e, (1 - p e) with hP
  have hP0 : 0 ≤ P := prod_nonneg fun e _ => (hq e).le
  set M := ∏ e ∈ Sᶜ, (1 - p e) with hM
  have hPM : P * ∏ e ∈ S, (1 + x e) = M := by
    rw [hP, ← prod_mul_prod_compl S, mul_right_comm, ← prod_mul_distrib, hM]
    rw [prod_eq_one fun e _ => ?_, one_mul]
    simp only [hx]; field_simp [(hq e).ne']; ring
  -- overlap with the target
  have hT : target p g = fun z => (∏ e, √(1 - p e)) * G z := target_eq hp1 hg
  have hc : dot X (target p g) ^ 2 ≤ M * dot X X := by
    have e1 : dot X (target p g) = ∑ a, dot (f a) X * dot (f a) (target p g) := by
      conv_lhs => rw [hrep]
      simp only [dot, sum_mul, mul_sum]
      rw [sum_comm]
      exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
    have e2 : ∑ a, dot (f a) (target p g) ^ 2 ≤ M := by
      have : ∀ a, dot (f a) (target p g) ^ 2 = P * dot (f a) G ^ 2 := by
        intro a
        rw [hT, dot_smul', mul_pow, ← prod_pow]
        congr 1
        exact prod_congr rfl fun e _ => Real.sq_sqrt (hq e).le
      simp only [this, ← mul_sum]
      rw [← hPM]
      exact mul_le_mul_of_nonneg_left (hs.trans hmu) hP0
    rw [e1]
    refine (sum_mul_sq_le_sq_mul_sq _ _ _).trans ?_
    rw [mul_comm]
    exact mul_le_mul e2 (hf.bessel X) (sum_nonneg fun _ _ => sq_nonneg _)
      (prod_nonneg fun e _ => (hq e).le)
  have hn : dot (target p g) (target p g) = 1 := by
    have h1 := sum_bits hg univ (amp p)
    have h2 := mass hp0 hp1 univ
    rw [powerset_univ, compl_univ, prod_empty] at h2
    rw [h2] at h1
    simpa only [dot, target, sq] using h1
  have hE : err (target p g) X = 1 - 2 * dot X (target p g) + dot X X := by
    rw [← hn]
    simp only [err, dot, mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
    exact sum_congr rfl fun _ _ => by ring
  have hM0 : 0 ≤ M := prod_nonneg fun e _ => (hq e).le
  have hXX := dot_self_nonneg X
  have : 2 * dot X (target p g) ≤ M + dot X X := by
    have h1 : (2 * dot X (target p g)) ^ 2 ≤ (M + dot X X) ^ 2 := by
      nlinarith [sq_nonneg (M - dot X X)]
    exact (abs_le.1 (abs_le_of_sq_le_sq h1 (by positivity))).2
  rw [hE, loss]; linarith

/-- The approximant that keeps `S`. -/
noncomputable def keep (p : ι → ℝ) (g : Fin n → ι) (S : Finset ι) : Tensor n := fun z =>
  ∑ σ ∈ S.powerset, if z = bits g σ then amp p σ else 0

theorem keep_err (hp0 : ∀ e, 0 ≤ p e) (hp1 : ∀ e, p e ≤ 1 / 2) (hg : Function.Surjective g)
    (S : Finset ι) : err (target p g) (keep p g S) = loss p S := by
  have h : ∀ z, target p g z - keep p g S z
      = ∑ σ ∈ (S.powerset)ᶜ, if z = bits g σ then amp p σ else 0 := by
    intro z
    rw [target, keep, sub_eq_iff_eq_add, sum_compl_add_sum]
  simp only [err, h]
  rw [sum_bits hg]
  have h1 := sum_compl_add_sum S.powerset (fun σ => amp p σ ^ 2)
  have h2 := mass hp0 hp1 univ
  rw [powerset_univ, compl_univ, prod_empty] at h2
  rw [mass hp0 hp1, h2] at h1
  rw [loss]; linarith

omit [Fintype ι] in
lemma sum_powerset_union {A B : Finset ι} (h : Disjoint A B) (F : Finset ι → ℝ) :
    ∑ σ ∈ (A ∪ B).powerset, F σ = ∑ a ∈ A.powerset, ∑ b ∈ B.powerset, F (a ∪ b) := by
  induction A using Finset.induction_on generalizing F with
  | empty => simp
  | insert e A he ih =>
    have hA : Disjoint A B := (disjoint_insert_left.1 h).2
    have hB : e ∉ B := (disjoint_insert_left.1 h).1
    rw [insert_union, sum_powerset_insert (by simp [he, hB]), sum_powerset_insert he, ih hA,
      ih hA]
    simp only [insert_union]

theorem keep_feasible {S : Finset ι} (hS : Keepable g S) : Feasible (keep p g S) := by
  classical
  intro k
  let E := S.filter (Splits g k)
  let R := S.filter fun e => ¬ ∃ i : Fin n, i.val < k ∧ g i = e
  let A := S.filter fun e => ∃ i : Fin n, i.val < k ∧ g i = e
  have hAR : Disjoint A R := disjoint_filter_filter_not _ _ _
  have hSAR : S = A ∪ R := (filter_union_filter_not_eq _ _).symm
  have hE : E.card ≤ 1 := card_le_one.2 fun e he f hf =>
    hS k e (mem_filter.1 he).1 f (mem_filter.1 hf).1 (mem_filter.1 he).2 (mem_filter.1 hf).2
  let wB : Finset ι → Finset ι → ℝ := fun a b => amp p (a ∪ b)
  -- amplitudes factor over the two sides
  let cA : Finset ι → ℝ := fun a => (∏ e ∈ a, √(p e)) * ∏ e ∈ A \ a, √(1 - p e)
  let cR : Finset ι → ℝ := fun b => (∏ e ∈ b, √(p e)) * ∏ e ∈ Rᶜ \ A ∪ (R \ b), √(1 - p e)
  have hamp : ∀ a ∈ A.powerset, ∀ b ∈ R.powerset, amp p (a ∪ b) = cA a * cR b := by
    intro a ha b hb
    have ha := mem_powerset.1 ha
    have hb := mem_powerset.1 hb
    have hab : Disjoint a b := disjoint_of_subset_left ha (disjoint_of_subset_right hb hAR)
    have e : (a ∪ b)ᶜ = (A \ a) ∪ (Rᶜ \ A ∪ (R \ b)) := by
      ext v
      have h1 := @ha v; have h2 := @hb v
      have h3 : v ∈ A → v ∉ R := fun h h' => disjoint_left.1 hAR h h'
      simp only [mem_compl, mem_union, mem_sdiff]; tauto
    have hd : Disjoint (A \ a) (Rᶜ \ A ∪ (R \ b)) := disjoint_left.2 fun v h h' => by
      have h1 := (mem_sdiff.1 h).1
      rcases mem_union.1 h' with h' | h'
      · exact (mem_sdiff.1 h').2 h1
      · exact disjoint_left.1 hAR h1 (mem_sdiff.1 h').1
    simp only [amp, cA, cR]
    rw [prod_union hab, e, prod_union hd]; ring
  let right : Finset ι → (Fin n → Bool) → ℝ := fun τ w =>
    ∑ b ∈ R.powerset, if (∀ i : Fin n, k ≤ i.val → w i = decide (g i ∈ τ ∪ b)) then cR b else 0
  have hrow : ∀ z, (unfold k (keep p g S)).row z
      ∈ Submodule.span ℝ (Set.range fun τ : E.powerset => right τ.1) := by
    intro z
    have e : (unfold k (keep p g S)).row z = ∑ a ∈ A.powerset,
        (if (∀ i : Fin n, i.val < k → z i = decide (g i ∈ a)) then cA a else 0) •
          right (a ∩ E) := by
      funext w
      have hw : (unfold k (keep p g S)).row z w
          = keep p g S (fun i => if i.val < k then z i else w i) := rfl
      rw [hw, keep]
      conv_lhs => rw [hSAR]
      rw [sum_powerset_union hAR, Finset.sum_apply]
      refine sum_congr rfl fun a ha => ?_
      simp only [Pi.smul_apply, smul_eq_mul, right, mul_sum]
      refine sum_congr rfl fun b hb => ?_
      have ha' := mem_powerset.1 ha
      have hb' := mem_powerset.1 hb
      have key : ((fun i => if i.val < k then z i else w i) = bits g (a ∪ b)) ↔
          (∀ i : Fin n, i.val < k → z i = decide (g i ∈ a)) ∧
          (∀ i : Fin n, k ≤ i.val → w i = decide (g i ∈ a ∩ E ∪ b)) := by
        have hl : ∀ i : Fin n, i.val < k → (g i ∈ a ∪ b ↔ g i ∈ a) := by
          intro i hi
          have : g i ∉ b := fun h => (mem_filter.1 (hb' h)).2 ⟨i, hi, rfl⟩
          simp [this]
        have hr : ∀ i : Fin n, k ≤ i.val → (g i ∈ a ∪ b ↔ g i ∈ a ∩ E ∪ b) := by
          intro i hi
          have : g i ∈ a → g i ∈ E := fun h =>
            mem_filter.2 ⟨(mem_filter.1 (ha' h)).1, (mem_filter.1 (ha' h)).2, i, hi, rfl⟩
          simp only [mem_union, mem_inter]; tauto
        constructor
        · intro h
          refine ⟨fun i hi => ?_, fun i hi => ?_⟩
          · have := congrFun h i
            simp only [hi, ite_true, bits, hl i hi] at this; exact this
          · have := congrFun h i
            simp only [not_lt.2 hi, ite_false, bits, hr i hi] at this; exact this
        · rintro ⟨h1, h2⟩
          funext i
          by_cases hi : i.val < k
          · simp only [hi, ite_true, bits, hl i hi]; exact h1 i hi
          · simp only [hi, ite_false, bits, hr i (not_lt.1 hi)]; exact h2 i (not_lt.1 hi)
      by_cases h1 : ∀ i : Fin n, i.val < k → z i = decide (g i ∈ a)
      · by_cases h2 : ∀ i : Fin n, k ≤ i.val → w i = decide (g i ∈ a ∩ E ∪ b)
        · rw [ite_eq_left (key.2 ⟨h1, h2⟩), ite_eq_left h1, ite_eq_left h2, hamp a ha b hb]
        · rw [ite_eq_right fun h => h2 (key.1 h).2, ite_eq_right h2, mul_zero]
      · rw [ite_eq_right fun h => h1 (key.1 h).1, ite_eq_right h1, zero_mul]
    rw [e]
    exact Submodule.sum_mem _ fun a _ => Submodule.smul_mem _ _
      (Submodule.subset_span ⟨⟨a ∩ E, mem_powerset.2 inter_subset_right⟩, rfl⟩)
  rw [← Matrix.finrank_span_range_row]
  refine (Submodule.finrank_mono (Submodule.span_le.2 ?_)).trans
    ((finrank_range_le_card (R := ℝ) (fun τ : E.powerset => right τ.1)).trans ?_)
  · rintro _ ⟨z, rfl⟩; exact hrow z
  · rw [Fintype.card_coe, card_powerset]
    calc 2 ^ E.card ≤ 2 ^ 1 := Nat.pow_le_pow_right (by norm_num) hE
      _ = 2 := by norm_num

/-- **Main theorem.** On a chain of any length, with any group sizes and strengths in `[0, 1/2]`,
some set `S` of whole groups gives the least squared error among all tensors of bond dimension two,
and that error is the smallest `loss` over keepable sets. -/
theorem isLeast_error (p : ι → ℝ) (g : Fin n → ι) (hp0 : ∀ e, 0 ≤ p e)
    (hp1 : ∀ e, p e ≤ 1 / 2) (hg : Function.Surjective g) :
    ∃ U, IsLeast {d | ∃ X : Tensor n, Feasible X ∧ d = err (target p g) X} U ∧
      IsLeast {d | ∃ S : Finset ι, Keepable g S ∧ d = loss p S} U := by
  classical
  have hne : (univ.filter fun S : Finset ι => Keepable g S).Nonempty :=
    ⟨∅, mem_filter.2 ⟨mem_univ _, fun _ e he => absurd he (notMem_empty e)⟩⟩
  obtain ⟨S, hS, hmin⟩ := exists_min_image _ (loss p) hne
  have hS := (mem_filter.1 hS).2
  refine ⟨loss p S, ⟨⟨keep p g S, keep_feasible hS, (keep_err hp0 hp1 hg S).symm⟩, ?_⟩,
    ⟨S, hS, rfl⟩, ?_⟩
  · rintro _ ⟨X, hX, rfl⟩
    obtain ⟨S', h1, h2⟩ := lower_bound hp0 hp1 hg X hX
    exact (hmin S' (mem_filter.2 ⟨mem_univ _, h1⟩)).trans h2
  · rintro _ ⟨S', h, rfl⟩
    exact hmin S' (mem_filter.2 ⟨mem_univ _, h⟩)

end target

end ChainRankTwo
