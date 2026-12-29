import ChainRankTwo.KyFan

/-! Tensors on a chain, unfoldings, and right-canonical frames of width two. -/

namespace ChainRankTwo

open Finset

/-- Real tensors with `n` binary sites. -/
abbrev Tensor (n : ℕ) := (Fin n → Bool) → ℝ

/-- Entrywise (Frobenius) inner product. -/
def dot {Z : Type*} [Fintype Z] (f y : Z → ℝ) : ℝ := ∑ z, f z * y z

/-- Unfolding at the cut before site `k`: rows fix the sites `< k`, columns the sites `≥ k`.
Repeated rows and columns do not change the rank. -/
def unfold {n : ℕ} (k : ℕ) (X : Tensor n) : Matrix (Fin n → Bool) (Fin n → Bool) ℝ :=
  fun z w => X (fun i => if i.val < k then z i else w i)

lemma sum_cons {n : ℕ} (F : (Fin (n + 1) → Bool) → ℝ) :
    ∑ z, F z = ∑ t : Bool, ∑ q : Fin n → Bool, F (Fin.cons t q) := by
  rw [← (Fin.consEquiv fun _ => Bool).sum_comp, Fintype.sum_prod_type]; rfl

section dot
variable {Z : Type*} [Fintype Z]

lemma dot_comm (f y : Z → ℝ) : dot f y = dot y f := by simp [dot, mul_comm]
lemma dot_self_nonneg (f : Z → ℝ) : 0 ≤ dot f f := sum_nonneg fun _ _ => mul_self_nonneg _
lemma dot_lin (f u v : Z → ℝ) (a b : ℝ) :
    dot f (fun z => a * u z + b * v z) = a * dot f u + b * dot f v := by
  simp only [dot, mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun _ _ => by ring

/-- Two orthogonal vectors, each a unit vector or shorter. -/
structure IsFrame (f : Fin 2 → Z → ℝ) : Prop where
  ortho : dot (f 0) (f 1) = 0
  le : ∀ a, dot (f a) (f a) ≤ 1

lemma IsFrame.comb {f : Fin 2 → Z → ℝ} (hf : IsFrame f) (c : Fin 2 → ℝ) :
    dot (fun z => ∑ a, c a * f a z) (fun z => ∑ a, c a * f a z) ≤ ∑ a, c a ^ 2 := by
  have e : dot (fun z => ∑ a, c a * f a z) (fun z => ∑ a, c a * f a z)
      = c 0 ^ 2 * dot (f 0) (f 0) + c 1 ^ 2 * dot (f 1) (f 1)
        + 2 * c 0 * c 1 * dot (f 0) (f 1) := by
    simp only [dot, mul_sum, ← sum_add_distrib, Fin.sum_univ_two]
    exact sum_congr rfl fun _ _ => by ring
  rw [e, hf.ortho, Fin.sum_univ_two]
  nlinarith [mul_le_mul_of_nonneg_left (hf.le 0) (sq_nonneg (c 0)),
    mul_le_mul_of_nonneg_left (hf.le 1) (sq_nonneg (c 1))]

lemma IsFrame.bessel {f : Fin 2 → Z → ℝ} (hf : IsFrame f) (y : Z → ℝ) :
    ∑ a, dot (f a) y ^ 2 ≤ dot y y := by
  set c := fun a => dot (f a) y with hc
  have h0 := dot_self_nonneg (fun z => y z - ∑ a, c a * f a z)
  have e : dot (fun z => y z - ∑ a, c a * f a z) (fun z => y z - ∑ a, c a * f a z)
      = dot y y - 2 * ∑ a, c a ^ 2
        + dot (fun z => ∑ a, c a * f a z) (fun z => ∑ a, c a * f a z) := by
    have : ∑ a, c a ^ 2 = dot y (fun z => ∑ a, c a * f a z) := by
      simp only [Fin.sum_univ_two, dot_lin]
      simp only [hc, dot_comm y]; ring
    rw [this]
    simp only [dot, mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
    refine sum_congr rfl fun _ _ => ?_
    simp only [Fin.sum_univ_two]; ring
  have := hf.comb c
  rw [e] at h0
  change ∑ a, c a ^ 2 ≤ _
  linarith

lemma exists_frame (V : Submodule ℝ (Z → ℝ)) (hV : Module.finrank ℝ V ≤ 2) :
    ∃ f : Fin 2 → Z → ℝ, IsFrame f ∧ (∀ a, f a ∈ V) ∧
      ∀ v ∈ V, v = fun z => ∑ a, dot (f a) v * f a z := by
  classical
  have key : ∃ d ≤ 2, ∃ b : Fin d → Z → ℝ,
      (∀ i j, dot (b i) (b j) = if i = j then 1 else 0) ∧ (∀ i, b i ∈ V) ∧
      ∀ v ∈ V, v = fun z => ∑ i, dot (b i) v * b i z := by
    let L := (WithLp.linearEquiv 2 ℝ (Z → ℝ)).symm
    let W : Submodule ℝ (EuclideanSpace ℝ Z) := V.map L.toLinearMap
    have hW : Module.finrank ℝ W ≤ 2 := by
      rw [LinearEquiv.finrank_map_eq]; exact hV
    let b := stdOrthonormalBasis ℝ W
    have inner_eq : ∀ u v : EuclideanSpace ℝ Z,
        inner ℝ u v = dot (fun z => u z) (fun z => v z) := by
      intro u v
      simp only [PiLp.inner_apply, dot, RCLike.inner_apply, conj_trivial]
      exact sum_congr rfl fun _ _ => mul_comm _ _
    refine ⟨_, hW, fun i z => (b i : EuclideanSpace ℝ Z) z, ?_, ?_, ?_⟩
    · intro i j
      rw [← inner_eq, ← Submodule.coe_inner]
      exact orthonormal_iff_ite.1 b.orthonormal i j
    · intro i
      obtain ⟨v, hv, h⟩ := (b i).2
      have : (fun z => (b i : EuclideanSpace ℝ Z) z) = v := by rw [← h]; rfl
      change (fun z => (b i : EuclideanSpace ℝ Z) z) ∈ V
      rw [this]; exact hv
    · intro v hv
      let w : W := ⟨L v, v, hv, rfl⟩
      have h := b.sum_repr w
      have h2 := congrArg (fun u : W => (u : EuclideanSpace ℝ Z)) h
      funext z
      have h3 := congrArg (fun u : EuclideanSpace ℝ Z => u z) h2
      simp only [Submodule.coe_sum, Submodule.coe_smul, WithLp.ofLp_sum, WithLp.ofLp_smul,
        Finset.sum_apply, Pi.smul_apply, smul_eq_mul] at h3
      rw [show v z = (w : EuclideanSpace ℝ Z) z from rfl, ← h3]
      refine sum_congr rfl fun i _ => ?_
      rw [b.repr_apply_apply, Submodule.coe_inner, inner_eq]
      rfl
  obtain ⟨d, hd, b, h1, h2, h3⟩ := key
  interval_cases d
  · refine ⟨fun _ _ => 0, ⟨by simp [dot], by simp [dot]⟩, fun _ => V.zero_mem, ?_⟩
    intro v hv; have := h3 v hv; simpa using this
  · refine ⟨![b 0, fun _ => 0], ⟨by simp [dot], ?_⟩, ?_, ?_⟩
    · intro a; fin_cases a
      · simpa using (h1 0 0).le
      · simp [dot]
    · intro a; fin_cases a
      · exact h2 0
      · exact V.zero_mem
    · intro v hv; have := h3 v hv; simpa [Fin.sum_univ_two] using this
  · exact ⟨b, ⟨by simpa using h1 0 1, fun a => by simpa using (h1 a a).le⟩, h2, h3⟩

end dot

/-- A frame generated from right to left by contractions of width two. -/
def Good : (n : ℕ) → (Fin 2 → Tensor n) → Prop
  | 0, f => ∀ q, ∑ a, f a q ^ 2 ≤ 1
  | n + 1, f => ∃ f' : Fin 2 → Tensor n, Good n f' ∧ ∃ C, IsContr C ∧
      ∀ a t q, f a (Fin.cons t q) = ∑ b, C a t b * f' b q

/-- Row span at cut `k` of a family of tensors. -/
def rows {P : Type} {n : ℕ} (F : P → Tensor n) (k : ℕ) : Submodule ℝ (Tensor n) :=
  Submodule.span ℝ (Set.range fun pz : P × (Fin n → Bool) =>
    fun w => F pz.1 (fun i => if i.val < k then pz.2 i else w i))

lemma mem_rows {P : Type} {n : ℕ} (F : P → Tensor n) (p : P) : F p ∈ rows F 0 :=
  Submodule.subset_span ⟨(p, fun _ => false), by simp⟩

theorem exists_good : ∀ (n : ℕ) (P : Type) (F : P → Tensor n),
    (∀ k, Module.finrank ℝ (rows F k) ≤ 2) →
    ∃ f : Fin 2 → Tensor n, IsFrame f ∧ Good n f ∧ (∀ a, f a ∈ rows F 0) ∧
      ∀ v ∈ rows F 0, v = fun z => ∑ a, dot (f a) v * f a z := by
  intro n
  induction n with
  | zero =>
    intro P F h
    obtain ⟨f, h1, h2, h3⟩ := exists_frame _ (h 0)
    refine ⟨f, h1, ?_, h2, h3⟩
    intro q
    have h4 := h1.bessel (fun _ => 1)
    have e : ∀ v w : Tensor 0, dot v w = v q * w q := fun v w => by
      rw [dot, Fintype.sum_eq_single q fun z hz => absurd (Subsingleton.elim z q) hz]
    simpa only [e, mul_one, one_pow] using h4
  | succ n ih =>
    intro P F h
    let F' : P × Bool → Tensor n := fun pt q => F pt.1 (Fin.cons pt.2 q)
    -- the tail family inherits the rank conditions
    let R : Bool → Tensor (n + 1) →ₗ[ℝ] Tensor n := fun t =>
      { toFun := fun v q => v (Fin.cons t q), map_add' := fun _ _ => rfl,
        map_smul' := fun _ _ => rfl }
    have h' : ∀ k, Module.finrank ℝ (rows F' k) ≤ 2 := by
      intro k
      have hle : rows F' k ≤ (rows F (k + 1)).map (R false) := by
        refine Submodule.span_le.2 ?_
        rintro _ ⟨⟨⟨p, t⟩, z⟩, rfl⟩
        refine ⟨_, Submodule.subset_span ⟨(p, Fin.cons t z), rfl⟩, ?_⟩
        funext w
        change F p _ = F p _
        congr 1; funext i
        refine Fin.cases ?_ (fun i => ?_) i <;> simp
      exact (Submodule.finrank_mono hle).trans
        ((Submodule.finrank_map_le _ _).trans (h (k + 1)))
    obtain ⟨f', g1, g2, _, g4⟩ := ih _ F' h'
    obtain ⟨f, h1, h2, h3⟩ := exists_frame _ (h 0)
    refine ⟨f, h1, ⟨f', g2, fun a t b => dot (f' b) (fun q => f a (Fin.cons t q)), ?_, ?_⟩,
      h2, h3⟩
    · intro c
      let H : Tensor (n + 1) := fun z => ∑ b, c (z 0) b * f' b (Fin.tail z)
      have e : ∀ a, ∑ t, ∑ b, dot (f' b) (fun q => f a (Fin.cons t q)) * c t b
          = dot (f a) H := by
        intro a
        rw [dot, sum_cons]
        refine sum_congr rfl fun t _ => ?_
        simp only [H, Fin.cons_zero, Fin.tail_cons, dot, sum_mul, mul_sum]
        rw [sum_comm]
        exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
      simp only [e]
      refine (h1.bessel H).trans ?_
      rw [dot, sum_cons]
      refine sum_le_sum fun t _ => ?_
      simpa [H, dot] using g1.comb (c t)
    · intro a t q
      have hm : ∀ v ∈ rows F 0, R t v ∈ rows F' 0 := by
        intro v hv
        have : rows F 0 ≤ (rows F' 0).comap (R t) := by
          refine Submodule.span_le.2 ?_
          rintro _ ⟨⟨p, z⟩, rfl⟩
          have := mem_rows F' (p, t)
          simpa [R, F'] using this
        exact this hv
      have := congrFun (g4 _ (hm _ (h2 a))) q
      simpa [R] using this

lemma rows_single {n : ℕ} (X : Tensor n) (k : ℕ) :
    Module.finrank ℝ (rows (fun _ : Unit => X) k) = (unfold k X).rank := by
  rw [← Matrix.finrank_span_range_row]
  have : (Set.range fun pz : Unit × (Fin n → Bool) => fun w =>
      (fun _ : Unit => X) pz.1 (fun i => if i.val < k then pz.2 i else w i))
      = Set.range (unfold k X).row := by
    apply Set.Subset.antisymm
    · rintro _ ⟨⟨_, z⟩, rfl⟩; exact ⟨z, rfl⟩
    · rintro _ ⟨z, rfl⟩; exact ⟨((), z), rfl⟩
  unfold rows
  rw [this]

/-- A tensor whose unfoldings all have rank at most two lies in a frame built by a chain. -/
theorem exists_good_of_rank {n : ℕ} (X : Tensor n) (hX : ∀ k, (unfold k X).rank ≤ 2) :
    ∃ f : Fin 2 → Tensor n, IsFrame f ∧ Good n f ∧ X = fun z => ∑ a, dot (f a) X * f a z := by
  obtain ⟨f, h1, h2, _, h4⟩ := exists_good n Unit (fun _ => X)
    (fun k => (rows_single X k).trans_le (hX k))
  exact ⟨f, h1, h2, h4 X (mem_rows (fun _ : Unit => X) ())⟩

end ChainRankTwo
