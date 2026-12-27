/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/
import Mathlib.LinearAlgebra.TensorProduct.Finiteness
import Mathlib.Algebra.Module.Projective
import Mathlib.RingTheory.Finiteness.Basic
import Mathlib.Algebra.Module.BigOperators
import Moritaéquivalence.BalancedTensorProduct
import Moritaéquivalence.ProjectiveModule

/-!
# Bimodules inversibles : projectivité, idéal trace et fidèle projectivité

Ce fichier développe la notion de **bimodule inversible** (équivalence de Morita) et
démontre que ses modules à gauche et à droite sont **fidèlement projectifs**.

* `IsInvertibleBimodule R A B P Q` : un `(A,B)`-bimodule `P` est inversible s'il existe des
  isomorphismes de bimodules `φ : P ⊗_B Q ≃ A` et `ψ : Q ⊗_A P ≃ B`, compatibles ;
* `exists_sum_phi_tmul_eq_one` / `exists_sum_psi_tmul_eq_one` : relations de dualité
  `1_A = ∑ φ(p_j ⊗ q_j)` et `1_B = ∑ ψ(q_j ⊗ p_j)` ;
* `projective_left_finite` / `projective_right_finite` : un bimodule inversible est projectif
  et de type fini à gauche sur `A` et à droite sur `B` (base duale finie) ;
* `traceIdeal A P` : l'idéal trace `Tr_A(P) = ∑_{f ∈ Hom_A(P,A)} Im(f)` ;
* `traceIdeal_eq_top_left` / `traceIdeal_eq_top_right` : pour un bimodule inversible, l'idéal
  trace vaut `⊤`, i.e. `P` est un générateur ;
* `IsFaithfullyProjectiveLeft` / `IsFaithfullyProjectiveRight` : projectif de type fini **et**
  générateur ;
* `invertible_bimodule_faithfully_projective_left` / `..._right` : un bimodule inversible est
  fidèlement projectif à gauche et à droite.
-/

open TensorProduct MulOpposite BigOperators Submodule

set_option linter.unusedSectionVars false

section

variable (R : Type*) [CommRing R]
variable (A : Type*) [Ring A] [Algebra R A]
variable (B : Type*) [Ring B] [Algebra R B]
variable (P : Type*) [AddCommGroup P] [Module R P] [Module A P] [Module Bᵐᵒᵖ P]
  [Bimodule R A B P]
variable (Q : Type*) [AddCommGroup Q] [Module R Q] [Module B Q] [Module Aᵐᵒᵖ Q]
  [Bimodule R B A Q]

theorem BalancedTensorProduct.exists_sum_tmul_eq_balanced {x : BalancedTensorProduct R B P Q} :
    ∃ (k : ℕ) (p : Fin k → P) (q : Fin k → Q),
      x = ∑ j, BalancedTensorProduct.tmul R B P Q (p j) (q j) := by
  have hsurj : Function.Surjective (BalancedTensorProduct.rel R B P Q).mkQ :=
    Submodule.mkQ_surjective _
  obtain ⟨y, hy⟩ := hsurj x
  obtain ⟨k, p, q, hy'⟩ := TensorProduct.exists_sum_tmul_eq y
  refine ⟨k, p, q, ?_⟩
  rw [← hy, hy', map_sum]
  simp only [Submodule.mkQ_apply, BalancedTensorProduct.tmul]

/-- Structure d'un `(A, B)`-bimodule inversible : il existe des isomorphismes
`φ : P ⊗_B Q ≃ A` et `ψ : Q ⊗_A P ≃ B` (compatibles aux actions) vérifiant la condition
d'associativité `φ(x ⊗ q) • y = x • ψ(q ⊗ y)`. La structure porte les données des
isomorphismes (et non seulement leur existence), ce qui facilite le développement. -/
structure IsInvertibleBimodule where
  /-- `φ : P ⊗_B Q → A`, isomorphisme R-linéaire, à gauche A-linéaire. -/
  phi : BalancedTensorProduct R B P Q ≃ₗ[R] A
  /-- `φ` est à gauche A-linéaire. -/
  phi_smul : ∀ (a : A) (z : BalancedTensorProduct R B P Q), phi (a • z) = a • phi z
  /-- `ψ : Q ⊗_A P → B`, isomorphisme R-linéaire, à droite B-linéaire. -/
  psi : BalancedTensorProduct R A Q P ≃ₗ[R] B
  /-- `ψ` est à droite B-linéaire. -/
  psi_smul : ∀ (z : BalancedTensorProduct R A Q P) (b : B), psi (op b • z) = op b • psi z
  /-- Condition d'associativité (compatibilité de Morita). -/
  compat : ∀ (x y : P) (q : Q),
    phi (BalancedTensorProduct.tmul R B P Q x q) • y =
      op (psi (BalancedTensorProduct.tmul R A Q P q y)) • x

variable {h : IsInvertibleBimodule R A B P Q}

/-- De la surjectivité de `ψ` : `1_B = ∑ j, ψ(q_j ⊗ p_j)` pour un family fini. -/
theorem exists_sum_psi_tmul_eq_one :
    ∃ (k : ℕ) (q : Fin k → Q) (p : Fin k → P),
      ∑ j, h.psi (BalancedTensorProduct.tmul R A Q P (q j) (p j)) = 1 := by
  obtain ⟨k, q, p, hk⟩ :=
    BalancedTensorProduct.exists_sum_tmul_eq_balanced (x := h.psi.symm 1)
  refine ⟨k, q, p, ?_⟩
  have := congrArg h.psi hk
  simp only [LinearEquiv.apply_symm_apply, map_sum] at this
  exact this.symm

/-- De la surjectivité de `φ` : `1_A = ∑ j, φ(p_j ⊗ q_j)` pour un family fini. -/
theorem exists_sum_phi_tmul_eq_one :
    ∃ (k : ℕ) (p : Fin k → P) (q : Fin k → Q),
      ∑ j, h.phi (BalancedTensorProduct.tmul R B P Q (p j) (q j)) = 1 := by
  obtain ⟨k, p, q, hk⟩ :=
    BalancedTensorProduct.exists_sum_tmul_eq_balanced (x := h.phi.symm 1)
  refine ⟨k, p, q, ?_⟩
  have := congrArg h.phi hk
  simp only [LinearEquiv.apply_symm_apply, map_sum] at this
  exact this.symm
/-- `tmul` est additif dans sa première variable. -/
theorem tmul_add (x y : P) (q : Q) :
    BalancedTensorProduct.tmul R B P Q (x + y) q =
      BalancedTensorProduct.tmul R B P Q x q + BalancedTensorProduct.tmul R B P Q y q := by
  simp only [BalancedTensorProduct.tmul, TensorProduct.add_tmul, Submodule.Quotient.mk_add]
/-- **Fidélité à gauche** : si `c ∈ A` annihile `P` à gauche (`c • y = 0` pour tout `y ∈ P`),
alors `c = 0`. La fidélité gauche de `P` comme `A`-module à gauche se démontre via la relation de
dualité `1_A = ∑_j φ(p_j ⊗ q_j)` et la A-linéarité `phi_smul` de `φ`. -/
theorem eq_zero_of_smul_eq_zero (hB : IsInvertibleBimodule R A B P Q) (c : A)
    (hc : ∀ (y : P), c • y = 0) : c = 0 := by
  obtain ⟨k, p, q, hk⟩ := exists_sum_phi_tmul_eq_one (h := hB)
  have hf : ∀ (j : Fin k), c • hB.phi (BalancedTensorProduct.tmul R B P Q (p j) (q j)) = 0 := by
    intro j
    have h1 : c • BalancedTensorProduct.tmul R B P Q (p j) (q j) = 0 := by
      rw [BalancedTensorProduct.smul_tmul_left, hc (p j), BalancedTensorProduct.tmul,
        TensorProduct.zero_tmul, Submodule.Quotient.mk_zero]
    rw [← hB.phi_smul, h1]
    simp
  have h2 : (∑ j, c • hB.phi (BalancedTensorProduct.tmul R B P Q (p j) (q j))) = c := by
    rw [← Finset.smul_sum, hk]
    simp
  rw [← h2]
  exact Finset.sum_eq_zero fun j _ => hf j

/-- **Fidélité à droite** : si `d ∈ B` annihile `P` à droite (`op d • x = 0` pour tout `x ∈ P`),
alors `d = 0`. La fidélité droite de `P` comme `Bᵐᵒᵖ`-module à gauche se démontre via la relation de
dualité `1_B = ∑_j ψ(q_j ⊗ p_j)` et la droite-B-linéarité `psi_smul` de `ψ`. -/
theorem eq_zero_of_smul_right_eq_zero (hB : IsInvertibleBimodule R A B P Q) (d : B)
    (hd : ∀ (x : P), op d • x = 0) : d = 0 := by
  obtain ⟨k, q, p, hk⟩ := exists_sum_psi_tmul_eq_one (h := hB)
  have hf : ∀ (j : Fin k),
      hB.psi (BalancedTensorProduct.tmul R A Q P (q j) (p j)) * d = 0 := by
    intro j
    have h1 : op d • BalancedTensorProduct.tmul R A Q P (q j) (p j) = 0 := by
      rw [BalancedTensorProduct.smul_tmul_right, hd (p j), BalancedTensorProduct.tmul,
        TensorProduct.tmul_zero, Submodule.Quotient.mk_zero]
    have h2 : hB.psi (op d • BalancedTensorProduct.tmul R A Q P (q j) (p j)) =
        hB.psi (BalancedTensorProduct.tmul R A Q P (q j) (p j)) * d := by
      rw [hB.psi_smul, op_smul_eq_mul]
    rw [← h2, h1]
    simp
  have hd1 : d = (1 : B) * d := by simp
  rw [hd1, ← hk, Finset.sum_mul]
  exact Finset.sum_eq_zero fun j _ => hf j

/-- Un `(A,B)`-bimodule inversible est projectif et de type fini à gauche sur `A`. -/
theorem projective_left_finite (hB : IsInvertibleBimodule R A B P Q) :
    Module.Projective A P ∧ Module.Finite A P := by
  obtain ⟨k, q, p, hk⟩ := exists_sum_psi_tmul_eq_one (h := hB)
  -- applications `f_j : P →ₗ[A] A`, `f_j(x) = φ(x ⊗ q_j)`
  let f : Fin k → (P →ₗ[A] A) := fun j =>
    { toFun := fun x => hB.phi (BalancedTensorProduct.tmul R B P Q x (q j))
      map_add' := fun x y => by rw [tmul_add R B P Q x y (q j), map_add]
      map_smul' := fun a x => by
        rw [← BalancedTensorProduct.smul_tmul_left, hB.phi_smul]
        rfl }
  -- base duale : `∑ j, f_j(x) • p_j = x`
  have db : ∀ x : P, ∑ j, f j x • p j = x := by
    intro x
    calc ∑ j, f j x • p j
        = ∑ j, op (hB.psi (BalancedTensorProduct.tmul R A Q P (q j) (p j))) • x := by
          congr; ext j; exact hB.compat x (p j) (q j)
      _ = op (∑ j, hB.psi (BalancedTensorProduct.tmul R A Q P (q j) (p j))) • x := by
          have hsum : (∑ j, op (hB.psi (BalancedTensorProduct.tmul R A Q P (q j) (p j)))) =
              op (∑ j, hB.psi (BalancedTensorProduct.tmul R A Q P (q j) (p j))) :=
            (map_sum opAddEquiv _ _).symm
          rw [← Finset.sum_smul, hsum]
      _ = op (1 : B) • x := by rw [hk]
      _ = x := one_smul _ _
  -- inclusion `i : P →ₗ[A] (Fin k → A)` et scindement `s : (Fin k → A) →ₗ[A] P`
  let i : P →ₗ[A] (Fin k → A) :=
    { toFun := fun x j => f j x
      map_add' := fun x y => funext fun j => map_add (f j) x y
      map_smul' := fun a x => funext fun j => map_smul (f j) a x }
  let s : (Fin k → A) →ₗ[A] P :=
    { toFun := fun v => ∑ j, v j • p j
      map_add' := fun v w => by
        have : (∑ j, (v + w) j • p j) = ∑ j, (v j • p j + w j • p j) := by
          refine Finset.sum_congr rfl fun j _ => ?_; rw [Pi.add_apply, add_smul]
        rw [this, Finset.sum_add_distrib]
      map_smul' := fun c v => by
        have : (∑ j, (c • v) j • p j) = ∑ j, c • (v j • p j) := by
          refine Finset.sum_congr rfl fun j _ => ?_; rw [Pi.smul_apply, smul_eq_mul, mul_smul]
        rw [this, ← Finset.smul_sum]
        rfl }
  have H : s.comp i = LinearMap.id := by
    ext x
    change ∑ j, f j x • p j = x
    exact db x
  refine ⟨Module.Projective.of_split i s H, ?_⟩
  have hs_surj : Function.Surjective s := by
    intro x
    use i x
    have : (s.comp i) x = x := by rw [H]; rfl
    simpa [LinearMap.comp_apply] using this
  exact Module.Finite.of_surjective s hs_surj

/-- Un `(A,B)`-bimodule inversible est projectif et de type fini à droite sur `B`
(modélisé comme `Bᵐᵒᵖ`-module à gauche). -/
theorem projective_right_finite (hB : IsInvertibleBimodule R A B P Q) :
    Module.Projective Bᵐᵒᵖ P ∧ Module.Finite Bᵐᵒᵖ P := by
  obtain ⟨k, p, q, hk⟩ := exists_sum_phi_tmul_eq_one (h := hB)
  -- applications `g_j : P →ₗ[Bᵐᵒᵖ] Bᵐᵒᵖ`, `g_j(x) = op(ψ(q_j ⊗ x))`
  let g : Fin k → (P →ₗ[Bᵐᵒᵖ] Bᵐᵒᵖ) := fun j =>
    { toFun := fun x => op (hB.psi (BalancedTensorProduct.tmul R A Q P (q j) x))
      map_add' := fun x y => by
        have h : BalancedTensorProduct.tmul R A Q P (q j) (x + y) =
            BalancedTensorProduct.tmul R A Q P (q j) x +
              BalancedTensorProduct.tmul R A Q P (q j) y := by
          simp only [BalancedTensorProduct.tmul, TensorProduct.tmul_add,
            Submodule.Quotient.mk_add]
        rw [h, map_add, op_add]
      map_smul' := fun b x => by
        have h : BalancedTensorProduct.tmul R A Q P (q j) (b • x) =
            b • BalancedTensorProduct.tmul R A Q P (q j) x := by
          rw [← BalancedTensorProduct.smul_tmul_right]
        have hpsi : hB.psi (b • BalancedTensorProduct.tmul R A Q P (q j) x) =
            b • hB.psi (BalancedTensorProduct.tmul R A Q P (q j) x) := by
          have := hB.psi_smul (BalancedTensorProduct.tmul R A Q P (q j) x) (MulOpposite.unop b)
          simpa using this
        rw [h, hpsi]
        simp }
  -- base duale : `∑ j, g_j(x) • p_j = x`
  have db : ∀ x : P, ∑ j, g j x • p j = x := by
    intro x
    calc ∑ j, g j x • p j
        = ∑ j, hB.phi (BalancedTensorProduct.tmul R B P Q (p j) (q j)) • x := by
          congr; ext j; exact (hB.compat (p j) x (q j)).symm
      _ = (∑ j, hB.phi (BalancedTensorProduct.tmul R B P Q (p j) (q j))) • x := by
          rw [← Finset.sum_smul]
      _ = (1 : A) • x := by rw [hk]
      _ = x := one_smul _ _
  -- inclusion `i : P →ₗ[Bᵐᵒᵖ] (Fin k → Bᵐᵒᵖ)` et scindement `s : (Fin k → Bᵐᵒᵖ) →ₗ[Bᵐᵒᵖ] P`
  let i : P →ₗ[Bᵐᵒᵖ] (Fin k → Bᵐᵒᵖ) :=
    { toFun := fun x j => g j x
      map_add' := fun x y => funext fun j => map_add (g j) x y
      map_smul' := fun b x => funext fun j => map_smul (g j) b x }
  let s : (Fin k → Bᵐᵒᵖ) →ₗ[Bᵐᵒᵖ] P :=
    { toFun := fun v => ∑ j, v j • p j
      map_add' := fun v w => by
        have : (∑ j, (v + w) j • p j) = ∑ j, (v j • p j + w j • p j) := by
          refine Finset.sum_congr rfl fun j _ => ?_; rw [Pi.add_apply, add_smul]
        rw [this, Finset.sum_add_distrib]
      map_smul' := fun b v => by
        have : (∑ j, (b • v) j • p j) = ∑ j, b • (v j • p j) := by
          refine Finset.sum_congr rfl fun j _ => ?_; rw [Pi.smul_apply, smul_eq_mul, mul_smul]
        rw [this, ← Finset.smul_sum]
        rfl }
  have H : s.comp i = LinearMap.id := by
    ext x
    change ∑ j, g j x • p j = x
    exact db x
  refine ⟨Module.Projective.of_split i s H, ?_⟩
  have hs_surj : Function.Surjective s := by
    intro x
    use i x
    have : (s.comp i) x = x := by rw [H]; rfl
    simpa [LinearMap.comp_apply] using this
  exact Module.Finite.of_surjective s hs_surj

end
section TraceIdealDef

variable (A : Type*) [Ring A]
variable (P : Type*) [AddCommMonoid P] [Module A P]

/-- L'idéal trace d'un `A`-module à gauche `P` :
`Tr_A(P) = ∑_{f ∈ Hom_A(P,A)} Im(f)`, c'est-à-dire le `A`-sous-module de `A` engendré par
les valeurs `g(x)` pour `g : P →ₗ[A] A` et `x ∈ P`. -/
def traceIdeal : Submodule A A :=
  Submodule.span A {a : A | ∃ (g : P →ₗ[A] A) (x : P), g x = a}

end TraceIdealDef

section FaithfullyProjective

variable (R : Type*) [CommRing R]
variable (A : Type*) [Ring A] [Algebra R A]
variable (B : Type*) [Ring B] [Algebra R B]
variable (P : Type*) [AddCommGroup P] [Module R P] [Module A P] [Module Bᵐᵒᵖ P]
  [Bimodule R A B P]
variable (Q : Type*) [AddCommGroup Q] [Module R Q] [Module B Q] [Module Aᵐᵒᵖ Q]
  [Bimodule R B A Q]

/-- Un `(A,B)`-bimodule inversible : `P` est un générateur à gauche, c'est-à-dire que son
idéal trace est tout `A` (`Tr_A(P) = A`). -/
theorem traceIdeal_eq_top_left (hB : IsInvertibleBimodule R A B P Q) :
    traceIdeal A P = ⊤ := by
  obtain ⟨k, p, q, hk⟩ := exists_sum_phi_tmul_eq_one (h := hB)
  let f : Fin k → (P →ₗ[A] A) := fun j =>
    { toFun := fun x => hB.phi (BalancedTensorProduct.tmul R B P Q x (q j))
      map_add' := fun x y => by rw [tmul_add R B P Q x y (q j), map_add]
      map_smul' := fun a x => by
        rw [← BalancedTensorProduct.smul_tmul_left, hB.phi_smul]
        rfl }
  have h1 : (∑ j, f j (p j)) = (1 : A) := by
    have hstep : (∑ j, f j (p j)) =
        ∑ j, hB.phi (BalancedTensorProduct.tmul R B P Q (p j) (q j)) :=
      Finset.sum_congr rfl fun j _ => rfl
    rw [hstep, hk]
  have hmem : (1 : A) ∈ traceIdeal A P := by
    rw [← h1]
    refine (traceIdeal A P).sum_mem ?_
    intro j _
    exact Submodule.subset_span ⟨f j, p j, rfl⟩
  rw [Submodule.eq_top_iff']
  intro a
  have haa : a • (1 : A) = a := by simp
  rw [← haa]
  exact (traceIdeal A P).smul_mem a hmem

/-- Un `(A,B)`-bimodule inversible : `P` est un générateur à droite, c'est-à-dire que son
idéal trace (Vu `P` comme `Bᵐᵒᵖ`-module à gauche) est tout `B`. -/
theorem traceIdeal_eq_top_right (hB : IsInvertibleBimodule R A B P Q) :
    traceIdeal Bᵐᵒᵖ P = ⊤ := by
  obtain ⟨k, q, p, hk⟩ := exists_sum_psi_tmul_eq_one (h := hB)
  let g : Fin k → (P →ₗ[Bᵐᵒᵖ] Bᵐᵒᵖ) := fun j =>
    { toFun := fun x => op (hB.psi (BalancedTensorProduct.tmul R A Q P (q j) x))
      map_add' := fun x y => by
        have h : BalancedTensorProduct.tmul R A Q P (q j) (x + y) =
            BalancedTensorProduct.tmul R A Q P (q j) x +
              BalancedTensorProduct.tmul R A Q P (q j) y := by
          simp only [BalancedTensorProduct.tmul, TensorProduct.tmul_add,
            Submodule.Quotient.mk_add]
        rw [h, map_add, op_add]
      map_smul' := fun b x => by
        have h : BalancedTensorProduct.tmul R A Q P (q j) (b • x) =
            b • BalancedTensorProduct.tmul R A Q P (q j) x := by
          rw [← BalancedTensorProduct.smul_tmul_right]
        have hpsi : hB.psi (b • BalancedTensorProduct.tmul R A Q P (q j) x) =
            b • hB.psi (BalancedTensorProduct.tmul R A Q P (q j) x) := by
          have := hB.psi_smul (BalancedTensorProduct.tmul R A Q P (q j) x) (MulOpposite.unop b)
          simpa using this
        rw [h, hpsi]
        simp }
  have h1 : (∑ j, g j (p j)) = (1 : Bᵐᵒᵖ) := by
    have hstep : (∑ j, g j (p j)) =
        ∑ j, op (hB.psi (BalancedTensorProduct.tmul R A Q P (q j) (p j))) :=
      Finset.sum_congr rfl fun j _ => rfl
    have hsum : (∑ j, op (hB.psi (BalancedTensorProduct.tmul R A Q P (q j) (p j)))) =
        op (∑ j, hB.psi (BalancedTensorProduct.tmul R A Q P (q j) (p j))) :=
      (map_sum opAddEquiv _ _).symm
    rw [hstep, hsum, hk]
    simp
  have hmem : (1 : Bᵐᵒᵖ) ∈ traceIdeal Bᵐᵒᵖ P := by
    rw [← h1]
    refine (traceIdeal Bᵐᵒᵖ P).sum_mem ?_
    intro j _
    exact Submodule.subset_span ⟨g j, p j, rfl⟩
  rw [Submodule.eq_top_iff']
  intro a
  have haa : a • (1 : Bᵐᵒᵖ) = a := by simp
  rw [← haa]
  exact (traceIdeal Bᵐᵒᵖ P).smul_mem a hmem

/-- Un `(A,B)`-bimodule `P` est **fidèlement projectif à gauche** s'il est projectif et de
type fini à gauche sur `A` **et** s'il est un générateur (idéal trace `= ⊤`). -/
def IsFaithfullyProjectiveLeft : Prop :=
  IsProjectiveLeft A P ∧ Module.Finite A P ∧ traceIdeal A P = ⊤

/-- Un `(A,B)`-bimodule `P` est **fidèlement projectif à droite** s'il est projectif et de
type fini à droite sur `B` (Vu comme `Bᵐᵒᵖ`-module à gauche) **et** s'il est un générateur. -/
def IsFaithfullyProjectiveRight : Prop :=
  IsProjectiveRight B P ∧ Module.Finite Bᵐᵒᵖ P ∧ traceIdeal Bᵐᵒᵖ P = ⊤

/-- Un `(A,B)`-bimodule inversible est fidèlement projectif à gauche. -/
theorem invertible_bimodule_faithfully_projective_left
    (hB : IsInvertibleBimodule R A B P Q) : IsFaithfullyProjectiveLeft A P := by
  refine ⟨?_, ?_, ?_⟩
  · exact (projective_left_finite (hB := hB)).1
  · exact (projective_left_finite (hB := hB)).2
  · exact traceIdeal_eq_top_left (hB := hB)

/-- Un `(A,B)`-bimodule inversible est fidèlement projectif à droite. -/
theorem invertible_bimodule_faithfully_projective_right
    (hB : IsInvertibleBimodule R A B P Q) : IsFaithfullyProjectiveRight B P := by
  refine ⟨?_, ?_, ?_⟩
  · exact (projective_right_finite (hB := hB)).1
  · exact (projective_right_finite (hB := hB)).2
  · exact traceIdeal_eq_top_right (hB := hB)

end FaithfullyProjective
