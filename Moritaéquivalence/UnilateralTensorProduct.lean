/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/
import Moritaéquivalence.BalancedTensorProduct

/-!
# Produit tensoriel balancé « unilatéral » de bimodules

Soient `R` un anneau commutatif, `B` et `A` deux `R`-algèbres, `P` un `(B, A)`-bimodule sur `R`
et `M` un `A`-module à gauche. Le produit tensoriel balancé `P ⊗_A M` (instancié via
`BalancedTensorProduct R A P M`, c'est-à-dire le quotient `(P ⊗_R M) ⧸ rel` où `rel` est engendré
par les relations `(op a • p) ⊗ m - p ⊗ (a • m)`) est muni d'une **action à gauche de `B`** héritée
de l'action de `B` sur `P` : c'est le tenseur « unilatéral », seul côté qui subsiste lorsque le
second facteur `M` n'est qu'un module à gauche (et non un bimodule).

Contrairement à `RectTensorProduct.lean` — où les deux facteurs sont des bimodules et le résultat
un `(L, Rt)`-bimodule — ici le résultat `P ⊗_A M` est uniquement un `B`-module à gauche, compatible
avec `R` (`IsScalarTower R B`). Les instances `SMul`/`Module` sont déclarées avec `priority := low`
afin de ne pas entrer en conflit avec les instances symétriques de `BalancedTensorProduct.lean` et
`RectTensorProduct.lean` lorsque les anneaux se spécialisent.

Ce fichier fournit également la **propriété universelle** (factorisation des applications
`R`-bilinéaires équilibrées), brique du foncteur de tensorisation `P ⊗_A -` construit plus bas.
-/

open TensorProduct MulOpposite

set_option linter.unusedSectionVars false

section Unilateral

variable (R : Type*) [CommRing R]
variable (B : Type*) [Ring B] [Algebra R B]
variable (A : Type*) [Ring A] [Algebra R A]
variable (P : Type*) [AddCommGroup P] [Module R P] [Module B P] [Module Aᵐᵒᵖ P]
  [Bimodule R B A P]
variable (M : Type*) [AddCommGroup M] [Module R M] [Module A M] [IsScalarTower R A M]

/-! ### Action à gauche de `B` sur `P ⊗_A M` -/

/-- Action à gauche de `B` sur `P ⊗[R] M` agissant sur le premier facteur : `p ⊗ m ↦ (b • p) ⊗ m`. -/
private def unilateralLeftMulRaw (b : B) : P ⊗[R] M →ₗ[R] P ⊗[R] M :=
  TensorProduct.map
    { toFun := fun p => b • p
      map_add' := fun p₁ p₂ => smul_add b p₁ p₂
      map_smul' := fun r p => smul_comm b r p }
    LinearMap.id

/-- `unilateralLeftMulRaw` préserve la relation d'équilibrage sur `A`. -/
private theorem unilateralLeftMulRaw_mem_rel (b : B) {z : P ⊗[R] M}
    (hz : z ∈ BalancedTensorProduct.rel R A P M) :
    unilateralLeftMulRaw R B A P M b z ∈ BalancedTensorProduct.rel R A P M := by
  refine Submodule.span_induction (fun y hy => ?_) (by simp)
    (fun u v _ _ hu hv => by rw [map_add]; exact Submodule.add_mem _ hu hv)
    (fun r u _ hu => by rw [map_smul]; exact Submodule.smul_mem _ r hu) hz
  rcases hy with ⟨p, a, m, rfl⟩
  simp only [unilateralLeftMulRaw, map_sub, TensorProduct.map_tmul, LinearMap.coe_mk, AddHom.coe_mk,
    LinearMap.id_coe, id_eq]
  rw [smul_comm b (op a) p]
  exact Submodule.subset_span ⟨b • p, a, m, rfl⟩

/-- Action à gauche de `B` sur le quotient `P ⊗_A M`. -/
private def unilateralLeftMul (b : B) :
    BalancedTensorProduct R A P M →ₗ[R] BalancedTensorProduct R A P M :=
  Submodule.mapQ (BalancedTensorProduct.rel R A P M) (BalancedTensorProduct.rel R A P M)
    (unilateralLeftMulRaw R B A P M b) (fun _ hx => unilateralLeftMulRaw_mem_rel R B A P M b hx)

instance (priority := low) : SMul B (BalancedTensorProduct R A P M) where
  smul b z := unilateralLeftMul R B A P M b z

/-- L'action de `B` commute au tenseur élémentaire : `b • (p ⊗ m) = (b • p) ⊗ m`. -/
theorem unilateral_smul_tmul_left (b : B) (p : P) (m : M) :
    b • BalancedTensorProduct.tmul R A P M p m =
      BalancedTensorProduct.tmul R A P M (b • p) m := rfl

instance (priority := low) : Module B (BalancedTensorProduct R A P M) where
  one_smul z := by
    induction z using BalancedTensorProduct.induction_on with
    | tmul p m => rw [unilateral_smul_tmul_left, one_smul]
    | add z w hz hw =>
      change unilateralLeftMul R B A P M 1 (z + w) = z + w
      rw [map_add]
      exact congrArg₂ (· + ·) hz hw
  mul_smul b₁ b₂ z := by
    induction z using BalancedTensorProduct.induction_on with
    | tmul p m =>
        calc
          (b₁ * b₂) • BalancedTensorProduct.tmul R A P M p m
              = BalancedTensorProduct.tmul R A P M ((b₁ * b₂) • p) m := by rfl
          _ = BalancedTensorProduct.tmul R A P M (b₁ • b₂ • p) m := by rw [mul_smul]
          _ = b₁ • b₂ • BalancedTensorProduct.tmul R A P M p m := by rfl
    | add z w hz hw =>
      change unilateralLeftMul R B A P M (b₁ * b₂) (z + w) =
        unilateralLeftMul R B A P M b₁ (unilateralLeftMul R B A P M b₂ (z + w))
      simp only [map_add]
      exact congrArg₂ (· + ·) hz hw
  smul_zero b := map_zero (unilateralLeftMul R B A P M b)
  smul_add b z w := map_add (unilateralLeftMul R B A P M b) z w
  add_smul b₁ b₂ z := by
    induction z using BalancedTensorProduct.induction_on with
    | tmul p m =>
      simp only [unilateral_smul_tmul_left, add_smul]
      change Submodule.Quotient.mk (((b₁ • p) + (b₂ • p)) ⊗ₜ[R] m) = _
      rw [TensorProduct.add_tmul, Submodule.Quotient.mk_add]
      rfl
    | add z w hz hw =>
      change unilateralLeftMul R B A P M (b₁ + b₂) (z + w) =
        unilateralLeftMul R B A P M b₁ (z + w) + unilateralLeftMul R B A P M b₂ (z + w)
      change unilateralLeftMul R B A P M (b₁ + b₂) z =
        unilateralLeftMul R B A P M b₁ z + unilateralLeftMul R B A P M b₂ z at hz
      change unilateralLeftMul R B A P M (b₁ + b₂) w =
        unilateralLeftMul R B A P M b₁ w + unilateralLeftMul R B A P M b₂ w at hw
      simp only [map_add]
      rw [hz, hw]
      abel
  zero_smul z := by
    induction z using BalancedTensorProduct.induction_on with
    | tmul p m =>
      simp only [unilateral_smul_tmul_left, zero_smul]
      change Submodule.Quotient.mk ((0 : P) ⊗ₜ[R] m) = 0
      rw [TensorProduct.zero_tmul, Submodule.Quotient.mk_zero]
    | add z w hz hw =>
      change unilateralLeftMul R B A P M 0 (z + w) = 0
      change unilateralLeftMul R B A P M 0 z = 0 at hz
      change unilateralLeftMul R B A P M 0 w = 0 at hw
      rw [map_add, hz, hw, add_zero]

/-! ### Compatibilité avec `R` : `P ⊗_A M` est un `B`-module à gauche sur `R` -/

instance : IsScalarTower R B (BalancedTensorProduct R A P M) where
  smul_assoc r b z := by
    induction z using BalancedTensorProduct.induction_on with
    | tmul p m =>
      simp only [unilateral_smul_tmul_left]
      change BalancedTensorProduct.tmul R A P M ((r • b) • p) m =
        Submodule.Quotient.mk (r • ((b • p) ⊗ₜ[R] m))
      rw [smul_assoc, TensorProduct.smul_tmul']
      rfl
    | add z w hz hw => simp [smul_add, hz, hw]

/-! ### Propriété universelle -/

/-- Propriété universelle du tenseur unilatéral : toute application `R`-bilinéaire équilibrée
`f : P × M → N` (équilibrée sur `A`) se factorise le long de `P ⊗_A M`. C'est la brique du
foncteur de tensorisation. -/
noncomputable def unilateralLift {N : Type*} [AddCommGroup N] [Module R N]
    (f : P →ₗ[R] M →ₗ[R] N)
    (hf : ∀ (p : P) (a : A) (m : M), f (op a • p) m = f p (a • m)) :
    BalancedTensorProduct R A P M →ₗ[R] N :=
  BalancedTensorProduct.lift R A P M f hf

/-- La factorisation universelle envoie le tenseur élémentaire `p ⊗ m` sur `f p m`. -/
theorem unilateralLift_tmul {N : Type*} [AddCommGroup N] [Module R N]
    (f : P →ₗ[R] M →ₗ[R] N)
    (hf : ∀ (p : P) (a : A) (m : M), f (op a • p) m = f p (a • m))
    (p : P) (m : M) :
    unilateralLift R A P M f hf
      (BalancedTensorProduct.tmul R A P M p m) = f p m :=
  BalancedTensorProduct.lift_tmul R A P M f hf p m

end Unilateral