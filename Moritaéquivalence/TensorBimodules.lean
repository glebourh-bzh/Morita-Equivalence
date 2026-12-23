/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/

import Mathlib.RingTheory.TensorProduct.Basic
import Mathlib.RingTheory.TensorProduct.Maps
import Mathlib.Algebra.Module.Projective
import Mathlib.Algebra.Algebra.Opposite
import Mathlib.LinearAlgebra.Quotient.Basic
import Moritaéquivalence.ABRbimodule

open TensorProduct MulOpposite

section Bimodule

variable (R : Type*) [CommRing R]
variable (A : Type*) [Ring A] [Algebra R A]
variable (B : Type*) [Ring B] [Algebra R B]
variable (M : Type*) [AddCommGroup M] [Module R M]

/-! La classe `Bimodule R A B M` (actions à gauche de `A`, à droite de `B` via $B^{\mathrm{op}}$)
est celle de `ABRbimodule.lean`, importée ci-dessus : la redéfinir ici provoquerait
`environment already contains 'Bimodule'`. -/

section TensorOverB

variable (P : Type*) [AddCommGroup P] [Module R P] [Module A P] [Module Bᵐᵒᵖ P] [Bimodule R A B P]
variable (Q : Type*) [AddCommGroup Q] [Module R Q] [Module B Q] [Module Aᵐᵒᵖ Q] [Bimodule R B A Q]

/-- Sous-$R$-module de $P \otimes_R Q$ engendré par les relations
$(p \cdot b) \otimes_R q - p \otimes_R (b \cdot q)$ pour $p \in P, q \in Q, b \in B$. -/
def TensorBimodule.rel : Submodule R (P ⊗[R] Q) :=
  Submodule.span R { x | ∃ (p : P) (b : B) (q : Q),
    x = ((op b • p) ⊗ₜ[R] q) - (p ⊗ₜ[R] (b • q)) }

/-- Le produit tensoriel $P \otimes_B Q$ sur un anneau $B$ non nécessairement commutatif,
défini comme le quotient $(P \otimes_R Q) / \mathrm{rel}$. -/
abbrev TensorBimodule := (P ⊗[R] Q) ⧸ (TensorBimodule.rel R B P Q)

/-- Tenseur élémentaire $p \otimes_B q$ dans $P \otimes_B Q$. -/
def TensorBimodule.tmul (p : P) (q : Q) : TensorBimodule R B P Q :=
  Submodule.Quotient.mk (p ⊗ₜ[R] q)

/-- Relation d'équilibrage sur $B$ : $(p \cdot b) \otimes_B q = p \otimes_B (b \cdot q)$. -/
theorem TensorBimodule.smul_tmul (p : P) (b : B) (q : Q) :
    TensorBimodule.tmul R B P Q (op b • p) q = TensorBimodule.tmul R B P Q p (b • q) := by
  rw [TensorBimodule.tmul, TensorBimodule.tmul, Submodule.Quotient.eq]
  exact Submodule.subset_span ⟨p, b, q, rfl⟩

/-- Principe d'induction sur $P \otimes_B Q$ à partir des tenseurs élémentaires. -/
@[elab_as_elim]
theorem TensorBimodule.induction_on {motive : TensorBimodule R B P Q → Prop}
    (x : TensorBimodule R B P Q)
    (zero : motive 0)
    (tmul : ∀ p q, motive (TensorBimodule.tmul R B P Q p q))
    (add : ∀ x y, motive x → motive y → motive (x + y)) :
    motive x := by
  induction x using Submodule.Quotient.induction_on with
  | H x =>
    induction x using TensorProduct.induction_on with
    | zero => exact zero
    | tmul p q => exact tmul p q
    | add x y hx hy => exact add _ _ hx hy

/-! ### Action à gauche de $A$ sur $P \otimes_B Q$ -/

private def leftMulRaw (a : A) : P ⊗[R] Q →ₗ[R] P ⊗[R] Q :=
  TensorProduct.map
    { toFun := fun p => a • p
      map_add' := fun p₁ p₂ => smul_add a p₁ p₂
      map_smul' := fun r p => smul_comm a r p }
    LinearMap.id

private theorem leftMulRaw_mem_rel (a : A) {x : P ⊗[R] Q} (hx : x ∈ TensorBimodule.rel R B P Q) :
    leftMulRaw R A B P Q a x ∈ TensorBimodule.rel R B P Q := by
  refine Submodule.span_induction (fun y hy => ?_) (by simp)
    (fun u v _ _ hu hv => by rw [map_add]; exact Submodule.add_mem _ hu hv)
    (fun r u _ hu => by rw [map_smul]; exact Submodule.smul_mem _ r hu) hx
  rcases hy with ⟨p, b, q, rfl⟩
  simp only [leftMulRaw, map_sub, TensorProduct.map_tmul, LinearMap.coe_mk, AddHom.coe_mk,
    LinearMap.id_coe, id_eq]
  rw [smul_comm a (op b) p]
  exact Submodule.subset_span ⟨a • p, b, q, rfl⟩

private def leftMul (a : A) : TensorBimodule R B P Q →ₗ[R] TensorBimodule R B P Q :=
  Submodule.mapQ (TensorBimodule.rel R B P Q) (TensorBimodule.rel R B P Q)
    (leftMulRaw R A B P Q a) (fun _ hx => leftMulRaw_mem_rel R A B P Q a hx)

instance : SMul A (TensorBimodule R B P Q) where
  smul a x := leftMul R A B P Q a x

@[simp]
theorem TensorBimodule.smul_tmul_left (a : A) (p : P) (q : Q) :
    a • TensorBimodule.tmul R B P Q p q = TensorBimodule.tmul R B P Q (a • p) q := rfl

instance : Module A (TensorBimodule R B P Q) where
  one_smul x := by
    induction x using TensorBimodule.induction_on with
    | zero => exact map_zero (leftMul R A B P Q 1)
    | tmul p q => simp [one_smul]
    | add x y hx hy =>
      change leftMul R A B P Q 1 (x + y) = x + y
      rw [map_add]
      exact congrArg₂ (· + ·) hx hy
  mul_smul a₁ a₂ x := by
    induction x using TensorBimodule.induction_on with
    | zero =>
      change leftMul R A B P Q (a₁ * a₂) 0 = leftMul R A B P Q a₁ (leftMul R A B P Q a₂ 0)
      simp
    | tmul p q => simp [mul_smul]
    | add x y hx hy =>
      change leftMul R A B P Q (a₁ * a₂) (x + y) =
        leftMul R A B P Q a₁ (leftMul R A B P Q a₂ (x + y))
      simp only [map_add]
      exact congrArg₂ (· + ·) hx hy
  smul_zero a := map_zero (leftMul R A B P Q a)
  smul_add a x y := map_add (leftMul R A B P Q a) x y
  add_smul a₁ a₂ x := by
    induction x using TensorBimodule.induction_on with
    | zero =>
      change leftMul R A B P Q (a₁ + a₂) 0 = leftMul R A B P Q a₁ 0 + leftMul R A B P Q a₂ 0
      simp
    | tmul p q =>
      simp only [TensorBimodule.smul_tmul_left, add_smul]
      change Submodule.Quotient.mk (((a₁ • p) + (a₂ • p)) ⊗ₜ[R] q) = _
      rw [TensorProduct.add_tmul, Submodule.Quotient.mk_add]
      rfl
    | add x y hx hy =>
      change leftMul R A B P Q (a₁ + a₂) (x + y) =
        leftMul R A B P Q a₁ (x + y) + leftMul R A B P Q a₂ (x + y)
      change leftMul R A B P Q (a₁ + a₂) x = leftMul R A B P Q a₁ x + leftMul R A B P Q a₂ x at hx
      change leftMul R A B P Q (a₁ + a₂) y = leftMul R A B P Q a₁ y + leftMul R A B P Q a₂ y at hy
      simp only [map_add]
      rw [hx, hy]
      abel
  zero_smul x := by
    induction x using TensorBimodule.induction_on with
    | zero => exact map_zero (leftMul R A B P Q 0)
    | tmul p q =>
      simp only [TensorBimodule.smul_tmul_left, zero_smul]
      change Submodule.Quotient.mk ((0 : P) ⊗ₜ[R] q) = 0
      rw [TensorProduct.zero_tmul, Submodule.Quotient.mk_zero]
    | add x y hx hy =>
      change leftMul R A B P Q 0 (x + y) = 0
      change leftMul R A B P Q 0 x = 0 at hx
      change leftMul R A B P Q 0 y = 0 at hy
      rw [map_add, hx, hy, add_zero]


/-! ### Action à droite de $A$ (via $A^{\mathrm{op}}$) sur $P \otimes_B Q$ -/

private def rightMulRaw (a : Aᵐᵒᵖ) : P ⊗[R] Q →ₗ[R] P ⊗[R] Q :=
  TensorProduct.map LinearMap.id
    { toFun := fun q => a • q
      map_add' := fun q₁ q₂ => smul_add a q₁ q₂
      map_smul' := fun r q => smul_comm a r q }

private theorem rightMulRaw_mem_rel (a : Aᵐᵒᵖ)
    {x : P ⊗[R] Q} (hx : x ∈ TensorBimodule.rel R B P Q) :
    rightMulRaw R A B P Q a x ∈ TensorBimodule.rel R B P Q := by
  refine Submodule.span_induction (fun y hy => ?_) (by simp)
    (fun u v _ _ hu hv => by rw [map_add]; exact Submodule.add_mem _ hu hv)
    (fun r u _ hu => by rw [map_smul]; exact Submodule.smul_mem _ r hu) hx
  rcases hy with ⟨p, b, q, rfl⟩
  simp only [rightMulRaw, map_sub, TensorProduct.map_tmul, LinearMap.coe_mk, AddHom.coe_mk,
    LinearMap.id_coe, id_eq]
  rw [← smul_comm b a q]
  exact Submodule.subset_span ⟨p, b, a • q, rfl⟩



private def rightMul (a : Aᵐᵒᵖ) : TensorBimodule R B P Q →ₗ[R] TensorBimodule R B P Q :=
  Submodule.mapQ (TensorBimodule.rel R B P Q) (TensorBimodule.rel R B P Q)
    (rightMulRaw R A B P Q a) (fun _ hx => rightMulRaw_mem_rel R A B P Q a hx)

instance : SMul Aᵐᵒᵖ (TensorBimodule R B P Q) where
  smul a x := rightMul R A B P Q a x

@[simp]
theorem TensorBimodule.smul_tmul_right (a : Aᵐᵒᵖ) (p : P) (q : Q) :
    a • TensorBimodule.tmul R B P Q p q = TensorBimodule.tmul R B P Q p (a • q) := rfl

instance : Module Aᵐᵒᵖ (TensorBimodule R B P Q) where
  one_smul x := by
    induction x using TensorBimodule.induction_on with
    | zero => exact map_zero (rightMul R A B P Q 1)
    | tmul p q => simp [one_smul]
    | add x y hx hy =>
      change rightMul R A B P Q 1 (x + y) = x + y
      rw [map_add]
      exact congrArg₂ (· + ·) hx hy
  mul_smul a₁ a₂ x := by
    induction x using TensorBimodule.induction_on with
    | zero =>
      change rightMul R A B P Q (a₁ * a₂) 0 = rightMul R A B P Q a₁ (rightMul R A B P Q a₂ 0)
      simp
    | tmul p q => simp [mul_smul]
    | add x y hx hy =>
      change rightMul R A B P Q (a₁ * a₂) (x + y) =
        rightMul R A B P Q a₁ (rightMul R A B P Q a₂ (x + y))
      simp only [map_add]
      exact congrArg₂ (· + ·) hx hy
  smul_zero a := map_zero (rightMul R A B P Q a)
  smul_add a x y := map_add (rightMul R A B P Q a) x y
  add_smul a₁ a₂ x := by
    induction x using TensorBimodule.induction_on with
    | zero =>
      change rightMul R A B P Q (a₁ + a₂) 0 = rightMul R A B P Q a₁ 0 + rightMul R A B P Q a₂ 0
      simp
    | tmul p q =>
      simp only [TensorBimodule.smul_tmul_right, add_smul]
      change Submodule.Quotient.mk (p ⊗ₜ[R] ((a₁ • q) + (a₂ • q))) = _
      rw [TensorProduct.tmul_add, Submodule.Quotient.mk_add]
      rfl
    | add x y hx hy =>
      change rightMul R A B P Q (a₁ + a₂) (x + y) =
        rightMul R A B P Q a₁ (x + y) + rightMul R A B P Q a₂ (x + y)
      change rightMul R A B P Q (a₁ + a₂) x = rightMul R A B P Q a₁ x + rightMul R A B P Q a₂ x at hx
      change rightMul R A B P Q (a₁ + a₂) y = rightMul R A B P Q a₁ y + rightMul R A B P Q a₂ y at hy
      simp only [map_add]
      rw [hx, hy]
      abel
  zero_smul x := by
    induction x using TensorBimodule.induction_on with
    | zero => exact map_zero (rightMul R A B P Q 0)
    | tmul p q =>
      simp only [TensorBimodule.smul_tmul_right, zero_smul]
      change Submodule.Quotient.mk (p ⊗ₜ[R] (0 : Q)) = 0
      rw [TensorProduct.tmul_zero, Submodule.Quotient.mk_zero]
    | add x y hx hy =>
      change rightMul R A B P Q 0 (x + y) = 0
      change rightMul R A B P Q 0 x = 0 at hx
      change rightMul R A B P Q 0 y = 0 at hy
      rw [map_add, hx, hy, add_zero]

/-! ### Compatibilité avec $R$ et commutation des actions : structure de $(A, A)$-bimodule -/

instance : IsScalarTower R A (TensorBimodule R B P Q) where
  smul_assoc r a x := by
    induction x using TensorBimodule.induction_on with
    | zero => simp [smul_zero]
    | tmul p q =>
      simp only [TensorBimodule.smul_tmul_left]
      change TensorBimodule.tmul R B P Q ((r • a) • p) q =
        Submodule.Quotient.mk (r • ((a • p) ⊗ₜ[R] q))
      rw [smul_assoc, TensorProduct.smul_tmul']
      rfl
    | add x y hx hy => simp [smul_add, hx, hy]

instance : IsScalarTower R Aᵐᵒᵖ (TensorBimodule R B P Q) where
  smul_assoc r a x := by
    induction x using TensorBimodule.induction_on with
    | zero => simp [smul_zero]
    | tmul p q =>
      simp only [TensorBimodule.smul_tmul_right]
      rw [smul_assoc]
      have hQ : r • (a • q) = (algebraMap R B r) • (a • q) :=
        (algebraMap_smul B r (a • q)).symm
      rw [hQ, ← TensorBimodule.smul_tmul]
      have hP : op (algebraMap R B r) • p = r • p := algebraMap_smul Bᵐᵒᵖ r p
      rw [hP]
      change Submodule.Quotient.mk ((r • p) ⊗ₜ[R] (a • q)) =
        Submodule.Quotient.mk (r • (p ⊗ₜ[R] (a • q)))
      rw [TensorProduct.smul_tmul']
    | add x y hx hy => simp [smul_add, hx, hy]

instance : SMulCommClass A Aᵐᵒᵖ (TensorBimodule R B P Q) where
  smul_comm a a' x := by
    induction x using TensorBimodule.induction_on with
    | zero => simp [smul_zero]
    | tmul p q => rfl
    | add x y hx hy => simp [smul_add, hx, hy]

/-- $P \otimes_B Q$ est un $(A, A)$-bimodule sur $R$. -/
instance : Bimodule R A A (TensorBimodule R B P Q) where
  isScalarTower_left := inferInstance
  isScalarTower_right := inferInstance
  smulCommClass := inferInstance

end TensorOverB

end Bimodule
