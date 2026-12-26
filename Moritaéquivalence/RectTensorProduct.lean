/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/
import Moritaéquivalence.BalancedTensorProduct

/-!
# Produit tensoriel balancé « rectangulaire » de bimodules

Soient `X` un `(L, M)`-bimodule et `Y` un `(M, Rt)`-bimodule sur un anneau commutatif `R`.
Le produit tensoriel balancé `X ⊗_M Y` est muni d'une action à gauche de `L` et d'une action
à droite de `Rt` (via `Rtᵐᵒᵖ`), compatibles avec `R` et commutatives : `X ⊗_M Y` est donc un
`(L, Rt)`-bimodule (`Bimodule R L Rt (X ⊗_M Y)`).

C'est la généralisation « rectangulaire » du cas symétrique `(A, A)` traité dans
`BalancedTensorProduct.lean`. Les instances `SMul`/`Module` sont déclarées avec `priority := low`
afin de ne pas entrer en conflit avec les instances symétriques lorsque `L = Rt`.
-/
open TensorProduct MulOpposite

set_option linter.unusedSectionVars false

section Rect

variable (R : Type*) [CommRing R]
variable (L M Rt : Type*) [Ring L] [Algebra R L] [Ring M] [Algebra R M] [Ring Rt] [Algebra R Rt]
variable (X : Type*) [AddCommGroup X] [Module R X] [Module L X] [Module Mᵐᵒᵖ X] [Bimodule R L M X]
variable (Y : Type*) [AddCommGroup Y] [Module R Y] [Module M Y] [Module Rtᵐᵒᵖ Y] [Bimodule R M Rt Y]

private def rectLeftMulRaw (l : L) : X ⊗[R] Y →ₗ[R] X ⊗[R] Y :=
  TensorProduct.map
    { toFun := fun x => l • x
      map_add' := fun x₁ x₂ => smul_add l x₁ x₂
      map_smul' := fun r x => smul_comm l r x }
    LinearMap.id

private theorem rectLeftMulRaw_mem_rel (l : L) {z : X ⊗[R] Y}
    (hz : z ∈ BalancedTensorProduct.rel R M X Y) :
    rectLeftMulRaw R L M X Y l z ∈ BalancedTensorProduct.rel R M X Y := by
  refine Submodule.span_induction (fun y hy => ?_) (by simp)
    (fun u v _ _ hu hv => by rw [map_add]; exact Submodule.add_mem _ hu hv)
    (fun r u _ hu => by rw [map_smul]; exact Submodule.smul_mem _ r hu) hz
  rcases hy with ⟨x, m, y, rfl⟩
  simp only [rectLeftMulRaw, map_sub, TensorProduct.map_tmul, LinearMap.coe_mk, AddHom.coe_mk,
    LinearMap.id_coe, id_eq]
  rw [smul_comm l (op m) x]
  exact Submodule.subset_span ⟨l • x, m, y, rfl⟩

private def rectLeftMul (l : L) :
    BalancedTensorProduct R M X Y →ₗ[R] BalancedTensorProduct R M X Y :=
  Submodule.mapQ (BalancedTensorProduct.rel R M X Y) (BalancedTensorProduct.rel R M X Y)
    (rectLeftMulRaw R L M X Y l) (fun _ hx => rectLeftMulRaw_mem_rel R L M X Y l hx)

instance (priority := low) : SMul L (BalancedTensorProduct R M X Y) where
  smul l z := rectLeftMul R L M X Y l z

theorem rect_smul_tmul_left (l : L) (x : X) (y : Y) :
    l • BalancedTensorProduct.tmul R M X Y x y =
      BalancedTensorProduct.tmul R M X Y (l • x) y := rfl

instance (priority := low) : Module L (BalancedTensorProduct R M X Y) where
  one_smul z := by
    induction z using BalancedTensorProduct.induction_on with
    | tmul x y => rw [rect_smul_tmul_left, one_smul]
    | add z w hz hw =>
      change rectLeftMul R L M X Y 1 (z + w) = z + w
      rw [map_add]
      exact congrArg₂ (· + ·) hz hw
  mul_smul l₁ l₂ z := by
    induction z using BalancedTensorProduct.induction_on with
    | tmul x y =>
        calc
          (l₁ * l₂) • BalancedTensorProduct.tmul R M X Y x y
              = BalancedTensorProduct.tmul R M X Y ((l₁ * l₂) • x) y := by rfl
          _ = BalancedTensorProduct.tmul R M X Y (l₁ • l₂ • x) y := by rw [mul_smul]
          _ = l₁ • l₂ • BalancedTensorProduct.tmul R M X Y x y := by rfl
    | add z w hz hw =>
      change rectLeftMul R L M X Y (l₁ * l₂) (z + w) =
        rectLeftMul R L M X Y l₁ (rectLeftMul R L M X Y l₂ (z + w))
      simp only [map_add]
      exact congrArg₂ (· + ·) hz hw
  smul_zero l := map_zero (rectLeftMul R L M X Y l)
  smul_add l z w := map_add (rectLeftMul R L M X Y l) z w
  add_smul l₁ l₂ z := by
    induction z using BalancedTensorProduct.induction_on with
    | tmul x y =>
      simp only [rect_smul_tmul_left, add_smul]
      change Submodule.Quotient.mk (((l₁ • x) + (l₂ • x)) ⊗ₜ[R] y) = _
      rw [TensorProduct.add_tmul, Submodule.Quotient.mk_add]
      rfl
    | add z w hz hw =>
      change rectLeftMul R L M X Y (l₁ + l₂) (z + w) =
        rectLeftMul R L M X Y l₁ (z + w) + rectLeftMul R L M X Y l₂ (z + w)
      change rectLeftMul R L M X Y (l₁ + l₂) z = rectLeftMul R L M X Y l₁ z + rectLeftMul R L M X Y l₂ z at hz
      change rectLeftMul R L M X Y (l₁ + l₂) w = rectLeftMul R L M X Y l₁ w + rectLeftMul R L M X Y l₂ w at hw
      simp only [map_add]
      rw [hz, hw]
      abel
  zero_smul z := by
    induction z using BalancedTensorProduct.induction_on with
    | tmul x y =>
      simp only [rect_smul_tmul_left, zero_smul]
      change Submodule.Quotient.mk ((0 : X) ⊗ₜ[R] y) = 0
      rw [TensorProduct.zero_tmul, Submodule.Quotient.mk_zero]
    | add z w hz hw =>
      change rectLeftMul R L M X Y 0 (z + w) = 0
      change rectLeftMul R L M X Y 0 z = 0 at hz
      change rectLeftMul R L M X Y 0 w = 0 at hw
      rw [map_add, hz, hw, add_zero]

/-! ### Action à droite de `Rt` (via `Rtᵐᵒᵖ`) sur `X ⊗_M Y` -/

private def rectRightMulRaw (rt : Rtᵐᵒᵖ) : X ⊗[R] Y →ₗ[R] X ⊗[R] Y :=
  TensorProduct.map LinearMap.id
    { toFun := fun y => rt • y
      map_add' := fun y₁ y₂ => smul_add rt y₁ y₂
      map_smul' := fun r y => smul_comm rt r y }

private theorem rectRightMulRaw_mem_rel (rt : Rtᵐᵒᵖ) {z : X ⊗[R] Y}
    (hz : z ∈ BalancedTensorProduct.rel R M X Y) :
    rectRightMulRaw R M Rt X Y rt z ∈ BalancedTensorProduct.rel R M X Y := by
  refine Submodule.span_induction (fun y hy => ?_) (by simp)
    (fun u v _ _ hu hv => by rw [map_add]; exact Submodule.add_mem _ hu hv)
    (fun r u _ hu => by rw [map_smul]; exact Submodule.smul_mem _ r hu) hz
  rcases hy with ⟨x, m, y, rfl⟩
  simp only [rectRightMulRaw, map_sub, TensorProduct.map_tmul, LinearMap.coe_mk, AddHom.coe_mk,
    LinearMap.id_coe, id_eq]
  rw [← smul_comm m rt y]
  exact Submodule.subset_span ⟨x, m, rt • y, rfl⟩

private def rectRightMul (rt : Rtᵐᵒᵖ) :
    BalancedTensorProduct R M X Y →ₗ[R] BalancedTensorProduct R M X Y :=
  Submodule.mapQ (BalancedTensorProduct.rel R M X Y) (BalancedTensorProduct.rel R M X Y)
    (rectRightMulRaw R M Rt X Y rt) (fun _ hx => rectRightMulRaw_mem_rel R M Rt X Y rt hx)

instance (priority := low) : SMul Rtᵐᵒᵖ (BalancedTensorProduct R M X Y) where
  smul rt z := rectRightMul R M Rt X Y rt z

theorem rect_smul_tmul_right (rt : Rtᵐᵒᵖ) (x : X) (y : Y) :
    rt • BalancedTensorProduct.tmul R M X Y x y =
      BalancedTensorProduct.tmul R M X Y x (rt • y) := rfl

instance (priority := low) : Module Rtᵐᵒᵖ (BalancedTensorProduct R M X Y) where
  one_smul z := by
    induction z using BalancedTensorProduct.induction_on with
    | tmul x y => rw [rect_smul_tmul_right, one_smul]
    | add z w hz hw =>
      change rectRightMul R M Rt X Y 1 (z + w) = z + w
      rw [map_add]
      exact congrArg₂ (· + ·) hz hw
  mul_smul rt₁ rt₂ z := by
    induction z using BalancedTensorProduct.induction_on with
    | tmul x y =>
        calc
          (rt₁ * rt₂) • BalancedTensorProduct.tmul R M X Y x y
              = BalancedTensorProduct.tmul R M X Y x ((rt₁ * rt₂) • y) := by rfl
          _ = BalancedTensorProduct.tmul R M X Y x (rt₁ • rt₂ • y) := by rw [mul_smul]
          _ = rt₁ • rt₂ • BalancedTensorProduct.tmul R M X Y x y := by rfl
    | add z w hz hw =>
      change rectRightMul R M Rt X Y (rt₁ * rt₂) (z + w) =
        rectRightMul R M Rt X Y rt₁ (rectRightMul R M Rt X Y rt₂ (z + w))
      simp only [map_add]
      exact congrArg₂ (· + ·) hz hw
  smul_zero rt := map_zero (rectRightMul R M Rt X Y rt)
  smul_add rt z w := map_add (rectRightMul R M Rt X Y rt) z w
  add_smul rt₁ rt₂ z := by
    induction z using BalancedTensorProduct.induction_on with
    | tmul x y =>
      simp only [rect_smul_tmul_right, add_smul]
      change Submodule.Quotient.mk (x ⊗ₜ[R] ((rt₁ • y) + (rt₂ • y))) = _
      rw [TensorProduct.tmul_add, Submodule.Quotient.mk_add]
      rfl
    | add z w hz hw =>
      change rectRightMul R M Rt X Y (rt₁ + rt₂) (z + w) =
        rectRightMul R M Rt X Y rt₁ (z + w) + rectRightMul R M Rt X Y rt₂ (z + w)
      change rectRightMul R M Rt X Y (rt₁ + rt₂) z =
        rectRightMul R M Rt X Y rt₁ z + rectRightMul R M Rt X Y rt₂ z at hz
      change rectRightMul R M Rt X Y (rt₁ + rt₂) w =
        rectRightMul R M Rt X Y rt₁ w + rectRightMul R M Rt X Y rt₂ w at hw
      simp only [map_add]
      rw [hz, hw]
      abel
  zero_smul z := by
    induction z using BalancedTensorProduct.induction_on with
    | tmul x y =>
      simp only [rect_smul_tmul_right, zero_smul]
      change Submodule.Quotient.mk (x ⊗ₜ[R] (0 : Y)) = 0
      rw [TensorProduct.tmul_zero, Submodule.Quotient.mk_zero]
    | add z w hz hw =>
      change rectRightMul R M Rt X Y 0 (z + w) = 0
      change rectRightMul R M Rt X Y 0 z = 0 at hz
      change rectRightMul R M Rt X Y 0 w = 0 at hw
      rw [map_add, hz, hw, add_zero]
/-! ### Compatibilité avec `R` et commutation des actions : structure de `(L, Rt)`-bimodule -/

instance : IsScalarTower R L (BalancedTensorProduct R M X Y) where
  smul_assoc r l z := by
    induction z using BalancedTensorProduct.induction_on with
    | tmul x y =>
      simp only [rect_smul_tmul_left]
      change BalancedTensorProduct.tmul R M X Y ((r • l) • x) y =
        Submodule.Quotient.mk (r • ((l • x) ⊗ₜ[R] y))
      rw [smul_assoc, TensorProduct.smul_tmul']
      rfl
    | add z w hz hw => simp [smul_add, hz, hw]

instance : SMulCommClass L Rtᵐᵒᵖ (BalancedTensorProduct R M X Y) where
  smul_comm l rt z := by
    induction z using BalancedTensorProduct.induction_on with
    | tmul x y => rfl
    | add z w hz hw => simp [smul_add, hz, hw]

/-- `X ⊗_M Y` est un `(L, Rt)`-bimodule sur `R`. -/
instance : Bimodule R L Rt (BalancedTensorProduct R M X Y) where
  isScalarTower_left := inferInstance
  isScalarTower_right :=
    { smul_assoc := fun r rt z => by
        induction z using BalancedTensorProduct.induction_on with
        | tmul x y =>
          simp only [rect_smul_tmul_right]
          rw [smul_assoc]
          have hY : r • (rt • y) = (algebraMap R M r) • (rt • y) :=
            (algebraMap_smul M r (rt • y)).symm
          rw [hY, ← BalancedTensorProduct.smul_tmul]
          have hX : op (algebraMap R M r) • x = r • x := algebraMap_smul Mᵐᵒᵖ r x
          rw [hX]
          change Submodule.Quotient.mk ((r • x) ⊗ₜ[R] (rt • y)) =
            Submodule.Quotient.mk (r • (x ⊗ₜ[R] (rt • y)))
          rw [TensorProduct.smul_tmul']
        | add z w hz hw => simp [smul_add, hz, hw] }
  smulCommClass := inferInstance
end Rect
