/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/
import Moritaéquivalence.TensorAssociativity
import Moritaéquivalence.Bimodulescategory
import Mathlib.CategoryTheory.NatIso

/-!
# Produits tensoriels triviaux : unités gauche et droite

Soient `R` un anneau commutatif, `A` et `B` deux `R`-algèbres, et `P` un `(A,B)`-bimodule
sur `R`. On munit `A` de sa structure naturelle de `(A,A)`-bimodule et `B` de sa structure
naturelle de `(B,B)`-bimodule. Alors :

* `leftUnit : (A ⊗_A P) →ₗ[R] P`, donné par `a ⊗ p ↦ a • p`, est un isomorphisme de
  `(A,B)`-bimodules ;
* `rightUnit : (P ⊗_B B) →ₗ[R] P`, donné par `p ⊗ b ↦ b ⬝ p` (c'est-à-dire `op b • p`),
  est un isomorphisme de `(A,B)`-bimodules.

La surjectivité est immédiate (`p = 1 ⊗ p = p ⊗ 1`). Pour l'injectivité, on montre que
tout tenseur `t = ∑ a_i ⊗ p_i` vérifie
`t = ∑ (1 ⊗ (a_i • p_i)) = 1 ⊗ (∑ a_i • p_i) = 1 ⊗ leftUnit t`, donc `leftUnit t = 0`
entraîne `t = 0`. Le raisonnement à droite est symétrique : `p ⊗ b = (op b • p) ⊗ 1`.

On prouve également la fonctorialité (naturalité en `P`) : pour tout morphisme de
`(A,B)`-bimodules `f : P →ₗ[R] P'`, les carrés
`A ⊗_A P --id ⊗ f--> A ⊗_A P'` et `P ⊗_B B --f ⊗ id--> P' ⊗_B B`
commutent avec `f`.

Enfin, ces résultats sont regroupés en isomorphismes de foncteurs sur la catégorie
`BimoduleCat R A B` des `(A,B)`-bimodules (`Bimodulescategory.lean`) :
* `leftTensorFunctor : P ↦ A ⊗_A P`, avec `leftUnitNatIso : leftTensorFunctor ≅ 𝟭 _` ;
* `rightTensorFunctor : P ↦ P ⊗_B B`, avec `rightUnitNatIso : rightTensorFunctor ≅ 𝟭 _`.
-/

open MulOpposite CategoryTheory

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false
set_option linter.style.haveILetI false

/-! ## Le bimodule régulier d'une algèbre -/

section SelfBimodule

variable (R : Type*) [CommRing R]
variable (A : Type*) [Ring A] [Algebra R A]

/-- Toute `R`-algèbre `A`, munie de la multiplication à gauche et à droite, est un
`(A,A)`-bimodule sur `R`. -/
instance instBimoduleSelf : Bimodule R A A A where
  isScalarTower_left := inferInstance
  isScalarTower_right := inferInstance
  smulCommClass := inferInstance

end SelfBimodule

/-! ## Lemmes génériques sur les tenseurs balancés -/

section GenericTensor

variable {R : Type*} [CommRing R]
variable {C : Type*} [Ring C] [Algebra R C]
variable {M N : Type*} [AddCommGroup M] [Module R M] [Module Cᵐᵒᵖ M]
  [AddCommGroup N] [Module R N] [Module C N]

theorem balanced_tmul_add_left (m₁ m₂ : M) (n : N) :
    BalancedTensorProduct.tmul R C M N (m₁ + m₂) n =
      BalancedTensorProduct.tmul R C M N m₁ n +
        BalancedTensorProduct.tmul R C M N m₂ n := by
  simp only [BalancedTensorProduct.tmul, TensorProduct.add_tmul, Submodule.Quotient.mk_add]

theorem balanced_tmul_add_right (m : M) (n₁ n₂ : N) :
    BalancedTensorProduct.tmul R C M N m (n₁ + n₂) =
      BalancedTensorProduct.tmul R C M N m n₁ +
        BalancedTensorProduct.tmul R C M N m n₂ := by
  simp only [BalancedTensorProduct.tmul, TensorProduct.tmul_add, Submodule.Quotient.mk_add]

theorem balanced_tmul_smul_left (r : R) (m : M) (n : N) :
    BalancedTensorProduct.tmul R C M N (r • m) n =
      r • BalancedTensorProduct.tmul R C M N m n := by
  rw [BalancedTensorProduct.tmul, BalancedTensorProduct.tmul,
    ← Submodule.Quotient.mk_smul, TensorProduct.smul_tmul']

theorem balanced_tmul_smul_right (r : R) (m : M) (n : N) :
    BalancedTensorProduct.tmul R C M N m (r • n) =
      r • BalancedTensorProduct.tmul R C M N m n := by
  rw [BalancedTensorProduct.tmul, BalancedTensorProduct.tmul,
    ← Submodule.Quotient.mk_smul, TensorProduct.smul_tmul']
  rw [TensorProduct.smul_tmul]

end GenericTensor

/-! ## Isomorphisme de gauche `A ⊗_A P ≃ P` -/

section LeftUnit

variable {R : Type*} [CommRing R]
variable {A : Type*} [Ring A] [Algebra R A]
variable {P : Type*} [AddCommGroup P] [Module R P] [Module A P]
variable [IsScalarTower R A P]

local notation "AP" => BalancedTensorProduct R A A P
local notation "aTmul" => BalancedTensorProduct.tmul R A A P

/-- Application `R`-bilinéaire `(a, p) ↦ a • p`, utilisée pour définir l'unité gauche. -/
noncomputable def leftMulMap : A →ₗ[R] P →ₗ[R] P where
  toFun a :=
    { toFun := fun p => a • p
      map_add' := fun p₁ p₂ => smul_add a p₁ p₂
      map_smul' := fun r p => smul_comm a r p }
  map_add' := fun a₁ a₂ => by
    ext p
    exact add_smul a₁ a₂ p
  map_smul' := fun r a => by
    ext p
    exact smul_assoc r a p

theorem leftMulMap_balanced (a' a : A) (p : P) :
    leftMulMap (R := R) (A := A) (P := P) (op a • a') p =
      leftMulMap (R := R) (A := A) (P := P) a' (a • p) := by
  change (op a • a') • p = a' • (a • p)
  rw [show op a • a' = a' * a from rfl, mul_smul]

theorem aTmul_add_right (a : A) (p₁ p₂ : P) :
    aTmul a (p₁ + p₂) = aTmul a p₁ + aTmul a p₂ :=
  balanced_tmul_add_right a p₁ p₂

/-- L'unité gauche `A ⊗_A P → P`, `a ⊗ p ↦ a • p`. -/
noncomputable def leftUnit : AP →ₗ[R] P :=
  BalancedTensorProduct.lift R A A P leftMulMap leftMulMap_balanced

theorem leftUnit_tmul (a : A) (p : P) :
    leftUnit (aTmul a p) = a • p :=
  BalancedTensorProduct.lift_tmul R A A P leftMulMap leftMulMap_balanced a p

/-- Tout tenseur `t : A ⊗_A P` est égal à `1 ⊗ leftUnit t`. -/
theorem eq_one_tmul_leftUnit (t : AP) :
    t = aTmul (1 : A) (leftUnit t) := by
  induction t using BalancedTensorProduct.induction_on with
  | tmul a p =>
    rw [leftUnit_tmul]
    have h := BalancedTensorProduct.smul_tmul R A A P (1 : A) a p
    simpa using h
  | add t₁ t₂ h₁ h₂ =>
    calc t₁ + t₂ = aTmul (1 : A) (leftUnit t₁) + aTmul (1 : A) (leftUnit t₂) :=
          congrArg₂ (· + ·) h₁ h₂
      _ = aTmul (1 : A) (leftUnit t₁ + leftUnit t₂) :=
          (aTmul_add_right (1 : A) (leftUnit t₁) (leftUnit t₂)).symm
      _ = aTmul (1 : A) (leftUnit (t₁ + t₂)) := by rw [map_add]

/-- L'unité gauche est injective. -/
theorem leftUnit_injective :
    Function.Injective (leftUnit (R := R) (A := A) (P := P)) := by
  intro t₁ t₂ h
  rw [eq_one_tmul_leftUnit t₁, eq_one_tmul_leftUnit t₂, h]

/-- L'unité gauche est surjective. -/
theorem leftUnit_surjective :
    Function.Surjective (leftUnit (R := R) (A := A) (P := P)) := by
  intro p
  exact ⟨aTmul (1 : A) p, by rw [leftUnit_tmul, one_smul]⟩

/-- L'équivalence `R`-linéaire `A ⊗_A P ≃ P`. -/
noncomputable def leftUnitEquiv : AP ≃ₗ[R] P :=
  LinearEquiv.ofBijective (leftUnit (R := R) (A := A) (P := P))
    ⟨leftUnit_injective, leftUnit_surjective⟩

theorem leftUnitEquiv_apply (t : AP) : leftUnitEquiv t = leftUnit t := rfl

/-- L'unité gauche est linéaire à gauche sur `A`. -/
theorem leftUnit_smul_left (a : A) (t : AP) :
    leftUnit (a • t) = a • leftUnit t := by
  induction t using BalancedTensorProduct.induction_on with
  | tmul a' p =>
    rw [rect_smul_tmul_left R A A A P a a' p,
      leftUnit_tmul, leftUnit_tmul]
    exact mul_smul a a' p
  | add t₁ t₂ h₁ h₂ =>
    simp only [smul_add, map_add, h₁, h₂]

end LeftUnit

/-! ## Isomorphisme de droite `P ⊗_B B ≃ P` -/

section RightUnit

variable {R : Type*} [CommRing R]
variable {B : Type*} [Ring B] [Algebra R B]
variable {P : Type*} [AddCommGroup P] [Module R P] [Module Bᵐᵒᵖ P]
variable [IsScalarTower R Bᵐᵒᵖ P]

local notation "PB" => BalancedTensorProduct R B P B
local notation "pTmul" => BalancedTensorProduct.tmul R B P B

/-- Application `R`-bilinéaire `(p, b) ↦ op b • p`, utilisée pour définir l'unité droite. -/
noncomputable def rightMulMap : P →ₗ[R] B →ₗ[R] P where
  toFun p :=
    { toFun := fun b => op b • p
      map_add' := fun b₁ b₂ => by
        change (op b₁ + op b₂) • p = op b₁ • p + op b₂ • p
        rw [add_smul]
      map_smul' := fun r b => by
        change op (r • b) • p = r • (op b • p)
        have hop : op (r • b) = r • (op b : Bᵐᵒᵖ) := by
          simp [Algebra.smul_def, op_mul, Algebra.commutes]
        rw [hop, smul_assoc] }
  map_add' := fun p₁ p₂ => by
    ext b
    exact smul_add (op b) p₁ p₂
  map_smul' := fun r p => by
    ext b
    change op b • (r • p) = r • (op b • p)
    rw [smul_comm (op b) r p]

theorem rightMulMap_balanced (p : P) (b b' : B) :
    rightMulMap (R := R) (B := B) (P := P) (op b • p) b' =
      rightMulMap (R := R) (B := B) (P := P) p (b • b') := by
  change op b' • (op b • p) = op (b * b') • p
  rw [← mul_smul, ← op_mul]

theorem pTmul_add_left (p₁ p₂ : P) (b : B) :
    pTmul (p₁ + p₂) b = pTmul p₁ b + pTmul p₂ b :=
  balanced_tmul_add_left p₁ p₂ b

/-- L'unité droite `P ⊗_B B → P`, `p ⊗ b ↦ op b • p`. -/
noncomputable def rightUnit : PB →ₗ[R] P :=
  BalancedTensorProduct.lift R B P B rightMulMap rightMulMap_balanced

theorem rightUnit_tmul (p : P) (b : B) :
    rightUnit (pTmul p b) = op b • p :=
  BalancedTensorProduct.lift_tmul R B P B rightMulMap rightMulMap_balanced p b

/-- Tout tenseur `t : P ⊗_B B` est égal à `rightUnit t ⊗ 1`. -/
theorem eq_pTmul_one_rightUnit (t : PB) :
    t = pTmul (rightUnit t) (1 : B) := by
  induction t using BalancedTensorProduct.induction_on with
  | tmul p b =>
    rw [rightUnit_tmul]
    have h := BalancedTensorProduct.smul_tmul R B P B p b (1 : B)
    simpa using h.symm
  | add t₁ t₂ h₁ h₂ =>
    calc t₁ + t₂ = pTmul (rightUnit t₁) (1 : B) + pTmul (rightUnit t₂) (1 : B) :=
          congrArg₂ (· + ·) h₁ h₂
      _ = pTmul (rightUnit t₁ + rightUnit t₂) (1 : B) :=
          (pTmul_add_left (rightUnit t₁) (rightUnit t₂) (1 : B)).symm
      _ = pTmul (rightUnit (t₁ + t₂)) (1 : B) := by rw [map_add]

/-- L'unité droite est injective. -/
theorem rightUnit_injective :
    Function.Injective (rightUnit (R := R) (B := B) (P := P)) := by
  intro t₁ t₂ h
  rw [eq_pTmul_one_rightUnit t₁, eq_pTmul_one_rightUnit t₂, h]

/-- L'unité droite est surjective. -/
theorem rightUnit_surjective :
    Function.Surjective (rightUnit (R := R) (B := B) (P := P)) := by
  intro p
  exact ⟨pTmul p (1 : B), by rw [rightUnit_tmul, op_one, one_smul]⟩

/-- L'équivalence `R`-linéaire `P ⊗_B B ≃ P`. -/
noncomputable def rightUnitEquiv : PB ≃ₗ[R] P :=
  LinearEquiv.ofBijective (rightUnit (R := R) (B := B) (P := P))
    ⟨rightUnit_injective, rightUnit_surjective⟩

theorem rightUnitEquiv_apply (t : PB) : rightUnitEquiv t = rightUnit t := rfl

/-- L'unité droite est linéaire à droite sur `B`. -/
theorem rightUnit_smul_right (b : Bᵐᵒᵖ) (t : PB) :
    rightUnit (b • t) = b • rightUnit t := by
  induction t using BalancedTensorProduct.induction_on with
  | tmul p b' =>
    rw [rect_smul_tmul_right R B B P B b p b',
      rightUnit_tmul, rightUnit_tmul]
    induction b using MulOpposite.rec' with
    | _ x =>
      simp only [MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op, op_mul, ← mul_smul]
  | add t₁ t₂ h₁ h₂ =>
    simp only [smul_add, map_add, h₁, h₂]

end RightUnit

/-! ## Linéarité bimodule des unités -/

section BimoduleUnits

variable {R : Type*} [CommRing R]
variable {A : Type*} [Ring A] [Algebra R A]
variable {B : Type*} [Ring B] [Algebra R B]
variable {P : Type*} [AddCommGroup P] [Module R P] [Module A P] [Module Bᵐᵒᵖ P]
  [Bimodule R A B P]

local notation "AP" => BalancedTensorProduct R A A P
local notation "PB" => BalancedTensorProduct R B P B

/-- L'unité gauche est linéaire à droite sur `B`. -/
theorem leftUnit_smul_right (b : Bᵐᵒᵖ) (t : AP) :
    leftUnit (b • t) = b • leftUnit t := by
  induction t using BalancedTensorProduct.induction_on with
  | tmul a p =>
    rw [rect_smul_tmul_right R A B A P b a p,
      leftUnit_tmul, leftUnit_tmul]
    exact smul_comm a b p
  | add t₁ t₂ h₁ h₂ =>
    simp only [smul_add, map_add, h₁, h₂]

/-- L'unité gauche comme isomorphisme de `(A,B)`-bimodules. -/
noncomputable def leftUnit_bimoduleEquiv : BimoduleEquiv R A B AP P where
  toLinearEquiv := leftUnitEquiv
  map_smul_left := leftUnit_smul_left
  map_smul_right := leftUnit_smul_right

/-- L'unité droite est linéaire à gauche sur `A`. -/
theorem rightUnit_smul_left (a : A) (t : PB) :
    rightUnit (a • t) = a • rightUnit t := by
  induction t using BalancedTensorProduct.induction_on with
  | tmul p b =>
    rw [rect_smul_tmul_left R A B P B a p b,
      rightUnit_tmul, rightUnit_tmul]
    exact (smul_comm a (op b) p).symm
  | add t₁ t₂ h₁ h₂ =>
    simp only [smul_add, map_add, h₁, h₂]

/-- L'unité droite comme isomorphisme de `(A,B)`-bimodules. -/
noncomputable def rightUnit_bimoduleEquiv : BimoduleEquiv R A B PB P where
  toLinearEquiv := rightUnitEquiv
  map_smul_left := rightUnit_smul_left
  map_smul_right := rightUnit_smul_right

end BimoduleUnits

/-! ## Fonctorialité des unités en `P` -/

section LeftNaturality

variable {R : Type*} [CommRing R]
variable {A : Type*} [Ring A] [Algebra R A]
variable {P : Type*} [AddCommGroup P] [Module R P] [Module A P]
variable {P' : Type*} [AddCommGroup P'] [Module R P'] [Module A P']
variable [IsScalarTower R A P] [IsScalarTower R A P']

local notation "AP" => BalancedTensorProduct R A A P
local notation "AP'" => BalancedTensorProduct R A A P'

/-- Application induite par `f : P → P'` sur `A ⊗_A P`. -/
noncomputable def leftTensorMap (f : P →ₗ[R] P')
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p) :
    AP →ₗ[R] AP' :=
  BalancedTensorProduct.lift R A A P
    { toFun := fun a =>
        { toFun := fun p => BalancedTensorProduct.tmul R A A P' a (f p)
          map_add' := fun p₁ p₂ => by
            rw [map_add, balanced_tmul_add_right]
          map_smul' := fun r p => by
            rw [map_smul, balanced_tmul_smul_right]
            rfl }
      map_add' := fun a₁ a₂ => by
        ext p
        exact balanced_tmul_add_left a₁ a₂ (f p)
      map_smul' := fun r a => by
        ext p
        exact balanced_tmul_smul_left r a (f p) }
    (by
      intro a a' p
      change BalancedTensorProduct.tmul R A A P' (op a' • a) (f p) =
        BalancedTensorProduct.tmul R A A P' a (f (a' • p))
      rw [hf_left a' p]
      exact BalancedTensorProduct.smul_tmul R A A P' a a' (f p))

theorem leftTensorMap_tmul (f : P →ₗ[R] P')
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (a : A) (p : P) :
    leftTensorMap f hf_left (BalancedTensorProduct.tmul R A A P a p) =
      BalancedTensorProduct.tmul R A A P' a (f p) :=
  BalancedTensorProduct.lift_tmul R A A P _ _ a p

/-- Naturalité de l'unité gauche en `P`. -/
theorem leftUnit_natural (f : P →ₗ[R] P')
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (t : AP) :
    leftUnit (leftTensorMap f hf_left t) = f (leftUnit t) := by
  induction t using BalancedTensorProduct.induction_on with
  | tmul a p =>
    rw [leftTensorMap_tmul, leftUnit_tmul, leftUnit_tmul]
    exact (hf_left a p).symm
  | add t₁ t₂ h₁ h₂ =>
    simp only [map_add, h₁, h₂]

end LeftNaturality

section RightNaturality

variable {R : Type*} [CommRing R]
variable {B : Type*} [Ring B] [Algebra R B]
variable {P : Type*} [AddCommGroup P] [Module R P] [Module Bᵐᵒᵖ P]
variable {P' : Type*} [AddCommGroup P'] [Module R P'] [Module Bᵐᵒᵖ P']
variable [IsScalarTower R Bᵐᵒᵖ P] [IsScalarTower R Bᵐᵒᵖ P']

local notation "PB" => BalancedTensorProduct R B P B
local notation "PB'" => BalancedTensorProduct R B P' B

/-- Application induite par `f : P → P'` sur `P ⊗_B B`. -/
noncomputable def rightTensorMap (f : P →ₗ[R] P')
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p) :
    PB →ₗ[R] PB' :=
  BalancedTensorProduct.lift R B P B
    { toFun := fun p =>
        { toFun := fun b => BalancedTensorProduct.tmul R B P' B (f p) b
          map_add' := fun b₁ b₂ => balanced_tmul_add_right (f p) b₁ b₂
          map_smul' := fun r b => by
            simp }
      map_add' := fun p₁ p₂ => by
        ext b
        change BalancedTensorProduct.tmul R B P' B (f (p₁ + p₂)) b =
          BalancedTensorProduct.tmul R B P' B (f p₁) b +
            BalancedTensorProduct.tmul R B P' B (f p₂) b
        rw [map_add, balanced_tmul_add_left]
      map_smul' := fun r p => by
        ext b
        change BalancedTensorProduct.tmul R B P' B (f (r • p)) b =
          r • BalancedTensorProduct.tmul R B P' B (f p) b
        rw [map_smul, balanced_tmul_smul_left] }
    (by
      intro p b b'
      change BalancedTensorProduct.tmul R B P' B (f (op b • p)) b' =
        BalancedTensorProduct.tmul R B P' B (f p) (b • b')
      rw [hf_right b p]
      exact BalancedTensorProduct.smul_tmul R B P' B (f p) b b')

theorem rightTensorMap_tmul (f : P →ₗ[R] P')
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (p : P) (b : B) :
    rightTensorMap f hf_right (BalancedTensorProduct.tmul R B P B p b) =
      BalancedTensorProduct.tmul R B P' B (f p) b :=
  BalancedTensorProduct.lift_tmul R B P B _ _ p b

/-- Naturalité de l'unité droite en `P`. -/
theorem rightUnit_natural (f : P →ₗ[R] P')
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (t : PB) :
    rightUnit (rightTensorMap f hf_right t) = f (rightUnit t) := by
  induction t using BalancedTensorProduct.induction_on with
  | tmul p b =>
    rw [rightTensorMap_tmul, rightUnit_tmul, rightUnit_tmul]
    exact (hf_right b p).symm
  | add t₁ t₂ h₁ h₂ =>
    simp only [map_add, h₁, h₂]

end RightNaturality

/-! ## Fonctorialité dans les `(A,B)`-bimodules -/

section BimoduleNaturality

variable {R : Type*} [CommRing R]
variable {A : Type*} [Ring A] [Algebra R A]
variable {B : Type*} [Ring B] [Algebra R B]
variable {P : Type*} [AddCommGroup P] [Module R P] [Module A P] [Module Bᵐᵒᵖ P]
  [Bimodule R A B P]
variable {P' : Type*} [AddCommGroup P'] [Module R P'] [Module A P'] [Module Bᵐᵒᵖ P']
  [Bimodule R A B P']

local notation "AP" => BalancedTensorProduct R A A P
local notation "PB" => BalancedTensorProduct R B P B

/-- L'application induite par un morphisme de `(A,B)`-bimodules est linéaire à gauche sur `A`
sur `A ⊗_A -`. -/
theorem leftTensorMap_smul_left (f : P →ₗ[R] P')
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (_hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (a : A) (t : AP) :
    leftTensorMap f hf_left (a • t) = a • leftTensorMap f hf_left t := by
  haveI : IsScalarTower R A P := Bimodule.isScalarTower_left B
  haveI : IsScalarTower R A P' := Bimodule.isScalarTower_left B
  induction t using BalancedTensorProduct.induction_on with
  | tmul a' p =>
    rw [rect_smul_tmul_left R A A A P a a' p,
      leftTensorMap_tmul (R := R) (A := A) (P := P) (P' := P'),
      leftTensorMap_tmul (R := R) (A := A) (P := P) (P' := P')]
    exact (rect_smul_tmul_left R A A A P' a a' (f p)).symm
  | add t₁ t₂ h₁ h₂ =>
    simp only [smul_add, map_add, h₁, h₂]

/-- L'application induite par un morphisme de `(A,B)`-bimodules est linéaire à droite sur `B`
sur `A ⊗_A -`. -/
theorem leftTensorMap_smul_right (f : P →ₗ[R] P')
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (b : Bᵐᵒᵖ) (t : AP) :
    leftTensorMap f hf_left (b • t) = b • leftTensorMap f hf_left t := by
  haveI : IsScalarTower R A P := Bimodule.isScalarTower_left B
  haveI : IsScalarTower R A P' := Bimodule.isScalarTower_left B
  induction t using BalancedTensorProduct.induction_on with
  | tmul a p =>
    rw [rect_smul_tmul_right R A B A P b a p,
      leftTensorMap_tmul (R := R) (A := A) (P := P) (P' := P'),
      leftTensorMap_tmul (R := R) (A := A) (P := P) (P' := P')]
    have hb : f (b • p) = b • f p := by
      simpa using hf_right b.unop p
    rw [hb]
    exact (rect_smul_tmul_right R A B A P' b a (f p)).symm
  | add t₁ t₂ h₁ h₂ =>
    simp only [smul_add, map_add, h₁, h₂]

/-- L'application induite par un morphisme de `(A,B)`-bimodules est linéaire à gauche sur `A`
sur `P ⊗_B B`. -/
theorem rightTensorMap_smul_left (f : P →ₗ[R] P')
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (a : A) (t : PB) :
    rightTensorMap f hf_right (a • t) = a • rightTensorMap f hf_right t := by
  haveI : IsScalarTower R Bᵐᵒᵖ P := Bimodule.isScalarTower_right A
  haveI : IsScalarTower R Bᵐᵒᵖ P' := Bimodule.isScalarTower_right A
  induction t using BalancedTensorProduct.induction_on with
  | tmul p b =>
    rw [rect_smul_tmul_left R A B P B a p b,
      rightTensorMap_tmul (R := R) (B := B) (P := P) (P' := P'),
      rightTensorMap_tmul (R := R) (B := B) (P := P) (P' := P')]
    rw [hf_left a p]
    exact (rect_smul_tmul_left R A B P' B a (f p) b).symm
  | add t₁ t₂ h₁ h₂ =>
    simp only [smul_add, map_add, h₁, h₂]

/-- L'application induite par un morphisme de `(A,B)`-bimodules est linéaire à droite sur `B`
sur `P ⊗_B B`. -/
theorem rightTensorMap_smul_right (f : P →ₗ[R] P')
    (_hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (b : Bᵐᵒᵖ) (t : PB) :
    rightTensorMap f hf_right (b • t) = b • rightTensorMap f hf_right t := by
  haveI : IsScalarTower R Bᵐᵒᵖ P := Bimodule.isScalarTower_right A
  haveI : IsScalarTower R Bᵐᵒᵖ P' := Bimodule.isScalarTower_right A
  induction t using BalancedTensorProduct.induction_on with
  | tmul p b' =>
    rw [rect_smul_tmul_right R B B P B b p b',
      rightTensorMap_tmul (R := R) (B := B) (P := P) (P' := P'),
      rightTensorMap_tmul (R := R) (B := B) (P := P) (P' := P')]
    exact (rect_smul_tmul_right R B B P' B b (f p) b').symm
  | add t₁ t₂ h₁ h₂ =>
    simp only [smul_add, map_add, h₁, h₂]

/-- Naturalité de l'unité gauche pour les morphismes de `(A,B)`-bimodules. -/
theorem leftUnit_natural_bimodule (f : P →ₗ[R] P')
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (_hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (t : AP) :
    leftUnit (leftTensorMap f hf_left t) = f (leftUnit t) := by
  haveI : IsScalarTower R A P := Bimodule.isScalarTower_left B
  haveI : IsScalarTower R A P' := Bimodule.isScalarTower_left B
  exact leftUnit_natural f hf_left t

/-- Naturalité de l'unité droite pour les morphismes de `(A,B)`-bimodules. -/
theorem rightUnit_natural_bimodule (f : P →ₗ[R] P')
    (_hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (t : PB) :
    rightUnit (rightTensorMap f hf_right t) = f (rightUnit t) := by
  haveI : IsScalarTower R Bᵐᵒᵖ P := Bimodule.isScalarTower_right A
  haveI : IsScalarTower R Bᵐᵒᵖ P' := Bimodule.isScalarTower_right A
  exact rightUnit_natural f hf_right t

end BimoduleNaturality

/-! ## Isomorphismes de foncteurs sur les `(A,B)`-bimodules -/

universe u

section FunctorIsomorphisms

variable {R : Type u} [CommRing R]
variable {A : Type u} [Ring A] [Algebra R A]
variable {B : Type u} [Ring B] [Algebra R B]

/-- Le foncteur `P ↦ A ⊗_A P` sur la catégorie des `(A,B)`-bimodules. -/
noncomputable def leftTensorFunctor : BimoduleCat R A B ⥤ BimoduleCat R A B where
  obj P := BimoduleCat.of R A B (BalancedTensorProduct R A A P)
  map f :=
    { toLinearMap := leftTensorMap (R := R) (A := A) f.toLinearMap f.map_smul_left
      map_smul_left := leftTensorMap_smul_left (R := R) (A := A) (B := B)
        f.toLinearMap f.map_smul_left (fun b m => f.map_smul_right (op b) m)
      map_smul_right := leftTensorMap_smul_right (R := R) (A := A) (B := B)
        f.toLinearMap f.map_smul_left (fun b m => f.map_smul_right (op b) m) }
  map_id P := by
    apply BimoduleHom.ext
    apply LinearMap.ext
    intro t
    induction t using BalancedTensorProduct.induction_on with
    | tmul a p =>
      exact leftTensorMap_tmul (R := R) (A := A) (P := P) (P' := P)
        (BimoduleHom.id : BimoduleHom R A B P P).toLinearMap
        (fun _ _ => rfl) a p
    | add t₁ t₂ h₁ h₂ => simp only [map_add, h₁, h₂]
  map_comp f g := by
    apply BimoduleHom.ext
    apply LinearMap.ext
    intro t
    induction t using BalancedTensorProduct.induction_on with
    | tmul a p =>
      change leftTensorMap (R := R) (A := A)
          (g.toLinearMap.comp f.toLinearMap)
          (fun x m => by simp [f.map_smul_left, g.map_smul_left])
          (BalancedTensorProduct.tmul R A A _ a p) =
        leftTensorMap (R := R) (A := A) g.toLinearMap g.map_smul_left
          (leftTensorMap (R := R) (A := A) f.toLinearMap f.map_smul_left
            (BalancedTensorProduct.tmul R A A _ a p))
      rw [leftTensorMap_tmul (R := R) (A := A) f.toLinearMap f.map_smul_left,
        leftTensorMap_tmul (R := R) (A := A) g.toLinearMap g.map_smul_left,
        leftTensorMap_tmul (R := R) (A := A) (g.toLinearMap.comp f.toLinearMap)]
      rfl
    | add t₁ t₂ h₁ h₂ => simp only [map_add, h₁, h₂]

/-- L'unité gauche est un isomorphisme naturel de `P ↦ A ⊗_A P` vers l'identité. -/
noncomputable def leftUnitNatIso :
    leftTensorFunctor (R := R) (A := A) (B := B) ≅ 𝟭 (BimoduleCat R A B) :=
  NatIso.ofComponents
    (fun P => BimoduleEquiv.toIso (leftUnit_bimoduleEquiv (R := R) (A := A) (B := B) (P := P)))
    (by
      intro P Q f
      apply BimoduleHom.ext
      ext t
      exact leftUnit_natural_bimodule (R := R) (A := A) (B := B) f.toLinearMap
        f.map_smul_left (fun b m => f.map_smul_right (op b) m) t)

/-- Le foncteur `P ↦ P ⊗_B B` sur la catégorie des `(A,B)`-bimodules. -/
noncomputable def rightTensorFunctor : BimoduleCat R A B ⥤ BimoduleCat R A B where
  obj P := BimoduleCat.of R A B (BalancedTensorProduct R B P B)
  map f :=
    { toLinearMap := rightTensorMap (R := R) (B := B) f.toLinearMap
        (fun b m => f.map_smul_right (op b) m)
      map_smul_left := rightTensorMap_smul_left (R := R) (A := A) (B := B)
        f.toLinearMap f.map_smul_left (fun b m => f.map_smul_right (op b) m)
      map_smul_right := rightTensorMap_smul_right (R := R) (A := A) (B := B)
        f.toLinearMap f.map_smul_left (fun b m => f.map_smul_right (op b) m) }
  map_id P := by
    apply BimoduleHom.ext
    apply LinearMap.ext
    intro t
    induction t using BalancedTensorProduct.induction_on with
    | tmul p b =>
      exact rightTensorMap_tmul (R := R) (B := B) (P := P) (P' := P)
        (BimoduleHom.id : BimoduleHom R A B P P).toLinearMap
        (fun _ _ => rfl) p b
    | add t₁ t₂ h₁ h₂ => simp only [map_add, h₁, h₂]
  map_comp f g := by
    apply BimoduleHom.ext
    apply LinearMap.ext
    intro t
    induction t using BalancedTensorProduct.induction_on with
    | tmul p b =>
      change rightTensorMap (R := R) (B := B)
          (g.toLinearMap.comp f.toLinearMap)
          (fun x m => by simp [f.map_smul_right (op x), g.map_smul_right (op x)])
          (BalancedTensorProduct.tmul R B _ B p b) =
        rightTensorMap (R := R) (B := B) g.toLinearMap
          (fun x m => g.map_smul_right (op x) m)
          (rightTensorMap (R := R) (B := B) f.toLinearMap
            (fun x m => f.map_smul_right (op x) m)
            (BalancedTensorProduct.tmul R B _ B p b))
      rw [rightTensorMap_tmul (R := R) (B := B) f.toLinearMap,
        rightTensorMap_tmul (R := R) (B := B) g.toLinearMap,
        rightTensorMap_tmul (R := R) (B := B) (g.toLinearMap.comp f.toLinearMap)]
      rfl
    | add t₁ t₂ h₁ h₂ => simp only [map_add, h₁, h₂]

/-- L'unité droite est un isomorphisme naturel de `P ↦ P ⊗_B B` vers l'identité. -/
noncomputable def rightUnitNatIso :
    rightTensorFunctor (R := R) (A := A) (B := B) ≅ 𝟭 (BimoduleCat R A B) :=
  NatIso.ofComponents
    (fun P => BimoduleEquiv.toIso
      (rightUnit_bimoduleEquiv (R := R) (A := A) (B := B) (P := P)))
    (by
      intro P Q f
      apply BimoduleHom.ext
      ext t
      exact rightUnit_natural_bimodule (R := R) (A := A) (B := B) f.toLinearMap
        f.map_smul_left (fun b m => f.map_smul_right (op b) m) t)

end FunctorIsomorphisms
