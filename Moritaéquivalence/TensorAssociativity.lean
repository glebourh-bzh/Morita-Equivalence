/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/
import Moritaéquivalence.RectTensorProduct

/-!
# Associativité du produit tensoriel balancé de bimodules

Soient `R` un anneau commutatif, `A` et `B` deux `R`-algèbres, `P` un `(A,B)`-bimodule
sur `R` et `Q` un `(B,A)`-bimodule sur `R`.

On construit l'isomorphisme canonique de `(A,B)`-bimodules
$$(P \otimes_B Q) \otimes_A P \;\simeq\; P \otimes_B (Q \otimes_A P).$$
Les produits tensoriels balancés sont ceux de `BalancedTensorProduct.lean`, et les deux
produits « mixtes » `(P ⊗_B Q) ⊗_A P` et `P ⊗_B (Q ⊗_A P)` sont munis de leur structure de
`(A,B)`-bimodule par `RectTensorProduct.lean`.

On établit en particulier :
* `assocEquiv` : l'équivalence `R`-linéaire sous-jacente ;
* `assoc_bimoduleEquiv` : l'isomorphisme de `(A,B)`-bimodules ;
* `assoc_natural` (et sa version ponctuelle `assoc_natural_pointwise`) : la naturalité
  en `P` et `Q` ;
* `assocSymmEquiv` / `assocSymm` : l'isomorphisme par symétrie des rôles
  `(Q ⊗_A P) ⊗_B Q ≃ Q ⊗_A (P ⊗_B Q)` en `(B,A)`-bimodules.
-/

open MulOpposite

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false

/-! ## Isomorphismes de bimodules

On introduit une structure légère pour désigner un isomorphisme `R`-linéaire compatible aux
actions à gauche de `A` et à droite de `B`. -/

section BimoduleEquiv

/-- Isomorphisme de `(A,B)`-bimodules sur `R` : une équivalence `R`-linéaire qui entrelace
les actions à gauche de `A` et à droite de `B` (via `Bᵐᵒᵖ`). -/
structure BimoduleEquiv (R : Type*) [CommRing R]
    (A : Type*) [Ring A] [Algebra R A]
    (B : Type*) [Ring B] [Algebra R B]
    (M N : Type*)
    [AddCommGroup M] [Module R M] [Module A M] [Module Bᵐᵒᵖ M] [Bimodule R A B M]
    [AddCommGroup N] [Module R N] [Module A N] [Module Bᵐᵒᵖ N] [Bimodule R A B N] where
  toLinearEquiv : M ≃ₗ[R] N
  map_smul_left : ∀ (a : A) (m : M), toLinearEquiv (a • m) = a • toLinearEquiv m
  map_smul_right : ∀ (b : Bᵐᵒᵖ) (m : M), toLinearEquiv (b • m) = b • toLinearEquiv m

instance {R : Type*} [CommRing R] {A : Type*} [Ring A] [Algebra R A]
    {B : Type*} [Ring B] [Algebra R B] {M N : Type*}
    [AddCommGroup M] [Module R M] [Module A M] [Module Bᵐᵒᵖ M] [Bimodule R A B M]
    [AddCommGroup N] [Module R N] [Module A N] [Module Bᵐᵒᵖ N] [Bimodule R A B N] :
    CoeFun (BimoduleEquiv R A B M N) (fun _ => M → N) where
  coe f := f.toLinearEquiv

end BimoduleEquiv

section TensorAssociativity

variable {R : Type*} [CommRing R]
variable {A : Type*} [Ring A] [Algebra R A]
variable {B : Type*} [Ring B] [Algebra R B]
variable {P : Type*} [AddCommGroup P] [Module R P] [Module A P] [Module Bᵐᵒᵖ P]
  [Bimodule R A B P]
variable {Q : Type*} [AddCommGroup Q] [Module R Q] [Module B Q] [Module Aᵐᵒᵖ Q]
  [Bimodule R B A Q]

/-! ## Produits tensoriels intervenant dans l'associateur -/

/-- `X = P ⊗_B Q`, un `(A,A)`-bimodule. -/
local notation "X" => BalancedTensorProduct R B P Q

/-- `Y = Q ⊗_A P`, un `(B,B)`-bimodule. -/
local notation "Y" => BalancedTensorProduct R A Q P

/-- `XAP = (P ⊗_B Q) ⊗_A P`, un `(A,B)`-bimodule par `RectTensorProduct`. -/
local notation "XAP" => BalancedTensorProduct R A (BalancedTensorProduct R B P Q) P

/-- `PY = P ⊗_B (Q ⊗_A P)`, un `(A,B)`-bimodule par `RectTensorProduct`. -/
local notation "PY" => BalancedTensorProduct R B P (BalancedTensorProduct R A Q P)

local notation "xTmul" => BalancedTensorProduct.tmul R B P Q
local notation "yTmul" => BalancedTensorProduct.tmul R A Q P
local notation "xapTmul" => BalancedTensorProduct.tmul R A (BalancedTensorProduct R B P Q) P
local notation "pyTmul" => BalancedTensorProduct.tmul R B P (BalancedTensorProduct R A Q P)

/-! ### Additivité et linéarité des tenseurs élémentaires -/

@[simp] theorem xTmul_add_left (p₁ p₂ : P) (q : Q) :
    xTmul (p₁ + p₂) q = xTmul p₁ q + xTmul p₂ q := by
  simp only [BalancedTensorProduct.tmul, TensorProduct.add_tmul, Submodule.Quotient.mk_add]

@[simp] theorem xTmul_add_right (p : P) (q₁ q₂ : Q) :
    xTmul p (q₁ + q₂) = xTmul p q₁ + xTmul p q₂ := by
  simp only [BalancedTensorProduct.tmul, TensorProduct.tmul_add, Submodule.Quotient.mk_add]

@[simp] theorem xTmul_smul_left (r : R) (p : P) (q : Q) :
    xTmul (r • p) q = r • xTmul p q := by
  simp only [BalancedTensorProduct.tmul, ← Submodule.Quotient.mk_smul, TensorProduct.smul_tmul']

@[simp] theorem xTmul_smul_right (r : R) (p : P) (q : Q) :
    xTmul p (r • q) = r • xTmul p q := by
  rw [BalancedTensorProduct.tmul, BalancedTensorProduct.tmul,
    ← Submodule.Quotient.mk_smul, TensorProduct.smul_tmul']
  rw [TensorProduct.smul_tmul]

@[simp] theorem yTmul_add_left (q₁ q₂ : Q) (p : P) :
    yTmul (q₁ + q₂) p = yTmul q₁ p + yTmul q₂ p := by
  simp only [BalancedTensorProduct.tmul, TensorProduct.add_tmul, Submodule.Quotient.mk_add]

@[simp] theorem yTmul_add_right (q : Q) (p₁ p₂ : P) :
    yTmul q (p₁ + p₂) = yTmul q p₁ + yTmul q p₂ := by
  simp only [BalancedTensorProduct.tmul, TensorProduct.tmul_add, Submodule.Quotient.mk_add]

@[simp] theorem yTmul_smul_left (r : R) (q : Q) (p : P) :
    yTmul (r • q) p = r • yTmul q p := by
  simp only [BalancedTensorProduct.tmul, ← Submodule.Quotient.mk_smul, TensorProduct.smul_tmul']

@[simp] theorem yTmul_smul_right (r : R) (q : Q) (p : P) :
    yTmul q (r • p) = r • yTmul q p := by
  rw [BalancedTensorProduct.tmul, BalancedTensorProduct.tmul,
    ← Submodule.Quotient.mk_smul, TensorProduct.smul_tmul']
  rw [TensorProduct.smul_tmul]

@[simp] theorem xapTmul_add_left (x₁ x₂ : X) (p : P) :
    xapTmul (x₁ + x₂) p = xapTmul x₁ p + xapTmul x₂ p := by
  simp only [BalancedTensorProduct.tmul, TensorProduct.add_tmul, Submodule.Quotient.mk_add]

@[simp] theorem xapTmul_add_right (x : X) (p₁ p₂ : P) :
    xapTmul x (p₁ + p₂) = xapTmul x p₁ + xapTmul x p₂ := by
  simp only [BalancedTensorProduct.tmul, TensorProduct.tmul_add, Submodule.Quotient.mk_add]

@[simp] theorem xapTmul_smul_left (r : R) (x : X) (p : P) :
    xapTmul (r • x) p = r • xapTmul x p := by
  simp only [BalancedTensorProduct.tmul, ← Submodule.Quotient.mk_smul, TensorProduct.smul_tmul']

@[simp] theorem xapTmul_smul_right (r : R) (x : X) (p : P) :
    xapTmul x (r • p) = r • xapTmul x p := by
  rw [BalancedTensorProduct.tmul, BalancedTensorProduct.tmul,
    ← Submodule.Quotient.mk_smul, TensorProduct.smul_tmul']
  rw [TensorProduct.smul_tmul]

@[simp] theorem pyTmul_add_left (p₁ p₂ : P) (y : Y) :
    pyTmul (p₁ + p₂) y = pyTmul p₁ y + pyTmul p₂ y := by
  simp only [BalancedTensorProduct.tmul, TensorProduct.add_tmul, Submodule.Quotient.mk_add]

@[simp] theorem pyTmul_add_right (p : P) (y₁ y₂ : Y) :
    pyTmul p (y₁ + y₂) = pyTmul p y₁ + pyTmul p y₂ := by
  simp only [BalancedTensorProduct.tmul, TensorProduct.tmul_add, Submodule.Quotient.mk_add]

@[simp] theorem pyTmul_smul_left (r : R) (p : P) (y : Y) :
    pyTmul (r • p) y = r • pyTmul p y := by
  simp only [BalancedTensorProduct.tmul, ← Submodule.Quotient.mk_smul, TensorProduct.smul_tmul']

@[simp] theorem pyTmul_smul_right (r : R) (p : P) (y : Y) :
    pyTmul p (r • y) = r • pyTmul p y := by
  rw [BalancedTensorProduct.tmul, BalancedTensorProduct.tmul,
    ← Submodule.Quotient.mk_smul, TensorProduct.smul_tmul']
  rw [TensorProduct.smul_tmul]

/-! ### L'associateur -/

/-- Application trilinéaire `(p, q, p') ↦ p ⊗_B (q ⊗_A p')`, sous forme d'application
`R`-linéaire en `p` vers les applications `R`-linéaires en `q` et `p'`. -/
noncomputable def Kmap :
    P →ₗ[R] Q →ₗ[R] (P →ₗ[R] PY) where
  toFun p :=
    { toFun := fun q =>
        { toFun := fun p' => pyTmul p (yTmul q p')
          map_add' := fun p₁ p₂ => by simp
          map_smul' := fun r p' => by simp }
      map_add' := fun q₁ q₂ => by
        ext p'
        simp
      map_smul' := fun r q => by
        ext p'
        simp }
  map_add' := fun p₁ p₂ => by
    ext q p'
    simp
  map_smul' := fun r p => by
    ext q p'
    simp

local notation "Kmap" => Kmap (R := R) (A := A) (B := B) (P := P) (Q := Q)

theorem Kmap_balanced (p : P) (b : B) (q : Q) :
    Kmap (op b • p) q = Kmap p (b • q) := by
  ext p'
  change pyTmul (op b • p) (yTmul q p') = pyTmul p (yTmul (b • q) p')
  calc pyTmul (op b • p) (yTmul q p')
      = pyTmul p (b • yTmul q p') :=
        BalancedTensorProduct.smul_tmul R B P Y p b (yTmul q p')
    _ = pyTmul p (yTmul (b • q) p') := by
        rw [BalancedTensorProduct.smul_tmul_left R B A Q P b q p']

local notation "Kmap_balanced" => Kmap_balanced (R := R) (A := A) (B := B) (P := P) (Q := Q)

/-- Application `P ⊗_B Q → (P → P ⊗_B (Q ⊗_A P))` envoyant `p ⊗ q` sur
`p' ↦ p ⊗ (q ⊗ p')`. -/
noncomputable def Fmap :
    X →ₗ[R] (P →ₗ[R] PY) :=
  BalancedTensorProduct.lift R B P Q Kmap Kmap_balanced

local notation "Fmap" => Fmap (R := R) (A := A) (B := B) (P := P) (Q := Q)

theorem Fmap_tmul (p : P) (q : Q) :
    Fmap (xTmul p q) = Kmap p q :=
  BalancedTensorProduct.lift_tmul R B P Q Kmap Kmap_balanced p q

theorem Fmap_tmul_apply (p : P) (q : Q) (p' : P) :
    Fmap (xTmul p q) p' = pyTmul p (yTmul q p') := by
  rw [Fmap_tmul]
  rfl

theorem Fmap_balanced (x : X) (a : A) (p : P) :
    Fmap (op a • x) p = Fmap x (a • p) := by
  induction x using BalancedTensorProduct.induction_on with
  | tmul p₀ q₀ =>
    have h1 : (op a) • xTmul p₀ q₀ = xTmul p₀ (op a • q₀) :=
      BalancedTensorProduct.smul_tmul_right R A B P Q (op a) p₀ q₀
    rw [h1, Fmap_tmul, Fmap_tmul]
    change pyTmul p₀ (yTmul (op a • q₀) p) = pyTmul p₀ (yTmul q₀ (a • p))
    rw [BalancedTensorProduct.smul_tmul R A Q P q₀ a p]
  | add x y hx hy =>
    simp only [smul_add, map_add, LinearMap.add_apply, hx, hy]

local notation "Fmap_balanced" => Fmap_balanced (R := R) (A := A) (B := B) (P := P) (Q := Q)

/-- L'associateur `(P ⊗_B Q) ⊗_A P → P ⊗_B (Q ⊗_A P)`. -/
noncomputable def assoc : XAP →ₗ[R] PY :=
  BalancedTensorProduct.lift R A X P Fmap Fmap_balanced

local notation "assoc" => assoc (R := R) (A := A) (B := B) (P := P) (Q := Q)

theorem assoc_tmul (x : X) (p : P) :
    assoc (xapTmul x p) = Fmap x p :=
  BalancedTensorProduct.lift_tmul R A X P Fmap Fmap_balanced x p

/-! ### L'inverse de l'associateur -/

noncomputable def KmapInv :
    Q →ₗ[R] P →ₗ[R] (P →ₗ[R] XAP) where
  toFun q :=
    { toFun := fun p' =>
        { toFun := fun p => xapTmul (xTmul p q) p'
          map_add' := fun p₁ p₂ => by simp
          map_smul' := fun r p => by simp }
      map_add' := fun p'₁ p'₂ => by
        ext p
        simp
      map_smul' := fun r p' => by
        ext p
        simp }
  map_add' := fun q₁ q₂ => by
    ext p' p
    simp
  map_smul' := fun r q => by
    ext p' p
    simp

local notation "KmapInv" => KmapInv (R := R) (A := A) (B := B) (P := P) (Q := Q)

theorem KmapInv_balanced (q : Q) (a : A) (p' : P) :
    KmapInv (op a • q) p' = KmapInv q (a • p') := by
  ext p
  change xapTmul (xTmul p (op a • q)) p' = xapTmul (xTmul p q) (a • p')
  rw [← BalancedTensorProduct.smul_tmul_right R A B P Q (op a) p q]
  rw [BalancedTensorProduct.smul_tmul R A X P (xTmul p q) a p']

local notation "KmapInv_balanced" =>
  KmapInv_balanced (R := R) (A := A) (B := B) (P := P) (Q := Q)

noncomputable def FmapInv : Y →ₗ[R] (P →ₗ[R] XAP) :=
  BalancedTensorProduct.lift R A Q P KmapInv KmapInv_balanced

local notation "FmapInv" => FmapInv (R := R) (A := A) (B := B) (P := P) (Q := Q)

theorem FmapInv_tmul (q : Q) (p' : P) :
    FmapInv (yTmul q p') = KmapInv q p' :=
  BalancedTensorProduct.lift_tmul R A Q P KmapInv KmapInv_balanced q p'

noncomputable def Gmap : P →ₗ[R] Y →ₗ[R] XAP where
  toFun p :=
    { toFun := fun y => FmapInv y p
      map_add' := fun y₁ y₂ => by simp
      map_smul' := fun r y => by simp }
  map_add' := fun p₁ p₂ => by
    ext y
    simp
  map_smul' := fun r p => by
    ext y
    simp

local notation "Gmap" => Gmap (R := R) (A := A) (B := B) (P := P) (Q := Q)

theorem Gmap_tmul (p : P) (q : Q) (p' : P) :
    Gmap p (yTmul q p') = xapTmul (xTmul p q) p' := by
  change FmapInv (yTmul q p') p = xapTmul (xTmul p q) p'
  rw [FmapInv_tmul]
  rfl

theorem Gmap_balanced (p : P) (b : B) (y : Y) :
    Gmap (op b • p) y = Gmap p (b • y) := by
  induction y using BalancedTensorProduct.induction_on with
  | tmul q p' =>
    rw [BalancedTensorProduct.smul_tmul_left R B A Q P b q p']
    rw [Gmap_tmul, Gmap_tmul]
    rw [BalancedTensorProduct.smul_tmul R B P Q p b q]
  | add y₁ y₂ hy₁ hy₂ =>
    simp only [map_add, smul_add, hy₁, hy₂]

local notation "Gmap_balanced" => Gmap_balanced (R := R) (A := A) (B := B) (P := P) (Q := Q)

noncomputable def assocInv : PY →ₗ[R] XAP :=
  BalancedTensorProduct.lift R B P Y Gmap Gmap_balanced

local notation "assocInv" => assocInv (R := R) (A := A) (B := B) (P := P) (Q := Q)

theorem assocInv_tmul (p : P) (y : Y) :
    assocInv (pyTmul p y) = Gmap p y :=
  BalancedTensorProduct.lift_tmul R B P Y Gmap Gmap_balanced p y

theorem assoc_assocInv (y : PY) : assoc (assocInv y) = y := by
  induction y using BalancedTensorProduct.induction_on with
  | tmul p y =>
    induction y using BalancedTensorProduct.induction_on with
    | tmul q p' =>
      calc assoc (assocInv (pyTmul p (yTmul q p')))
          = assoc (Gmap p (yTmul q p')) := by rw [assocInv_tmul]
        _ = assoc (xapTmul (xTmul p q) p') := by rw [Gmap_tmul]
        _ = Fmap (xTmul p q) p' := by rw [assoc_tmul]
        _ = pyTmul p (yTmul q p') := by rw [Fmap_tmul]; rfl
    | add y₁ y₂ hy₁ hy₂ =>
      simp only [pyTmul_add_right, map_add, hy₁, hy₂]
  | add y₁ y₂ hy₁ hy₂ =>
    simp only [map_add, hy₁, hy₂]

theorem assocInv_assoc (x : XAP) : assocInv (assoc x) = x := by
  induction x using BalancedTensorProduct.induction_on with
  | tmul x p =>
    induction x using BalancedTensorProduct.induction_on with
    | tmul p₀ q =>
      calc assocInv (assoc (xapTmul (xTmul p₀ q) p))
          = assocInv (Fmap (xTmul p₀ q) p) := by rw [assoc_tmul]
        _ = assocInv (pyTmul p₀ (yTmul q p)) := by rw [Fmap_tmul]; rfl
        _ = Gmap p₀ (yTmul q p) := by rw [assocInv_tmul]
        _ = xapTmul (xTmul p₀ q) p := by rw [Gmap_tmul]
    | add x₁ x₂ hx₁ hx₂ =>
      simp only [xapTmul_add_left, map_add, hx₁, hx₂]
  | add x₁ x₂ hx₁ hx₂ =>
    simp only [map_add, hx₁, hx₂]

/-- L'équivalence `R`-linéaire sous-jacente à l'associateur. -/
noncomputable def assocEquiv : XAP ≃ₗ[R] PY :=
  LinearEquiv.ofLinearMap assoc assocInv
    (LinearMap.ext fun y => assoc_assocInv y)
    (LinearMap.ext fun x => assocInv_assoc x)

theorem assocEquiv_apply (x : XAP) : assocEquiv x = assoc x := rfl

/-! ### Linéarité bimodule de l'associateur -/

theorem assoc_smul_left (a : A) (x : XAP) :
    assoc (a • x) = a • assoc x := by
  induction x using BalancedTensorProduct.induction_on with
  | tmul x p =>
    induction x using BalancedTensorProduct.induction_on with
    | tmul p₀ q =>
      rw [rect_smul_tmul_left R A A X P a (xTmul p₀ q) p]
      rw [BalancedTensorProduct.smul_tmul_left R A B P Q a p₀ q]
      simp only [assoc_tmul, Fmap_tmul]
      change pyTmul (a • p₀) (yTmul q p) = a • pyTmul p₀ (yTmul q p)
      rw [rect_smul_tmul_left R A B P Y a p₀ (yTmul q p)]
    | add x₁ x₂ hx₁ hx₂ =>
      simp only [xapTmul_add_left, smul_add, map_add, hx₁, hx₂]
  | add x₁ x₂ hx₁ hx₂ =>
    simp only [smul_add, map_add, hx₁, hx₂]

theorem assoc_smul_right (b : Bᵐᵒᵖ) (x : XAP) :
    assoc (b • x) = b • assoc x := by
  induction x using BalancedTensorProduct.induction_on with
  | tmul x p =>
    induction x using BalancedTensorProduct.induction_on with
    | tmul p₀ q =>
      rw [rect_smul_tmul_right R A B X P b (xTmul p₀ q) p]
      simp only [assoc_tmul, Fmap_tmul]
      change pyTmul p₀ (yTmul q (b • p)) = b • pyTmul p₀ (yTmul q p)
      rw [rect_smul_tmul_right R B B P Y b p₀ (yTmul q p)]
      rw [BalancedTensorProduct.smul_tmul_right R B A Q P b q p]
    | add x₁ x₂ hx₁ hx₂ =>
      simp only [xapTmul_add_left, smul_add, map_add, hx₁, hx₂]
  | add x₁ x₂ hx₁ hx₂ =>
    simp only [smul_add, map_add, hx₁, hx₂]

theorem assocInv_smul_left (a : A) (y : PY) :
    assocInv (a • y) = a • assocInv y := by
  have h : a • y = assoc (a • assocInv y) := by
    rw [assoc_smul_left, assoc_assocInv]
  rw [h, assocInv_assoc]

theorem assocInv_smul_right (b : Bᵐᵒᵖ) (y : PY) :
    assocInv (b • y) = b • assocInv y := by
  have h : b • y = assoc (b • assocInv y) := by
    rw [assoc_smul_right, assoc_assocInv]
  rw [h, assocInv_assoc]

/-- L'associateur comme isomorphisme de `(A,B)`-bimodules. -/
noncomputable def assoc_bimoduleEquiv : BimoduleEquiv R A B XAP PY where
  toLinearEquiv := assocEquiv
  map_smul_left := assoc_smul_left
  map_smul_right := assoc_smul_right

/-! ## Symétrie des rôles -/

/-- En échangeant `A ↔ B` et `P ↔ Q`, on obtient l'équivalence `R`-linéaire
`(Q ⊗_A P) ⊗_B Q ≃ Q ⊗_A (P ⊗_B Q)`. -/
noncomputable def assocSymmEquiv :
    BalancedTensorProduct R B (BalancedTensorProduct R A Q P) Q ≃ₗ[R]
      BalancedTensorProduct R A Q (BalancedTensorProduct R B P Q) :=
  assocEquiv (R := R) (A := B) (B := A) (P := Q) (Q := P)

/-- Par symétrie des rôles, l'associateur est un isomorphisme de `(B,A)`-bimodules
`(Q ⊗_A P) ⊗_B Q ≃ Q ⊗_A (P ⊗_B Q)`. -/
noncomputable def assocSymm :
    BimoduleEquiv R B A
      (BalancedTensorProduct R B (BalancedTensorProduct R A Q P) Q)
      (BalancedTensorProduct R A Q (BalancedTensorProduct R B P Q)) :=
  assoc_bimoduleEquiv (R := R) (A := B) (B := A) (P := Q) (Q := P)

/-! ## Naturalité en `P` et `Q` -/

variable {P' : Type*} [AddCommGroup P'] [Module R P'] [Module A P'] [Module Bᵐᵒᵖ P']
  [Bimodule R A B P']
variable {Q' : Type*} [AddCommGroup Q'] [Module R Q'] [Module B Q'] [Module Aᵐᵒᵖ Q']
  [Bimodule R B A Q']

local notation "X'" => BalancedTensorProduct R B P' Q'
local notation "Y'" => BalancedTensorProduct R A Q' P'
local notation "XAP'" => BalancedTensorProduct R A (BalancedTensorProduct R B P' Q') P'
local notation "PY'" => BalancedTensorProduct R B P' (BalancedTensorProduct R A Q' P')

local notation "xTmul'" => BalancedTensorProduct.tmul R B P' Q'
local notation "yTmul'" => BalancedTensorProduct.tmul R A Q' P'
local notation "xapTmul'" => BalancedTensorProduct.tmul R A (BalancedTensorProduct R B P' Q') P'
local notation "pyTmul'" => BalancedTensorProduct.tmul R B P' (BalancedTensorProduct R A Q' P')

local notation "assoc'" =>
  _root_.assoc (R := R) (A := A) (B := B) (P := P') (Q := Q')

/-- Application induite sur `X = P ⊗_B Q` par un morphisme de `(A,B)`-bimodules
`f : P → P'` et un morphisme de `(B,A)`-bimodules `g : Q → Q'`. -/
noncomputable def mapX (f : P →ₗ[R] P') (g : Q →ₗ[R] Q')
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (hg_left : ∀ (b : B) (q : Q), g (b • q) = b • g q) :
    X →ₗ[R] X' :=
  BalancedTensorProduct.lift R B P Q
    { toFun := fun p =>
        { toFun := fun q => xTmul' (f p) (g q)
          map_add' := fun q₁ q₂ => by simp
          map_smul' := fun r q => by simp }
      map_add' := fun p₁ p₂ => by
        ext q
        simp
      map_smul' := fun r p => by
        ext q
        simp }
    (by
      intro p b q
      change xTmul' (f (op b • p)) (g q) = xTmul' (f p) (g (b • q))
      rw [hf_right b p, hg_left b q]
      exact BalancedTensorProduct.smul_tmul R B P' Q' (f p) b (g q))

theorem mapX_tmul (f : P →ₗ[R] P') (g : Q →ₗ[R] Q')
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (hg_left : ∀ (b : B) (q : Q), g (b • q) = b • g q)
    (p : P) (q : Q) :
    mapX f g hf_right hg_left (xTmul p q) = xTmul' (f p) (g q) :=
  BalancedTensorProduct.lift_tmul R B P Q _ _ p q

theorem mapX_smul_left (f : P →ₗ[R] P') (g : Q →ₗ[R] Q')
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (hg_left : ∀ (b : B) (q : Q), g (b • q) = b • g q)
    (a : A) (x : X) :
    mapX f g hf_right hg_left (a • x) = a • mapX f g hf_right hg_left x := by
  induction x using BalancedTensorProduct.induction_on with
  | tmul p q =>
    rw [BalancedTensorProduct.smul_tmul_left R A B P Q a p q,
      mapX_tmul, mapX_tmul, hf_left a p]
    exact (BalancedTensorProduct.smul_tmul_left R A B P' Q' a (f p) (g q)).symm
  | add x₁ x₂ hx₁ hx₂ =>
    simp only [smul_add, map_add, hx₁, hx₂]

theorem mapX_smul_right (f : P →ₗ[R] P') (g : Q →ₗ[R] Q')
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (hg_left : ∀ (b : B) (q : Q), g (b • q) = b • g q)
    (hg_right : ∀ (a : A) (q : Q), g (op a • q) = op a • g q)
    (a : A) (x : X) :
    mapX f g hf_right hg_left (op a • x) =
      op a • mapX f g hf_right hg_left x := by
  induction x using BalancedTensorProduct.induction_on with
  | tmul p q =>
    rw [BalancedTensorProduct.smul_tmul_right R A B P Q (op a) p q,
      mapX_tmul, mapX_tmul, hg_right a q]
    exact (BalancedTensorProduct.smul_tmul_right R A B P' Q' (op a) (f p) (g q)).symm
  | add x₁ x₂ hx₁ hx₂ =>
    simp only [smul_add, map_add, hx₁, hx₂]

/-- Application induite sur `Y = Q ⊗_A P` par `f` et `g`. -/
noncomputable def mapY (f : P →ₗ[R] P') (g : Q →ₗ[R] Q')
    (hg_right : ∀ (a : A) (q : Q), g (op a • q) = op a • g q)
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p) :
    Y →ₗ[R] Y' :=
  BalancedTensorProduct.lift R A Q P
    { toFun := fun q =>
        { toFun := fun p => yTmul' (g q) (f p)
          map_add' := fun p₁ p₂ => by simp
          map_smul' := fun r p => by simp }
      map_add' := fun q₁ q₂ => by
        ext p
        simp
      map_smul' := fun r q => by
        ext p
        simp }
    (by
      intro q a p
      change yTmul' (g (op a • q)) (f p) = yTmul' (g q) (f (a • p))
      rw [hg_right a q, hf_left a p]
      exact BalancedTensorProduct.smul_tmul R A Q' P' (g q) a (f p))

theorem mapY_tmul (f : P →ₗ[R] P') (g : Q →ₗ[R] Q')
    (hg_right : ∀ (a : A) (q : Q), g (op a • q) = op a • g q)
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (q : Q) (p : P) :
    mapY f g hg_right hf_left (yTmul q p) = yTmul' (g q) (f p) :=
  BalancedTensorProduct.lift_tmul R A Q P _ _ q p

theorem mapY_smul_left (f : P →ₗ[R] P') (g : Q →ₗ[R] Q')
    (hg_left : ∀ (b : B) (q : Q), g (b • q) = b • g q)
    (hg_right : ∀ (a : A) (q : Q), g (op a • q) = op a • g q)
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (b : B) (y : Y) :
    mapY f g hg_right hf_left (b • y) = b • mapY f g hg_right hf_left y := by
  induction y using BalancedTensorProduct.induction_on with
  | tmul q p =>
    rw [BalancedTensorProduct.smul_tmul_left R B A Q P b q p,
      mapY_tmul, mapY_tmul, hg_left b q]
    exact (BalancedTensorProduct.smul_tmul_left R B A Q' P' b (g q) (f p)).symm
  | add y₁ y₂ hy₁ hy₂ =>
    simp only [smul_add, map_add, hy₁, hy₂]

theorem mapY_smul_right (f : P →ₗ[R] P') (g : Q →ₗ[R] Q')
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (hg_right : ∀ (a : A) (q : Q), g (op a • q) = op a • g q)
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (b : B) (y : Y) :
    mapY f g hg_right hf_left (op b • y) =
      op b • mapY f g hg_right hf_left y := by
  induction y using BalancedTensorProduct.induction_on with
  | tmul q p =>
    rw [BalancedTensorProduct.smul_tmul_right R B A Q P (op b) q p,
      mapY_tmul, mapY_tmul, hf_right b p]
    exact (BalancedTensorProduct.smul_tmul_right R B A Q' P' (op b) (g q) (f p)).symm
  | add y₁ y₂ hy₁ hy₂ =>
    simp only [smul_add, map_add, hy₁, hy₂]

/-- Application induite sur `(P ⊗_B Q) ⊗_A P`. -/
noncomputable def mapXAP (f : P →ₗ[R] P') (g : Q →ₗ[R] Q')
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (hg_left : ∀ (b : B) (q : Q), g (b • q) = b • g q)
    (hg_right : ∀ (a : A) (q : Q), g (op a • q) = op a • g q) :
    XAP →ₗ[R] XAP' :=
  BalancedTensorProduct.lift R A X P
    { toFun := fun x =>
        { toFun := fun p => xapTmul' (mapX f g hf_right hg_left x) (f p)
          map_add' := fun p₁ p₂ => by simp
          map_smul' := fun r p => by simp }
      map_add' := fun x₁ x₂ => by
        ext p
        simp
      map_smul' := fun r x => by
        ext p
        simp }
    (by
      intro x a p
      change xapTmul' (mapX f g hf_right hg_left (op a • x)) (f p) =
        xapTmul' (mapX f g hf_right hg_left x) (f (a • p))
      rw [mapX_smul_right f g hf_right hg_left hg_right a x, hf_left a p]
      exact BalancedTensorProduct.smul_tmul R A X' P'
        (mapX f g hf_right hg_left x) a (f p))

theorem mapXAP_tmul (f : P →ₗ[R] P') (g : Q →ₗ[R] Q')
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (hg_left : ∀ (b : B) (q : Q), g (b • q) = b • g q)
    (hg_right : ∀ (a : A) (q : Q), g (op a • q) = op a • g q)
    (x : X) (p : P) :
    mapXAP f g hf_left hf_right hg_left hg_right (xapTmul x p) =
      xapTmul' (mapX f g hf_right hg_left x) (f p) :=
  BalancedTensorProduct.lift_tmul R A X P _ _ x p

/-- Application induite sur `P ⊗_B (Q ⊗_A P)`. -/
noncomputable def mapPY (f : P →ₗ[R] P') (g : Q →ₗ[R] Q')
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (hg_left : ∀ (b : B) (q : Q), g (b • q) = b • g q)
    (hg_right : ∀ (a : A) (q : Q), g (op a • q) = op a • g q) :
    PY →ₗ[R] PY' :=
  BalancedTensorProduct.lift R B P Y
    { toFun := fun p =>
        { toFun := fun y => pyTmul' (f p) (mapY f g hg_right hf_left y)
          map_add' := fun y₁ y₂ => by simp
          map_smul' := fun r y => by simp }
      map_add' := fun p₁ p₂ => by
        ext y
        simp
      map_smul' := fun r p => by
        ext y
        simp }
    (by
      intro p b y
      change pyTmul' (f (op b • p)) (mapY f g hg_right hf_left y) =
        pyTmul' (f p) (mapY f g hg_right hf_left (b • y))
      rw [hf_right b p, mapY_smul_left f g hg_left hg_right hf_left b y]
      exact BalancedTensorProduct.smul_tmul R B P' Y' (f p) b
        (mapY f g hg_right hf_left y))

theorem mapPY_tmul (f : P →ₗ[R] P') (g : Q →ₗ[R] Q')
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (hg_left : ∀ (b : B) (q : Q), g (b • q) = b • g q)
    (hg_right : ∀ (a : A) (q : Q), g (op a • q) = op a • g q)
    (p : P) (y : Y) :
    mapPY f g hf_left hf_right hg_left hg_right (pyTmul p y) =
      pyTmul' (f p) (mapY f g hg_right hf_left y) :=
  BalancedTensorProduct.lift_tmul R B P Y _ _ p y

/-- L'application induite sur `(P ⊗_B Q) ⊗_A P` est compatible à l'action à gauche de `A`. -/
theorem mapXAP_smul_left
    (f : P →ₗ[R] P') (g : Q →ₗ[R] Q')
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (hg_left : ∀ (b : B) (q : Q), g (b • q) = b • g q)
    (hg_right : ∀ (a : A) (q : Q), g (op a • q) = op a • g q)
    (a : A) (z : XAP) :
    mapXAP f g hf_left hf_right hg_left hg_right (a • z) =
      a • mapXAP f g hf_left hf_right hg_left hg_right z := by
  induction z using BalancedTensorProduct.induction_on with
  | tmul x p =>
    rw [rect_smul_tmul_left R A A X P a x p,
      mapXAP_tmul, mapXAP_tmul,
      mapX_smul_left f g hf_left hf_right hg_left a x]
    exact (rect_smul_tmul_left R A A X' P' a
      (mapX f g hf_right hg_left x) (f p)).symm
  | add z₁ z₂ hz₁ hz₂ =>
    simp only [map_add, smul_add, hz₁, hz₂]

/-- L'application induite sur `(P ⊗_B Q) ⊗_A P` est compatible à l'action à droite de `B`. -/
theorem mapXAP_smul_right
    (f : P →ₗ[R] P') (g : Q →ₗ[R] Q')
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (hg_left : ∀ (b : B) (q : Q), g (b • q) = b • g q)
    (hg_right : ∀ (a : A) (q : Q), g (op a • q) = op a • g q)
    (b : B) (z : XAP) :
    mapXAP f g hf_left hf_right hg_left hg_right (op b • z) =
      op b • mapXAP f g hf_left hf_right hg_left hg_right z := by
  induction z using BalancedTensorProduct.induction_on with
  | tmul x p =>
    rw [rect_smul_tmul_right R A B X P (op b) x p,
      mapXAP_tmul, mapXAP_tmul, hf_right b p]
    exact (rect_smul_tmul_right R A B X' P' (op b)
      (mapX f g hf_right hg_left x) (f p)).symm
  | add z₁ z₂ hz₁ hz₂ =>
    simp only [map_add, smul_add, hz₁, hz₂]

/-- L'application induite sur `P ⊗_B (Q ⊗_A P)` est compatible à l'action à gauche de `A`. -/
theorem mapPY_smul_left
    (f : P →ₗ[R] P') (g : Q →ₗ[R] Q')
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (hg_left : ∀ (b : B) (q : Q), g (b • q) = b • g q)
    (hg_right : ∀ (a : A) (q : Q), g (op a • q) = op a • g q)
    (a : A) (z : PY) :
    mapPY f g hf_left hf_right hg_left hg_right (a • z) =
      a • mapPY f g hf_left hf_right hg_left hg_right z := by
  induction z using BalancedTensorProduct.induction_on with
  | tmul p y =>
    rw [rect_smul_tmul_left R A B P Y a p y,
      mapPY_tmul, mapPY_tmul, hf_left a p]
    exact (rect_smul_tmul_left R A B P' Y' a (f p)
      (mapY f g hg_right hf_left y)).symm
  | add z₁ z₂ hz₁ hz₂ =>
    simp only [map_add, smul_add, hz₁, hz₂]

/-- L'application induite sur `P ⊗_B (Q ⊗_A P)` est compatible à l'action à droite de `B`. -/
theorem mapPY_smul_right
    (f : P →ₗ[R] P') (g : Q →ₗ[R] Q')
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (hg_left : ∀ (b : B) (q : Q), g (b • q) = b • g q)
    (hg_right : ∀ (a : A) (q : Q), g (op a • q) = op a • g q)
    (b : B) (z : PY) :
    mapPY f g hf_left hf_right hg_left hg_right (op b • z) =
      op b • mapPY f g hf_left hf_right hg_left hg_right z := by
  induction z using BalancedTensorProduct.induction_on with
  | tmul p y =>
    rw [rect_smul_tmul_right R B B P Y (op b) p y,
      mapPY_tmul, mapPY_tmul,
      mapY_smul_right f g hf_right hg_right hf_left b y]
    exact (rect_smul_tmul_right R B B P' Y' (op b) (f p)
      (mapY f g hg_right hf_left y)).symm
  | add z₁ z₂ hz₁ hz₂ =>
    simp only [map_add, smul_add, hz₁, hz₂]

/-- Naturalité ponctuelle de l'associateur en `P` et `Q`. -/
theorem assoc_natural_pointwise
    (f : P →ₗ[R] P') (g : Q →ₗ[R] Q')
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (hg_left : ∀ (b : B) (q : Q), g (b • q) = b • g q)
    (hg_right : ∀ (a : A) (q : Q), g (op a • q) = op a • g q)
    (x : XAP) :
    mapPY f g hf_left hf_right hg_left hg_right (assoc x) =
      assoc' (mapXAP f g hf_left hf_right hg_left hg_right x) := by
  induction x using BalancedTensorProduct.induction_on with
  | tmul x p =>
    induction x using BalancedTensorProduct.induction_on with
    | tmul p₀ q =>
      simp only [assoc_tmul, Fmap_tmul]
      change mapPY f g hf_left hf_right hg_left hg_right
          (pyTmul p₀ (yTmul q p)) =
        assoc' (mapXAP f g hf_left hf_right hg_left hg_right
          (xapTmul (xTmul p₀ q) p))
      rw [mapPY_tmul, mapY_tmul, mapXAP_tmul, mapX_tmul]
      rw [assoc_tmul, Fmap_tmul_apply]
    | add x₁ x₂ hx₁ hx₂ =>
      simp only [xapTmul_add_left, map_add, hx₁, hx₂]
  | add x₁ x₂ hx₁ hx₂ =>
    simp only [map_add, hx₁, hx₂]

/-- Naturalité de l'associateur : le diagramme
`XAP --assoc--> PY` commute avec les applications induites par `f` et `g`. -/
theorem assoc_natural
    (f : P →ₗ[R] P') (g : Q →ₗ[R] Q')
    (hf_left : ∀ (a : A) (p : P), f (a • p) = a • f p)
    (hf_right : ∀ (b : B) (p : P), f (op b • p) = op b • f p)
    (hg_left : ∀ (b : B) (q : Q), g (b • q) = b • g q)
    (hg_right : ∀ (a : A) (q : Q), g (op a • q) = op a • g q) :
    (mapPY f g hf_left hf_right hg_left hg_right).comp assoc =
      (assoc').comp (mapXAP f g hf_left hf_right hg_left hg_right) := by
  apply LinearMap.ext
  intro x
  exact assoc_natural_pointwise f g hf_left hf_right hg_left hg_right x

end TensorAssociativity
