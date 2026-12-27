/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/
import Mathlib.CategoryTheory.NatIso
import Moritaéquivalence.ABRbimodule

/-!
# Catégorie des `(A, B)`-bimodules sur `R`

Ce fichier introduit la structure légère `BimoduleEquiv` déjà utilisée dans
`TensorAssociativity.lean` et `Trivialtensor.lean`, ainsi que la catégorie
`BimoduleCat R A B` des `(A, B)`-bimodules sur `R` :

* les objets sont des types `M` munis d'une structure de `(A, B)`-bimodule sur `R` ;
* les morphismes `M ⟶ N` sont les applications `R`-linéaires compatibles avec les actions
  à gauche de `A` et à droite de `B` (`BimoduleHom`) ;
* la composition est la composition des applications linéaires sous-jacentes.

Un isomorphisme de bimodules `e : BimoduleEquiv R A B M N` donne un isomorphisme dans cette
catégorie par `BimoduleEquiv.toIso`.

Cette catégorie permet de regrouper les isomorphismes de bimodules en isomorphismes de
foncteurs (`NatIso`).
-/

open MulOpposite CategoryTheory

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false
set_option linter.style.haveILetI false

universe u

/-! ## Isomorphismes de bimodules -/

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

/-! ## Morphismes et catégorie des bimodules -/

section BimoduleCategory

/-- Morphisme de `(A,B)`-bimodules sur `R`. -/
structure BimoduleHom (R : Type u) [CommRing R]
    (A : Type u) [Ring A] [Algebra R A]
    (B : Type u) [Ring B] [Algebra R B]
    (M N : Type u)
    [AddCommGroup M] [Module R M] [Module A M] [Module Bᵐᵒᵖ M] [Bimodule R A B M]
    [AddCommGroup N] [Module R N] [Module A N] [Module Bᵐᵒᵖ N] [Bimodule R A B N] where
  toLinearMap : M →ₗ[R] N
  map_smul_left : ∀ (a : A) (m : M), toLinearMap (a • m) = a • toLinearMap m
  map_smul_right : ∀ (b : Bᵐᵒᵖ) (m : M), toLinearMap (b • m) = b • toLinearMap m

namespace BimoduleHom

variable {R : Type u} [CommRing R]
variable {A : Type u} [Ring A] [Algebra R A]
variable {B : Type u} [Ring B] [Algebra R B]
variable {M N K : Type u}
  [AddCommGroup M] [Module R M] [Module A M] [Module Bᵐᵒᵖ M] [Bimodule R A B M]
  [AddCommGroup N] [Module R N] [Module A N] [Module Bᵐᵒᵖ N] [Bimodule R A B N]
  [AddCommGroup K] [Module R K] [Module A K] [Module Bᵐᵒᵖ K] [Bimodule R A B K]

@[ext]
theorem ext {f g : BimoduleHom R A B M N} (h : f.toLinearMap = g.toLinearMap) : f = g := by
  cases f
  cases g
  cases h
  rfl

/-- Linéarité à droite écrite avec un élément de `B`. -/
theorem map_smul_right_op (f : BimoduleHom R A B M N) (b : B) (m : M) :
    f.toLinearMap (op b • m) = op b • f.toLinearMap m :=
  f.map_smul_right (op b) m

/-- Identité. -/
def id : BimoduleHom R A B M M where
  toLinearMap := LinearMap.id
  map_smul_left := fun _ _ => rfl
  map_smul_right := fun _ _ => rfl

/-- Composition. -/
def comp (f : BimoduleHom R A B M N) (g : BimoduleHom R A B N K) :
    BimoduleHom R A B M K where
  toLinearMap := g.toLinearMap.comp f.toLinearMap
  map_smul_left := fun a m => by
    simp only [LinearMap.comp_apply]
    rw [f.map_smul_left, g.map_smul_left]
  map_smul_right := fun b m => by
    simp only [LinearMap.comp_apply]
    rw [f.map_smul_right, g.map_smul_right]

@[simp] theorem id_toLinearMap : (id : BimoduleHom R A B M M).toLinearMap = LinearMap.id := rfl

@[simp] theorem comp_toLinearMap (f : BimoduleHom R A B M N)
    (g : BimoduleHom R A B N K) :
    (comp f g).toLinearMap = g.toLinearMap.comp f.toLinearMap := rfl

end BimoduleHom

/-- Catégorie des `(A,B)`-bimodules sur `R` (dans un univers fixé). -/
structure BimoduleCat (R : Type u) [CommRing R]
    (A : Type u) [Ring A] [Algebra R A]
    (B : Type u) [Ring B] [Algebra R B] : Type (u + 1) where
  carrier : Type u
  [addCommGroup : AddCommGroup carrier]
  [moduleR : Module R carrier]
  [moduleA : Module A carrier]
  [moduleB : Module Bᵐᵒᵖ carrier]
  [bimodule : Bimodule R A B carrier]

attribute [instance] BimoduleCat.addCommGroup BimoduleCat.moduleR BimoduleCat.moduleA
  BimoduleCat.moduleB BimoduleCat.bimodule

instance BimoduleCat.instCoeSort (R A B : Type u) [CommRing R] [Ring A] [Algebra R A]
    [Ring B] [Algebra R B] :
    CoeSort (BimoduleCat R A B) (Type u) :=
  ⟨BimoduleCat.carrier⟩

/-- Objet de `BimoduleCat R A B` associé à un bimodule `M`. -/
abbrev BimoduleCat.of (R A B : Type u) [CommRing R] [Ring A] [Algebra R A]
    [Ring B] [Algebra R B]
    (M : Type u) [AddCommGroup M] [Module R M] [Module A M] [Module Bᵐᵒᵖ M]
    [Bimodule R A B M] : BimoduleCat R A B where
  carrier := M
  addCommGroup := inferInstance
  moduleR := inferInstance
  moduleA := inferInstance
  moduleB := inferInstance
  bimodule := inferInstance

instance BimoduleCat.instCategory (R A B : Type u) [CommRing R] [Ring A] [Algebra R A]
    [Ring B] [Algebra R B] : Category (BimoduleCat R A B) where
  Hom M N := BimoduleHom R A B M N
  id M := BimoduleHom.id
  comp f g := BimoduleHom.comp f g
  id_comp := fun f => by
    apply BimoduleHom.ext
    ext x
    rfl
  comp_id := fun f => by
    apply BimoduleHom.ext
    ext x
    rfl
  assoc := fun f g h => by
    apply BimoduleHom.ext
    ext x
    rfl

/-- Un isomorphisme de bimodules comme isomorphisme dans `BimoduleCat`. -/
noncomputable def BimoduleEquiv.toIso {R : Type u} [CommRing R]
    {A : Type u} [Ring A] [Algebra R A] {B : Type u} [Ring B] [Algebra R B]
    {M N : Type u}
    [AddCommGroup M] [Module R M] [Module A M] [Module Bᵐᵒᵖ M] [Bimodule R A B M]
    [AddCommGroup N] [Module R N] [Module A N] [Module Bᵐᵒᵖ N] [Bimodule R A B N]
    (e : BimoduleEquiv R A B M N) :
    BimoduleCat.of R A B M ≅ BimoduleCat.of R A B N where
  hom :=
    { toLinearMap := e.toLinearEquiv.toLinearMap
      map_smul_left := e.map_smul_left
      map_smul_right := e.map_smul_right }
  inv :=
    { toLinearMap := e.toLinearEquiv.symm.toLinearMap
      map_smul_left := fun a n => by
        apply e.toLinearEquiv.injective
        simp only [e.map_smul_left]
        simp
      map_smul_right := fun b n => by
        apply e.toLinearEquiv.injective
        simp only [e.map_smul_right]
        simp }
  hom_inv_id := by
    apply BimoduleHom.ext
    ext m
    exact e.toLinearEquiv.symm_apply_apply m
  inv_hom_id := by
    apply BimoduleHom.ext
    ext n
    exact e.toLinearEquiv.apply_symm_apply n

end BimoduleCategory
