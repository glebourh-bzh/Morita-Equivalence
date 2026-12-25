/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/

import Mathlib.Algebra.Module.Projective
import Mathlib.Algebra.Algebra.Opposite
import Moritaéquivalence.ABRbimodule

/-!
# Modules projectifs à gauche, à droite, et bimodules projectifs

Ce fichier introduit les notions de projectivité utilisées dans la suite :

* `IsProjectiveLeft A M` : `M` est un **A-module à gauche projectif**, c'est-à-dire qu'il est
  projectif vu comme `A`-module à gauche (définition Mathlib `Module.Projective A M`) ;
* `IsProjectiveRight B M` : `M` est un **B-module à droite projectif**, c'est-à-dire qu'il est
  projectif vu comme `Bᵐᵒᵖ`-module à gauche (un B-module à droite étant modélisé par un
  `Bᵐᵒᵖ`-module à gauche) ;
* `IsProjectiveBimodule R A B M` : un **(A,B)-bimodule sur `R` projectif**, c'est-à-dire un
  bimodule projectif **par rapport à sa structure gauche** (A-module à gauche projectif) **et
  par rapport à sa structure droite** (B-module à droite projectif).

On s'appuie sur la classe `Bimodule R A B M` de `Moritaéquivalence.ABRbimodule` et sur la
définition Mathlib `Module.Projective`.
-/

open MulOpposite

section ProjectiveLeft

variable (A : Type*) [Ring A]

/-- Un `A`-module à gauche `M` est **projectif à gauche** s'il est projectif en tant que
`A`-module à gauche, c'est-à-dire s'il est somme directe d'un module libre sur `A`.
C'est la définition Mathlib `Module.Projective A M`. -/
def IsProjectiveLeft (M : Type*) [AddCommMonoid M] [Module A M] : Prop :=
  Module.Projective A M

end ProjectiveLeft

section ProjectiveLeftLemmas

variable (A : Type*) [Ring A]
variable (M : Type*) [AddCommMonoid M] [Module A M]

/-- `IsProjectiveLeft A M` est par définition `Module.Projective A M`. -/
theorem isProjectiveLeft_iff : IsProjectiveLeft A M ↔ Module.Projective A M := Iff.rfl

/-- Le `A`-module à gauche `A` lui-même est projectif à gauche. -/
theorem isProjectiveLeft_self : IsProjectiveLeft A A := Module.Projective.of_free

end ProjectiveLeftLemmas

section ProjectiveRight

variable (B : Type*) [Ring B]

/-- Un `B`-module à droite `M` est **projectif à droite** s'il est projectif en tant que
`B`-module à droite. Un `B`-module à droite est modélisé par un `Bᵐᵒᵖ`-module à gauche, donc
cela signifie `Module.Projective Bᵐᵒᵖ M`. -/
def IsProjectiveRight (M : Type*) [AddCommMonoid M] [Module Bᵐᵒᵖ M] : Prop :=
  Module.Projective Bᵐᵒᵖ M

end ProjectiveRight

section ProjectiveRightLemmas

variable (B : Type*) [Ring B]
variable (M : Type*) [AddCommMonoid M] [Module Bᵐᵒᵖ M]

/-- `IsProjectiveRight B M` est par définition `Module.Projective Bᵐᵒᵖ M`. -/
theorem isProjectiveRight_iff : IsProjectiveRight B M ↔ Module.Projective Bᵐᵒᵖ M := Iff.rfl

/-- Un `B`-module à droite est projectif à droite ssi son `Bᵐᵒᵖ`-module à gauche associé est
projectif à gauche : les deux notions coïncident. -/
theorem isProjectiveRight_iff_left : IsProjectiveRight B M ↔ IsProjectiveLeft Bᵐᵒᵖ M := Iff.rfl

end ProjectiveRightLemmas

section ProjectiveBimodule

variable (R : Type*) [CommRing R]
variable (A : Type*) [Ring A] [Algebra R A]
variable (B : Type*) [Ring B] [Algebra R B]
variable (M : Type*) [AddCommGroup M] [Module R M]
variable [Module A M] [Module Bᵐᵒᵖ M]

/-- Un `(A,B)`-bimodule sur `R` est **projectif** s'il est projectif par rapport à sa structure
de `A`-module à gauche **et** projectif par rapport à sa structure de `B`-module à droite. -/
class IsProjectiveBimodule [Bimodule R A B M] : Prop where
  /-- Projectivité par rapport à la structure de `A`-module à gauche. -/
  projective_left : IsProjectiveLeft A M
  /-- Projectivité par rapport à la structure de `B`-module à droite. -/
  projective_right : IsProjectiveRight B M

/-- Un `(A,B)`-bimodule est projectif ssi et seulement s'il est projectif à gauche et projectif
à droite. -/
theorem isProjectiveBimodule_iff [Bimodule R A B M] :
    IsProjectiveBimodule R A B M ↔
      (IsProjectiveLeft A M ∧ IsProjectiveRight B M) :=
  Iff.intro
    (fun h => And.intro h.projective_left h.projective_right)
    (fun h => IsProjectiveBimodule.mk h.1 h.2)

end ProjectiveBimodule
