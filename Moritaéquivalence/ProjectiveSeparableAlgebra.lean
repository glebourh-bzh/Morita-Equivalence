/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/

import Mathlib.RingTheory.TensorProduct.Basic
import Mathlib.Algebra.Module.Projective
import Mathlib.Algebra.Algebra.Opposite
import Mathlib.Algebra.Azumaya.Defs

set_option linter.style.header false
set_option warn.classDefReducibility false

open TensorProduct MulOpposite

section SeparableAlgebra

variable (R : Type*) [CommRing R]
variable (A : Type*) [Ring A] [Algebra R A]

/-- L'algèbre enveloppante $A^e = A \otimes_R A^{\mathrm{op}}$. -/
abbrev EnvelopingAlgebra := A ⊗[R] Aᵐᵒᵖ

/-- Structure de $(A \otimes_R A^{\mathrm{op}})$-module à gauche sur $A$
donnée par $(x \otimes y^{\mathrm{op}}) \cdot a = x a y$. -/
def envelopingModule : Module (EnvelopingAlgebra R A) A :=
  Module.compHom A (AlgHom.mulLeftRight R A).toRingHom

/-- Une $R$-algèbre $A$ est **séparable** si $A$ est un module projectif
sur son algèbre enveloppante $A \otimes_R A^{\mathrm{op}}$. -/
class Algebra.IsSeparableRing : Prop where
  projective_enveloping :
    letI := envelopingModule R A
    Module.Projective (EnvelopingAlgebra R A) A


/-- Une $R$-algèbre est **séparable projective** si elle est séparable
et projective comme $R$-module. -/
class Algebra.IsProjectiveSeparable : Prop extends
    Algebra.IsSeparableRing R A, Module.Projective R A

end SeparableAlgebra
