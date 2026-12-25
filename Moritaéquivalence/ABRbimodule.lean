/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/

import Mathlib.RingTheory.TensorProduct.Basic
import Mathlib.RingTheory.TensorProduct.Maps
import Mathlib.Algebra.Module.Projective
import Mathlib.Algebra.Algebra.Opposite
import Mathlib.Algebra.Azumaya.Defs

/-!
# $(A, B)$-bimodules sur un anneau commutatif $R$

Un $(A, B)$-bimodule $M$ sur $R$ est un $R$-module muni d'une action à gauche de $A$ et d'une
action à droite de $B$ (modélisée par un $B^{\mathrm{op}}$-module), compatibles avec $R$ :
c'est la classe `Bimodule R A B M`.

Le fichier construit le morphisme canonique
$A \otimes_R B^{\mathrm{op}} \to \mathrm{End}_R(M)$ (`Bimodule.toEnd`) et la structure de
$(A \otimes_R B^{\mathrm{op}})$-module induite sur $M$ (`Bimodule.toTensorModule`).
-/

open TensorProduct MulOpposite

section Bimodule

variable (R : Type*) [CommRing R]
variable (A : Type*) [Ring A] [Algebra R A]
variable (B : Type*) [Ring B] [Algebra R B]
variable (M : Type*) [AddCommGroup M] [Module R M]

/-- Définition d'un $(A, B)$-bimodule sur $R$ via les actions à gauche de $A$
et à droite de $B$ (modélisée par $B^{\mathrm{op}}$), compatibles avec $R$. -/
class Bimodule (R A B M : Type*) [CommRing R] [Ring A] [Algebra R A]
    [Ring B] [Algebra R B] [AddCommGroup M] [Module R M]
    [Module A M] [Module Bᵐᵒᵖ M] : Prop where
  isScalarTower_left : IsScalarTower R A M
  isScalarTower_right : IsScalarTower R Bᵐᵒᵖ M
  smulCommClass : SMulCommClass A Bᵐᵒᵖ M

attribute [instance] Bimodule.isScalarTower_left
  Bimodule.isScalarTower_right Bimodule.smulCommClass

/-- Morphisme canonique $A \otimes_R B^{\mathrm{op}} \to \mathrm{End}_R(M)$
associé à un bimodule. -/
def Bimodule.toEnd [Module A M] [Module Bᵐᵒᵖ M] [Bimodule R A B M] :
    A ⊗[R] Bᵐᵒᵖ →ₐ[R] Module.End R M :=
  Algebra.TensorProduct.lift
    { toFun := fun a =>
        { toFun := fun m => a • m
          map_add' := fun m₁ m₂ => smul_add a m₁ m₂
          map_smul' := fun r m => smul_comm a r m }
      map_one' := by ext m; exact one_smul A m
      map_mul' := by intro a₁ a₂; ext m; exact mul_smul a₁ a₂ m
      map_zero' := by ext m; exact zero_smul A m
      map_add' := by intro a₁ a₂; ext m; exact add_smul a₁ a₂ m
      commutes' := fun r => by
        ext m
        exact algebraMap_smul A r m }
    { toFun := fun b =>
        { toFun := fun m => b • m
          map_add' := fun m₁ m₂ => smul_add b m₁ m₂
          map_smul' := fun r m => smul_comm b r m }
      map_one' := by ext m; exact one_smul Bᵐᵒᵖ m
      map_mul' := by intro b₁ b₂; ext m; exact mul_smul b₁ b₂ m
      map_zero' := by ext m; exact zero_smul Bᵐᵒᵖ m
      map_add' := by intro b₁ b₂; ext m; exact add_smul b₁ b₂ m
      commutes' := fun r => by
        ext m
        exact algebraMap_smul Bᵐᵒᵖ r m }
    (fun a b => by
      ext m
      exact smul_comm a b m)

-- `toTensorModule` n'est pas une instance : semiréductibilité intentionnelle
set_option warn.classDefReducibility false in
/-- Structure de $(A \otimes_R B^{\mathrm{op}})$-module à gauche induite sur tout
$(A, B)$-bimodule $M$. -/
def Bimodule.toTensorModule [Module A M] [Module Bᵐᵒᵖ M] [Bimodule R A B M] :
    Module (A ⊗[R] Bᵐᵒᵖ) M :=
  Module.compHom M (Bimodule.toEnd R A B M).toRingHom

end Bimodule
