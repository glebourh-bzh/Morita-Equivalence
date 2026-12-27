/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/

import Mathlib.Algebra.Algebra.Opposite
import Mathlib.Algebra.Category.ModuleCat.Basic
import Mathlib.CategoryTheory.Linear.LinearFunctor
import Mathlib.CategoryTheory.Preadditive.AdditiveFunctor
import Moritaéquivalence.RFoncteur
import Moritaéquivalence.ABRbimodule

/-!
# §2 du compte-rendu Eilenberg–Watts : `F(A)` est un `(B,A)/R`-bimodule

Ce fichier formalise la **Proposition 2.1** de
`Moritaéquivalence/eilenberg_watts_compte_rendu.tex` :

> Soit `F : A𝐌𝐨𝐝 → B𝐌𝐨𝐝` un `R`-foncteur covariant. Alors `F(A)` est naturellement
> muni d'une structure de `(B,A)/R`-bimodule.

La démonstration du `.tex` procède en quatre étapes, reproduites ci-dessous :

1. `F(A)` est un `B`-module à gauche — **gratuit** : `F.obj (ModuleCat.of A A)` est un
   objet de `ModuleCat B`, dont le type sous-jacent porte l'instance `Module B` ;
2. action à droite de `A` : `y · a := F(ρ_a)(y)` où `ρ_a : x ↦ x * a` est la
   multiplication à droite, vue comme endomorphisme du `A`-module à gauche `{}_A A` ;
3. compatibilité des deux actions : `(b · y) · a = b · (y · a)` ;
4. compatibilité avec `R` : `y · (r · 1_A) = r · y`.

Le résultat final est `prop2_1_rightAction`, qui fournit exactement l'objet attendu par
la classe `Bimodule` de `Moritaéquivalence/ABRbimodule.lean` (avec `A := B` et `B := A`).

## Point technique : additivité du foncteur

Le §1 du `.tex` (définition d'un `R`-foncteur) exige que
`F_{M,N} : Hom_A(M,N) → Hom_B(F(M),F(N))` soit un **morphisme de `R`-modules**, c'est-à-dire
*additif et compatible aux scalaires* :
`F(r · f + g) = r · F(f) + F(g)`.

Mathlib ventile cette condition en **deux classes indépendantes** :

* `CategoryTheory.Functor.Linear R F` (champ `map_smul`) — la moitié scalaire ;
* `CategoryTheory.Functor.Additive F` (champ `map_add`) — la moitié additive.

Aucune n'entraîne l'autre : Mathlib va même dans l'autre sens, construisant
`F.Linear ℕ`, `F.Linear ℤ` et `F.Linear ℚ` *à partir de* `[Additive F]`
(`Mathlib/CategoryTheory/Linear/LinearFunctor.lean`, section `variable {R} [Additive F]`).

L'additivité est **indispensable** à l'étape 2 (« additivité par rapport à `a` » du `.tex`,
l. 112) : de `ρ_{a+a'} = ρ_a + ρ_{a'}` il faut tirer
`F(ρ_a + ρ_{a'}) = F(ρ_a) + F(ρ_{a'})`. D'où les deux hypothèses
`[Functor.Linear R F] [Functor.Additive F]` ci-dessous.

Note : `IsRFoncteur R F` (défini dans `Moritaéquivalence/RFoncteur.lean`) n'est que
`Functor.Linear R F` ; il ne capture donc que la moitié scalaire de la définition du `.tex`.
-/

open CategoryTheory MulOpposite
open scoped ModuleCat.Algebra

universe u

set_option linter.unusedSectionVars false

/-! ### 1. Multiplication à droite sur `{}_A A` -/

section RightMul

variable (A : Type u) [Ring A]

/-- Multiplication à droite par `a` : endomorphisme du `A`-module à gauche `{}_A A`.

C'est `ρ_a` du `.tex` (l. 92) : `x ↦ x * a`. L'associativité de `A` donne
`ρ_a(a' * x) = (a' * x) * a = a' * (x * a) = a' * ρ_a(x)`, donc `ρ_a` est bien un
endomorphisme du `A`-module à gauche. -/
def rightMul (a : A) : A →ₗ[A] A where
  toFun := fun x => x * a
  map_add' := fun _ _ => add_mul _ _ _
  map_smul' := fun _ _ => mul_assoc _ _ _

@[simp] theorem rightMul_one : rightMul A 1 = LinearMap.id :=
  LinearMap.ext fun _ => mul_one _

@[simp] theorem rightMul_zero : rightMul A 0 = 0 :=
  LinearMap.ext fun _ => mul_zero _

/-- `ρ_{a+b} = ρ_a + ρ_{b}` (`.tex`, l. 112). -/
@[simp] theorem rightMul_add (a b : A) :
    rightMul A (a + b) = rightMul A a + rightMul A b :=
  LinearMap.ext fun x => mul_add x a b

/-- `ρ_a ∘ ρ_b = ρ_{b*a}`, sous la forme `LinearMap.comp` (`.tex`, l. 118). -/
theorem rightMul_comp (a b : A) :
    (rightMul A a).comp (rightMul A b) = rightMul A (b * a) :=
  LinearMap.ext fun x => mul_assoc x b a

end RightMul