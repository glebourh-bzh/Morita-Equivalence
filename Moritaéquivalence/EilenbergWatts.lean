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
import Moritaéquivalence.UnilateralTensorProduct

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

/-! ### 2. L'action à droite de `A` sur `F(A)` -/

section ActionADroite

variable {R : Type*} [CommRing R]
variable {A : Type u} [Ring A] [Algebra R A]
variable {B : Type u} [Ring B] [Algebra R B]
variable {F : ModuleCat.{u} A ⥤ ModuleCat.{u} B}
variable [Functor.Linear R F] [Functor.Additive F]

/-- `y · a := F(ρ_a)(y)` : action à droite de `A` sur `F(A)` (`.tex`, l. 104).

`ρ_a` est un endomorphisme du `A`-module à gauche `{}_A A`, donc `F(ρ_a)` est un
endomorphisme de `B`-modules à gauche de `F(A)` (`.tex`, l. 100). -/
def rightAction (y : ↥(F.obj (ModuleCat.of A A))) (a : A) :
    ↥(F.obj (ModuleCat.of A A)) :=
  F.map (ModuleCat.ofHom (rightMul A a)) y

/-! #### Les identités structurelles de `rightAction` -/

/-- Additivité par rapport à `y` (`.tex`, l. 108-111) : `F(ρ_a)` est un morphisme de
`B`-modules à gauche, donc additif. -/
theorem rightAction_add_y (y z : ↥(F.obj (ModuleCat.of A A))) (a : A) :
    rightAction (y + z) a = rightAction y a + rightAction z a :=
  LinearMap.map_add (ModuleCat.Hom.hom' (F.map (ModuleCat.ofHom (rightMul A a)))) y z

/-- `F(ρ_a)` envoie `0` sur `0`. -/
theorem rightAction_smul_zero (a : A) :
    rightAction (0 : ↥(F.obj (ModuleCat.of A A))) a = 0 :=
  LinearMap.map_zero (ModuleCat.Hom.hom' (F.map (ModuleCat.ofHom (rightMul A a))))

/-- Additivité par rapport à `a` (`.tex`, l. 112-115) : c'est ici qu'intervient
`Functor.Additive F`, via `ρ_{a+b} = ρ_a + ρ_{b}`. -/
theorem rightAction_add_a (y : ↥(F.obj (ModuleCat.of A A))) (a b : A) :
    rightAction y (a + b) = rightAction y a + rightAction y b := by
  have h : ModuleCat.ofHom (rightMul A (a + b)) =
      ModuleCat.ofHom (rightMul A a) + ModuleCat.ofHom (rightMul A b) := by
    rw [rightMul_add]; rfl
  change F.map (ModuleCat.ofHom (rightMul A (a + b))) y = _
  rw [h, Functor.Additive.map_add]
  rfl

/-- `y · 1_A = y` (`.tex`, l. 124-127) : `ρ_1 = id` et `F(id) = id`. -/
theorem rightAction_one (y : ↥(F.obj (ModuleCat.of A A))) : rightAction y 1 = y := by
  have h : ModuleCat.ofHom (rightMul A 1) = 𝟙 (ModuleCat.of A A) := by
    rw [rightMul_one]; rfl
  change F.map (ModuleCat.ofHom (rightMul A 1)) y = _
  rw [h]
  simp

/-- `y · 0 = 0`. -/
theorem rightAction_zero (y : ↥(F.obj (ModuleCat.of A A))) : rightAction y 0 = 0 := by
  have h : rightAction y 0 = rightAction y 0 + rightAction y 0 := by
    have := rightAction_add_a y 0 0
    simpa using this
  have h' : (0 : ↥(F.obj (ModuleCat.of A A))) = rightAction y 0 := by
    have := congrArg (fun t => t - rightAction y 0) h
    simpa using this
  exact h'.symm

/-- `ρ_a ∘ ρ_b = ρ_{a*b}` au niveau des morphismes de `ModuleCat A`. -/
theorem ofHom_rightMul_comp (a b : A) :
    ModuleCat.ofHom (rightMul A (a * b)) =
      ModuleCat.ofHom (rightMul A a) ≫ ModuleCat.ofHom (rightMul A b) := by
  ext
  simp [rightMul]

/-- Associativité mixte (`.tex`, l. 116-123) : `(y · a) · b = y · (a * b)`. -/
theorem rightAction_mul (y : ↥(F.obj (ModuleCat.of A A))) (a b : A) :
    rightAction (rightAction y a) b = rightAction y (a * b) := by
  have h : F.map (ModuleCat.ofHom (rightMul A (a * b))) =
      F.map (ModuleCat.ofHom (rightMul A a)) ≫ F.map (ModuleCat.ofHom (rightMul A b)) := by
    rw [← Functor.map_comp, ofHom_rightMul_comp]
  have hy := congrArg (fun f : F.obj (ModuleCat.of A A) ⟶ F.obj (ModuleCat.of A A) => f y) h
  simpa [rightAction] using hy.symm

/-! #### Étape 2 : la structure de `Aᵐᵒᵖ`-module sur `F(A)` -/

/-- **Étape 2** (`.tex`, l. 106-129) : `F(A)` est un `A`-module à droite, c'est-à-dire un
`Aᵐᵒᵖ`-module à gauche. L'action est `op a • y = y · a = F(ρ_a)(y)`.

Cette instance est placée *après* les six identités structurelles de `rightAction` : Lean 4
est ordre-dépendant, et les champs de `Module` (`smul_zero`, `smul_add`, `one_smul`,
`mul_smul`, `add_smul`, `zero_smul`) sont exactement ces lemmes. -/
instance instModuleOppRight : Module Aᵐᵒᵖ ↥(F.obj (ModuleCat.of A A)) where
  smul a y := rightAction y (MulOpposite.unop a)
  smul_zero a := rightAction_smul_zero (MulOpposite.unop a)
  smul_add a y z := rightAction_add_y y z (MulOpposite.unop a)
  one_smul y := rightAction_one y
  -- `op a' * op b' = op (b' * a')` (multiplication *inversée* dans `Aᵐᵒᵖ`) : d'où les
  -- arguments de `rightAction_mul` dans l'ordre inverse, et le `.symm`.
  mul_smul a b y := by
    obtain ⟨a'⟩ := a
    obtain ⟨b'⟩ := b
    exact (rightAction_mul y b' a').symm
  add_smul a b y := by
    obtain ⟨a'⟩ := a
    obtain ⟨b'⟩ := b
    exact rightAction_add_a y a' b'
  zero_smul y := rightAction_zero y

/-- Conversion entre l'instance `SMul Aᵐᵒᵖ` et l'action explicite `rightAction`. -/
theorem rightAction_op (a : A) (y : ↥(F.obj (ModuleCat.of A A))) :
    (MulOpposite.op a) • y = rightAction y a := rfl

/-! #### Étape 3 : les deux actions commutent -/

/-- **Étape 3** (`.tex`, l. 131-136) : les deux actions de `F(A)` commutent.

`F(ρ_a)` est un morphisme de `B`-modules à gauche, donc il commute avec la multiplication
à gauche par `b` : `(b · y) · a = F(ρ_a)(b · y) = b · F(ρ_a)(y) = b · (y · a)`. -/
theorem rightAction_smul (b : B) (y : ↥(F.obj (ModuleCat.of A A))) (a : A) :
    b • rightAction y a = rightAction (b • y) a :=
  (LinearMap.map_smulₛₗ
    (ModuleCat.Hom.hom' (F.map (ModuleCat.ofHom (rightMul A a)))) b y).symm

/-- Les actions de `B` et de `Aᵐᵒᵖ` sur `F(A)` commutent. -/
instance instSMulCommClassRight : SMulCommClass B Aᵐᵒᵖ ↥(F.obj (ModuleCat.of A A)) where
  smul_comm b a y := rightAction_smul b y (MulOpposite.unop a)

/-! #### Étape 4 : compatibilité avec l'anneau de base `R` -/

/-- **Étape 4** (`.tex`, l. 138-155) : `y · (r · 1_A) = r · y`.

`ρ_{r · 1_A}(x) = x * (r · 1_A) = r * x = (r · id_A)(x)`, donc
`ρ_{r · 1_A} = r · id_A` dans `End_A({}_A A)`. Comme `F` est un `R`-foncteur,
`F(ρ_{r · 1_A}) = F(r · id_A) = r · F(id_A) = r · id_{F(A)}`. -/
theorem rightAction_algebraMap (r : R) (y : ↥(F.obj (ModuleCat.of A A))) :
    rightAction y (algebraMap R A r) = r • y := by
  have h : ModuleCat.ofHom (rightMul A (algebraMap R A r)) = r • 𝟙 (ModuleCat.of A A) := by
    ext
    simp [rightMul, Algebra.smul_def]
  have key : F.map (ModuleCat.ofHom (rightMul A (algebraMap R A r)))
      = F.map (r • 𝟙 (ModuleCat.of A A)) := congrArg (F.map ·) h
  rw [rightAction, key]
  have hm : F.map (r • 𝟙 (ModuleCat.of A A))
      = r • 𝟙 (F.obj (ModuleCat.of A A)) := by
    have hmap := Functor.Linear.map_smul (F := F) (𝟙 (ModuleCat.of A A)) r
    rw [CategoryTheory.Functor.map_id] at hmap
    convert hmap using 2
    apply ModuleCat.hom_injective
    ext
    simp [Algebra.smul_def]
    change (algebraMap R A r) = (algebraMap R A r) * (1 : A)
    rw [mul_one]
  rw [hm]
  rfl

/-- Compatibilité de la structure de `R`-module induite par `Aᵐᵒᵖ` avec celle de `R`. -/
instance instIsScalarTowerOppRight :
    IsScalarTower R Aᵐᵒᵖ ↥(F.obj (ModuleCat.of A A)) where
  smul_assoc r a y := by
    obtain ⟨a'⟩ := a
    change (r • (MulOpposite.op a' : Aᵐᵒᵖ)) • y =
      r • (MulOpposite.op a') • y
    have hsmul : r • (MulOpposite.op a' : Aᵐᵒᵖ) =
        MulOpposite.op (algebraMap R A r * a') := by
      rw [Algebra.smul_def]
      simp [Algebra.commutes]
    rw [hsmul, rightAction_op, ← rightAction_mul, rightAction_algebraMap,
      rightAction_op]
    exact (rightAction_smul (algebraMap R B r) y a').symm

/-! #### Conclusion : la structure de `(B,A)/R`-bimodule sur `F(A)` -/

/-- **Proposition 2.1** (`.tex`, l.79-81) : pour tout `R`-foncteur covariant
`F : A𝐌𝐨𝐝 → B𝐌𝐨𝐝`, `F(A)` est naturellement muni d'une structure de `(B,A)/R`-bimodule.

C'est exactement la classe `Bimodule R B A` de `Moritaéquivalence/ABRbimodule.lean`
(action à gauche de `B`, action à droite de `A` modélisée par `Aᵐᵒⁱ`, avec `A := B` et
`B := A`). Les trois champs se lisent directement sur les instances démontrées ci-dessus. -/
instance prop2_1_rightAction : Bimodule R B A ↥(F.obj (ModuleCat.of A A)) where
  isScalarTower_left := inferInstance   -- portée `ModuleCat.Algebra`
  isScalarTower_right := inferInstance  -- `instIsScalarTowerOppRight`
  smulCommClass := inferInstance        -- `instSMulCommClassRight`

end ActionADroite

/-! ### 3. Application de la Proposition 2.1 au foncteur de tensorisation -/

section ApplicationTensorisation

variable {R : Type*} [CommRing R]
variable {B : Type u} [Ring B] [Algebra R B]
variable {A : Type u} [Ring A] [Algebra R A]
variable {P : Type u} [AddCommGroup P] [Module R P] [Module B P] [Module Aᵐᵒᵖ P]
  [Bimodule R B A P]

/-- Le foncteur de tensorisation `tensoringP R B A P : ModuleCat A ⥤ ModuleCat B`
(cf. `Moritaéquivalence/UnilateralTensorProduct.lean`) est un `R`-foncteur au sens du §1 du
compte-rendu : sa moitié scalaire est `tensoringP_linear`.

Preuve en mode terme : `IsRFoncteur R F` se réduit definitionnellement à
`Functor.Linear R F`, si bien que `tensoringP_linear` s'applique directement. -/
theorem isRFoncteur_tensoringP : IsRFoncteur R (tensoringP R B A P) :=
  tensoringP_linear

/-- **Proposition 2.1 appliquée à la tensorisation** : pour `P` un `(B,A)/R`-bimodule,
`P ⊗_A A = (tensoringP R B A P)(A)` est muni de la structure de `(B,A)/R`-bimodule héritée
de la Prop. 2.1. -/
theorem prop2_1_tensoringP :
    Bimodule R B A ↥((tensoringP R B A P).obj (ModuleCat.of A A)) :=
  inferInstance

end ApplicationTensorisation
