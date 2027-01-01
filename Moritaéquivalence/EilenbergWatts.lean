/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/

import Mathlib.Algebra.Algebra.Opposite
import Mathlib.Algebra.Category.ModuleCat.Abelian
import Mathlib.CategoryTheory.Limits.Preserves.Shapes.Kernels
import Mathlib.Algebra.Category.ModuleCat.Basic
import Mathlib.CategoryTheory.Linear.LinearFunctor
import Mathlib.CategoryTheory.Preadditive.AdditiveFunctor
import Mathlib.CategoryTheory.Limits.Preserves.Finite
import Mathlib.CategoryTheory.Adjunction.Limits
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

/-! ### §3 du compte-rendu : transformation naturelle `Φ : F(A) ⊗_A - ⇒ F`

D'après le sens (2) ⟹ (1) de la caractérisation d'Eilenberg–Watts, on pose `P := F(A)`,
muni de sa structure de `(B,A)/R`-bimodule (Prop. 2.1, `rightAction`). On construit la
transformation naturelle `Φ_M : F(A) ⊗_A M → F(M)` (Étape 1) et l'on montre qu'elle est
naturelle (Étape 2). -/

section TransformationNaturelle

variable {R : Type*} [CommRing R]
variable {B : Type u} [Ring B] [Algebra R B]
variable {A : Type u} [Ring A] [Algebra R A]
variable {F : ModuleCat.{u} A ⥤ ModuleCat.{u} B}
variable [Functor.Linear R F] [Functor.Additive F]

/-- `λ_m : A → M` : l'unique morphisme de `A`-modules à gauche avec `λ_m(x) = x • m`
(Étape 1 du `.tex`, l. 181). -/
private noncomputable def lambdaMLinear {M : Type u} [AddCommGroup M] [Module R M] [Module A M]
    [IsScalarTower R A M] (m : M) : A →ₗ[A] M where
  toFun := fun x => x • m
  map_add' := fun _ _ => add_smul _ _ _
  map_smul' := fun _ _ => smul_assoc _ _ _

/-- `λ_m : A → M` vue comme morphisme de `A`-modules. -/
private noncomputable def lambdaM {M : Type u} [AddCommGroup M] [Module R M] [Module A M]
    [IsScalarTower R A M] (m : M) : ModuleCat.of A A ⟶ ModuleCat.of A M :=
  ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) m)

/-- `λ_m` est additif en `m` : `λ_{m + m'} = λ_m + λ_{m'}`. -/
private lemma lambdaMLinear_add {M : Type u} [AddCommGroup M] [Module R M] [Module A M]
    [IsScalarTower R A M] (m m' : M) :
    lambdaMLinear (R := R) (A := A) (m + m') =
      lambdaMLinear (R := R) (A := A) m + lambdaMLinear (R := R) (A := A) m' := by
  apply LinearMap.ext
  intro x
  change (x : A) • (m + m') = (x : A) • m + (x : A) • m'
  exact smul_add _ _ _

/-- `λ_m` est `R`-homogène en `m` : `λ_{r • m} = r • λ_m`. -/
private lemma lambdaMLinear_smul {M : Type u} [AddCommGroup M] [Module R M] [Module A M]
    [IsScalarTower R A M] (r : R) (m : M) :
    lambdaMLinear (R := R) (A := A) (r • m) = r • lambdaMLinear (R := R) (A := A) m := by
  apply LinearMap.ext
  intro x
  rw [LinearMap.smul_apply]
  change (x : A) • (r • m) = r • ((x : A) • m)
  conv_lhs => rw [← IsScalarTower.algebraMap_smul A r m]
  conv_rhs => rw [← IsScalarTower.algebraMap_smul A r ((x : A) • m)]
  simp only [smul_smul, Algebra.commutes r x]

/-- `Φ̃_M : F(A) × M → F(M)` : `(y, m) ↦ F(λ_m)(y)` (Étape 1 du `.tex`, l. 185).
`R`-linéaire en `y`, `R`-linéaire en `m`. -/
private noncomputable def ΦtildeRaw {M : Type u} [AddCommGroup M] [Module R M] [Module A M]
    [IsScalarTower R A M] : ↥(F.obj (ModuleCat.of A A)) →ₗ[R] M →ₗ[R]
    ↥(F.obj (ModuleCat.of A M)) :=
  LinearMap.mk₂ R
    (fun y m => F.map (ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) m)) y)
    (fun y₁ y₂ m => by
      show F.map (ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) m)) (y₁ + y₂) =
        F.map (ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) m)) y₁ +
          F.map (ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) m)) y₂
      exact map_add _ y₁ y₂)
    (fun r y m => by
      change F.map (ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) m)) (r • y) =
        r • F.map (ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) m)) y
      exact (ModuleCat.Hom.hom
        (F.map (ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) m)))).map_smul_of_tower r y)
    (fun y m₁ m₂ => by
      show F.map (ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) (m₁ + m₂))) y =
        F.map (ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) m₁)) y +
          F.map (ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) m₂)) y
      rw [lambdaMLinear_add, ModuleCat.ofHom_add, Functor.map_add]
      rfl)
    (fun r y m => by
      change F.map (ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) (r • m))) y =
        r • F.map (ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) m)) y
      rw [lambdaMLinear_smul]
      have hmap := F.map_smul r (ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) m))
      have hm : F.map (ModuleCat.ofHom (r • lambdaMLinear (R := R) (A := A) m)) =
          r • F.map (ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) m)) := by
        convert hmap using 2
        apply ModuleCat.hom_ext
        apply LinearMap.ext
        intro x
        change r • (x • m) = (algebraMap R A r) • (x • m)
        rw [IsScalarTower.algebraMap_smul]
      exact congrArg
        (fun g : F.obj (ModuleCat.of A A) ⟶ F.obj (ModuleCat.of A M) => g y) hm)

/-! #### Équilibrage sur `A` et factorisation en `Φ_M` (Étape 1 du `.tex`, l. 197-209) -/

/-- `(λ_m ∘ ρ_a) = λ_{a • m}` (.tex, l. 199) : `(x * a) • m = x • (a • m)`,
c'est-à-dire l'associativité du `A`-module à gauche `M`. -/
private lemma lambdaMLinear_comp_rightMul {M : Type u} [AddCommGroup M] [Module R M]
    [Module A M] [IsScalarTower R A M] (m : M) (a : A) :
    (lambdaMLinear (R := R) (A := A) m).comp (rightMul A a) =
      lambdaMLinear (R := R) (A := A) (a • m) := by
  apply LinearMap.ext
  intro x
  change (x * a) • m = x • (a • m)
  exact smul_assoc x a m

/-- Équilibrage sur `A` (.tex, l. 197-205) : `Φ̃_M(y · a, m) = Φ̃_M(y, a • m)`.

On suit la démonstration du `.tex` :
`Φ̃_M(y · a, m) = F(λ_m)(F(ρ_a)(y)) = F(λ_m ∘ ρ_a)(y) = F(λ_{a • m})(y) = Φ̃_M(y, a • m)`,
où le saut de ligne duale utilise `ofHom (rightMul A a) ≫ ofHom (lambdaMLinear m)
= ofHom (lambdaMLinear (a • m))`, conséquence de `lambdaMLinear_comp_rightMul`. -/
private lemma ΦtildeRaw_balanced {M : Type u} [AddCommGroup M] [Module R M]
    [Module A M] [IsScalarTower R A M]
    (y : ↥(F.obj (ModuleCat.of A A))) (a : A) (m : M) :
    ΦtildeRaw (R := R) (A := A) (MulOpposite.op a • y) m =
      ΦtildeRaw (R := R) (A := A) y (a • m) := by
  have h : ModuleCat.ofHom (rightMul A a) ≫
      ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) m) =
      ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) (a • m)) := by
    rw [← ModuleCat.ofHom_comp, lambdaMLinear_comp_rightMul (M := M) m a]
  have hy := congrArg
    (fun f : F.obj (ModuleCat.of A A) ⟶ F.obj (ModuleCat.of A M) => f y)
    (congrArg F.map h)
  simpa [ΦtildeRaw, rightAction, rightAction_op] using hy

/-- **Étape 1** (.tex, l. 206-209) : `Φ_M : F(A) ⊗_A M → F(M)`, `y ⊗ m ↦ F(λ_m)(y)`.

La propriété universelle `unilateralLift` s'applique car `Φ̃_M` est `R`-bilinéaire
(`ΦtildeRaw`) et équilibrée sur `A` (`ΦtildeRaw_balanced`). -/
private noncomputable def Φtilde (M : Type u) [AddCommGroup M] [Module R M] [Module A M]
    [IsScalarTower R A M] :
    BalancedTensorProduct R A ↥(F.obj (ModuleCat.of A A)) M
      →ₗ[R] ↥(F.obj (ModuleCat.of A M)) :=
  unilateralLift R A ↥(F.obj (ModuleCat.of A A)) M ΦtildeRaw
    (fun y a m => ΦtildeRaw_balanced y a m)

/-- `Φ_M` envoie le tenseur élémentaire `y ⊗ m` sur `F(λ_m)(y)` (.tex, l. 208). -/
private lemma Φtilde_tmul {M : Type u} [AddCommGroup M] [Module R M]
    [Module A M] [IsScalarTower R A M]
    (y : ↥(F.obj (ModuleCat.of A A))) (m : M) :
    Φtilde M (BalancedTensorProduct.tmul R A ↥(F.obj (ModuleCat.of A A)) M y m) =
      F.map (ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) m)) y :=
  unilateralLift_tmul R A ↥(F.obj (ModuleCat.of A A)) M ΦtildeRaw
    (fun y a m => ΦtildeRaw_balanced y a m) y m

/-! #### Étape 2 : naturalité de `Φ` (.tex, l. 216-232) -/

/-- `f ∘ λ_m = λ_{f(m)}` (.tex, l. 217-221) : `f(x • m) = x • f(m)`, car `f` est `A`-linéaire. -/
private lemma comp_lambdaMLinear {M N : ModuleCat.{u} A} (f : M ⟶ N) (m : ↥M) :
    (ModuleCat.Hom.hom f).comp (lambdaMLinear (R := R) (A := A) m) =
      lambdaMLinear (R := R) (A := A) (ModuleCat.Hom.hom f m) := by
  apply LinearMap.ext
  intro x
  change ModuleCat.Hom.hom f (x • m) = x • ModuleCat.Hom.hom f m
  exact (ModuleCat.Hom.hom f).map_smul x m

/-- `Φ_M` est `B`-linéaire à gauche (.tex, l. 210-214) : `F(λ_m)` l'est aussi. -/
private lemma Φtilde_map_smul {M : ModuleCat.{u} A} (b : B)
    (z : BalancedTensorProduct R A ↥(F.obj (ModuleCat.of A A)) ↥M) :
    Φtilde ↥M (b • z) = b • Φtilde ↥M z := by
  induction z using BalancedTensorProduct.induction_on with
  | tmul p m =>
      rw [unilateral_smul_tmul_left, Φtilde_tmul]
      exact (ModuleCat.Hom.hom
        (F.map (ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) m)))).map_smul b p
  | add u v hu hv => simp only [smul_add, map_add, hu, hv]

/-- `Φ_M` vue comme morphisme de `B`-modules à gauche (`.tex`, l. 214).

`ModuleCat.of B ↥(F.obj M)` est identifiable à `F.obj M` par `rfl` (structure `ModuleCat` à
champs `carrier`, `isAddCommGroup`, `isModule`), donc ce `LinearMap` donne bien un morphisme
`(tensoringP R B A (F(A))).obj M ⟶ F.obj M` via `ModuleCat.ofHom`. -/
private noncomputable def ΦBLinear {M : ModuleCat.{u} A} :
    BalancedTensorProduct R A ↥(F.obj (ModuleCat.of A A)) ↥M →ₗ[B] ↥(F.obj M) where
  toFun := Φtilde ↥M
  map_add' := fun _ _ => map_add _ _ _
  map_smul' := fun b _ => Φtilde_map_smul b _

/-- Naturalité de `Φ` (.tex, l. 216-225) : `Φ_N ∘ (id_{F(A)} ⊗_A f) = F(f) ∘ Φ_M`.

La clé est `f ∘ λ_m = λ_{f(m)}` (.tex, l. 219), transportée par `F` via `Functor.map_comp`. -/
private lemma Φtilde_nat {M N : ModuleCat.{u} A} (f : M ⟶ N)
    (z : BalancedTensorProduct R A ↥(F.obj (ModuleCat.of A A)) ↥M) :
    Φtilde ↥N ((tensoringP R B A ↥(F.obj (ModuleCat.of A A))).map f z) =
      ModuleCat.Hom.hom (F.map f) (Φtilde ↥M z) := by
  induction z using BalancedTensorProduct.induction_on with
  | tmul p m =>
      have h1 : (tensoringP R B A ↥(F.obj (ModuleCat.of A A))).map f
          (BalancedTensorProduct.tmul R A ↥(F.obj (ModuleCat.of A A)) ↥M p m) =
          BalancedTensorProduct.tmul R A ↥(F.obj (ModuleCat.of A A)) ↥N p
            (ModuleCat.Hom.hom f m) := tensoringP_map_tmul f p m
      rw [h1, Φtilde_tmul]
      have h : ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) m) ≫ f =
          ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) (ModuleCat.Hom.hom f m)) := by
        apply ModuleCat.hom_ext
        apply LinearMap.ext
        intro x
        exact congrArg (fun l : A →ₗ[A] N => l x)
          (comp_lambdaMLinear (R := R) (A := A) f m)
      have hy := congrArg
        (fun g : F.obj (ModuleCat.of A A) ⟶ F.obj N => g p)
        (congrArg F.map h)
      simp only [Φtilde_tmul]
      simpa using hy.symm
  | add u v hu hv =>
      let G : BalancedTensorProduct R A ↥(F.obj (ModuleCat.of A A)) ↥M →ₗ[B]
          BalancedTensorProduct R A ↥(F.obj (ModuleCat.of A A)) ↥N :=
        ConcreteCategory.hom ((tensoringP R B A ↥(F.obj (ModuleCat.of A A))).map f)
      change (Φtilde ↥N) (G (u + v)) =
        (ModuleCat.Hom.hom (F.map f)) ((Φtilde ↥M) (u + v))
      have hu' : (Φtilde ↥N) (G u) =
          (ModuleCat.Hom.hom (F.map f)) ((Φtilde ↥M) u) := hu
      have hv' : (Φtilde ↥N) (G v) =
          (ModuleCat.Hom.hom (F.map f)) ((Φtilde ↥M) v) := hv
      rw [map_add, map_add, hu', hv', map_add, map_add]

/-- **Étape 2** (.tex, l. 216-232) : la transformation naturelle
`Φ : F(A) ⊗_A - ⇒ F`. -/
private noncomputable def ΦNatTrans :
    tensoringP R B A ↥(F.obj (ModuleCat.of A A)) ⟶ F where
  app M := ModuleCat.ofHom (ΦBLinear (M := M))
  naturality {M N : ModuleCat.{u} A} (f : M ⟶ N) := by
    apply ModuleCat.hom_ext
    apply LinearMap.ext
    intro z
    exact Φtilde_nat f z
end TransformationNaturelle

/-! ### §3 du compte-rendu : hypothèses (2) du théorème d'Eilenberg–Watts

L'énoncé du théorème (`.tex`, l. 160-167) est une équivalence entre :

* **(1)** l'existence d'un `(B,A)/R`-bimodule `P` tel que `F` soit naturellement isomorphe
  au foncteur `P ⊗_A -` ;
* **(2)** le fait que `F` est exact à droite et commute aux sommes directes quelconques.

**Pourquoi une section dédiée ?** La transformation naturelle `ΦNatTrans` construite dans
`TransformationNaturelle` (étapes 1 et 2 du `.tex`) est définie pour *tout* `R`-foncteur
covariant additif, sans aucune hypothèse supplémentaire : la construction de `Φ` est valide
inconditionnellement. Seule sa **bijectivité** — l'étape 3 du `.tex` — exige l'hypothèse (2).

Sans elle l'énoncé serait faux : pour `F = Hom_A(M, -)` avec `M` admettant une présentation
infinie `A^(J) → A^(I) → M → 0`, l'application `Φ_M : F(A) ⊗_A M → F(M)` n'est pas
bijective, car `F(A) ⊗_A -` ne commute pas aux coproduits infinis alors que `Hom_A(M, -)`
non plus. On ajoute donc (2) ici, en laissant la section `TransformationNaturelle`
totalement inchangée. -/

section HypothesesEW

variable {R : Type*} [CommRing R]
variable {B : Type u} [Ring B] [Algebra R B]
variable {A : Type u} [Ring A] [Algebra R A]

/-- **Hypothèse (2), première moitié** (`.tex`, l. 164 ; employée à l'étape b, l. 244) :
`F` commute aux sommes directes quelconques, c'est-à-dire qu'il préserve toute colimite de
forme `Discrete ι`, l'indice `ι` étant arbitraire — fini *ou infini*.

C'est la seule des deux hypothèses qui nécessite un énoncé *ad hoc* : Mathlib ne fournit
de préservation que pour les colimites finies (`Functor.Additive` donne `map_sum`, soit les
coproduits finis) ou pour une forme fixée (`PreservesColimitsOfShape`). -/
def PreservesArbitraryCoproducts
    (F : ModuleCat.{u} A ⥤ ModuleCat.{u} B) : Prop :=
  ∀ (ι : Type u), CategoryTheory.Limits.PreservesColimitsOfShape (Discrete ι) F

/-- **Hypothèse (2), deuxième moitié** (`.tex`, l. 164 ; employée à l'étape c, l. 257) :
`F` est exact à droite.

*Justification du choix de `PreservesFiniteColimits`.* Pour un foncteur **additif** entre
catégories abéliennes, les coproduits finis (sommes directes finies) sont automatiquement
préservés par additivité — c'est exactement `Functor.Additive.map_sum`. « `F` préserve les
colimites finies » se réduit donc à « `F` préserve les cokernel », ce qui est la définition
de l'exactitude à droite.

C'est la convention retenue par Mathlib, vérifiée dans les sources :

* `Mathlib/CategoryTheory/Limits/ExactFunctor.lean`, en-tête du fichier :
  « *it is **right exact if it preserves finite colimits*** » ;
* `Mathlib/CategoryTheory/Limits/Preserves/Finite.lean`, en-tête du fichier :
  « *also known as left exact (flat) or **right exact** functors when the categories involved
  are abelian* ».

C'est aussi précisément ce dont l'étape c) du `.tex` a besoin : y présentant `M` comme
cokernel d'une suite `A^(J) → A^(I) → M → 0`, il faut pouvoir écrire
`F(M) = coker(F(A^(J)) → F(A^(I)))`. -/
abbrev IsRightExact (F : ModuleCat.{u} A ⥤ ModuleCat.{u} B) : Prop :=
  CategoryTheory.Limits.PreservesFiniteColimits F

end HypothesesEW

/-! #### Route « adjonction » : `tensoringP R B A P ⊣ Hom_B(P, -)`

Un foncteur **adjoint à gauche** préserve toutes les colimites. Établir l'adjonction entre
`tensoringP R B A P` et `Hom_B(P, -)` livre donc *d'un coup* les deux ingrédients manquants
des étapes 3.b et 3.c du compte-rendu :

* la préservation des **coproduits** — étape 3.b (`Φ_M` bijectif pour `M` libre) ;
* la préservation des **conoyaux**, donc des colimites finies — étape 3.c (exactitude à droite,
  utilisée pour identifier l'image de `M = coker(u)` par `F`).

Le foncteur droit est `N ↦ Hom_B(P, N)`, muni de sa structure de `A`-module à gauche héritée de
l'action à **droite** de `A` sur `P` : `(a • φ)(p) = φ(p • a)`.

*Point technique.* `MulOpposite.op` est un anti-morphisme (`op a * op b = op (b * a)`), si bien
que cette définition donne bien une action à **gauche** : `a₁ • (a₂ • φ) = (a₁ * a₂) • φ`. En
revanche, la `B`-linéarité de `a • φ` exige la compatibilité `SMulCommClass B Aᵐᵒᵖ P` fournie
par `Bimodule R B A P`. -/

section AdjonctionTensorHom

variable {R : Type*} [CommRing R]
variable {B : Type u} [Ring B] [Algebra R B]
variable {A : Type u} [Ring A] [Algebra R A]
variable {P : Type u} [AddCommGroup P] [Module R P] [Module B P] [Module Aᵐᵒᵖ P]
  [Bimodule R B A P]

/-- Structure de `A`-module à gauche sur `Hom_B(P, M)` : `(a • φ)(p) = φ(op a • p)`.

Le choix du côté est forcé par `op` étant un anti-morphisme (`op a * op b = op (b * a)`), ce qui
donne `a₁ • (a₂ • φ) = (a₁ * a₂) • φ` : une action à **gauche**.

*Point critique.* L'instance est paramétrée par le type sous-jacent `M` (et non par
`N : ModuleCat B`), et surtout par `SMulCommClass B Aᵐᵒᵖ P` **écrit en toutes lettres** plutôt que
par `Bimodule R B A P` : c'est la seule façon d'écarter `R` de ses binders. Sinon le premier
implicite reste une metavariable indéterminée par la conclusion `Module A (P →ₗ[B] M)`, et la
synthèse échoue avec « cannot find synthesization order ». -/
private instance instModuleA_linearMap (M : Type u) [AddCommGroup M] [Module B M]
    [SMulCommClass B Aᵐᵒᵖ P] : Module A (P →ₗ[B] M) where
  smul a φ :=
    { toFun := fun p => φ (op a • p)
      map_add' := fun p q => by rw [smul_add]; exact map_add φ _ _
      map_smul' := fun b p =>
        (congrArg φ (smul_comm b (op a) p).symm).trans (map_smul φ b _) }
  one_smul φ := by
    ext p
    show φ (op (1 : A) • p) = φ p
    simp
  mul_smul a₁ a₂ φ := by
    ext p
    show φ (op (a₁ * a₂) • p) = φ (op a₂ • (op a₁ • p))
    rw [MulOpposite.op_mul, mul_smul]
  smul_zero a := by ext p; rfl
  smul_add a φ ψ := by ext p; rfl
  add_smul a₁ a₂ φ := by
    ext p
    show φ (op (a₁ + a₂) • p) = φ (op a₁ • p) + φ (op a₂ • p)
    rw [MulOpposite.op_add, add_smul, map_add]
  zero_smul φ := by
    ext p
    show φ (op (0 : A) • p) = 0
    simp

/-- Le foncteur droit de l'adjonction : `Hom_B(P, -) : ModuleCat B ⥤ ModuleCat A`. -/
def homBFunctor : ModuleCat.{u} B ⥤ ModuleCat.{u} A where
  obj N := ModuleCat.of A (P →ₗ[B] ↥N)
  map {N N'} f :=
    ModuleCat.ofHom
      { toFun := fun φ => (ModuleCat.Hom.hom f).comp φ
        map_add' := fun φ ψ => LinearMap.ext fun p => by
          simp [LinearMap.add_apply, LinearMap.comp_apply, LinearMap.map_add]
        map_smul' := fun a φ => LinearMap.ext fun _ => rfl }
  map_id _ := by ext φ; rfl
  map_comp {N N' N''} f g := by ext φ; rfl

/-! ##### Les deux directions de l'équivalence tensor–Hom -/

/-- Additivité à gauche de `tmul` : `(p₁ + p₂) ⊗ m = p₁ ⊗ m + p₂ ⊗ m`. -/
private theorem tmul_add_left {M : ModuleCat.{u} A} (p₁ p₂ : P) (m : ↥M) :
    BalancedTensorProduct.tmul R A P ↥M (p₁ + p₂) m =
      BalancedTensorProduct.tmul R A P ↥M p₁ m +
        BalancedTensorProduct.tmul R A P ↥M p₂ m := by
  simp only [BalancedTensorProduct.tmul, TensorProduct.add_tmul, Submodule.Quotient.mk_add]

/-- Additivité à droite de `tmul` : `p ⊗ (m₁ + m₂) = p ⊗ m₁ + p ⊗ m₂`. -/
private theorem tmul_add_right {M : ModuleCat.{u} A} (p : P) (m₁ m₂ : ↥M) :
    BalancedTensorProduct.tmul R A P ↥M p (m₁ + m₂) =
      BalancedTensorProduct.tmul R A P ↥M p m₁ +
        BalancedTensorProduct.tmul R A P ↥M p m₂ := by
  simp only [BalancedTensorProduct.tmul, TensorProduct.tmul_add, Submodule.Quotient.mk_add]

/-- Sens direct de l'équivalence tensor–Hom au niveau des applications linéaires :
`Hom_B(P ⊗_A M, N) → (M → Hom_B(P, N))`, `f ↦ (m ↦ (p ↦ f (p ⊗ m)))`. -/
private noncomputable def tensorHomFwdLin {M : ModuleCat.{u} A} {N : ModuleCat.{u} B}
    (f : BalancedTensorProduct R A P ↥M →ₗ[B] ↥N) : ↥M →ₗ[A] (P →ₗ[B] ↥N) where
  toFun m :=
    { toFun := fun p => f (BalancedTensorProduct.tmul R A P ↥M p m)
      map_add' := fun p q => by
        show f (BalancedTensorProduct.tmul R A P ↥M (p + q) m)
            = f (BalancedTensorProduct.tmul R A P ↥M p m)
              + f (BalancedTensorProduct.tmul R A P ↥M q m)
        rw [tmul_add_left p q m]
        exact map_add f _ _
      map_smul' := fun b p => by
        show f (BalancedTensorProduct.tmul R A P ↥M (b • p) m)
            = b • f (BalancedTensorProduct.tmul R A P ↥M p m)
        rw [← unilateral_smul_tmul_left]
        exact map_smul f _ _ }
  map_add' := fun m₁ m₂ => by
    ext p
    show f (BalancedTensorProduct.tmul R A P ↥M p (m₁ + m₂))
        = f (BalancedTensorProduct.tmul R A P ↥M p m₁)
          + f (BalancedTensorProduct.tmul R A P ↥M p m₂)
    rw [tmul_add_right p m₁ m₂]
    exact map_add f _ _
  map_smul' := fun a m => by
    ext p
    show f (BalancedTensorProduct.tmul R A P ↥M p (a • m))
        = f (BalancedTensorProduct.tmul R A P ↥M (op a • p) m)
    rw [BalancedTensorProduct.smul_tmul]

/-- L'application `R`-bilinéaire équilibrée `P × M → N` associée à `g : M → Hom_B(P, N)` :
`(p, m) ↦ g(m)(p)`. -/
private noncomputable def tensorHomInvFbal {M : ModuleCat.{u} A} {N : ModuleCat.{u} B}
    (g : ↥M →ₗ[A] (P →ₗ[B] ↥N)) : P →ₗ[R] (↥M →ₗ[R] ↥N) where
  toFun p :=
    { toFun := fun m => (g m) p
      map_add' := fun m₁ m₂ => by
        show (g (m₁ + m₂)) p = (g m₁) p + (g m₂) p
        rw [LinearMap.map_add g m₁ m₂, LinearMap.add_apply]
      map_smul' := fun r m => by
        have h3 : op (algebraMap R A r) • p = algebraMap R B r • p := by
          rw [IsScalarTower.algebraMap_smul B r p]
          exact IsScalarTower.algebraMap_smul Aᵐᵒᵖ r p
        show (g (r • m)) p = r • (g m) p
        show (g (algebraMap R A r • m)) p = algebraMap R B r • (g m) p
        rw [LinearMap.map_smul g]
        show (g m) (op (algebraMap R A r) • p) = algebraMap R B r • (g m) p
        rw [h3]
        exact LinearMap.map_smul (g m) _ _ }
  map_add' := fun p₁ p₂ => by
    ext m
    show (g m) (p₁ + p₂) = (g m) p₁ + (g m) p₂
    exact LinearMap.map_add (g m) p₁ p₂
  map_smul' := fun r p => by
    ext m
    show (g m) (r • p) = r • (g m) p
    rw [show (r : R) • p = algebraMap R B r • p from
      (IsScalarTower.algebraMap_smul B r p).symm]
    exact LinearMap.map_smul (g m) _ _

/-- La condition d'équilibrage exigée par `BalancedTensorProduct.lift` pour
`tensorHomInvFbal g`, écrite sous sa forme dépliée. -/
private theorem tensorHomInvFbal_balanced {M : ModuleCat.{u} A} {N : ModuleCat.{u} B}
    (g : ↥M →ₗ[A] (P →ₗ[B] ↥N)) :
    ∀ (p : P) (a : A) (m : ↥M),
      (g m) (op a • p) = (g (a • m)) p :=
  fun p a m => by
    rw [LinearMap.map_smul g a m]
    rfl

/-- La factorisation `R`-linéaire `P ⊗_A M → N` associée à `g : M → Hom_B(P, N)`. -/
private noncomputable def tensorHomInvLift {M : ModuleCat.{u} A} {N : ModuleCat.{u} B}
    (g : ↥M →ₗ[A] (P →ₗ[B] ↥N)) :
    BalancedTensorProduct R A P ↥M →ₗ[R] ↥N :=
  BalancedTensorProduct.lift R A P ↥M (tensorHomInvFbal (R := R) g)
    (fun p a m => tensorHomInvFbal_balanced (R := R) g p a m)

/-- Évaluation de la factorisation ci-dessus sur un élément pur. -/
private theorem tensorHomInvLift_tmul {M : ModuleCat.{u} A} {N : ModuleCat.{u} B}
    (g : ↥M →ₗ[A] (P →ₗ[B] ↥N)) (p : P) (m : ↥M) :
    tensorHomInvLift g (BalancedTensorProduct.tmul R A P ↥M p m) = (g m) p :=
  BalancedTensorProduct.lift_tmul R A P ↥M (tensorHomInvFbal (R := R) g)
    (fun p a m => tensorHomInvFbal_balanced (R := R) g p a m) p m

/-- Additivité de la factorisation `tensorHomInvLift`. -/
private theorem tensorHomInvLift_map_add {M : ModuleCat.{u} A} {N : ModuleCat.{u} B}
    (g : ↥M →ₗ[A] (P →ₗ[B] ↥N)) (z w : BalancedTensorProduct R A P ↥M) :
    tensorHomInvLift g (z + w) = tensorHomInvLift g z + tensorHomInvLift g w :=
  map_add (tensorHomInvLift g) z w

/-- `B`-homogénéité de la factorisation `tensorHomInvLift`. -/
private theorem tensorHomInvLift_map_smul {M : ModuleCat.{u} A} {N : ModuleCat.{u} B}
    (g : ↥M →ₗ[A] (P →ₗ[B] ↥N)) (b : B) (z : BalancedTensorProduct R A P ↥M) :
    tensorHomInvLift g (b • z) = b • tensorHomInvLift g z := by
  induction z using BalancedTensorProduct.induction_on with
  | tmul p m =>
    simp only [unilateral_smul_tmul_left, tensorHomInvLift_tmul]
    exact LinearMap.map_smul (g m) b p
  | add z w hz hw => simp only [smul_add, map_add, hz, hw]

/-! ##### Les deux directions de l'adjonction au niveau des morphismes -/

/-- Vue linéaire d'un morphisme de `ModuleCat B`, avec un domaine explicitement typé
comme produit tensoriel balancé. -/
private noncomputable def tensorPToModuleHom {M : ModuleCat.{u} A} {N : ModuleCat.{u} B}
    (f : (tensoringP R B A P).obj M ⟶ N) :
    BalancedTensorProduct R A P ↥M →ₗ[B] ↥N :=
  ModuleCat.Hom.hom f

/-- Vue linéaire d'un morphisme à valeurs dans `Hom_B(P, N)`. -/
private noncomputable def homBMapToLin {M : ModuleCat.{u} A} {N : ModuleCat.{u} B}
    (g : M ⟶ (homBFunctor (R := R) (B := B) (A := A) (P := P)).obj N) :
    ↥M →ₗ[A] (P →ₗ[B] ↥N) :=
  ModuleCat.Hom.hom g

/-- Action d'un morphisme `N ⟶ N'` sur `Hom_B(P, N)`. -/
private noncomputable def homBMapLin {N N' : ModuleCat.{u} B}
    (g : N ⟶ N') :
    (P →ₗ[B] ↥N) →ₗ[A] (P →ₗ[B] ↥N') :=
  ModuleCat.Hom.hom ((homBFunctor (R := R) (B := B) (A := A) (P := P)).map g)

/-- Vue linéaire de `tensoringP.map f`, avec un domaine et un codomaine explicitement
typés comme produits tensoriels balancés. -/
private noncomputable def tP_mapLinear {M N : ModuleCat.{u} A} (f : M ⟶ N) :
    BalancedTensorProduct R A P ↥M →ₗ[B] BalancedTensorProduct R A P ↥N :=
  ModuleCat.Hom.hom ((tensoringP R B A P).map f)

private theorem tP_mapLinear_tmul {M N : ModuleCat.{u} A} (f : M ⟶ N)
    (p : P) (m : ↥M) :
    tP_mapLinear (R := R) (B := B) (A := A) (P := P) f
        (BalancedTensorProduct.tmul R A P ↥M p m) =
      BalancedTensorProduct.tmul R A P ↥N p
        (LinearMap.restrictScalars R (ModuleCat.Hom.hom f) m) :=
  tensoringP_map_tmul (R := R) (B := B) (A := A) (P := P) f p m

private theorem homBMapToLin_comp_linear {M X : ModuleCat.{u} A} {N : ModuleCat.{u} B}
    (f : M ⟶ X)
    (g : X ⟶ (homBFunctor (R := R) (B := B) (A := A) (P := P)).obj N) :
    homBMapToLin (f ≫ g) =
      (homBMapToLin g).comp (ModuleCat.Hom.hom f) := rfl

private theorem homBMapLin_apply_apply {N N' : ModuleCat.{u} B} (g : N ⟶ N')
    (φ : P →ₗ[B] ↥N) (p : P) :
    (homBMapLin (R := R) (B := B) (A := A) (P := P) g φ) p =
      (ModuleCat.Hom.hom g) (φ p) := rfl

/-- Sens direct de l'équivalence tensor–Hom au niveau des morphismes de `ModuleCat`. -/
private noncomputable def tensorHomFwd {M : ModuleCat.{u} A} {N : ModuleCat.{u} B}
    (f : (tensoringP R B A P).obj M ⟶ N) :
    M ⟶ (homBFunctor (R := R) (B := B) (A := A) (P := P)).obj N :=
  ModuleCat.ofHom (tensorHomFwdLin (tensorPToModuleHom f))

/-- Sens indirect de l'équivalence tensor–Hom au niveau des morphismes de `ModuleCat`. -/
private noncomputable def tensorHomInv {M : ModuleCat.{u} A} {N : ModuleCat.{u} B}
    (g : M ⟶ (homBFunctor (R := R) (B := B) (A := A) (P := P)).obj N) :
    (tensoringP R B A P).obj M ⟶ N :=
  ModuleCat.ofHom
    { toFun := fun z => tensorHomInvLift (homBMapToLin g) z
      map_add' := fun z w =>
        tensorHomInvLift_map_add (homBMapToLin g) z w
      map_smul' := fun b z =>
        tensorHomInvLift_map_smul (homBMapToLin g) b z }

/-- Évaluation de `tensorHomFwd` : `(tensorHomFwd f).hom m p = f.hom (p ⊗ m)`. -/
private theorem homBMapToLin_tensorHomFwd {M : ModuleCat.{u} A} {N : ModuleCat.{u} B}
    (f : (tensoringP R B A P).obj M ⟶ N) (m : ↥M) (p : P) :
    (homBMapToLin (tensorHomFwd f) m) p =
      tensorPToModuleHom f (BalancedTensorProduct.tmul R A P ↥M p m) := rfl

/-- Évaluation de `tensorHomInv`. -/
private theorem tensorPToModuleHom_tensorHomInv {M : ModuleCat.{u} A} {N : ModuleCat.{u} B}
    (g : M ⟶ (homBFunctor (R := R) (B := B) (A := A) (P := P)).obj N)
    (z : BalancedTensorProduct R A P ↥M) :
    tensorPToModuleHom (tensorHomInv g) z =
      tensorHomInvLift (homBMapToLin g) z := rfl

private theorem tensorPToModuleHom_comp_apply {M : ModuleCat.{u} A} {N N' : ModuleCat.{u} B}
    (f : (tensoringP R B A P).obj M ⟶ N) (g : N ⟶ N')
    (z : BalancedTensorProduct R A P ↥M) :
    tensorPToModuleHom (f ≫ g) z =
      (ModuleCat.Hom.hom g) (tensorPToModuleHom f z) := rfl

/-- L'équivalence `Hom(tensoringP M, N) ≃ Hom(M, Hom_B(P, N))` au niveau des objets. -/
private noncomputable def tensorHomEquiv (M : ModuleCat.{u} A) (N : ModuleCat.{u} B) :
    ((tensoringP R B A P).obj M ⟶ N) ≃
      (M ⟶ (homBFunctor (R := R) (B := B) (A := A) (P := P)).obj N) where
  toFun := tensorHomFwd
  invFun := tensorHomInv
  left_inv := fun f => by
    apply ModuleCat.hom_ext
    apply LinearMap.ext
    intro z
    change tensorPToModuleHom (tensorHomInv (tensorHomFwd f)) z =
      tensorPToModuleHom f z
    induction z using BalancedTensorProduct.induction_on with
    | tmul p m =>
      rw [tensorPToModuleHom_tensorHomInv, tensorHomInvLift_tmul]
      exact homBMapToLin_tensorHomFwd f m p
    | add z w hz hw =>
      simp only [map_add, hz, hw]
  right_inv := fun g => by
    apply ModuleCat.hom_ext
    apply LinearMap.ext
    intro m
    apply LinearMap.ext
    intro p
    change (homBMapToLin (tensorHomFwd (tensorHomInv g)) m) p =
      (homBMapToLin g m) p
    rw [homBMapToLin_tensorHomFwd, tensorPToModuleHom_tensorHomInv,
      tensorHomInvLift_tmul]

/-- L'adjonction `tensoringP R B A P ⊣ Hom_B(P, -)`. -/
noncomputable def tensoringP_adj_homB :
    tensoringP R B A P ⊣ homBFunctor (R := R) (B := B) (A := A) (P := P) :=
  Adjunction.mkOfHomEquiv
    { homEquiv := tensorHomEquiv
      homEquiv_naturality_left_symm := by
        intro X' X Y f g
        apply ModuleCat.hom_ext
        apply LinearMap.ext
        intro z
        change tensorPToModuleHom (tensorHomInv (f ≫ g)) z =
          tensorPToModuleHom (tensorHomInv g) (tP_mapLinear f z)
        induction z using BalancedTensorProduct.induction_on with
        | tmul p m =>
          rw [tensorPToModuleHom_tensorHomInv, tensorHomInvLift_tmul,
            tP_mapLinear_tmul, tensorPToModuleHom_tensorHomInv,
            tensorHomInvLift_tmul, homBMapToLin_comp_linear,
            LinearMap.comp_apply]
          rfl
        | add z w hz hw =>
          simp only [map_add, hz, hw]
      homEquiv_naturality_right := by
        intro X Y Y' f g
        apply ModuleCat.hom_ext
        apply LinearMap.ext
        intro m
        apply LinearMap.ext
        intro p
        change (homBMapToLin (tensorHomFwd (f ≫ g)) m) p =
          ((homBMapLin (R := R) (B := B) (A := A) (P := P) g)
            (homBMapToLin (tensorHomFwd f) m)) p
        rw [homBMapToLin_tensorHomFwd, homBMapLin_apply_apply,
          homBMapToLin_tensorHomFwd, tensorPToModuleHom_comp_apply]
    }

end AdjonctionTensorHom

/-! #### Étape 3.a : `Φ_A : F(A) ⊗_A A → F(A)` est un isomorphisme (.tex, l. 240-250)

Sous-étape (a) de l'étape 3. C'est la **seule** qui ne requière aucune des hypothèses (2) :
elle est purement formelle et vaut pour tout `R`-foncteur additif.

La clé du `.tex` (l. 244) est le calcul `Φ_A(y ⊗ 1) = F(λ_1)(y) = F(id_A)(y) = y`, car
`λ_1 = id_A`. L'application réciproque est `ψ_A(y) = y ⊗ 1`, et la composée `ψ_A ∘ Φ_A` est
l'identité grâce à l'équilibrage sur `A` : `(y · a) ⊗ 1 = y ⊗ (a · 1) = y ⊗ a`
(`.tex`, l. 246).

Le point technique est que `λ_a`, pour `a ∈ A`, n'est autre que la multiplication à droite
`ρ_a` : `λ_a(x) = x • a = x * a`. On en déduit `Φ_A(y ⊗ a) = y · a`, c'est-à-dire l'action à
droite de `A` sur `F(A)` de la Prop. 2.1 — ce qui relie directement cette sous-étape à
`rightAction` et donc à la structure de bimodule construite au §2. -/

section Etape3a

variable {R : Type*} [CommRing R]
variable {B : Type u} [Ring B] [Algebra R B]
variable {A : Type u} [Ring A] [Algebra R A]
variable {F : ModuleCat.{u} A ⥤ ModuleCat.{u} B}
variable [Functor.Linear R F] [Functor.Additive F]

/-- Copie nommée de `ModuleCat.of A A`, pour garder les instances regroupées par l'objet. -/
private def unitModule : ModuleCat.{u} A := ModuleCat.of A A

/-- Élément `1` du module unité, avec son type exact `↥unitModule`. -/
private def unitOne : ↥(unitModule (A := A)) := (1 : A)

/-- Coercition explicite `↥unitModule → A`, utile pour les calculs de multiplication. -/
private def toA (a : ↥(unitModule (A := A))) : A := a

/-- Coercition explicite `A → ↥unitModule`. -/
private def fromA (a : A) : ↥(unitModule (A := A)) := a

/-- `A`, muni de son `A`-module à gauche régulier, est un `R`-scalar tower sur lui-même.

Mathlib ne déclare **pas** `IsScalarTower R A A` comme instance globale : la clause n'y
apparaît que comme *hypothesis* (`Mathlib/Algebra/Algebra/Basic.lean`, l. 328 et 498).
L'étape 3.a en a besoin pour instancier `Φtilde` en `M := A`. -/
private instance instIsScalarTowerSelf : IsScalarTower R A ↥(unitModule (A := A)) where
  smul_assoc r a m := by
    rw [smul_assoc]

/-- `λ_a = ρ_a` : le morphisme `λ_a : x ↦ x • a` de l'étape 1 coïncide avec la multiplication
à droite par `a`, l'action de `A` sur `{}_A A` étant la multiplication régulier. -/
private lemma lambdaMLinear_eq_rightMul (a : A) :
    lambdaMLinear (R := R) (A := A) a = rightMul A a := by
  apply LinearMap.ext
  intro x
  show x • a = x * a
  simp

/-- **Calcul clé de l'étape 3.a** : `Φ_A(y ⊗ a) = y · a = (op a) • y`, c'est-à-dire
l'action à droite de `A` sur `F(A)` fournie par la Prop. 2.1. -/
private lemma ΦtildeA_tmul (y : ↥(F.obj (ModuleCat.of A A))) (a : A) :
    Φtilde A (BalancedTensorProduct.tmul R A ↥(F.obj (ModuleCat.of A A)) A y a) =
      MulOpposite.op a • y := by
  rw [Φtilde_tmul, lambdaMLinear_eq_rightMul]
  exact (rightAction_op a y).symm

/-- `Φ_A(y ⊗ 1) = y` (.tex, l. 244) : cas particulier de `ΦtildeA_tmul` avec `a = 1`,
puisque `y · 1 = y` (`rightAction_one`). -/
private lemma ΦtildeA_tmul_one (y : ↥(F.obj (ModuleCat.of A A))) :
    Φtilde A (BalancedTensorProduct.tmul R A ↥(F.obj (ModuleCat.of A A)) A y 1) = y := by
  rw [ΦtildeA_tmul, rightAction_op, rightAction_one]

/-- `ψ_A : F(A) → F(A) ⊗_A A`, `y ↦ y ⊗ 1` (.tex, l. 243) : réciproque candidate de `Φ_A`.

`B`-linéaire à gauche : l'action de `B` sur `F(A) ⊗_A A` étant celle héritée de `F(A)`
(`unilateral_smul_tmul_left`, qui est un `rfl`), la vérification est immédiate. -/
private noncomputable def ψA : ↥(F.obj (ModuleCat.of A A)) →ₗ[B]
    BalancedTensorProduct R A ↥(F.obj (ModuleCat.of A A)) A where
  toFun := fun y => BalancedTensorProduct.tmul R A ↥(F.obj (ModuleCat.of A A)) A y 1
  map_add' := fun y z => by
    show BalancedTensorProduct.tmul R A ↥(F.obj (ModuleCat.of A A)) A (y + z) 1 =
      BalancedTensorProduct.tmul R A ↥(F.obj (ModuleCat.of A A)) A y 1 +
        BalancedTensorProduct.tmul R A ↥(F.obj (ModuleCat.of A A)) A z 1
    simp only [BalancedTensorProduct.tmul, TensorProduct.add_tmul,
      Submodule.Quotient.mk_add]
  map_smul' := fun _ _ => rfl

/-- `Φ_A ∘ ψ_A = id` (.tex, l. 244).

Le `(R := R)` explicite est nécessaire : dans `Φtilde A (ψA y)`, le `R` implicite de `Φtilde`
n'est pas déterminé par le seul type de `ψA y` (il l'est dans `ΦtildeA_tmul_one` grâce au
`tmul R A …` qui l'écrit en toutes lettres). -/
private lemma ΦtildeA_comp_ψA (y : ↥(F.obj (ModuleCat.of A A))) :
    Φtilde (R := R) A (ψA y) = y :=
  ΦtildeA_tmul_one y

/-- `ψ_A ∘ Φ_A = id` : c'est ici qu'intervient l'équilibrage sur `A`,
`(y · a) ⊗ 1 = y ⊗ (a · 1) = y ⊗ a` (.tex, l. 246). -/
private lemma ψA_comp_ΦtildeA
    (z : BalancedTensorProduct R A ↥(F.obj (ModuleCat.of A A)) A) : ψA (Φtilde A z) = z := by
  induction z using BalancedTensorProduct.induction_on with
  | tmul y a =>
      -- `(op a • y) ⊗ 1 = y ⊗ (a • 1) = y ⊗ a`
      have hbal := BalancedTensorProduct.smul_tmul
        R A ↥(F.obj (ModuleCat.of A A)) A y a (1 : A)
      have hone : a • (1 : A) = a := by simp
      rw [hone] at hbal
      rw [ΦtildeA_tmul]
      show BalancedTensorProduct.tmul R A ↥(F.obj (ModuleCat.of A A)) A
          (MulOpposite.op a • y) 1 =
        BalancedTensorProduct.tmul R A ↥(F.obj (ModuleCat.of A A)) A y a
      exact hbal
  | add z w hz hw => simp only [map_add, hz, hw]

/-- **Étape 3.a** (.tex, l. 240-250) : `Φ_A : F(A) ⊗_A A → F(A)` est bijectif, de réciproque
`ψ_A(y) = y ⊗ 1`.

Aucune hypothèse (2) n'est utilisée : cette sous-étape vaut pour tout `R`-foncteur covariant
additif. -/
theorem ΦA_bijective :
    Function.Bijective
      (Φtilde A : BalancedTensorProduct R A ↥(F.obj (ModuleCat.of A A)) A →
        ↥(F.obj (ModuleCat.of A A))) := by
  refine ⟨fun x y hxy => ?_, fun z => ⟨ψA z, ?_⟩⟩
  · rw [← ψA_comp_ΦtildeA x, ← ψA_comp_ΦtildeA y]
    exact congrArg (fun t => ψA t) hxy
  · exact ΦtildeA_comp_ψA z


/-- Variante paramétrée de `ψ_A`, utilisant un module `M` et un élément `q : M` comme second
facteur du produit tensoriel. La paramétrisation par une variable de catégorie `M` conserve
exactement les instances de module portées par `M`. -/
private noncomputable def ψAaux (M : ModuleCat.{u} A) (q : ↥M) :
    ↥(F.obj (ModuleCat.of A A)) →ₗ[B]
      BalancedTensorProduct R A ↥(F.obj (ModuleCat.of A A)) ↥M where
  toFun := fun y =>
    BalancedTensorProduct.tmul R A ↥(F.obj (ModuleCat.of A A)) ↥M y q
  map_add' := fun y z => tmul_add_left y z q
  map_smul' := fun b y => by
    exact (unilateral_smul_tmul_left R B A ↥(F.obj (ModuleCat.of A A)) ↥M b y q).symm

/-- Évaluation de `Φ` sur `ψAaux M q`. -/
private lemma Φtilde_ψAaux (M : ModuleCat.{u} A) (q : ↥M)
    (y : ↥(F.obj (ModuleCat.of A A))) :
    Φtilde (R := R) (B := B) (A := A) ↥M (ψAaux M q y) =
      F.map (ModuleCat.ofHom (lambdaMLinear (R := R) (A := A) q)) y := by
  simpa [ψAaux] using
    (Φtilde_tmul (R := R) (B := B) (A := A) (F := F) (M := ↥M) y q)

/-- Version sur `(unitModule (A := A))` de `lambdaMLinear_eq_rightMul`. -/
private lemma lambdaMLinear_unitModule (a : A) :
    lambdaMLinear (R := R) (A := A) (M := ↥(unitModule (A := A)))
      (fromA a) = rightMul A a := by
  apply LinearMap.ext
  intro x
  change x * toA (fromA a) = x * a
  rfl

/-- Calcul de `Φ_A` sur le module `(unitModule (A := A))` : `Φ_A(y ⊗ a) = y · a`. -/
private lemma Φtilde_unitModule_tmul (y : ↥(F.obj (ModuleCat.of A A)))
    (a : ↥(unitModule (A := A))) :
    Φtilde (R := R) (B := B) (A := A) (F := F) ↥(unitModule (A := A))
        (BalancedTensorProduct.tmul R A ↥(F.obj (ModuleCat.of A A))
          ↥(unitModule (A := A)) y a) =
      MulOpposite.op (toA a) • y := by
  rw [Φtilde_tmul]
  have hlam : ModuleCat.ofHom
      (lambdaMLinear (R := R) (A := A) (M := ↥(unitModule (A := A))) a) =
      ModuleCat.ofHom (rightMul A (toA a)) := by
    apply ModuleCat.hom_ext
    apply LinearMap.ext
    intro x
    change x * toA a = x * toA a
    rfl
  rw [hlam]
  exact (rightAction_op (toA a) y).symm

/-- `ψ_A ∘ Φ_A = id` sur `(unitModule (A := A))`. -/
private lemma ψAaux_unitModule_left_inv
    (z : BalancedTensorProduct R A
      ↥(F.obj (ModuleCat.of A A)) ↥(unitModule (A := A))) :
    ψAaux (R := R) (B := B) (A := A) (F := F) (unitModule (A := A))
      unitOne
      (Φtilde (R := R) (B := B) (A := A) (F := F)
        ↥(unitModule (A := A)) z) = z := by
  induction z using BalancedTensorProduct.induction_on with
  | tmul y a =>
      change BalancedTensorProduct.tmul R A ↥(F.obj (ModuleCat.of A A))
        ↥(unitModule (A := A))
        (Φtilde (R := R) (B := B) (A := A) (F := F)
          ↥(unitModule (A := A))
          (BalancedTensorProduct.tmul R A ↥(F.obj (ModuleCat.of A A))
            ↥(unitModule (A := A)) y a))
        unitOne =
        BalancedTensorProduct.tmul R A ↥(F.obj (ModuleCat.of A A))
          ↥(unitModule (A := A)) y a
      rw [Φtilde_unitModule_tmul]
      have hbal := BalancedTensorProduct.smul_tmul
        R A ↥(F.obj (ModuleCat.of A A)) ↥(unitModule (A := A))
        y (toA a) unitOne
      have hone : toA a • unitOne = a := by
        change toA a * (1 : A) = toA a
        rw [mul_one]
      rw [hone] at hbal
      exact hbal
  | add z w hz hw =>
      have hΦ : Φtilde (R := R) (B := B) (A := A) (F := F)
            ↥(unitModule (A := A)) (z + w) =
          Φtilde (R := R) (B := B) (A := A) (F := F)
            ↥(unitModule (A := A)) z +
          Φtilde (R := R) (B := B) (A := A) (F := F)
            ↥(unitModule (A := A)) w := map_add _ _ _
      rw [hΦ]
      let u : ↥(F.obj (ModuleCat.of A A)) :=
        Φtilde (R := R) (B := B) (A := A) (F := F) ↥(unitModule (A := A)) z
      let v : ↥(F.obj (ModuleCat.of A A)) :=
        Φtilde (R := R) (B := B) (A := A) (F := F) ↥(unitModule (A := A)) w
      change ψAaux (R := R) (B := B) (A := A) (F := F) (unitModule (A := A))
          unitOne (u + v) = z + w
      rw [map_add]
      change ψAaux (R := R) (B := B) (A := A) (F := F) (unitModule (A := A))
          unitOne (Φtilde (R := R) (B := B) (A := A) (F := F)
            ↥(unitModule (A := A)) z) +
        ψAaux (R := R) (B := B) (A := A) (F := F) (unitModule (A := A))
          unitOne (Φtilde (R := R) (B := B) (A := A) (F := F)
            ↥(unitModule (A := A)) w) = z + w
      rw [hz, hw]

/-- `Φ_A ∘ ψ_A = id` sur `(unitModule (A := A))`. -/
private lemma ψAaux_unitModule_right_inv
    (y : ↥(F.obj (ModuleCat.of A A))) :
    Φtilde (R := R) (B := B) (A := A) (F := F) ↥(unitModule (A := A))
      (ψAaux (R := R) (B := B) (A := A) (F := F) (unitModule (A := A))
        unitOne y) = y := by
  rw [Φtilde_ψAaux]
  have hlam : lambdaMLinear (R := R) (A := A) (M := ↥(unitModule (A := A)))
      unitOne = LinearMap.id := by
    apply LinearMap.ext
    intro x
    change x * toA unitOne = x
    change x * (1 : A) = x
    rw [mul_one]
  have hmap : ModuleCat.ofHom
      (lambdaMLinear (R := R) (A := A) (M := ↥(unitModule (A := A)))
        unitOne) =
      𝟙 (ModuleCat.of A A) := by
    rw [hlam]
    rfl
  have hy := congrArg
    (fun f : ModuleCat.of A A ⟶ ModuleCat.of A A =>
      (F.map f) y) hmap
  rw [F.map_id, CategoryTheory.id_apply] at hy
  exact hy

/-! ##### Étape 3.b du compte-rendu : `Φ_M` est un isomorphisme pour `M` libre
(.tex, l. 244-251)

L'étape 3.b traite le cas où `M` est un **module libre** `A^(I) = ⨁_{i ∈ I} A`, l'ensemble
`I` étant arbitraire — fini *ou infini*. Le raisonnement est celui du **carré naturel des
coproduits** :

```text
  ⨁_{i ∈ I} (F(A) ⊗_A A) ──────────⨁_{i ∈ I} Φ_A──────────▶ ⨁_{i ∈ I} F(A)
          │                                                        │
          ~│ (colim des ι)                                 ~│ (colim des ι)
          ▼                                                        ▼
  F(A) ⊗_A ⨁_{i ∈ I} A ──────────────Φ_{A^(I)}────────────▶ F(⨁_{i ∈ I} A)
```

La ligne du haut est la colimite du composé `freeDiagram I ⋙ tensoringP R B A ↥(F A)`, la ligne
du bas celle du composé `freeDiagram I ⋙ F`, où `freeDiagram I` est le diagramme constant de
shape `Discrete I` en `{}_A A`. Les deux flèches verticales sont les isomorphismes de
`preservesColimitIso` : le foncteur de tensorisation préserve les coproduits car il est adjoint
à gauche (`tensoringP_adj_homB`), et `F` par hypothèse (2) du théorème
(`PreservesArbitraryCoproducts`).

*Hypothèse utilisée.* Seule l'hypothèse **(2)** (`PreservesArbitraryCoproducts F`) est mobilisée
ici, pour la colonne droite du carré. Les hypothèses (1) et (3) ne sont pas nécessaires pour
cette sous-étape — contrairement à l'étape 3.c, qui utilise aussi la préservation des conoyaux
par `F` et par le foncteur tensoriel.

*Cette section est placée à l'intérieur de `Etape3a`* afin d'accéder à `ΦNatTrans`, `ψA`,
`ΦtildeA_comp_ψA` et `ψA_comp_ΦtildeA`, qui y sont déclarés.
-/

/-- Le diagramme constant `Discrete I → ModuleCat A` en `{}_A A`. Sa colimite est le module
libre `A^(I) = ⨁_{i ∈ I} A` du compte-rendu (.tex, l. 244). -/
private noncomputable def freeDiagram (I : Type u) : Discrete I ⥤ ModuleCat.{u} A :=
  (Functor.const (Discrete I)).obj (ModuleCat.of A A)

@[simp] private theorem freeDiagram_obj (I : Type u) (i : Discrete I) :
    (freeDiagram I).obj i = ModuleCat.of A A := rfl

/-- La transformation naturelle `Φ` transportée le long du diagramme constant `A^(I)`. -/
private noncomputable def freeNatTrans (I : Type u) :
    (freeDiagram I ⋙ tensoringP R B A ↥(F.obj (ModuleCat.of A A))) ⟶
      (freeDiagram I ⋙ F) where
  app i := (ΦNatTrans (R := R) (B := B) (A := A) (F := F)).app ((freeDiagram I).obj i)
  naturality := fun _ _ f =>
    (ΦNatTrans (R := R) (B := B) (A := A) (F := F)).naturality ((freeDiagram I).map f)

@[simp] private theorem freeNatTrans_app (I : Type u) (i : Discrete I) :
    (freeNatTrans I).app i =
      (ΦNatTrans (R := R) (B := B) (A := A) (F := F)).app (ModuleCat.of A A) := rfl

/-- **Étape 3.a** en formulation catégorique : `Φ_A` est un isomorphisme de `B`-modules à
gauche, de réciproque `ψ_A`. -/
private theorem ΦA_isIso :
    IsIso ((ΦNatTrans (R := R) (B := B) (A := A) (F := F)).app (ModuleCat.of A A)) := by
  let X : ModuleCat.{u} B :=
    (tensoringP R B A ↥(F.obj (ModuleCat.of A A))).obj (ModuleCat.of A A)
  let g : ↥(F.obj (ModuleCat.of A A)) →ₗ[B] ↥X :=
    ψAaux (R := R) (B := B) (A := A) (F := F) (unitModule (A := A))
      unitOne
  let inv : F.obj (ModuleCat.of A A) ⟶ X :=
    @ModuleCat.ofHom.{u, u} B (inferInstance : Ring B)
      ↥(F.obj (ModuleCat.of A A)) ↥X
      (F.obj (ModuleCat.of A A)).isAddCommGroup (F.obj (ModuleCat.of A A)).isModule
      X.isAddCommGroup X.isModule g
  refine ⟨inv, ?_, ?_⟩
  · apply ModuleCat.hom_ext
    apply LinearMap.ext
    intro z
    change g (Φtilde (R := R) (B := B) (A := A) (F := F)
      ↥(unitModule (A := A)) z) = z
    exact ψAaux_unitModule_left_inv z
  · apply ModuleCat.hom_ext
    apply LinearMap.ext
    intro y
    change Φtilde (R := R) (B := B) (A := A) (F := F)
      ↥(unitModule (A := A)) (g y) = y
    exact ψAaux_unitModule_right_inv y

/-- **Étape 3.b** (.tex, l. 244-251) : `Φ_{A^(I)}` est un isomorphisme pour tout module libre
`A^(I) = ⨁_{i ∈ I} A`, `I` arbitraire — fini *ou infini*.

Hors de l'étape 3.a, seule l'hypothèse (2) du théorème est utilisée : `F` préserve les coproduits
indexés par `I`. -/
theorem Φ_isIso_free (I : Type u) (hFcop : PreservesArbitraryCoproducts F) :
    IsIso ((ΦNatTrans (R := R) (B := B) (A := A) (F := F)).app
      (CategoryTheory.Limits.colimit (freeDiagram I))) := by
  -- les deux foncteurs préservent les coproduits indexés par `I`
  have hG₁ : CategoryTheory.Limits.PreservesColimitsOfShape (Discrete I)
      (tensoringP R B A ↥(F.obj (ModuleCat.of A A))) :=
    (tensoringP_adj_homB (R := R) (B := B) (A := A)
      (P := ↥(F.obj (ModuleCat.of A A)))).leftAdjoint_preservesColimits
      |>.preservesColimitsOfShape
  have hF' : CategoryTheory.Limits.PreservesColimitsOfShape (Discrete I) F := hFcop I
  -- `Φ` transportée le long du diagramme est composante par composante `Φ_A`, donc un isomorphisme
  have hα : IsIso (freeNatTrans (R := R) (B := B) (A := A) (F := F) I) := by
    rw [CategoryTheory.NatTrans.isIso_iff_isIso_app]
    intro i
    show IsIso ((ΦNatTrans (R := R) (B := B) (A := A) (F := F)).app (ModuleCat.of A A))
    exact ΦA_isIso
  -- donc la ligne du haut du carré, `colimMap`, est aussi un isomorphisme
  have hcol : IsIso (CategoryTheory.Limits.colimMap (freeNatTrans (R := R) (B := B) (A := A) (F := F) I)) :=
    CategoryTheory.Limits.isIso_colimMap (freeNatTrans (R := R) (B := B) (A := A) (F := F) I)
  -- le carré des coproduits commute (`.tex`, l. 246-249)
  have hsq : (CategoryTheory.preservesColimitIso
          (tensoringP R B A ↥(F.obj (ModuleCat.of A A))) (freeDiagram I)).inv ≫
        (ΦNatTrans (R := R) (B := B) (A := A) (F := F)).app
          (CategoryTheory.Limits.colimit (freeDiagram I)) =
      CategoryTheory.Limits.colimMap (freeNatTrans (R := R) (B := B) (A := A) (F := F) I) ≫
        (CategoryTheory.preservesColimitIso F (freeDiagram I)).inv := by
    refine CategoryTheory.Limits.colimit.hom_ext fun i => ?_
    rw [← Category.assoc, CategoryTheory.ι_preservesColimitIso_inv]
    rw [← Category.assoc, CategoryTheory.Limits.ι_colimMap, Category.assoc]
    rw [CategoryTheory.ι_preservesColimitIso_inv]
    exact (ΦNatTrans (R := R) (B := B) (A := A) (F := F)).naturality
      (CategoryTheory.Limits.colimit.ι (freeDiagram I) i)
  -- transitivité dans le carré : `Φ_{A^(I)}` est conjugué à `colimMap`, donc un isomorphisme
  have hmain : (ΦNatTrans (R := R) (B := B) (A := A) (F := F)).app
      (CategoryTheory.Limits.colimit (freeDiagram I)) =
      (CategoryTheory.preservesColimitIso
        (tensoringP R B A ↥(F.obj (ModuleCat.of A A))) (freeDiagram I)).hom ≫
        CategoryTheory.Limits.colimMap (freeNatTrans (R := R) (B := B) (A := A) (F := F) I) ≫
          (CategoryTheory.preservesColimitIso F (freeDiagram I)).inv := by
    have h1 := congrArg (fun f => (CategoryTheory.preservesColimitIso
      (tensoringP R B A ↥(F.obj (ModuleCat.of A A))) (freeDiagram I)).hom ≫ f) hsq
    rw [← Category.assoc, CategoryTheory.Iso.hom_inv_id, Category.id_comp] at h1
    exact h1
  rw [hmain]
  infer_instance

end Etape3a

/-! #### Étapes 3.b et 3.c : `P ⊗_A -` satisfait l'hypothèse (2) d'Eilenberg–Watts

Le théorème d'Eilenberg–Watts (`.tex`, l. 160-167) caractérise les `R`-foncteurs covariants
additifs naturellement isomorphes à un foncteur `P ⊗_A -` par l'hypothèse (2) :

> `F` est exact à droite et commute aux sommes directes quelconques.

Cette section vérifie que le foncteur construit dans `UnilateralTensorProduct.lean`,
`tensoringP R B A P`, satisfait **précisément** cette hypothèse — et ce d'un seul coup,
grâce à l'adjonction `tensoringP_adj_homB` de la section précédente :

* **étape 3.b** (`.tex`, l. 244) : `tensoringP R B A P` commute aux sommes directes
  quelconques — il préserve les colimites de forme `Discrete ι` pour tout `ι`
  (`tensoringP_preserves_coproducts`) ;
* **étape 3.c** (`.tex`, l. 257) : `tensoringP R B A P` est exact à droite — il préserve
  les colimites finies, donc les cokernels (`tensoringP_rightExact`).

La clé est que **un adjoint à gauche préserve toutes les colimites**
(`Adjunction.leftAdjoint_preservesColimits`, `Mathlib/CategoryTheory/Adjunction/Limits.lean`,
l. 84-92) : comme `tensoringP R B A P ⊣ homBFunctor`, les deux moitiés de (2) suivent
sans aucun calcul supplémentaire sur les modules présentés. -/

section Etape3b3c

variable {R : Type*} [CommRing R]
variable {B : Type u} [Ring B] [Algebra R B]
variable {A : Type u} [Ring A] [Algebra R A]
variable {P : Type u} [AddCommGroup P] [Module R P] [Module B P] [Module Aᵐᵒᵖ P]
  [Bimodule R B A P]

/-- **Étape 3.b** (`.tex`, l. 244) : `P ⊗_A -` commute aux sommes directes quelconques.

C'est la première moitié de l'hypothèse (2) du théorème d'Eilenberg–Watts
(`PreservesArbitraryCoproducts`, section `HypothesesEW`) : pour tout type `ι`, le foncteur
préserve les colimites de forme `Discrete ι`, c'est-à-dire les coproduits indexés par `ι` —
`ι` étant arbitraire, fini *ou infini*.

*Preuve.* `tensoringP R B A P` est adjoint à gauche de `homBFunctor`
(`tensoringP_adj_homB`), et un adjoint à gauche préserve toutes les colimites
(`Adjunction.leftAdjoint_preservesColimits`) : en particulier celles de forme `Discrete ι`. -/
theorem tensoringP_preserves_coproducts :
    PreservesArbitraryCoproducts (tensoringP R B A P) := by
  intro ι
  exact (tensoringP_adj_homB (R := R) (B := B) (A := A) (P := P)).leftAdjoint_preservesColimits
    |>.preservesColimitsOfShape

/-- **Étape 3.c** (`.tex`, l. 257) : `P ⊗_A -` est exact à droite.

C'est la deuxième moitié de l'hypothèse (2) (`IsRightExact`, section `HypothesesEW`) : le
foncteur préserve les colimites finies, donc en particulier les cokernels — l'énoncé dont
l'étape c du `.tex` a besoin pour écrire `F(M) = coker(F(A^(J)) → F(A^(I)))` à partir d'une
présentation `A^(J) → A^(I) → M → 0`.

*Preuve.* Même argument : adjoint à gauche ⇒ préservation de toutes les colimites, donc de
toutes les colimites finies. L'annotation `.{0, 0}` fixe les univers de *shape* : les
diagrammes finies vivent en `Type 0`, et
`PreservesColimitsOfSize.preservesFiniteColimits`
(`Mathlib/CategoryTheory/Limits/Preserves/Finite.lean`, l. 77-89) adapte ensuite les
univers. -/
theorem tensoringP_rightExact :
    IsRightExact (tensoringP R B A P) := by
  have h : CategoryTheory.Limits.PreservesColimitsOfSize.{0, 0} (tensoringP R B A P) :=
    (tensoringP_adj_homB (R := R) (B := B) (A := A) (P := P)).leftAdjoint_preservesColimits
  exact CategoryTheory.Limits.PreservesColimitsOfSize.preservesFiniteColimits _

end Etape3b3c

section Etape3c

variable {R : Type*} [CommRing R]
variable {B : Type u} [Ring B] [Algebra R B]
variable {A : Type u} [Ring A] [Algebra R A]
variable {F : ModuleCat.{u} A ⥤ ModuleCat.{u} B}

open CategoryTheory Limits

/-- Cocone on the constant diagram `freeDiagram I` describing a map out of the free module
`A^(I)`. -/
private noncomputable def freeCocone {I : Type u} {N : ModuleCat.{u} A}
    (f : I → ↥N) : Limits.Cocone (freeDiagram (A := A) I) where
  pt := N
  ι :=
    { app := fun j =>
        match j with
        | Discrete.mk i =>
          ModuleCat.ofHom (R := A)
            { toFun := fun a : A => a • f i
              map_add' := fun a b => add_smul a b (f i)
              map_smul' := fun a b => by
                change (a * b) • f i = a • b • f i
                exact (smul_smul a b (f i)).symm }
      naturality := by
        intro j j' g
        rcases j with ⟨i⟩
        rcases j' with ⟨i'⟩
        have h : i = i' := g.eq
        subst h
        simp }

/-- Canonical map out of the free module `A^(I)` sending generator `i` to `f i`. -/
private noncomputable def freeMap {I : Type u} {N : ModuleCat.{u} A} (f : I → ↥N) :
    Limits.colimit (freeDiagram (A := A) I) ⟶ N :=
  Limits.colimit.desc (freeDiagram (A := A) I) (freeCocone (A := A) f)

private noncomputable def colimGen {I : Type u} (i : I) :
    ↥(Limits.colimit (freeDiagram (A := A) I)) :=
  Limits.colimit.ι (freeDiagram (A := A) I) (Discrete.mk i)
    (show ↥((freeDiagram (A := A) I).obj (Discrete.mk i)) from (1 : A))

private lemma freeMap_gen {I : Type u} {N : ModuleCat.{u} A} (f : I → ↥N) (i : I) :
    freeMap (A := A) f (colimGen (A := A) i) = f i := by
  have hdesc : freeMap (A := A) f =
      Limits.colimit.desc (freeDiagram (A := A) I) (freeCocone (A := A) f) := rfl
  rw [hdesc]
  change (ConcreteCategory.hom
      (Limits.colimit.ι (freeDiagram (A := A) I) (Discrete.mk i) ≫
        Limits.colimit.desc (freeDiagram (A := A) I) (freeCocone (A := A) f)))
      (show ↥((freeDiagram (A := A) I).obj (Discrete.mk i)) from (1 : A)) = f i
  rw [Limits.colimit.ι_desc]
  change (1 : A) • f i = f i
  simp

private lemma freeMap_epi {I : Type u} {N : ModuleCat.{u} A} (f : I → ↥N)
    (hf : Function.Surjective f) : Epi (freeMap (A := A) f) := by
  rw [ModuleCat.epi_iff_surjective]
  intro n
  obtain ⟨i, rfl⟩ := hf n
  exact ⟨colimGen (A := A) i, freeMap_gen (A := A) f i⟩


private noncomputable def freePresentationMap (M : ModuleCat.{u} A) :
    Limits.colimit (freeDiagram (A := A) ↥M) ⟶ M :=
  freeMap (A := A) (fun m : ↥M => m)

private lemma freePresentationMap_epi (M : ModuleCat.{u} A) :
    Epi (freePresentationMap (A := A) M) :=
  freeMap_epi (A := A) (fun m : ↥M => m) (fun m => ⟨m, rfl⟩)

private noncomputable def kernelFreeMap (M : ModuleCat.{u} A) :
    Limits.colimit (freeDiagram (A := A)
      ↥(Limits.kernel (freePresentationMap (A := A) M))) ⟶
      Limits.kernel (freePresentationMap (A := A) M) :=
  freeMap (A := A) (fun k : ↥(Limits.kernel (freePresentationMap (A := A) M)) => k)

private lemma kernelFreeMap_epi (M : ModuleCat.{u} A) :
    Epi (kernelFreeMap (A := A) M) :=
  freeMap_epi (A := A)
    (fun k : ↥(Limits.kernel (freePresentationMap (A := A) M)) => k)
    (fun k => ⟨k, rfl⟩)

private noncomputable def freePresentationRel (M : ModuleCat.{u} A) :
    Limits.colimit (freeDiagram (A := A)
      ↥(Limits.kernel (freePresentationMap (A := A) M))) ⟶
      Limits.colimit (freeDiagram (A := A) ↥M) :=
  kernelFreeMap (A := A) M ≫ Limits.kernel.ι (freePresentationMap (A := A) M)

private lemma freePresentation_comp_eq_zero (M : ModuleCat.{u} A) :
    freePresentationRel (A := A) M ≫ freePresentationMap (A := A) M = 0 := by
  unfold freePresentationRel
  rw [Category.assoc, Limits.kernel.condition, comp_zero]

private noncomputable def freePresentation_cokernel (M : ModuleCat.{u} A) :
    IsColimit (CokernelCofork.ofπ (freePresentationMap (A := A) M)
      (freePresentation_comp_eq_zero (A := A) M)) := by
  let p := freePresentationMap (A := A) M
  let K := Limits.kernel p
  let κ : K ⟶ Limits.colimit (freeDiagram (A := A) ↥M) := Limits.kernel.ι p
  have hp_epi : Epi p := freePresentationMap_epi (A := A) M
  have hp : IsColimit (CokernelCofork.ofπ p (Limits.kernel.condition p)) :=
    Abelian.epiIsCokernelOfKernel (Fork.ofι (Limits.kernel.ι p) (Limits.kernel.condition p))
      (Limits.kernelIsKernel p)
  have hq : Epi (kernelFreeMap (A := A) M) := kernelFreeMap_epi (A := A) M
  have hcomp : freePresentationRel (A := A) M =
      kernelFreeMap (A := A) M ≫ κ := rfl
  exact isCokernelEpiComp (f := κ) hp (g := kernelFreeMap (A := A) M)
    (h := freePresentationRel (A := A) M) hcomp

/-- **Étape 3.c** (.tex, l. 253-264) : `Φ_M` est un isomorphisme pour tout `M` dès que
`F` commute aux coproduits et est exact à droite. -/
theorem Φ_isIso [Functor.Linear R F] [Functor.Additive F]
    (M : ModuleCat.{u} A)
    (hFcop : PreservesArbitraryCoproducts F)
    (hFexact : IsRightExact F) :
    IsIso ((ΦNatTrans (R := R) (B := B) (A := A) (F := F)).app M) := by
  let T : ModuleCat.{u} A ⥤ ModuleCat.{u} B :=
    tensoringP R B A ↥(F.obj (ModuleCat.of A A))
  let Φ : T ⟶ F := ΦNatTrans (R := R) (B := B) (A := A) (F := F)
  let Y := Limits.colimit (freeDiagram (A := A) ↥M)
  let p : Y ⟶ M := freePresentationMap (A := A) M
  let X := Limits.colimit (freeDiagram (A := A) ↥(Limits.kernel p))
  let u : X ⟶ Y := freePresentationRel (A := A) M
  let coker : CokernelCofork u :=
    CokernelCofork.ofπ p (freePresentation_comp_eq_zero (A := A) M)
  have hco : IsColimit coker := freePresentation_cokernel (A := A) M
  have hXiso : IsIso (Φ.app X) :=
    Φ_isIso_free (R := R) (B := B) (A := A) (F := F)
      ↥(Limits.kernel p) hFcop
  have hYiso : IsIso (Φ.app Y) :=
    Φ_isIso_free (R := R) (B := B) (A := A) (F := F) ↥M hFcop
  let eX : T.obj X ≅ F.obj X := asIso (Φ.app X)
  let eY : T.obj Y ≅ F.obj Y := asIso (Φ.app Y)
  have hFfin : PreservesFiniteColimits F := hFexact
  have hTright : IsRightExact T :=
    tensoringP_rightExact (R := R) (B := B) (A := A)
      (P := ↥(F.obj (ModuleCat.of A A)))
  have hTfin : PreservesFiniteColimits T := hTright
  have hFco : IsColimit (coker.map F) :=
    CokernelCofork.mapIsColimit coker hco F
  have hTco : IsColimit (coker.map T) :=
    CokernelCofork.mapIsColimit coker hco T
  -- Construction de l'inverse de `Φ_M` par la propriété universelle du conoyau.
  let k : F.obj Y ⟶ T.obj M := eY.inv ≫ T.map p
  have hnat_u : T.map u ≫ eY.hom = eX.hom ≫ F.map u := Φ.naturality u
  have hnat_p : T.map p ≫ Φ.app M = eY.hom ≫ F.map p := Φ.naturality p
  have hnatural_inv : F.map u ≫ eY.inv = eX.inv ≫ T.map u := by
    calc
      F.map u ≫ eY.inv
          = eX.inv ≫ eX.hom ≫ (F.map u ≫ eY.inv) := by simp
      _ = eX.inv ≫ (eX.hom ≫ F.map u) ≫ eY.inv := by simp [Category.assoc]
      _ = eX.inv ≫ (T.map u ≫ eY.hom) ≫ eY.inv := by rw [← hnat_u]
      _ = eX.inv ≫ T.map u := by simp
  have hk : F.map u ≫ k = 0 := by
    change F.map u ≫ (eY.inv ≫ T.map p) = 0
    rw [← Category.assoc, hnatural_inv]
    rw [Category.assoc, ← T.map_comp]
    have hup : u ≫ p = 0 := freePresentation_comp_eq_zero (A := A) M
    rw [hup]
    simp
  obtain ⟨δ, hδ⟩ := CokernelCofork.IsColimit.desc' hFco k hk
  change F.map p ≫ δ = k at hδ
  -- On montre que `δ` est un inverse de `Φ_M`.
  refine ⟨δ, ?_, ?_⟩
  · have hTepi : Epi (T.map p) := Cofork.IsColimit.epi hTco
    apply (cancel_epi (T.map p)).1
    calc
      T.map p ≫ (Φ.app M ≫ δ)
          = (T.map p ≫ Φ.app M) ≫ δ := by simp [Category.assoc]
      _ = (eY.hom ≫ F.map p) ≫ δ := by rw [hnat_p]
      _ = eY.hom ≫ (F.map p ≫ δ) := by simp [Category.assoc]
      _ = eY.hom ≫ k := by rw [hδ]
      _ = eY.hom ≫ eY.inv ≫ T.map p := by rfl
      _ = T.map p := by simp
      _ = T.map p ≫ 𝟙 (T.obj M) := by simp
  · have hFepi : Epi (F.map p) := Cofork.IsColimit.epi hFco
    apply (cancel_epi (F.map p)).1
    calc
      F.map p ≫ (δ ≫ Φ.app M)
          = (F.map p ≫ δ) ≫ Φ.app M := by simp [Category.assoc]
      _ = k ≫ Φ.app M := by rw [hδ]
      _ = eY.inv ≫ T.map p ≫ Φ.app M := by rfl
      _ = eY.inv ≫ (T.map p ≫ Φ.app M) := by rfl
      _ = eY.inv ≫ (eY.hom ≫ F.map p) := by rw [hnat_p]
      _ = F.map p := by simp
      _ = F.map p ≫ 𝟙 (F.obj M) := by simp

/-- **Étape 3** complète : sous l'hypothèse (2), la transformation naturelle `Φ` est un
isomorphisme naturel. C'est la conclusion du compte-rendu (`.tex`, l. 264). -/
theorem ΦNatTrans_isIso [Functor.Linear R F] [Functor.Additive F]
    (hFcop : PreservesArbitraryCoproducts F)
    (hFexact : IsRightExact F) :
    IsIso (ΦNatTrans (R := R) (B := B) (A := A) (F := F)) := by
  rw [CategoryTheory.NatTrans.isIso_iff_isIso_app]
  intro M
  exact Φ_isIso (R := R) (B := B) (A := A) (F := F) M hFcop hFexact

/-- **Isomorphisme naturel canonique d'Eilenberg–Watts** (`.tex`, l. 166) :
sous l'hypothèse (2), `F` est naturellement isomorphe au foncteur
`F(A) ⊗_A -`, le bimodule étant `P = F(A)`. -/
noncomputable def ΦNatIso [Functor.Linear R F] [Functor.Additive F]
    (hFcop : PreservesArbitraryCoproducts F)
    (hFexact : IsRightExact F) :
    tensoringP R B A ↥(F.obj (ModuleCat.of A A)) ≅ F :=
  @asIso _ _ _ _ (ΦNatTrans (R := R) (B := B) (A := A) (F := F))
    (ΦNatTrans_isIso (R := R) (B := B) (A := A) (F := F) hFcop hFexact)

/-- Direction (1) ⟹ (2) du théorème d'Eilenberg–Watts : si `F` est naturellement isomorphe
à un foncteur tensoriel `P ⊗_A -` pour un `(B,A)/R`-bimodule `P`, alors `F` commute aux
sommes directes quelconques. -/
theorem preservesArbitraryCoproducts_of_natIso
    {P : Type u} [AddCommGroup P] [Module R P] [Module B P] [Module Aᵐᵒᵖ P]
    [Bimodule R B A P]
    (e : F ≅ tensoringP R B A P) :
    PreservesArbitraryCoproducts F := by
  intro ι
  have hP : PreservesColimitsOfShape (Discrete ι) (tensoringP R B A P) :=
    tensoringP_preserves_coproducts (R := R) (B := B) (A := A) (P := P) ι
  exact preservesColimitsOfShape_of_natIso e.symm

/-- Direction (1) ⟹ (2) du théorème d'Eilenberg–Watts : si `F` est naturellement isomorphe
à un foncteur tensoriel `P ⊗_A -`, alors `F` est exact à droite. -/
theorem isRightExact_of_natIso
    {P : Type u} [AddCommGroup P] [Module R P] [Module B P] [Module Aᵐᵒᵖ P]
    [Bimodule R B A P]
    (e : F ≅ tensoringP R B A P) :
    IsRightExact F := by
  have hP : PreservesFiniteColimits (tensoringP R B A P) :=
    tensoringP_rightExact (R := R) (B := B) (A := A) (P := P)
  exact preservesFiniteColimits_of_natIso e.symm

/-- Témoin de la condition (1) du théorème d'Eilenberg–Watts : `F` est naturellement
isomorphe à `P ⊗_A -` pour un certain `(B,A)/R`-bimodule `P`. -/
structure TensorRepresentation (F : ModuleCat.{u} A ⥤ ModuleCat.{u} B) where
  carrier : Type u
  [addCommGroup : AddCommGroup carrier]
  [moduleR : Module R carrier]
  [moduleB : Module B carrier]
  [moduleA : Module Aᵐᵒᵖ carrier]
  [bimodule : Bimodule R B A carrier]
  iso : tensoringP R B A carrier ≅ F

/-- **Théorème d'Eilenberg–Watts (cas covariant)** (`.tex`, l. 160–167) : pour un `R`-foncteur
covariant additif `F : A𝐌𝐨𝐝 → B𝐌𝐨𝐝`, les assertions « `F` est naturellement isomorphe à
`P ⊗_A -` pour un `(B,A)/R`-bimodule `P` » et « `F` est exact à droite et commute aux sommes
directes quelconques » sont équivalentes. -/
theorem eilenbergWatts_iff [Functor.Linear R F] [Functor.Additive F] :
    Nonempty (TensorRepresentation (R := R) (B := B) (A := A) F) ↔
      PreservesArbitraryCoproducts F ∧ IsRightExact F := by
  constructor
  · rintro ⟨d⟩
    let : AddCommGroup d.carrier := d.addCommGroup
    let : Module R d.carrier := d.moduleR
    let : Module B d.carrier := d.moduleB
    let : Module Aᵐᵒᵖ d.carrier := d.moduleA
    let : Bimodule R B A d.carrier := d.bimodule
    exact ⟨preservesArbitraryCoproducts_of_natIso d.iso.symm,
      isRightExact_of_natIso d.iso.symm⟩
  · rintro ⟨hFcop, hFexact⟩
    exact ⟨{ carrier := ↥(F.obj (ModuleCat.of A A))
             iso := ΦNatIso (R := R) (B := B) (A := A) (F := F) hFcop hFexact }⟩

/-- Forme canonique du théorème d'Eilenberg–Watts : sous l'hypothèse (2), on peut prendre
`P = F(A)` et l'isomorphisme naturel est `Φ`. -/
theorem eilenbergWatts_canonical [Functor.Linear R F] [Functor.Additive F]
    (hFcop : PreservesArbitraryCoproducts F)
    (hFexact : IsRightExact F) :
    Nonempty (tensoringP R B A ↥(F.obj (ModuleCat.of A A)) ≅ F) :=
  ⟨ΦNatIso (R := R) (B := B) (A := A) (F := F) hFcop hFexact⟩
end Etape3c
