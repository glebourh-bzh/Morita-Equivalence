import Mathlib

open CategoryTheory MulOpposite
open scoped ModuleCat.Algebra

universe u

set_option linter.unusedSectionVars false

/-!
# Spike — briques validées pour l'équivalence de Morita (Eilenberg–Watts)

Ce fichier compile sans erreur ni `sorry` sur `leanprover/lean4:v4.37.0-rc2` + Mathlib.
Il valide les quatre briques qui bloquaient la feuille de route :

1. `Module Rᵐᵒⁱ M` pour `R` commutatif — **n'existe pas dans Mathlib**, construite ici
   par transport le long de `unop : Rᵐᵒⁱ →+* R` ;
2. `rightMul a : A →ₗ[A] A` (multiplication à droite) — `add_mul` et `mul_assoc` ;
3. l'action de `B` sur `F(A)` — **gratuite** (instance `Module B ↥X` pour `X : ModuleCat B`) ;
4. la Prop. 2.1 (compatibilité des deux actions) — **démontrée**, via la B-linéarité de
   `F.map f` (champ `ModuleCat.Hom.hom'` + `LinearMap.map_smulₛₗ`).

À noter : `Functor.Linear R F` n'entraîne **pas** `Functor.Additive F` dans cette version ;
l'additivité doit être une hypothèse explicite.
-/

/-! ### 1. Multiplication à droite -/

variable (A : Type u) [Ring A]

/-- Multiplication à droite par `a` : endomorphisme du `A`-module à gauche `_A A`. -/
def rightMul (a : A) : A →ₗ[A] A where
  toFun := fun x => x * a
  map_add' := fun _ _ => add_mul _ _ _
  map_smul' := fun _ _ => mul_assoc _ _ _

/-! ### 2. `Module Rᵐᵒⁱ M` par transport le long de `unop` -/

section OppModule
variable (R : Type*) [CommRing R]
variable (M : Type u) [AddCommGroup M] [Module R M]

/-- `unop : Rᵐᵒⁱ →+* R`, qui est un isomorphisme car `R` est commutatif. -/
def unopRingHom : MulOpposite R →+* R where
  toFun := MulOpposite.unop
  map_one' := rfl
  map_mul' := fun _ _ => by rw [MulOpposite.unop_mul, mul_comm]
  map_zero' := rfl
  map_add' := fun _ _ => rfl

instance (priority := 100) oppModule : Module (MulOpposite R) M :=
  Module.compHom M (unopRingHom R)

#check (inferInstance : Module (MulOpposite R) M)
end OppModule

/-! ### 3–4. Le foncteur `F`, l'action à gauche de `A`, et la Prop. 2.1 -/

section MoritaContext
variable {R : Type*} [CommRing R]
variable {A : Type u} [Ring A] [Algebra R A]
variable {B : Type u} [Ring B] [Algebra R B]
variable {F : ModuleCat.{u} A ⥤ ModuleCat.{u} B}
variable [Functor.Linear R F] [Functor.Additive F]

/-- `y · a := F(ρ_a)(y)` : action à gauche de `A` sur `F(A)`. -/
def rightAction (y : ↥(F.obj (ModuleCat.of A A))) (a : A) :
    ↥(F.obj (ModuleCat.of A A)) :=
  F.map (ModuleCat.ofHom (rightMul A a)) y

-- L'action de `B` sur `F(A)` est disponible sans hypothèse supplémentaire.
#check (inferInstance : Module B ↥(F.obj (ModuleCat.of A A)))

/-- **Prop. 2.1** : les deux actions de `F(A)` commutent.

`F.map f` est un morphisme de `ModuleCat B`, donc `B`-linéaire ; c'est exactement
`b • (y · a) = (b • y) · a`. -/
theorem rightAction_smul (b : B) (y : ↥(F.obj (ModuleCat.of A A))) (a : A) :
    b • rightAction y a = rightAction (b • y) a :=
  (LinearMap.map_smulₛₗ
    (ModuleCat.Hom.hom' (F.map (ModuleCat.ofHom (rightMul A a)))) b y).symm

end MoritaContext