import Mathlib

open CategoryTheory MulOpposite
open scoped ModuleCat.Algebra

universe u v w

set_option linter.unusedSectionVars false

-- ### C1 : `rightMul` est bien A-linéaire (à gauche)
variable (A : Type u) [Ring A]

def rightMul (a : A) : A →ₗ[A] A where
  toFun := fun x => x * a
  map_add' := fun _ _ => add_mul _ _ _
  map_smul' := fun _ _ => mul_assoc _ _ _

-- ### C2 : `Module Rᵐᵒⁱ M` par transport le long de `unop`
section C2
variable (R : Type*) [CommRing R]
variable (M : Type w) [AddCommGroup M] [Module R M]

def unopRingHom' : MulOpposite R →+* R where
  toFun := MulOpposite.unop
  map_one' := rfl
  map_mul' := fun _ _ => by rw [MulOpposite.unop_mul, mul_comm]
  map_zero' := rfl
  map_add' := fun _ _ => rfl

instance (priority := 100) myOppModule : Module (MulOpposite R) M :=
  Module.compHom M (unopRingHom' R)

#check (inferInstance : Module (MulOpposite R) M)
end C2

-- ### C3 : le foncteur, et la Prop. 2.1
section C3
variable (R : Type*) [CommRing R]
variable (A : Type u) [Ring A] [Algebra R A]
variable (B : Type u) [Ring B] [Algebra R B]
variable (F : ModuleCat.{u} A ⥤ ModuleCat.{u} B)
variable [Functor.Linear R F] [Functor.Additive F]

/-- `y · a := F(ρ_a)(y)` : action à gauche de `A` sur `F(A)`. -/
def rightAction (y : ↥(F.obj (ModuleCat.of A A))) (a : A) :
    ↥(F.obj (ModuleCat.of A A)) :=
  F.map (ModuleCat.ofHom (rightMul A a)) y

-- L'action de B est-elle accessible comme un Endomorphisme additif de F(A) ?
#check (inferInstance : Module B ↥(F.obj (ModuleCat.of A A)))

example (b : B) (y : ↥(F.obj (ModuleCat.of A A))) (a : A) :
    b • rightAction R A B F y a = rightAction R A B F (b • y) a := by
  sorry
end C3