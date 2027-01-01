/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/

import Mathlib.RingTheory.Morita.Basic
import Mathlib.CategoryTheory.Preadditive.AdditiveFunctor
import Moritaéquivalence.Basic

/-!
# `R`-foncteurs et `R`-équivalences de catégories (§1.1 du document)

Le §1.1 de `Morita_gauche.tex` définit deux notions :

* un foncteur `F : A-𝔐𝔬𝔡 → B-𝔐𝔬𝔡` est un **`R`-foncteur** si les morphismes
  `f_{X,Y} : Hom_A(X,Y) → Hom_B(F(X), F(Y))` sont `R`-linéaires ;
* une **`R`-équivalence** est un `R`-foncteur qui est de plus une équivalence de catégories.

Dans Mathlib, la `R`-linéarité complète d'un foncteur est scindée en deux classes :

* `CategoryTheory.Functor.Additive F` (compatibilité avec la somme `F(u + v) = F(u) + F(v)`) ;
* `CategoryTheory.Functor.Linear R F` (compatibilité avec l'action scalaire `F(r • u) = r • F(u)`).

La conjonction `F.Additive ∧ Functor.Linear R F` traduit exactement la `R`-linéarité des
applications `Hom_A(X,Y) → Hom_B(F(X), F(Y))`. Pour une équivalence de catégories, l'additivité
est automatiquement déduite par Mathlib, assurant la correspondance exacte avec
`CategoryTheory.MoritaEquivalence R A B`.

**Convention (modules à gauche).** Dans Mathlib, `ModuleCat A` est la catégorie des `A`-modules
**à gauche** (la classe `Module A M` encode une action à gauche de `A`) ; les `A`-modules à droite
se codent par les modules à gauche sur l'anneau opposé, c'est-à-dire les objets de `ModuleCat Aᵐᵒᵖ`.
Ce fichier — comme toute la formalisation (`Bimodule R A B M` : action à gauche sur `A`, à droite
sur `B` via `Bᵐᵒᵖ` ; produits tensoriels balancés de `BalancedTensorProduct.lean`) — travaille
donc avec les catégories de modules **à gauche**, notées `A-𝔐𝔬𝔡` dans `Morita_gauche.tex`.

**Point technique.** La `R`-structure de `ModuleCat A` (c'est-à-dire l'instance
`CategoryTheory.Linear R (ModuleCat A)`) est déclarée en Mathlib comme une instance
`scoped` (`Mathlib/Algebra/Category/ModuleCat/Basic.lean`, `instLinear`, sous
`open scoped ModuleCat.Algebra`). Sans `open scoped ModuleCat.Algebra`, la résolution
d'instances échoue et `Functor.Linear R F` n'est pas même énonçable. C'est la raison
de la ligne `open scoped` ci-dessous.
-/

open CategoryTheory
open scoped ModuleCat.Algebra

set_option linter.style.show false

universe u

section RFoncteur
/-! ### `R`-foncteurs -/

variable (R : Type*) [CommRing R]
variable {A B : Type u} [Ring A] [Algebra R A] [Ring B] [Algebra R B]

/-- **§1.1.** Un foncteur `F` de `A-𝔐𝔬𝔡` vers `B-𝔐𝔬𝔡` est un **`R`-foncteur** si les
morphismes `Hom_A(X,Y) → Hom_B(F(X), F(Y))` sont `R`-linéaires, c'est-à-dire compatibles
avec la somme (`F.Additive`) et avec la multiplication par un scalaire (`Functor.Linear R F`). -/
def IsRFoncteur (F : ModuleCat.{u} A ⥤ ModuleCat.{u} B) : Prop :=
  F.Additive ∧ Functor.Linear R F

/-- Le foncteur identité est un `R`-foncteur. -/
theorem isRFoncteur_id : IsRFoncteur R (𝟭 (ModuleCat.{u} A)) :=
  ⟨inferInstance, inferInstance⟩

/-- Le composé de deux `R`-foncteurs est un `R`-foncteur. -/
theorem isRFoncteur_comp {C : Type u} [Ring C] [Algebra R C]
    (F : ModuleCat.{u} A ⥤ ModuleCat.{u} B) (G : ModuleCat.{u} B ⥤ ModuleCat.{u} C)
    (hF : IsRFoncteur R F) (hG : IsRFoncteur R G) :
    IsRFoncteur R (F ⋙ G) := by
  have := hF.1
  have := hG.1
  have := hF.2
  have := hG.2
  exact ⟨inferInstance, inferInstance⟩

/-- Un foncteur **additif** est un `R`-foncteur si et seulement si
`F.map (r • 𝟙 X) = r • 𝟙 (F.obj X)` pour tout objet `X` et tout scalaire `r`. -/
theorem isRFoncteur_iff_map_id (F : ModuleCat.{u} A ⥤ ModuleCat.{u} B) [F.Additive] :
    IsRFoncteur R F ↔ ∀ (X : ModuleCat.{u} A) (r : R),
      F.map (r • 𝟙 X) = r • 𝟙 (F.obj X) := by
  constructor
  · intro h
    exact (Functor.linear_iff R F).mp h.2
  · intro h
    exact ⟨inferInstance, (Functor.linear_iff R F).mpr h⟩

end RFoncteur

section REquivalence
/-! ### `R`-équivalences de catégories -/

variable (R : Type*) [CommRing R]
variable {A B : Type u} [Ring A] [Algebra R A] [Ring B] [Algebra R B]

/-- **§1.2.** `A` et `B` sont `R`-Morita-équivalentes si et seulement s'il existe une
**`R`-équivalence** de catégories entre `A-𝔐𝔬𝔡` et `B-𝔐𝔬𝔡`, c'est-à-dire un
`R`-foncteur qui est une équivalence de catégories.

C'est le théorème-pont entre la définition du document (§1.1 + §1.2) et l'objet
`IsMoritaEquivalent` de Mathlib : le membre de droite est la traduction littérale de
« les catégories `A-𝔐𝔬𝔡` et `B-𝔐𝔬𝔡` sont `R`-équivalentes ». -/
theorem morita_iff_exists_REquivalence :
    (A ⊩[R] B) ↔
      ∃ (e : ModuleCat.{u} A ≌ ModuleCat.{u} B), IsRFoncteur R e.functor := by
  constructor
  · rintro ⟨⟨h⟩⟩
    exact ⟨h.eqv, ⟨inferInstance, h.linear⟩⟩
  · rintro ⟨e, he⟩
    exact ⟨⟨{ eqv := e, linear := he.2 }⟩⟩

/-- Dans une `R`-équivalence, le foncteur direct est un `R`-foncteur. -/
theorem isRFoncteur_of_morita (h : MoritaEquivalence R A B) :
    IsRFoncteur R h.eqv.functor :=
  ⟨inferInstance, h.linear⟩

/-- Le foncteur inverse d'une `R`-équivalence est aussi un `R`-foncteur : la
`R`-linéarité se transporte par équivalence. -/
theorem isRFoncteur_inverse_of_morita (h : MoritaEquivalence R A B) :
    IsRFoncteur R h.eqv.inverse :=
  ⟨inferInstance, h.eqv.inverseLinear R⟩

/-- La réciproque d'une `R`-équivalence est une `R`-équivalence : les `R`-Morita-équivalences
forment une relation d'équivalence. -/
theorem morita_symm' (h : A ⊩[R] B) : B ⊩[R] A :=
  .symm R h

end REquivalence
