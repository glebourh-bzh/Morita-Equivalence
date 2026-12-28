/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/

import Mathlib.Algebra.Algebra.Subalgebra.Lattice

/-!
# Le centre d'une `R`-algèbre (§2 de `Morita_gauche.tex`)

Le §2 du document construit un isomorphisme **canonique** `Φ : Z(A) ≃ Z(B)` entre les
centres de deux algèbres Morita-équivalentes (théorème 2.2.1), puis en déduit le
corollaire 2.3.1 : *deux `R`-algèbres commutatives Morita-équivalentes sont
`R`-isomorphes*.

La clé de ce corollaire est le fait qu'une algèbre **commutative** a pour centre tout
l'anneau : `Z(A) = A`. Le lemme `algebra_center_eq_top_iff` ci-dessous en donne le
caractère équivalent exact, valable pour une `R`-algèbre non nécessairement commutative.

**Statut du §2.** Le théorème 2.2.1 (isomorphisme canonique `Φ`) et le sens réciproque
du corollaire 2.3.1 ne sont **pas** formalisés : ils exigent la théorie des bimodules
projectifs de type fini (théorème 1.3.3 du document), cf. `COUVERTURE.md`. Ce fichier
ne fournit que la brique élémentaire sur le centre.
-/

variable (R : Type*) [CommRing R]

/-- **§2 (brique).** Le centre d'une `R`-algèbre `A` est égal à `⊤` si et seulement si
`A` est commutative.

C'est le caractère équivalent de `Subalgebra.center_eq_top` (qui n'exige `CommSemiring A`)
dans le cas général d'une algèbre non commutative : il montre que « `Z(A) = A` » et
« `A` est commutative » sont équivalents, ce qui est précisément le pas manquant pour
transformer l'isomorphisme canonique `Φ : Z(A) ≃ Z(B)` du théorème 2.2.1 en un
isomorphisme `A ≃ B` quand `A` et `B` sont commutatives (corollaire 2.3.1). -/
theorem algebra_center_eq_top_iff {A : Type*} [Ring A] [Algebra R A] :
    Subalgebra.center R A = ⊤ ↔ ∀ x y : A, x * y = y * x := by
  constructor
  · -- Si `Z(A) = ⊤`, tout élément de `A` est central, donc commute avec tout.
    intro h x y
    have hx : x ∈ (Subalgebra.center R A : Set A) := by
      rw [h]; exact Set.mem_univ x
    exact ((Subalgebra.mem_center_iff (a := x)).mp hx y).symm
  · -- Si `A` est commutative, chaque élément est central, donc `Z(A) = ⊤`.
    intro h
    ext x
    rw [Subalgebra.mem_center_iff]
    exact ⟨fun _ => trivial, fun _ b => (h x b).symm⟩

/-- Une `R`-algèbre commutative a pour centre tout l'anneau (`Subalgebra.center_eq_top`).

Cas particulier du corollaire 2.3.1 : si `A` et `B` sont des `R`-algèbres commutatives
et `Φ : Z(A) ≃ Z(B)` (théorème 2.2.1), alors `Φ` identifie `A` à `B`. -/
theorem algebra_center_eq_top {A : Type*} [CommSemiring A] [Algebra R A] :
    Subalgebra.center R A = ⊤ :=
  Subalgebra.center_eq_top R A

/-- Forme « `Z(A) = A` » du lemme précédent, sous la seule hypothèse
`IsMulCommutative A`. -/
theorem algebra_center_eq_top_of_mul_comm {A : Type*} [Ring A] [Algebra R A]
    [IsMulCommutative A] :
    Subalgebra.center R A = ⊤ := by
  rw [algebra_center_eq_top_iff]
  exact isMulCommutative_iff.mp inferInstance
