/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/

import Mathlib.Tactic.NoncommRing
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Moritaéquivalence.Basic

/-!
# Décomposition de Pierce (§1.4.2 du document)

Soit `e` un idempotent d'un anneau `M`. La décomposition de Pierce écrit tout élément `x` de
`M` comme somme de quatre composantes :

```
x = e·x·e + e·x·(1-e) + (1-e)·x·e + (1-e)·x·(1-e)
```

C'est le cœur du foncteur « décomposition de Pierce » `𝔓` du théorème 1.4.2 :

```
𝔓(A, e) = (eAe, (1-e)A(1-e), eA(1-e), (1-e)Ae, u, v)
```

Les quatre prédicats `Pierce.eAe`, `Pierce.eA1e`, `Pierce.A1eA`, `Pierce.A1eA1` caractérisent
les quatre composantes. La condition « `AeA = A` » des algèbres de Morita (§1.4.3) est traduite
par `Pierce.IsFull`.

**Note sur `Ideal.span`.** Dans Mathlib, `Ideal R` pour `R` non commutatif est un idéal *à
gauche* (`Submodule R R`) : l'idempotence bilatère n'est pas automatique (classe
`Ideal.IsTwoSided`, sans instance générale). `Ideal.span {e}` est donc l'idéal *gauche* `M·e`,
ce qui n'est pas `AeA`. C'est la raison pour laquelle `IsFull` est défini via
`AddSubmonoid.closure`, qui encode exactement l'idéal bilatère engendré par `e`.
-/

universe u

namespace Pierce

variable {M : Type u} [Ring M]

/-! ### Les quatre composantes -/

/-- `eAe e x` : `x` appartient à la composante `eMe` de la décomposition de Pierce, c'est-à-dire
`e * x * e = x`. -/
def eAe (e x : M) : Prop := e * x * e = x

/-- `eA1e e x` : `x` appartient à la composante `eM(1-e)`, c'est-à-dire `e * x * (1-e) = x`. -/
def eA1e (e x : M) : Prop := e * x * (1 - e) = x

/-- `A1eA e x` : `x` appartient à la composante `(1-e)Me`, c'est-à-dire `(1-e) * x * e = x`. -/
def A1eA (e x : M) : Prop := (1 - e) * x * e = x

/-- `A1eA1 e x` : `x` appartient à la composante `(1-e)M(1-e)`, c'est-à-dire
`(1-e) * x * (1-e) = x`. -/
def A1eA1 (e x : M) : Prop := (1 - e) * x * (1 - e) = x

/-! ### Décomposition de Pierce -/

/-- L'opposé d'un idempotent est idempotent : si `e * e = e` alors `(1-e) * (1-e) = 1-e`. -/
theorem oneSubE_idem (e : M) (he : e * e = e) : (1 - e) * (1 - e) = 1 - e := by
  rw [mul_sub, sub_mul, one_mul, sub_mul, one_mul, he, mul_one]
  abel

/-- **Décomposition de Pierce** : tout élément `x` d'un anneau est la somme de ses quatre
composantes relatives à l'idempotent `e`. -/
theorem decomposition (e x : M) :
    e * x * e + e * x * (1 - e) + (1 - e) * x * e + (1 - e) * x * (1 - e) = x := by
  noncomm_ring

/-! ### Règles de fermeture -/

/-- Si `L` est idempotent et `L * z * R = z`, alors `L * z = z`. -/
theorem left_of {L z R : M} (hLL : L * L = L) (h : L * z * R = z) : L * z = z := by
  calc L * z = L * (L * z * R) := by rw [h]
    _ = (L * L) * z * R := by rw [← mul_assoc, ← mul_assoc]
    _ = L * z * R := by rw [hLL]
    _ = z := h

/-- Si `R` est idempotent et `L * z * R = z`, alors `z * R = z`. -/
theorem right_of {L z R : M} (hRR : R * R = R) (h : L * z * R = z) : z * R = z := by
  calc z * R = (L * z * R) * R := by rw [h]
    _ = L * z * (R * R) := by rw [mul_assoc]
    _ = L * z * R := by rw [hRR]
    _ = z := h

/-- **Règle de fermeture générique** : si `L` et `R` sont idempotents et si `x` et `y` sont
stables par `z ↦ L * z * R`, alors il en est de même de leur produit. C'est la forme unifiée des
quatre règles de fermeture de la décomposition de Pierce. -/
theorem mul_of {L R x y : M} (hLL : L * L = L) (hRR : R * R = R)
    (hx : L * x * R = x) (hy : L * y * R = y) : L * (x * y) * R = x * y := by
  calc L * (x * y) * R = L * (x * (y * R)) := by simp only [mul_assoc]
    _ = (L * x) * (y * R) := by rw [← mul_assoc]
    _ = x * (y * R) := by rw [left_of hLL hx]
    _ = x * y := by rw [right_of hRR hy]

/-- La composante `eMe` est stable par produit : c'est un sous-anneau de `M` d'unité `e`
(§1.1 du document). -/
theorem mul_eAe (e : M) (he : e * e = e) {x y : M}
    (hx : eAe e x) (hy : eAe e y) : eAe e (x * y) :=
  mul_of he he hx hy

/-- **Règle de fermeture croisée** (`u` et `v` du théorème 1.4.2).

Si `x` est stable par `z ↦ L * z * R` et `y` par `z ↦ S * z * T`, avec `L` et `T` idempotents,
alors `x * y` est stable par `z ↦ L * z * T`. Les deux cas d'application sont :
* `L = e`, `R = 1-e`, `S = 1-e`, `T = e` : `eM(1-e) · (1-e)Me ⊆ eMe` (l'application `u`);
* `L = 1-e`, `R = e`, `S = e`, `T = 1-e` : `(1-e)Me · eM(1-e) ⊆ (1-e)M(1-e)` (l'application `v`). -/
theorem mul_cross {L R S T x y : M} (hLL : L * L = L) (hTT : T * T = T)
    (hx : L * x * R = x) (hy : S * y * T = y) : L * (x * y) * T = x * y := by
  calc L * (x * y) * T = L * (x * (y * T)) := by simp only [mul_assoc]
    _ = (L * x) * (y * T) := by rw [← mul_assoc]
    _ = x * (y * T) := by rw [left_of hLL hx]
    _ = x * y := by rw [right_of hTT hy]

/-- **Application `u` du théorème 1.4.2** : `eM(1-e) · (1-e)Me ⊆ eMe`. -/
theorem mul_eA1e_A1eA (e : M) (he : e * e = e) {x y : M}
    (hx : eA1e e x) (hy : A1eA e y) : eAe e (x * y) :=
  mul_cross he he hx hy

/-- **Application `v` du théorème 1.4.2** : `(1-e)Me · eM(1-e) ⊆ (1-e)M(1-e)`. -/
theorem mul_A1eA_eA1e (e : M) (he : e * e = e) {x y : M}
    (hx : A1eA e x) (hy : eA1e e y) : A1eA1 e (x * y) :=
  mul_cross (oneSubE_idem e he) (oneSubE_idem e he) hx hy

/-- La composante `(1-e)M(1-e)` est stable par produit : c'est un anneau d'unité `1-e`. -/
theorem mul_A1eA1 (e : M) (he : e * e = e) {x y : M}
    (hx : A1eA1 e x) (hy : A1eA1 e y) : A1eA1 e (x * y) :=
  mul_of (oneSubE_idem e he) (oneSubE_idem e he) hx hy
/-! ### `AeA = A` : la condition d'algèbre de Morita (§1.4.3) -/

/-- **`AeA = A`** : `1` appartient à la fermeture additive des produits `a * e * b`.

C'est la traduction fidèle de la condition « `AeA = A` » de la définition 1.4.3 des algèbres de
Morita. On utilise `AddSubmonoid.closure` plutôt que `Ideal.span` : dans Mathlib un `Ideal` d'un
anneau non commutatif est un idéal *à gauche*, alors que `AeA` est l'idéal *bilatère* engendré
par `e`. -/
def IsFull (e : M) : Prop :=
  (1 : M) ∈ AddSubmonoid.closure {x | ∃ a b : M, x = a * e * b}

/-- Construire `IsFull e` à partir d'une décomposition de `1` en deux produits `a * e * b`.

C'est la forme utilisée par le théorème 1.4.3 : `1 = e·1·e + a·e·b`. -/
theorem IsFull.of_two (e a₁ b₁ a₂ b₂ : M) (h : a₁ * e * b₁ + a₂ * e * b₂ = 1) : IsFull e := by
  rw [IsFull, ← h]
  exact AddSubmonoid.add_mem _
    (AddSubmonoid.subset_closure ⟨a₁, b₁, rfl⟩)
    (AddSubmonoid.subset_closure ⟨a₂, b₂, rfl⟩)

/-- Construire `IsFull e` à partir d'une famille finie de produits `a * e * b` sommant à `1`. -/
theorem IsFull.of_sum (e : M) {s : Finset (M × M)}
    (h : ∑ x ∈ s, x.1 * e * x.2 = 1) : IsFull e := by
  rw [IsFull, ← h]
  refine AddSubmonoid.sum_mem (AddSubmonoid.closure {x | ∃ a b : M, x = a * e * b}) ?_
  intro x _
  exact AddSubmonoid.subset_closure ⟨x.1, x.2, rfl⟩

/-- **Pont liste → `IsFull`** (surjectivité « somme finie de produits »).

`Pierce.surj_u` / `surj_v` et les hypothèses `f_surj` / `g_surj` d'`EquivalenceContext` donnent
des *listes* `l` de couples `(a, b)` avec `Σ (aᵢ * e * bᵢ) = 1`. Ce lemme en déduit `IsFull e`,
par induction sur la liste (le cas nil utilise `0 ∈ closure`, le cas cons `add_mem`). -/
theorem IsFull.of_list (e : M) {l : List (M × M)}
    (h : (l.map fun p => p.1 * e * p.2).sum = 1) : IsFull e := by
  have key : ∀ k : List (M × M), (k.map fun p => p.1 * e * p.2).sum ∈
      AddSubmonoid.closure {x | ∃ a b : M, x = a * e * b} := by
    intro k
    induction k with
    | nil => exact AddSubmonoid.zero_mem _
    | cons x xs ih =>
        rw [List.map_cons, List.sum_cons]
        exact AddSubmonoid.add_mem _
          (AddSubmonoid.subset_closure ⟨x.1, x.2, rfl⟩) ih
  rw [IsFull, ← h]
  exact key l

end Pierce
