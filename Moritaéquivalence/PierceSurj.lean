/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/
import Mathlib.Tactic.NoncommRing
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Group.Submonoid.Membership
import Moritaéquivalence.Pierce

/-!
# Surjectivité des morphismes `u` et `v` (théorèmes 1.4.3 et 1.4.4 du document)

Le théorème 1.4.3 du document (l. 424-436) s'appuie sur deux égalités :

```
eM(1-e) · (1-e)Me = eMe        et        (1-e)Me · eM(1-e) = (1-e)M(1-e)
```

et en déduit que les morphismes produits

```
u : eM(1-e) ⊗_{(1-e)M(1-e)} (1-e)Me  →  eMe
v : (1-e)Me ⊗_{eM(1-e)} eM(1-e)      →  (1-e)M(1-e)
```

sont **surjectifs**, d'où (théorème 1.3.2) leur fait d'isomorphismes.

## Traduction formelle

Un élément du tenseur `X ⊗_R Y` est une **somme finie** d'éléments décomposables `x ⊗ y` ;
son image par `u` vaut `Σ xᵢ * yᵢ`. La surjectivité de `u` s'écrit donc :

> tout `z ∈ eMe` est de la forme `Σᵢ xᵢ * yᵢ` avec `xᵢ ∈ eM(1-e)` et `yᵢ ∈ (1-e)Me`.

C'est `Pierce.surj_u`. Le lemme `Pierce.IsFull.exists_list` fournit la décomposition de `1`
en somme finie `Σ aᵢ * e * bᵢ` exigée par `IsFull e`, sous forme exploitable par induction.

## Le calcul sous-jacent

Pour `z` avec `e * z * e = z` et `1 = Σ aᵢ * (1-e) * bᵢ` (c'est-à-dire `IsFull (1-e)`) :

```
z = e * z * e = e * z * (Σ aᵢ * (1-e) * bᵢ) * e = Σ (e * z * aᵢ * (1-e)) * ((1-e) * bᵢ * e)
```

et symétriquement, pour `w` avec `(1-e) * w * (1-e) = w` et `1 = Σ aᵢ * e * bᵢ`
(`IsFull e`) :

```
w = (1-e) * w * (1-e) = Σ ((1-e) * w * aᵢ * e) * (e * bᵢ * (1-e))
```

Les deux calculs n'utilisent que l'associativité et l'idempotence `e * e = e`
(donc `(1-e) * (1-e) = 1-e`), jamais la commutativité : `noncomm_ring` les discharge.

**Écart au document.** Le document écrit `u` et `v` comme des morphismes de *bimodules*
sur des tenseurs. Formaliser les tenseurs `eM(1-e) ⊗_{(1-e)M(1-e)} (1-e)Me` exigerait les
structures de bimodules sur les quatre composantes de la décomposition de Pierce ; or `eMe`
n'est pas un sous-anneau de `M` (son unité est `e`, pas `1`), donc il n'existe pas de
`Subring` exploitable. On se contente donc de l'expression « somme finie de produits »,
qui est exactement le contenu mathématique de la surjectivité.
-/

universe u

namespace Pierce

variable {M : Type u} [Ring M]

/-! ### Décomposition exploitable d'un élément de `IsFull` -/

/-- `IsFull e` signifie que `1` appartient à la fermeture additive des produits `a * e * b`.
Cette version « liste » en est la forme exploitable par induction : il existe une liste
d'éléments `a * e * b` dont la somme vaut `1`. -/
theorem IsFull.exists_list (e : M) (h : IsFull e) :
    ∃ l : List M, (∀ x ∈ l, ∃ a b : M, x = a * e * b) ∧ l.sum = 1 :=
  AddSubmonoid.exists_list_of_mem_closure h

/-- **Pont `IsFull` → décomposition indexée par `Finset`.**

`IsFull.exists_list` fournit une *liste* `l` telle que `l.sum = 1` et chaque élément de `l` est de
la forme `a * e * b`. Les lemmes `centerMap` (`Corner.lean`) attendent une somme indexée par un
`Finset`. On réindexe la liste par ses positions `Fin l.length`, en **conservant les doublons**
(`List.toFinset` les fusionnerait et modifierait la somme), via `Fin.sum_univ_getElem`. -/
theorem IsFull.exists_finset_decomp (e : M) (h : IsFull e) :
    ∃ (n : ℕ) (m μ : Fin n → M), ∑ i : Fin n, m i * e * μ i = 1 := by
  obtain ⟨l, hl, hls⟩ := h.exists_list
  -- Pour chaque position `i`, choisir un couple `(a, b)` avec `a * e * b = l[i]`.
  have hpick : ∀ i : Fin l.length, ∃ p : M × M, p.1 * e * p.2 = l[↑i] := by
    intro i
    obtain ⟨a, b, hab⟩ := hl (l[↑i]) (List.getElem_mem (h := i.isLt))
    exact ⟨(a, b), hab.symm⟩
  let f : Fin l.length → M × M := fun i => Classical.choose (hpick i)
  refine ⟨l.length, fun i => (f i).1, fun i => (f i).2, ?_⟩
  have hfg : ∀ i : Fin l.length, (f i).1 * e * (f i).2 = l[↑i] :=
    fun i => Classical.choose_spec (hpick i)
  calc ∑ i : Fin l.length, (f i).1 * e * (f i).2
      = ∑ i : Fin l.length, l[↑i] := Finset.sum_congr rfl (fun i _ => hfg i)
    _ = l.sum := Fin.sum_univ_getElem l
    _ = 1 := hls

/-! ### Surjectivité de `u : eM(1-e) × (1-e)Me → eMe` -/

/-- **Surjectivité de `u`** (théorème 1.4.3 du document, l. 426-436).

Si `e` est idempotent et `IsFull (1 - e)` — c'est-à-dire `M(1-e)M = M` — alors tout élément
`z` de la composante `eMe` est une somme finie `Σ xᵢ * yᵢ` avec `xᵢ ∈ eM(1-e)` et
`yᵢ ∈ (1-e)Me`. C'est l'égalité `eM(1-e) · (1-e)Me = eMe` du document. -/
theorem surj_u (e : M) (he : e * e = e) (h : IsFull (1 - e)) :
    ∀ z : M, eAe e z →
      ∃ l : List (M × M), (∀ p ∈ l, eA1e e p.1 ∧ A1eA e p.2) ∧
        (l.map fun p => p.1 * p.2).sum = z := by
  have h1e : (1 - e) * (1 - e) = 1 - e := oneSubE_idem e he
  intro z hz
  obtain ⟨l, hl, hls⟩ := h.exists_list
  -- Construction par induction sur la liste `l` fournie par `IsFull.exists_list`.
  have key : ∀ (k : List M), (∀ x ∈ k, ∃ a b : M, x = a * (1 - e) * b) →
      ∃ t : List (M × M), (∀ p ∈ t, eA1e e p.1 ∧ A1eA e p.2) ∧
        (t.map fun p => p.1 * p.2).sum = e * z * k.sum * e := by
    intro k
    induction k with
    | nil =>
        intro _
        exact ⟨[], by simp⟩
    | cons x xs ih =>
        intro hx
        obtain ⟨a, b, hab⟩ := hx x (List.mem_cons.mpr (Or.inl rfl))
        obtain ⟨t, ht, ht'⟩ := ih (fun y hy => hx y (List.mem_cons_of_mem x hy))
        have hprod : (e * z * a * (1 - e)) * ((1 - e) * b * e) = e * z * (a * (1 - e) * b) * e := by
          calc (e * z * a * (1 - e)) * ((1 - e) * b * e)
              = e * z * a * ((1 - e) * (1 - e)) * b * e := by noncomm_ring
            _ = e * z * a * (1 - e) * b * e := by rw [h1e]
            _ = e * z * (a * (1 - e) * b) * e := by noncomm_ring
        refine ⟨(e * z * a * (1 - e), (1 - e) * b * e) :: t, ?_, ?_⟩
        · intro p hp
          rcases List.mem_cons.mp hp with rfl | hp
          · constructor
            · calc e * (e * z * a * (1 - e)) * (1 - e)
                = (e * e) * z * a * ((1 - e) * (1 - e)) := by noncomm_ring
              _ = e * z * a * ((1 - e) * (1 - e)) := by rw [he]
              _ = e * z * a * (1 - e) := by rw [h1e]
            · calc (1 - e) * ((1 - e) * b * e) * e
                = ((1 - e) * (1 - e)) * b * (e * e) := by noncomm_ring
              _ = (1 - e) * b * (e * e) := by rw [h1e]
              _ = (1 - e) * b * e := by rw [he]
          · exact ht p hp
        · have hmap : ((e * z * a * (1 - e), (1 - e) * b * e) :: t).map (fun p => p.1 * p.2)
            = (e * z * a * (1 - e) * ((1 - e) * b * e)) :: t.map (fun p => p.1 * p.2) := rfl
          rw [hmap, List.sum_cons, hprod, ht']
          calc e * z * (a * (1 - e) * b) * e + e * z * xs.sum * e
              = e * z * (a * (1 - e) * b + xs.sum) * e := by noncomm_ring
            _ = e * z * (x + xs.sum) * e := by rw [hab]
            _ = e * z * (x :: xs).sum * e := by rw [List.sum_cons]
  obtain ⟨t, ht, ht'⟩ := key l hl
  refine ⟨t, ht, ?_⟩
  rw [ht', hls]
  calc e * z * 1 * e = e * z * e := by noncomm_ring
    _ = z := hz

/-! ### Surjectivité de `v : (1-e)Me × eM(1-e) → (1-e)M(1-e)` -/

/-- **Surjectivité de `v`** (théorème 1.4.3 du document, l. 426-436).

Si `e` est idempotent et `IsFull e` — c'est-à-dire `MeM = M` — alors tout élément `z` de la
composante `(1-e)M(1-e)` est une somme finie `Σ xᵢ * yᵢ` avec `xᵢ ∈ (1-e)Me` et
`yᵢ ∈ eM(1-e)`. C'est l'égalité `(1-e)Me · eM(1-e) = (1-e)M(1-e)` du document. -/
theorem surj_v (e : M) (he : e * e = e) (h : IsFull e) :
    ∀ z : M, A1eA1 e z →
      ∃ l : List (M × M), (∀ p ∈ l, A1eA e p.1 ∧ eA1e e p.2) ∧
        (l.map fun p => p.1 * p.2).sum = z := by
  have h1e : (1 - e) * (1 - e) = 1 - e := oneSubE_idem e he
  intro z hz
  obtain ⟨l, hl, hls⟩ := h.exists_list
  have key : ∀ (k : List M), (∀ x ∈ k, ∃ a b : M, x = a * e * b) →
      ∃ t : List (M × M), (∀ p ∈ t, A1eA e p.1 ∧ eA1e e p.2) ∧
        (t.map fun p => p.1 * p.2).sum = (1 - e) * z * k.sum * (1 - e) := by
    intro k
    induction k with
    | nil =>
        intro _
        exact ⟨[], by simp⟩
    | cons x xs ih =>
        intro hx
        obtain ⟨a, b, hab⟩ := hx x (List.mem_cons.mpr (Or.inl rfl))
        obtain ⟨t, ht, ht'⟩ := ih (fun y hy => hx y (List.mem_cons_of_mem x hy))
        have hprod : ((1 - e) * z * a * e) * (e * b * (1 - e))
            = (1 - e) * z * (a * e * b) * (1 - e) := by
          calc ((1 - e) * z * a * e) * (e * b * (1 - e))
              = (1 - e) * z * a * (e * e) * b * (1 - e) := by noncomm_ring
            _ = (1 - e) * z * a * e * b * (1 - e) := by rw [he]
            _ = (1 - e) * z * (a * e * b) * (1 - e) := by noncomm_ring
        refine ⟨((1 - e) * z * a * e, e * b * (1 - e)) :: t, ?_, ?_⟩
        · intro p hp
          rcases List.mem_cons.mp hp with rfl | hp
          · constructor
            · calc (1 - e) * ((1 - e) * z * a * e) * e
                = ((1 - e) * (1 - e)) * z * a * (e * e) := by noncomm_ring
              _ = (1 - e) * z * a * (e * e) := by rw [h1e]
              _ = (1 - e) * z * a * e := by rw [he]
            · calc e * (e * b * (1 - e)) * (1 - e)
                = (e * e) * b * ((1 - e) * (1 - e)) := by noncomm_ring
              _ = e * b * ((1 - e) * (1 - e)) := by rw [he]
              _ = e * b * (1 - e) := by rw [h1e]
          · exact ht p hp
        · have hmap : (((1 - e) * z * a * e, e * b * (1 - e)) :: t).map (fun p => p.1 * p.2)
            = ((1 - e) * z * a * e * (e * b * (1 - e))) :: t.map (fun p => p.1 * p.2) := rfl
          rw [hmap, List.sum_cons, hprod, ht']
          calc (1 - e) * z * (a * e * b) * (1 - e) + (1 - e) * z * xs.sum * (1 - e)
              = (1 - e) * z * (a * e * b + xs.sum) * (1 - e) := by noncomm_ring
            _ = (1 - e) * z * (x + xs.sum) * (1 - e) := by rw [hab]
            _ = (1 - e) * z * (x :: xs).sum * (1 - e) := by rw [List.sum_cons]
  obtain ⟨t, ht, ht'⟩ := key l hl
  refine ⟨t, ht, ?_⟩
  rw [ht', hls]
  calc (1 - e) * z * 1 * (1 - e) = (1 - e) * z * (1 - e) := by noncomm_ring
    _ = z := hz

/-! ### Conclusion : les deux morphismes sont surjectifs -/

/-- **Théorème 1.4.3 du document, direction « algèbre de Morita ⇒ donnée d'équivalence »**
(l. 424-436).

Pour `(M, e)` une algèbre pointée avec `e` idempotent vérifiant `MeM = M` et `M(1-e)M = M`
(conditions `IsFull e` et `IsFull (1-e)` de la définition 1.4.3), les deux morphismes produits
`u : eM(1-e) ⊗ (1-e)Me → eMe` et `v : (1-e)Me ⊗ eM(1-e) → (1-e)M(1-e)` sont surjectifs.

Le document en déduit (théorème 1.3.2) que `u` et `v` sont des isomorphismes, donc que la
donnée de pré-équivalence associée à `(M, e)` est une donnée d'équivalence. Cette dernière
étape — « surjectif ⇒ isomorphisme » — n'est **pas** formalisée : elle requiert la théorie
des bimodules projectifs de type fini. -/
theorem morita_isEquivalenceData (e : M) (he : e * e = e)
    (h : IsFull e ∧ IsFull (1 - e)) :
    (∀ z : M, eAe e z →
      ∃ l : List (M × M), (∀ p ∈ l, eA1e e p.1 ∧ A1eA e p.2) ∧
        (l.map fun p => p.1 * p.2).sum = z) ∧
    (∀ z : M, A1eA1 e z →
      ∃ l : List (M × M), (∀ p ∈ l, A1eA e p.1 ∧ eA1e e p.2) ∧
        (l.map fun p => p.1 * p.2).sum = z) :=
  ⟨surj_u e he h.2, surj_v e he h.1⟩

end Pierce
