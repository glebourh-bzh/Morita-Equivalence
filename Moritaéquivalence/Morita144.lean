/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/
import Mathlib.CategoryTheory.Equivalence
import Mathlib.Tactic.NoncommRing
import Moritaéquivalence.Foncteurs
import Moritaéquivalence.PierceSurj

/-!
# L'équivalence de catégories du théorème 1.4.4 : `R-𝔢𝔮 ≃ R-𝔐𝔬𝔯`

Ce fichier assemble l'équivalence de catégories

```
R-𝔢𝔮  ≃  R-𝔐𝔬𝔯
```

entre la sous-catégorie pleine `EqSubcat R` des données d'équivalence (`Category.lean`) et la
sous-catégorie pleine `MoritaAlgSubcat R` des algèbres de Morita (`Category.lean`), en restreignant
les foncteurs `𝔐 = MoritaFunctor` et `𝔓 = PierceFunctor` du théorème 1.4.2 (`Foncteurs.lean`).

## Phase 1 : `𝔓` envoie `R-𝔐𝔬𝔯` dans `R-𝔢𝔮`

`pierceObj_isEqData` : si `(M, e)` est une algèbre pointée dont `e` et `1 - e` sont « pleins »
(`IsMoritaAlgebra`), alors la donnée de Pierce `𝔓(M, e)` est une donnée d'équivalence
(`eqDataObjProp`). La preuve transporte les surjectivités `Pierce.surj_u` / `Pierce.surj_v`
(`PierceSurj.lean`), exprimées sous forme « somme finie de produits » dans `M`, vers la forme
« somme finie de produits » attendue par `eqDataObjProp` dans les coins `eAf` / `fAe` de
`pierceObj`.
-/

open CategoryTheory

set_option linter.unusedSectionVars false

universe u

namespace MoritaEq

variable {R : Type u} [CommRing R]

/-! ### Phase 1 : `𝔓` envoie les algèbres de Morita dans `R-𝔢𝔮` -/

/-- **Phase 1 du théorème 1.4.4** : le foncteur `𝔓` envoie une algèbre de Morita sur une donnée
d'équivalence. Si `T` est une algèbre pointée avec `IsFull T.e` et `IsFull (1 - T.e)`
(`IsMoritaAlgebra`), alors `pierceObj T` satisfait `eqDataObjProp` : les produits croisés `f` et `g`
de la donnée de Pierce sont surjectifs au sens « somme finie de produits ». -/
theorem pierceObj_isEqData (T : PointedAlgCatStd R)
    (hM : IsMoritaAlgebra R T.carrier T.e) : eqDataObjProp R (pierceObj T) := by
  have he : T.e * T.e = T.e := T.e_idem
  have h1e : (1 - T.e) * (1 - T.e) = 1 - T.e := Pierce.oneSubE_idem T.e he
  obtain ⟨hfull_e, hfull_1me⟩ := hM
  obtain ⟨surjA, surjB⟩ := Pierce.morita_isEquivalenceData T.e he ⟨hfull_e, hfull_1me⟩
  constructor
  · -- Surjectivité de `f` : tout `a : (pierceObj T).A = corner T.e` est une somme `Σ f (pᵢ) (qᵢ)`.
    intro a
    have ha : Pierce.eAe T.e (coeCorner T.e_idem a) := Pierce.corner.e_mul_e T.e_idem a
    obtain ⟨l, hl, hls⟩ := surjA (coeCorner T.e_idem a) ha
    -- Conversion de la liste `l : List (M × M)` en une liste de couples `(eAf × fAe)`,
    have key : ∀ (k : List (T.carrier × T.carrier)),
        (∀ p ∈ k, Pierce.eA1e T.e p.1 ∧ Pierce.A1eA T.e p.2) →
        ∃ t : List (↥(eAf (R := R) T.e (1 - T.e) T.e_idem h1e) ×
            ↥(fAe (R := R) T.e (1 - T.e) T.e_idem h1e)),
          ((t.map fun pq => (pierceData T.e (1 - T.e) T.e_idem h1e).f pq.1 pq.2).sum : T.carrier)
            = (k.map fun p => p.1 * p.2).sum := by
      intro k
      induction k with
      | nil =>
          intro _
          exact ⟨[], rfl⟩
      | cons p ps ih =>
          intro hp
          have hp1 : Pierce.eA1e T.e p.1 := (hp p (List.mem_cons.mpr (Or.inl rfl))).1
          have hp2 : Pierce.A1eA T.e p.2 := (hp p (List.mem_cons.mpr (Or.inl rfl))).2
          obtain ⟨t, ht⟩ := ih (fun q hq => hp q (List.mem_cons_of_mem p hq))
          refine ⟨(⟨p.1, hp1⟩, ⟨p.2, hp2⟩) :: t, ?_⟩
          simp only [List.map_cons, List.sum_cons, pierceData_coe_f,
            Pierce.corner.coe_add, ht]
    obtain ⟨t, ht⟩ := key l hl
    refine ⟨t, Subtype.ext ?_⟩
    rw [ht, hls]
    rfl
  · -- Surjectivité de `g` : tout `b : (pierceObj T).B = corner (1 - T.e)`
    -- est une somme `Σ g (qⱼ) (pⱼ)`.
    intro b
    have hb : Pierce.A1eA1 T.e (coeCorner h1e b) := Pierce.corner.e_mul_e h1e b
    obtain ⟨l, hl, hls⟩ := surjB (coeCorner h1e b) hb
    have key : ∀ (k : List (T.carrier × T.carrier)),
        (∀ p ∈ k, Pierce.A1eA T.e p.1 ∧ Pierce.eA1e T.e p.2) →
        ∃ t : List (↥(fAe (R := R) T.e (1 - T.e) T.e_idem h1e) ×
            ↥(eAf (R := R) T.e (1 - T.e) T.e_idem h1e)),
          ((t.map fun qp => (pierceData T.e (1 - T.e) T.e_idem h1e).g qp.1 qp.2).sum : T.carrier)
            = (k.map fun p => p.1 * p.2).sum := by
      intro k
      induction k with
      | nil =>
          intro _
          exact ⟨[], rfl⟩
      | cons p ps ih =>
          intro hp
          have hp1 : Pierce.A1eA T.e p.1 := (hp p (List.mem_cons.mpr (Or.inl rfl))).1
          have hp2 : Pierce.eA1e T.e p.2 := (hp p (List.mem_cons.mpr (Or.inl rfl))).2
          obtain ⟨t, ht⟩ := ih (fun q hq => hp q (List.mem_cons_of_mem p hq))
          refine ⟨(⟨p.1, hp1⟩, ⟨p.2, hp2⟩) :: t, ?_⟩
          simp only [List.map_cons, List.sum_cons, pierceData_coe_g,
            Pierce.corner.coe_add, ht]
    obtain ⟨t, ht⟩ := key l hl
    refine ⟨t, Subtype.ext ?_⟩
    rw [ht, hls]
    rfl

end MoritaEq
