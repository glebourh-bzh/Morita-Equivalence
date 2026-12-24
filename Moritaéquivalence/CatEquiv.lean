/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/
import Mathlib.CategoryTheory.Equivalence
import Mathlib.Tactic.NoncommRing
import Moritaéquivalence.Foncteurs
import Moritaéquivalence.Pointed

/-!
# L'unité de l'équivalence du théorème 1.4.4 : `η_S : S ⟶ 𝔓(𝔐(S))`

Ce fichier construit l'**unité** de l'équivalence de catégories du théorème 1.4.4,

```
R-𝔢𝔮  ≃  R-𝔐𝔬𝔯
```

à partir des foncteurs `𝔐 = MoritaFunctor` et `𝔓 = PierceFunctor` du théorème 1.4.2
(`Foncteurs.lean`). L'unité envoie une donnée de pré-équivalence `S = (A, B, P, Q, f, g)` sur
l'algèbre de Morita `𝔐(S) = MoritaAlg(d_S)` munie de l'idempotent `e = MoritaAlg.idem(d_S)`, puis
applique la décomposition de Pierce : les quatre composantes de `S` sont rebondies dans les quatre
coins de la décomposition de Pierce de `𝔐(S)` :

* `A` dans le coin `e·𝔐(S)·e = corner(eS)` via `a ↦ (a 0 0 0)` ;
* `B` dans le coin `f·𝔐(S)·f = corner(1 - eS)` via `b ↦ (0 0 0 b)` ;
* `P` dans `e·𝔐(S)·f = eAf` via `p ↦ (0 p 0 0)` ;
* `Q` dans `f·𝔐(S)·e = fAe` via `q ↦ (0 0 q 0)`.

Les identités de Pierce `MoritaAlg.idem_mul_mul_idem` / `oneSubIdem_mul_mul_oneSubIdem`
(`Pointed.lean`) garantissent que ces matrices vivent bien dans les coins / composantes croisées.
-/

open CategoryTheory

set_option linter.unusedSectionVars false
set_option linter.style.longLine false
set_option linter.unusedSimpArgs false

universe u

namespace MoritaEq

variable {R : Type u} [CommRing R] {S : PreEqCat R}

local notation "𝔐S" => MoritaAlg R S.A S.B S.P S.Q S.d
local notation "eS" => MoritaAlg.idem S.d
local notation "heS" => MoritaAlg.idem_idem S.d
local notation "fS" => (1 - eS)
local notation "hfS" => Pierce.oneSubE_idem eS heS

/-! ### Les quatre composantes de l'unité -/

/-- La composante `A` de l'unité : `a ↦ (a 0 0 0) ∈ e·𝔐(S)·e`. -/
noncomputable def unitA : S.A →+* Pierce.corner eS heS where
  toFun a := Pierce.cornerMk heS (⟨a, 0, 0, 0⟩ : 𝔐S)
    (Pierce.left_of heS (MoritaAlg.idem_mul_mul_idem _))
    (Pierce.right_of heS (MoritaAlg.idem_mul_mul_idem _))
  map_one' := by apply Subtype.ext; rfl
  map_mul' := fun _ _ => by
    apply Subtype.ext; simp only [Pierce.cornerMk_val, Pierce.corner.coe_mul]; ext <;> simp
  map_zero' := by apply Subtype.ext; rfl
  map_add' := fun _ _ => by
    apply Subtype.ext; simp only [Pierce.cornerMk_val, Pierce.corner.coe_add]; ext <;> simp

/-- La composante `B` de l'unité : `b ↦ (0 0 0 b) ∈ f·𝔐(S)·f` avec `f = 1 - eS`. -/
noncomputable def unitB : S.B →+* Pierce.corner fS hfS where
  toFun b := Pierce.cornerMk hfS (⟨0, 0, 0, b⟩ : 𝔐S)
    (Pierce.left_of hfS (by rw [MoritaAlg.one_sub_idem]; exact MoritaAlg.oneSubIdem_mul_mul_oneSubIdem _))
    (Pierce.right_of hfS (by rw [MoritaAlg.one_sub_idem]; exact MoritaAlg.oneSubIdem_mul_mul_oneSubIdem _))
  map_one' := by apply Subtype.ext; simp only [Pierce.corner.coe_one, MoritaAlg.one_sub_idem]; rfl
  map_mul' := fun _ _ => by
    apply Subtype.ext; simp only [Pierce.cornerMk_val, Pierce.corner.coe_mul]; ext <;> simp
  map_zero' := by apply Subtype.ext; rfl
  map_add' := fun _ _ => by
    apply Subtype.ext; simp only [Pierce.cornerMk_val, Pierce.corner.coe_add]; ext <;> simp

/-- La composante `P` de l'unité : `p ↦ (0 p 0 0) ∈ e·𝔐(S)·f`. -/
noncomputable def unitP : S.P → ↥(eAf (R := R) eS fS heS hfS) :=
  fun p => ⟨⟨0, p, 0, 0⟩, by
    simp only [eAf, Submodule.mem_mk]; rw [MoritaAlg.one_sub_idem]
    exact MoritaAlg.idem_mul_mul_oneSubIdem _⟩

/-- La composante `Q` de l'unité : `q ↦ (0 0 q 0) ∈ f·𝔐(S)·e`. -/
noncomputable def unitQ : S.Q → ↥(fAe (R := R) eS fS heS hfS) :=
  fun q => ⟨⟨0, 0, q, 0⟩, by
    simp only [fAe, Submodule.mem_mk]; rw [MoritaAlg.one_sub_idem]
    exact MoritaAlg.oneSubIdem_mul_mul_idem _⟩

/-! ### Les valeurs des composantes dans l'anneau ambiant `𝔐(S)` -/

@[simp] private theorem unitA_val (a : S.A) : (unitA a : 𝔐S) = ⟨a, 0, 0, 0⟩ := rfl
@[simp] private theorem unitB_val (b : S.B) : (unitB b : 𝔐S) = ⟨0, 0, 0, b⟩ := rfl
@[simp] private theorem unitP_val (p : S.P) : (unitP p : 𝔐S) = ⟨0, p, 0, 0⟩ := rfl
@[simp] private theorem unitQ_val (q : S.Q) : (unitQ q : 𝔐S) = ⟨0, 0, q, 0⟩ := rfl

/-! ### Le morphisme unitaire `η_S : S ⟶ 𝔓(𝔐(S))` -/

/-- **L'unité de l'équivalence** (théorème 1.4.4) : le morphisme de données de pré-équivalence
`η_S : S ⟶ 𝔓(𝔐(S))` dont les quatre composantes sont les inclusions dans les coins de Pierce de
`MoritaAlg(d_S)`. -/
noncomputable def unitHom : S ⟶ pierceObj (MObj S) where
  wA := unitA
  wB := unitB
  wP := unitP
  wQ := unitQ
  wP_add := fun _ _ => by apply Subtype.ext; simp only [unitP_val, coe_add_eAf]; ext <;> simp
  wP_smulA := fun a p => by
    apply Subtype.ext
    change (unitP (a • p) : 𝔐S) = (unitA a : 𝔐S) * (unitP p : 𝔐S)
    simp only [unitP_val, unitA_val]; ext <;> simp
  wP_smulB := fun b p => by
    apply Subtype.ext
    change (unitP (MulOpposite.op b • p) : 𝔐S) = (unitP p : 𝔐S) * (unitB b : 𝔐S)
    simp only [unitP_val, unitB_val]; ext <;> simp
  wQ_add := fun _ _ => by apply Subtype.ext; simp only [unitQ_val, coe_add_fAe]; ext <;> simp
  wQ_smulB := fun b q => by
    apply Subtype.ext
    change (unitQ (b • q) : 𝔐S) = (unitB b : 𝔐S) * (unitQ q : 𝔐S)
    simp only [unitQ_val, unitB_val]; ext <;> simp
  wQ_smulA := fun a q => by
    apply Subtype.ext
    change (unitQ (MulOpposite.op a • q) : 𝔐S) = (unitQ q : 𝔐S) * (unitA a : 𝔐S)
    simp only [unitQ_val, unitA_val]; ext <;> simp
  map_f := fun _ _ => by
    apply Subtype.ext
    simp only [unitA_val, pierceData_coe_f, unitP_val, unitQ_val]
    ext <;> simp
  map_g := fun _ _ => by
    apply Subtype.ext
    simp only [unitB_val, pierceData_coe_g, unitQ_val, unitP_val]
    ext <;> simp

end MoritaEq