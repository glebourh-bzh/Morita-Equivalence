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


/-! ### Lecture des quatre composantes : les éléments des coins et des composantes croisées
sont déterminés par leur composante « diagonale » -/

/-- Un élément du coin `e·𝔐(S)·e` est sa composante `aa` : les autres composantes s'annulent. -/
private theorem cornerE_val (c : Pierce.corner eS heS) : (c : 𝔐S) = ⟨(c : 𝔐S).aa, 0, 0, 0⟩ := by
  have h : eS * (c : 𝔐S) * eS = ⟨(c : 𝔐S).aa, 0, 0, 0⟩ := by
    ext <;> simp [MoritaAlg.mul_aa, MoritaAlg.mul_pp, MoritaAlg.mul_qq, MoritaAlg.mul_bb,
      MoritaAlg.idem_aa, MoritaAlg.idem_pp, MoritaAlg.idem_qq, MoritaAlg.idem_bb,
      MoritaAlg.f_zero_right, MoritaAlg.f_zero_left, MoritaAlg.g_zero_right,
      MoritaAlg.g_zero_left, one_smul, zero_smul, smul_zero, MulOpposite.op_zero, one_mul, mul_one,
      mul_zero, zero_mul, add_zero, zero_add]
  exact (Pierce.corner.e_mul_e heS c).symm.trans h

private theorem cornerF_val (c : Pierce.corner fS hfS) : (c : 𝔐S) = ⟨0, 0, 0, (c : 𝔐S).bb⟩ := by
  have h : fS * (c : 𝔐S) * fS = ⟨0, 0, 0, (c : 𝔐S).bb⟩ := by
    ext <;> simp [MoritaAlg.mul_aa, MoritaAlg.mul_pp, MoritaAlg.mul_qq, MoritaAlg.mul_bb,
      MoritaAlg.one_sub_idem, MoritaAlg.oneSubIdem_aa, MoritaAlg.oneSubIdem_pp,
      MoritaAlg.oneSubIdem_qq, MoritaAlg.oneSubIdem_bb,
      MoritaAlg.f_zero_right, MoritaAlg.f_zero_left, MoritaAlg.g_zero_right,
      MoritaAlg.g_zero_left, one_smul, zero_smul, smul_zero, MulOpposite.op_zero, one_mul, mul_one,
      mul_zero, zero_mul, add_zero, zero_add]
  exact (Pierce.corner.e_mul_e hfS c).symm.trans h

/-- Un élément de `e·𝔐(S)·f` est sa composante `pp`. -/
private theorem eAf_val (p : ↥(eAf (R := R) eS fS heS hfS)) :
    (p : 𝔐S) = ⟨0, (p : 𝔐S).pp, 0, 0⟩ := by
  have hp : eS * (p : 𝔐S) * fS = (p : 𝔐S) := by
    have h := p.property
    simp only [eAf, Submodule.mem_mk] at h
    exact h
  have h : eS * (p : 𝔐S) * fS = ⟨0, (p : 𝔐S).pp, 0, 0⟩ := by
    ext <;> simp [MoritaAlg.mul_aa, MoritaAlg.mul_pp, MoritaAlg.mul_qq, MoritaAlg.mul_bb,
      MoritaAlg.idem_aa, MoritaAlg.idem_pp, MoritaAlg.idem_qq, MoritaAlg.idem_bb,
      MoritaAlg.one_sub_idem, MoritaAlg.oneSubIdem_aa, MoritaAlg.oneSubIdem_pp,
      MoritaAlg.oneSubIdem_qq, MoritaAlg.oneSubIdem_bb,
      MoritaAlg.f_zero_right, MoritaAlg.f_zero_left, MoritaAlg.g_zero_right,
      MoritaAlg.g_zero_left, one_smul, zero_smul, smul_zero, MulOpposite.op_zero, one_mul, mul_one,
      mul_zero, zero_mul, add_zero, zero_add]
  exact hp.symm.trans h

/-- Un élément de `f·𝔐(S)·e` est sa composante `qq`. -/
private theorem fAe_val (q : ↥(fAe (R := R) eS fS heS hfS)) :
    (q : 𝔐S) = ⟨0, 0, (q : 𝔐S).qq, 0⟩ := by
  have hq : fS * (q : 𝔐S) * eS = (q : 𝔐S) := by
    have h := q.property
    simp only [fAe, Submodule.mem_mk] at h
    exact h
  have h : fS * (q : 𝔐S) * eS = ⟨0, 0, (q : 𝔐S).qq, 0⟩ := by
    ext <;> simp [MoritaAlg.mul_aa, MoritaAlg.mul_pp, MoritaAlg.mul_qq, MoritaAlg.mul_bb,
      MoritaAlg.one_sub_idem, MoritaAlg.oneSubIdem_aa, MoritaAlg.oneSubIdem_pp,
      MoritaAlg.oneSubIdem_qq, MoritaAlg.oneSubIdem_bb,
      MoritaAlg.f_zero_right, MoritaAlg.f_zero_left, MoritaAlg.g_zero_right,
      MoritaAlg.g_zero_left, one_smul, zero_smul, smul_zero, MulOpposite.op_zero, one_mul, mul_one,
      mul_zero, zero_mul, add_zero, zero_add]
  exact hq.symm.trans h

@[simp] private theorem cornerE_pp (c : Pierce.corner eS heS) : (c : 𝔐S).pp = 0 := by
  rw [cornerE_val]

@[simp] private theorem cornerE_qq (c : Pierce.corner eS heS) : (c : 𝔐S).qq = 0 := by
  rw [cornerE_val]

@[simp] private theorem cornerE_bb (c : Pierce.corner eS heS) : (c : 𝔐S).bb = 0 := by
  rw [cornerE_val]

@[simp] private theorem cornerF_aa (c : Pierce.corner fS hfS) : (c : 𝔐S).aa = 0 := by
  rw [cornerF_val]

@[simp] private theorem cornerF_pp (c : Pierce.corner fS hfS) : (c : 𝔐S).pp = 0 := by
  rw [cornerF_val]

@[simp] private theorem cornerF_qq (c : Pierce.corner fS hfS) : (c : 𝔐S).qq = 0 := by
  rw [cornerF_val]

@[simp] private theorem eAf_aa (p : ↥(eAf (R := R) eS fS heS hfS)) : (p : 𝔐S).aa = 0 := by
  rw [eAf_val]

@[simp] private theorem eAf_qq (p : ↥(eAf (R := R) eS fS heS hfS)) : (p : 𝔐S).qq = 0 := by
  rw [eAf_val]

@[simp] private theorem eAf_bb (p : ↥(eAf (R := R) eS fS heS hfS)) : (p : 𝔐S).bb = 0 := by
  rw [eAf_val]

@[simp] private theorem fAe_aa (q : ↥(fAe (R := R) eS fS heS hfS)) : (q : 𝔐S).aa = 0 := by
  rw [fAe_val]

@[simp] private theorem fAe_pp (q : ↥(fAe (R := R) eS fS heS hfS)) : (q : 𝔐S).pp = 0 := by
  rw [fAe_val]

@[simp] private theorem fAe_bb (q : ↥(fAe (R := R) eS fS heS hfS)) : (q : 𝔐S).bb = 0 := by
  rw [fAe_val]


/-! ### Le morphisme inverse `𝔓(𝔐(S)) ⟶ S` : lecture des quatre composantes de Pierce -/

/-- L'inverse de `η_S` sur la composante `A` : lit le coin `aa` de `𝔓(𝔐(S))`. -/
noncomputable def unitInvA : Pierce.corner eS heS →+* S.A where
  toFun c := (c : 𝔐S).aa
  map_one' := by
    change ((1 : Pierce.corner eS heS) : 𝔐S).aa = 1
    rw [Pierce.corner.coe_one]
    rfl
  map_mul' := fun c₁ c₂ => by
    change ((c₁ * c₂ : Pierce.corner eS heS) : 𝔐S).aa = (c₁ : 𝔐S).aa * (c₂ : 𝔐S).aa
    rw [Pierce.corner.coe_mul, MoritaAlg.mul_aa, cornerE_pp, cornerE_qq,
      MoritaAlg.f_zero_left, add_zero]
  map_zero' := by
    change ((0 : Pierce.corner eS heS) : 𝔐S).aa = 0
    rw [Pierce.corner.coe_zero]
    rfl
  map_add' := fun c₁ c₂ => by
    change ((c₁ + c₂ : Pierce.corner eS heS) : 𝔐S).aa = (c₁ : 𝔐S).aa + (c₂ : 𝔐S).aa
    rw [Pierce.corner.coe_add, MoritaAlg.add_aa]

/-- L'inverse de `η_S` sur la composante `B` : lit le coin `bb` de `𝔓(𝔐(S))`. -/
noncomputable def unitInvB : Pierce.corner fS hfS →+* S.B where
  toFun c := (c : 𝔐S).bb
  map_one' := by
    change ((1 : Pierce.corner fS hfS) : 𝔐S).bb = 1
    rw [Pierce.corner.coe_one, MoritaAlg.one_sub_idem, MoritaAlg.oneSubIdem_bb]
  map_mul' := fun c₁ c₂ => by
    change ((c₁ * c₂ : Pierce.corner fS hfS) : 𝔐S).bb = (c₁ : 𝔐S).bb * (c₂ : 𝔐S).bb
    rw [Pierce.corner.coe_mul, MoritaAlg.mul_bb, cornerF_qq, cornerF_pp,
      MoritaAlg.g_zero_right, zero_add]
  map_zero' := by
    change ((0 : Pierce.corner fS hfS) : 𝔐S).bb = 0
    rw [Pierce.corner.coe_zero]
    rfl
  map_add' := fun c₁ c₂ => by
    change ((c₁ + c₂ : Pierce.corner fS hfS) : 𝔐S).bb = (c₁ : 𝔐S).bb + (c₂ : 𝔐S).bb
    rw [Pierce.corner.coe_add, MoritaAlg.add_bb]

/-- L'inverse de `η_S` sur la composante `P` : lit la composante `pp` de `𝔓(𝔐(S))`. -/
def unitInvP : ↥(eAf (R := R) eS fS heS hfS) → S.P := fun p => (p : 𝔐S).pp

/-- L'inverse de `η_S` sur la composante `Q` : lit la composante `qq` de `𝔓(𝔐(S))`. -/
def unitInvQ : ↥(fAe (R := R) eS fS heS hfS) → S.Q := fun q => (q : 𝔐S).qq

/-- **L'inverse de l'unité** : le morphisme de données de pré-équivalence
`𝔓(𝔐(S)) ⟶ S` qui relit les quatre composantes de Pierce de `MoritaAlg(d_S)`. -/
noncomputable def unitInv : pierceObj (MObj S) ⟶ S where
  wA := unitInvA
  wB := unitInvB
  wP := unitInvP
  wQ := unitInvQ
  wP_add := fun p p' => by
    change ((p + p' : ↥(eAf (R := R) eS fS heS hfS)) : 𝔐S).pp = (p : 𝔐S).pp + (p' : 𝔐S).pp
    rw [coe_add_eAf, MoritaAlg.add_pp]
  wP_smulA := fun (a : Pierce.corner eS heS) (p : ↥(eAf (R := R) eS fS heS hfS)) => by
    change ((a : 𝔐S) * (p : 𝔐S)).pp = unitInvA a • unitInvP p
    rw [MoritaAlg.mul_pp, cornerE_pp, smul_zero, add_zero]
    rfl
  wP_smulB := fun (b : Pierce.corner fS hfS) (p : ↥(eAf (R := R) eS fS heS hfS)) => by
    change ((p : 𝔐S) * (b : 𝔐S)).pp = MulOpposite.op (unitInvB b) • unitInvP p
    rw [MoritaAlg.mul_pp, eAf_aa, zero_smul, zero_add]
    rfl
  wQ_add := fun q q' => by
    change ((q + q' : ↥(fAe (R := R) eS fS heS hfS)) : 𝔐S).qq = (q : 𝔐S).qq + (q' : 𝔐S).qq
    rw [coe_add_fAe, MoritaAlg.add_qq]
  wQ_smulB := fun (b : Pierce.corner fS hfS) (q : ↥(fAe (R := R) eS fS heS hfS)) => by
    change ((b : 𝔐S) * (q : 𝔐S)).qq = unitInvB b • unitInvQ q
    rw [MoritaAlg.mul_qq, fAe_aa, MulOpposite.op_zero, zero_smul, zero_add]
    rfl
  wQ_smulA := fun (a : Pierce.corner eS heS) (q : ↥(fAe (R := R) eS fS heS hfS)) => by
    change ((q : 𝔐S) * (a : 𝔐S)).qq = MulOpposite.op (unitInvA a) • unitInvQ q
    rw [MoritaAlg.mul_qq, fAe_bb, zero_smul, add_zero]
    rfl
  map_f := fun p q => by
    change ((p : 𝔐S) * (q : 𝔐S)).aa = S.d.f (unitInvP p) (unitInvQ q)
    rw [MoritaAlg.mul_aa, eAf_aa, zero_mul, zero_add]
    rfl
  map_g := fun q p => by
    change ((q : 𝔐S) * (p : 𝔐S)).bb = S.d.g (unitInvQ q) (unitInvP p)
    rw [MoritaAlg.mul_bb, fAe_bb, zero_mul, add_zero]
    rfl

end MoritaEq
