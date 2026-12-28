/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/

import Mathlib.CategoryTheory.Category.Basic
import Mathlib.CategoryTheory.ObjectProperty.FullSubcategory
import Moritaéquivalence.Basic
import Moritaéquivalence.MoritaAlgebra
import Moritaéquivalence.Pointed

/-!
# Les catégories `R-𝔞𝔩𝔤*` et `R-𝔭𝔢𝔮` (§1.4.1 du `Morita_gauche.tex`, lignes 283–311 et 313)

Ce fichier enregistre formellement, comme instances de `CategoryTheory.Category`, les deux
catégories introduites au §1.4.1 du document :

* **`R-𝔞𝔩𝔤*`** (`PointedAlgCat R`) : catégorie des algèbres pointées sur `R` (§1.4.1, l. 342).
  Les objets sont des couples `(A, e)` où `A` est une `R`-algèbre et `e` un idempotent ; les
  morphismes sont les morphismes d'algèbres pointées `PointedAlgebraHom` (`Pointed.lean`) :
  les morphismes d'algèbres `f` tels que `f (e_A) = e_B`. Les conversions `toPointedAlgebra` /
  `ofPointedAlgebra` font le pont entre `PointedAlgCat R` et `PointedAlgebra`.

* **`R-𝔭𝔢𝔮`** (`PreEqCat R`) : catégorie des données de pré-équivalence (§1.4.1, l. 305–340).
  Les objets sont des données de pré-équivalence `(A, B, P, Q, f, g)` sur `R` — i.e. des
  `MoritaContext` (`MoritaAlgebra.lean`) — et les morphismes sont les quadruples
  `ω = (ω_A, ω_B, ω_P, ω_Q)` du document, formalisés en `PreEqHom` : morphismes d'anneaux
  `ω_A`, `ω_B`, applications additives `ω_P`, `ω_Q` compatibles avec les structures bimodules,
  vérifiant les deux relations de compatibilité `ω_A (f p q) = f' (ω_P p) (ω_Q q)` et
  `ω_B (g q p) = g' (ω_Q q) (ω_P p)`. Les relations bilinéaires
  `ω_P (a·p·b) = ω_A(a)·ω_P(p)·ω_B(b)` et `ω_Q (b·q·a) = ω_B(b)·ω_Q(q)·ω_A(a)` du document
  en sont des lemmes dérivés (`map_apb`, `map_bqa`).

Pour les deux catégories, les lois de catégorie sont déchargées automatiquement par le
*discharger* `cat_disch` de Mathlib (`grind`), la composition étant composante par composante
et l'identité étant l'identité : les lois valent par `rfl` à l'irrélevance de preuve près.

Enfin, les deux sous-catégories pleines des §1.4.3–1.4.4 sont préparées :
`MoritaAlgSubcat R` (algèbres de Morita, via `IsMoritaAlgebra`) et `EqSubcat R`
(données d'équivalence, via la surjectivité de `f` et `g`).

Les foncteurs `𝔐` et `𝔓` des théorèmes 1.4.2 et 1.4.4 (étapes 2.2–2.4) ne sont pas formalisés ici.
-/

open CategoryTheory MulOpposite

set_option linter.unusedSectionVars false

/-! ### La catégorie `R-𝔞𝔩𝔤*` des algèbres pointées (§1.4.1, l. 342) -/

/-- La catégorie `R-𝔞𝔩𝔤*` (§1.4.1, l. 342) : les objets sont des algèbres pointées sur `R`,
c'est-à-dire des couples `(A, e)` où `A` est une `R`-algèbre et `e : A` un idempotent. -/
structure PointedAlgCat (R : Type u) [CommRing R] where
  /-- La `R`-algèbre sous-jacente. -/
  carrier : Type v
  [ring : Ring carrier]
  [alg : Algebra R carrier]
  /-- L'idempotent `e`. -/
  e : carrier
  /-- Condition d'idempotence : `e * e = e`. -/
  e_idem : e * e = e

attribute [instance] PointedAlgCat.ring PointedAlgCat.alg

instance PointedAlgCat.coeSort (R : Type u) [CommRing R] :
    CoeSort (PointedAlgCat R) (Type v) := ⟨PointedAlgCat.carrier⟩

/-- L'algèbre pointée sous-jacente à un objet de `PointedAlgCat R`. -/
abbrev toPointedAlgebra {R : Type u} [CommRing R] (S : PointedAlgCat R) :
    PointedAlgebra R S.carrier where
  e := S.e
  e_idem := S.e_idem

/-- Une algèbre pointée `(A, e)` comme objet de `PointedAlgCat R`. -/
def ofPointedAlgebra {R : Type u} [CommRing R] {A : Type v} [Ring A] [Algebra R A]
    (S : PointedAlgebra R A) : PointedAlgCat R where
  carrier := A
  e := S.e
  e_idem := S.e_idem

/-! ### La catégorie `R-𝔭𝔢𝔮` des données de pré-équivalence (§1.4.1, l. 305–340) -/

/-- La catégorie `R-𝔭𝔢𝔮` (§1.4.1, l. 305–340) : les objets sont des données de pré-équivalence
`(A, B, P, Q, f, g)` sur `R` — un `MoritaContext` (`MoritaAlgebra.lean`) — et les morphismes
sont les quadruples `ω = (ω_A, ω_B, ω_P, ω_Q)` du §1.4.1, formalisés en `PreEqHom`. -/
structure PreEqCat (R : Type u) [CommRing R] where
  /-- La `R`-algèbre `A`. -/
  A : Type u
  /-- La `R`-algèbre `B`. -/
  B : Type u
  /-- Le bimodule `A`-`B` `P`. -/
  P : Type u
  /-- Le bimodule `B`-`A` `Q`. -/
  Q : Type u
  [ringA : Ring A]
  [algA : Algebra R A]
  [ringB : Ring B]
  [algB : Algebra R B]
  [addP : AddCommGroup P]
  [modRP : Module R P]
  [modAP : Module A P]
  [modBopP : Module Bᵐᵒᵖ P]
  [towerP : IsScalarTower R A P]
  [commP : SMulCommClass A Bᵐᵒᵖ P]
  [addQ : AddCommGroup Q]
  [modRQ : Module R Q]
  [modBQ : Module B Q]
  [modAopQ : Module Aᵐᵒᵖ Q]
  [towerQ : IsScalarTower R B Q]
  [commQ : SMulCommClass B Aᵐᵒᵖ Q]
  /-- Les données de pré-équivalence : `f : P ⊗_B Q → A` et `g : Q ⊗_A P → B`, écrites
  élément par élément (`PreEquivalenceData`, `Basic.lean`). -/
  d : MoritaContext R A B P Q

attribute [instance] PreEqCat.ringA PreEqCat.algA PreEqCat.ringB PreEqCat.algB
  PreEqCat.addP PreEqCat.modRP PreEqCat.modAP PreEqCat.modBopP PreEqCat.towerP PreEqCat.commP
  PreEqCat.addQ PreEqCat.modRQ PreEqCat.modBQ PreEqCat.modAopQ PreEqCat.towerQ PreEqCat.commQ

/-- Morphisme de `R-𝔭𝔢𝔮` (§1.4.1, l. 305–340) : un quadruple `ω = (ω_A, ω_B, ω_P, ω_Q)` où
`ω_A : A → A'` et `ω_B : B → B'` sont des morphismes d'anneaux, `ω_P : P → P'` et `ω_Q : Q → Q'`
des applications additives compatibles avec les structures bimodules, telles que les deux
relations de compatibilité du document soient vérifiées :
`ω_A (f (p, q)) = f' (ω_P p, ω_Q q)` et `ω_B (g (q, p)) = g' (ω_Q q, ω_P p)`.

Les relations bilinéaires `ω_P (a · p · b) = ω_A(a) · ω_P(p) · ω_B(b)` et
`ω_Q (b · q · a) = ω_B(b) · ω_Q(q) · ω_A(a)` du document en sont des lemmes dérivés
(`PreEqHom.map_apb`, `PreEqHom.map_bqa`). -/
structure PreEqHom (R : Type u) [CommRing R] (S T : PreEqCat R) where
  /-- `ω_A : A → A'`. -/
  wA : S.A →+* T.A
  /-- `ω_B : B → B'`. -/
  wB : S.B →+* T.B
  /-- `ω_P : P → P'`. -/
  wP : S.P → T.P
  /-- `ω_Q : Q → Q'`. -/
  wQ : S.Q → T.Q
  /-- `ω_P` est additive. -/
  wP_add : ∀ p p' : S.P, wP (p + p') = wP p + wP p'
  /-- `ω_P` est `A`-linéaire. -/
  wP_smulA : ∀ (a : S.A) (p : S.P), wP (a • p) = wA a • wP p
  /-- `ω_P` est `B`-linéaire (action à droite via `Bᵐᵒᵖ`). -/
  wP_smulB : ∀ (b : S.B) (p : S.P), wP (MulOpposite.op b • p) = MulOpposite.op (wB b) • wP p
  /-- `ω_Q` est additive. -/
  wQ_add : ∀ q q' : S.Q, wQ (q + q') = wQ q + wQ q'
  /-- `ω_Q` est `B`-linéaire. -/
  wQ_smulB : ∀ (b : S.B) (q : S.Q), wQ (b • q) = wB b • wQ q
  /-- `ω_Q` est `A`-linéaire (action à droite via `Aᵐᵒᵖ`). -/
  wQ_smulA : ∀ (a : S.A) (q : S.Q), wQ (MulOpposite.op a • q) = MulOpposite.op (wA a) • wQ q
  /-- Compatibilité avec `f` : `ω_A (f p q) = f' (ω_P p) (ω_Q q)`. -/
  map_f : ∀ p q, wA (S.d.f p q) = T.d.f (wP p) (wQ q)
  /-- Compatibilité avec `g` : `ω_B (g q p) = g' (ω_Q q) (ω_P p)`. -/
  map_g : ∀ q p, wB (S.d.g q p) = T.d.g (wQ q) (wP p)

namespace PreEqHom

variable {R : Type u} [CommRing R] {S T : PreEqCat R} (w : PreEqHom R S T)

/-- **Relation bilinéaire du document** (§1.4.1) pour `P` :
`ω_P (a · p · b) = ω_A(a) · ω_P(p) · ω_B(b)`. -/
@[simp] theorem map_apb (a : S.A) (b : S.B) (p : S.P) :
    w.wP (a • MulOpposite.op b • p) = w.wA a • MulOpposite.op (w.wB b) • w.wP p := by
  rw [w.wP_smulA, w.wP_smulB]

/-- **Relation bilinéaire du document** (§1.4.1) pour `Q` :
`ω_Q (b · q · a) = ω_B(b) · ω_Q(q) · ω_A(a)`. -/
@[simp] theorem map_bqa (b : S.B) (a : S.A) (q : S.Q) :
    w.wQ (b • MulOpposite.op a • q) = w.wB b • MulOpposite.op (w.wA a) • w.wQ q := by
  rw [w.wQ_smulB, w.wQ_smulA]

/-- Extensionnalité pour `PreEqHom` : deux morphismes sont égaux dès que leurs quatre
composantes de données le sont (les champs de preuve étant égaux par irrélevance). -/
theorem ext {w₁ w₂ : PreEqHom R S T} (hA : w₁.wA = w₂.wA) (hB : w₁.wB = w₂.wB)
    (hP : w₁.wP = w₂.wP) (hQ : w₁.wQ = w₂.wQ) : w₁ = w₂ := by
  cases w₁; cases w₂
  cases hA; cases hB; cases hP; cases hQ
  congr

end PreEqHom

/-- Structure de catégorie sur `PreEqCat R` (§1.4.1, l. 305–340) : la composition est
composante par composante, et les lois de catégorie sont déchargées par `cat_disch`. -/
instance PreEqCat.instCategory (R : Type u) [CommRing R] : Category (PreEqCat R) where
  Hom S T := PreEqHom R S T
  id S :=
    { wA := RingHom.id S.A
      wB := RingHom.id S.B
      wP := fun x => x
      wQ := fun x => x
      wP_add := fun _ _ => rfl
      wP_smulA := fun _ _ => rfl
      wP_smulB := fun _ _ => rfl
      wQ_add := fun _ _ => rfl
      wQ_smulB := fun _ _ => rfl
      wQ_smulA := fun _ _ => rfl
      map_f := fun _ _ => rfl
      map_g := fun _ _ => rfl }
  comp f g :=
    { wA := g.wA.comp f.wA
      wB := g.wB.comp f.wB
      wP := fun x => g.wP (f.wP x)
      wQ := fun x => g.wQ (f.wQ x)
      wP_add := fun p p' => by rw [f.wP_add, g.wP_add]
      wP_smulA := fun a p => by rw [f.wP_smulA, g.wP_smulA, RingHom.comp_apply]
      wP_smulB := fun b p => by rw [f.wP_smulB, g.wP_smulB, RingHom.comp_apply]
      wQ_add := fun q q' => by rw [f.wQ_add, g.wQ_add]
      wQ_smulB := fun b q => by rw [f.wQ_smulB, g.wQ_smulB, RingHom.comp_apply]
      wQ_smulA := fun a q => by rw [f.wQ_smulA, g.wQ_smulA, RingHom.comp_apply]
      map_f := fun p q => by rw [RingHom.comp_apply, f.map_f, g.map_f]
      map_g := fun q p => by rw [RingHom.comp_apply, f.map_g, g.map_g] }

namespace PreEqCat

variable {R : Type u} [CommRing R]

@[simp] theorem id_hom (S : PreEqCat R) : (𝟙 S : PreEqHom R S S).wA = RingHom.id S.A := rfl

@[simp] theorem id_homB (S : PreEqCat R) : (𝟙 S : PreEqHom R S S).wB = RingHom.id S.B := rfl

@[simp] theorem comp_hom {S T U : PreEqCat R} (f : S ⟶ T) (g : T ⟶ U) :
    ((f ≫ g) : PreEqHom R S U).wA = g.wA.comp f.wA := rfl

@[simp] theorem comp_homB {S T U : PreEqCat R} (f : S ⟶ T) (g : T ⟶ U) :
    ((f ≫ g) : PreEqHom R S U).wB = g.wB.comp f.wB := rfl

@[simp] theorem id_wP (S : PreEqCat R) : (𝟙 S : PreEqHom R S S).wP = fun x => x := rfl

@[simp] theorem id_wQ (S : PreEqCat R) : (𝟙 S : PreEqHom R S S).wQ = fun x => x := rfl

@[simp] theorem comp_wP {S T U : PreEqCat R} (f : S ⟶ T) (g : T ⟶ U) :
    ((f ≫ g) : PreEqHom R S U).wP = fun x => g.wP (f.wP x) := rfl

@[simp] theorem comp_wQ {S T U : PreEqCat R} (f : S ⟶ T) (g : T ⟶ U) :
    ((f ≫ g) : PreEqHom R S U).wQ = fun x => g.wQ (f.wQ x) := rfl

end PreEqCat

/-- Structure de catégorie sur `PointedAlgCat R` (§1.4.1, l. 342) : les morphismes sont les
`PointedAlgebraHom` (`Pointed.lean`), la composition est la composition des morphismes
d'anneaux sous-jacents, et les lois de catégorie sont déchargées par `cat_disch`. -/
instance PointedAlgCat.instCategory (R : Type u) [CommRing R] : Category (PointedAlgCat R) where
  Hom S T := PointedAlgebraHom R (toPointedAlgebra S) (toPointedAlgebra T)
  id S := { hom := RingHom.id S.carrier, map_e := rfl }
  comp f g :=
    { hom := g.hom.comp f.hom
      map_e := by rw [RingHom.comp_apply, f.map_e, g.map_e] }

namespace PointedAlgCat

variable {R : Type u} [CommRing R]

@[simp] theorem id_hom (S : PointedAlgCat R) :
    (𝟙 S : PointedAlgebraHom R (toPointedAlgebra S) (toPointedAlgebra S)).hom
      = RingHom.id S.carrier := rfl

@[simp] theorem comp_hom {S T U : PointedAlgCat R} (f : S ⟶ T) (g : T ⟶ U) :
    ((f ≫ g) : PointedAlgebraHom R (toPointedAlgebra S) (toPointedAlgebra U)).hom
      = g.hom.comp f.hom := rfl

end PointedAlgCat

/-! ### Sous-catégories pleines `R-𝔐𝔬𝔯` et `R-𝔢𝔮` (§1.4.3, §1.4.4) -/

/-- Propriété des objets de `PointedAlgCat R` d'être des algèbres de Morita (§1.4.3, def 1.4.3) :
`Pierce.IsFull e ∧ Pierce.IsFull (1 - e)` (`IsMoritaAlgebra`, `Pointed.lean`). -/
def moritaObjProp (R : Type u) [CommRing R] : ObjectProperty (PointedAlgCat R) :=
  fun S => IsMoritaAlgebra R S.carrier S.e

/-- La sous-catégorie pleine `R-𝔐𝔬𝔯` des algèbres de Morita (§1.4.3) : les objets de
`PointedAlgCat R` vérifiant `IsMoritaAlgebra`. Sa structure de catégorie est fournie
automatiquement par `FullSubcategory.category`. -/
abbrev MoritaAlgSubcat (R : Type u) [CommRing R] : Type _ :=
  (moritaObjProp R).FullSubcategory

/-- Propriété des objets de `PreEqCat R` d'être des données d'équivalence : surjectivité de
`f` et `g` (§1.3, « donnée d'équivalence » ; cf. `EquivalenceContext`, `Pointed.lean`).
La surjectivité est exprimée sous la forme « somme finie de produits », traduisant fidèlement
le tenseur `P ⊗_B Q → A` du document (cf. `Morita_gauche.tex`, §1.3.2) et les lemmes
`Pierce.surj_u` / `Pierce.surj_v` (`PierceSurj.lean`). -/
def eqDataObjProp (R : Type u) [CommRing R] : ObjectProperty (PreEqCat R) :=
  fun S =>
    (∀ a : S.A, ∃ l : List (S.P × S.Q), (l.map fun pq => S.d.f pq.1 pq.2).sum = a) ∧
      (∀ b : S.B, ∃ l : List (S.Q × S.P), (l.map fun qp => S.d.g qp.1 qp.2).sum = b)

/-- La sous-catégorie pleine `R-𝔢𝔮` des données d'équivalence (§1.4.4). -/
abbrev EqSubcat (R : Type u) [CommRing R] : Type _ := (eqDataObjProp R).FullSubcategory
