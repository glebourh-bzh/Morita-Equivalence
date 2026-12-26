/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/

import Mathlib.Algebra.Algebra.Opposite
import Moritaéquivalence.Basic
import Moritaéquivalence.MoritaAlgebra
import Moritaéquivalence.Pierce

/-!
# Algèbres pointées et algèbres de Morita (§1.4.1–§1.4.3)

Le document introduit deux notions :

* **`R`-algèbre pointée** (§1.4.1, l. 342) : couple `(A, e)` où `A` est une `R`-algèbre et `e` un
  idempotent. Un morphisme `f : (A, e_A) → (B, e_B)` est un morphisme de `R`-algèbres tel que
  `f (e_A) = e_B`. Cela définit la catégorie `R-𝔞𝔩𝔤*`.
* **algèbre de Morita** (§1.4.3, définition 1.4.3) : algèbre pointée `(A, e)` telle que
  `AeA = A(1-e)A = A`.

Le théorème 1.4.3 affirme l'équivalence de catégories `R-𝔢𝔮 ≃ R-𝔐𝔬𝔯`. Sa direction
« donnée d'équivalence ⇒ algèbre de Morita » passe par le foncteur `𝔐`, qui envoie une donnée
d'équivalence `(A, B, P, Q, f, g)` sur l'algèbre de Morita `MoritaAlg R A B P Q d` pointée par
l'idempotent `e = (1 0; 0 0)` (`MoritaAlg.idem`).

Ce fichier formalise :
* les `R`-algèbres pointées et leurs morphismes (§1.4.1) ;
* la définition 1.4.3 d'algèbre de Morita, via `Pierce.IsFull` ;
* la **décomposition de Pierce dans `MoritaAlg`** : les quatre produits `e·x·e`, `e·x·(1-e)`,
  `(1-e)·x·e`, `(1-e)·x·(1-e)` redonnent exactement les quatre composantes matricielles de `x`.
  C'est le pont entre `Pierce.lean` et `MoritaAlgebra.lean`.

Les deux foncteurs `𝔐` et `𝔓` eux-mêmes (qui exigeraient la théorie des catégories de modules)
ne sont pas formalisés.
-/

open MulOpposite

set_option linter.style.longLine false
set_option linter.unusedSimpArgs false

universe u v w

/-! ### `R`-algèbres pointées (§1.4.1) -/

/-- `R`-algèbre pointée (§1.4.1, l. 342) : couple `(A, e)` où `A` est une `R`-algèbre et `e` un
idempotent de `A`. -/
structure PointedAlgebra (R : Type u) (A : Type v) [CommRing R] [Ring A] [Algebra R A] where
  /-- L'idempotent `e`. -/
  e : A
  /-- Condition d'idempotence : `e * e = e`. -/
  e_idem : e * e = e

/-- Morphisme de `R`-algèbres pointées (§1.4.1, l. 342) : morphisme de `R`-algèbres
`f : A → B` tel que `f (e_A) = e_B`. -/
structure PointedAlgebraHom (R : Type u) {A : Type v} {B : Type w}
    [CommRing R] [Ring A] [Algebra R A] [Ring B] [Algebra R B]
    (S : PointedAlgebra R A) (T : PointedAlgebra R B) where
  /-- Le morphisme de `R`-algèbres sous-jacent. -/
  hom : A →+* B
  /-- Compatibilité avec les idempotents : `f (e_A) = e_B`. -/
  map_e : hom S.e = T.e

/-- Extensionnalité : deux morphismes d'algèbres pointées sont égaux dès que leurs morphismes
sous-jacents le sont (le champ `map_e` étant une preuve, il est égal par irrélevance). -/
theorem PointedAlgebraHom.ext {R : Type u} {A : Type v} {B : Type w} [CommRing R] [Ring A]
    [Algebra R A] [Ring B] [Algebra R B] {S : PointedAlgebra R A} {T : PointedAlgebra R B}
    {f g : PointedAlgebraHom R S T} (h : f.hom = g.hom) : f = g := by
  cases f; cases g
  cases h
  congr

/-! ### Algèbres de Morita (§1.4.3) -/

/-- **Algèbre de Morita** (§1.4.3, définition 1.4.3) : algèbre pointée `(A, e)` telle que
`AeA = A(1-e)A = A`. Les deux conditions sont portées par `Pierce.IsFull`. -/
def IsMoritaAlgebra (R : Type u) (A : Type v) [CommRing R] [Ring A] [Algebra R A] (e : A) :
    Prop :=
  Pierce.IsFull e ∧ Pierce.IsFull (1 - e)

/-- Contexte d'équivalence (§1.3.1) : un contexte de Morita dont `f` et `g` sont surjectives,
autrement dit une donnée d'équivalence. -/
structure EquivalenceContext (R A B P Q : Type u)
    [CommRing R] [Ring A] [Algebra R A] [Ring B] [Algebra R B]
    [AddCommGroup P] [Module R P] [Module A P] [Module Bᵐᵒᵖ P] [IsScalarTower R A P]
    [SMulCommClass A Bᵐᵒᵖ P]
    [AddCommGroup Q] [Module R Q] [Module B Q] [Module Aᵐᵒᵖ Q] [IsScalarTower R B Q]
    [SMulCommClass B Aᵐᵒᵖ Q]
    extends MoritaContext R A B P Q where
  /-- `f : P ⊗_B Q → A` est surjective : tout élément de `A` est une somme finie `Σᵢ f (pᵢ) (qᵢ)`. -/
  f_surj : ∀ a : A, ∃ l : List (P × Q), (l.map fun pq => f pq.1 pq.2).sum = a
  /-- `g : Q ⊗_A P → B` est surjective : tout élément de `B` est une somme finie `Σⱼ g (qⱼ) (pⱼ)`. -/
  g_surj : ∀ b : B, ∃ l : List (Q × P), (l.map fun qp => g qp.1 qp.2).sum = b

namespace MoritaAlg

variable {R A B P Q : Type u} [CommRing R] [Ring A] [Algebra R A] [Ring B] [Algebra R B]
variable [AddCommGroup P] [Module R P] [Module A P] [Module Bᵐᵒᵖ P] [IsScalarTower R A P]
  [SMulCommClass A Bᵐᵒᵖ P]
variable [AddCommGroup Q] [Module R Q] [Module B Q] [Module Aᵐᵒᵖ Q] [IsScalarTower R B Q]
  [SMulCommClass B Aᵐᵒᵖ Q]

/-- L'idempotent `e = (1 0; 0 0)` du §1.4.3 : c'est l'idempotent utilisé par le foncteur `𝔐`
(théorème 1.4.2) et par la définition 1.4.3 des algèbres de Morita. -/
def idem (d : MoritaContext R A B P Q) : MoritaAlg R A B P Q d := ⟨1, 0, 0, 0⟩

/-- `1 - e = (0 0; 0 1)`, l'idempotent complémentaire de `MoritaAlg.idem`. -/
def oneSubIdem (d : MoritaContext R A B P Q) : MoritaAlg R A B P Q d := ⟨0, 0, 0, 1⟩

@[simp] theorem idem_aa (d : MoritaContext R A B P Q) : (idem d).aa = 1 := rfl
@[simp] theorem idem_pp (d : MoritaContext R A B P Q) : (idem d).pp = 0 := rfl
@[simp] theorem idem_qq (d : MoritaContext R A B P Q) : (idem d).qq = 0 := rfl
@[simp] theorem idem_bb (d : MoritaContext R A B P Q) : (idem d).bb = 0 := rfl

@[simp] theorem oneSubIdem_aa (d : MoritaContext R A B P Q) : (oneSubIdem d).aa = 0 := rfl
@[simp] theorem oneSubIdem_pp (d : MoritaContext R A B P Q) : (oneSubIdem d).pp = 0 := rfl
@[simp] theorem oneSubIdem_qq (d : MoritaContext R A B P Q) : (oneSubIdem d).qq = 0 := rfl
@[simp] theorem oneSubIdem_bb (d : MoritaContext R A B P Q) : (oneSubIdem d).bb = 1 := rfl

/-- `e = (1 0; 0 0)` est idempotent. -/
theorem idem_idem (d : MoritaContext R A B P Q) : idem d * idem d = idem d := by
  ext <;> simp [idem]

/-- `1 - e = (0 0; 0 1)` est idempotent. -/
theorem oneSubIdem_idem (d : MoritaContext R A B P Q) :
    oneSubIdem d * oneSubIdem d = oneSubIdem d := by
  ext <;> simp [oneSubIdem]

/-- Le complément de `e` dans l'algèbre de Morita est `oneSubIdem`. -/
theorem one_sub_idem (d : MoritaContext R A B P Q) : 1 - idem d = oneSubIdem d := by
  ext <;> simp [idem, oneSubIdem]

/-! ### Décomposition de Pierce dans l'algèbre de Morita -/

/-- Dans `MoritaAlg`, la composante `eAe` de la décomposition de Pierce relative à
`e = (1 0; 0 0)` est la partie `(x 0; 0 0)`. -/
theorem idem_mul_mul_idem (x : MoritaAlg R A B P Q d) :
    idem d * x * idem d = ⟨x.aa, 0, 0, 0⟩ := by
  ext <;> simp [idem]

/-- La composante `eA1e` est la partie `(0 x; 0 0)`. -/
theorem idem_mul_mul_oneSubIdem (x : MoritaAlg R A B P Q d) :
    idem d * x * oneSubIdem d = ⟨0, x.pp, 0, 0⟩ := by
  ext <;> simp [idem, oneSubIdem]

/-- La composante `A1eA` est la partie `(0 0; x 0)`. -/
theorem oneSubIdem_mul_mul_idem (x : MoritaAlg R A B P Q d) :
    oneSubIdem d * x * idem d = ⟨0, 0, x.qq, 0⟩ := by
  ext <;> simp [idem, oneSubIdem]

/-- La composante `A1eA1` est la partie `(0 0; 0 x)`. -/
theorem oneSubIdem_mul_mul_oneSubIdem (x : MoritaAlg R A B P Q d) :
    oneSubIdem d * x * oneSubIdem d = ⟨0, 0, 0, x.bb⟩ := by
  ext <;> simp [oneSubIdem]

/-- **Décomposition de Pierce dans l'algèbre de Morita.**

Pour l'idempotent `e = (1 0; 0 0)` du §1.4.3, la décomposition de Pierce (§1.4.2) d'un élément
`x = (a p; q b)` de `MoritaAlg` s'écrit avec les quatre produits `e·x·e`, `e·x·(1-e)`,
`(1-e)·x·e`, `(1-e)·x·(1-e)`. La preuve injecte `Pierce.decomposition` dans `MoritaAlg`, qui
porte une instance `Ring` (`MoritaAlg.instRing`) : c'est le lien entre `Pierce.lean` et
`MoritaAlgebra.lean`. -/
theorem pierce_decomposition (x : MoritaAlg R A B P Q d) :
    idem d * x * idem d + idem d * x * (1 - idem d) +
      (1 - idem d) * x * idem d + (1 - idem d) * x * (1 - idem d) = x :=
  Pierce.decomposition (idem d) x

/-- Les quatre composantes matricielles recomposent `x` : c'est la décomposition de Pierce
écrite dans la base des blocs. -/
theorem pierce_sum (x : MoritaAlg R A B P Q d) :
    ⟨x.aa, 0, 0, 0⟩ + ⟨0, x.pp, 0, 0⟩ + ⟨0, 0, x.qq, 0⟩ + ⟨0, 0, 0, x.bb⟩ = x := by
  ext <;> simp

/-! ### Direction 2 du théorème 1.4.4 : l'algèbre de Morita est bien pointée-pleine -/

/-- **`MoritaAlg.idem` est plein dès que `g` est surjective.**

Le théorème 1.4.4 du document (direction « donnée d'équivalence ⇒ algèbre de Morita ») affirme
que l'algèbre de Morita `MoritaAlg R A B P Q d`, pointée par `e = (1 0; 0 0)`, est une algèbre
de Morita au sens de la définition 1.4.3, c'est-à-dire `AeA = A(1-e)A = A`. La moitié
`AeA = A` se ramène à la surjectivité de `g : Q ⊗_A P → B`, sous la forme « somme finie de
produits » (cf. `EquivalenceContext.g_surj`) :

* `idem d * idem d * idem d = idem d` (idempotence) fournit la composante (1,1) ;
* chaque couple `(q, p)` donne `(0 0; q 0) * e * (0 p; 0 0) = (0 0; 0 g q p)`, et la somme
  sur la liste fournie par `g_surj 1` vaut `⟨0, 0, 0, Σ g qⱼ pⱼ⟩ = ⟨0, 0, 0, 1⟩ = oneSubIdem d`.

Comme `1 = e + (1-e)`, l'unité est dans la fermeture additive des produits `a * e * b`. -/
theorem idem_isFull_of_g_surj (d : MoritaContext R A B P Q)
    (hg : ∀ b : B, ∃ l : List (Q × P), (l.map fun qp => d.g qp.1 qp.2).sum = b) :
    Pierce.IsFull (idem d) := by
  obtain ⟨l, hl⟩ := hg 1
  -- Somme des produits matriciels `(⟨0,0,q,0⟩, ⟨0,p,0,0⟩)` le long de la liste.
  -- (induction sur une variable générale `k`, car `hl` dépend de `l` ; la forme de `h2`
  --  reproduit exactement celle du but, avec `List.map` appliqué à `k.map`.)
  have h2 : ∀ k : List (Q × P),
      (List.map (fun p => p.1 * idem d * p.2)
        (k.map (fun qp => (⟨0, 0, qp.1, 0⟩, ⟨0, qp.2, 0, 0⟩)))).sum
        = ⟨0, 0, 0, (k.map fun qp => d.g qp.1 qp.2).sum⟩ := by
    intro k
    induction k with
    | nil => ext <;> simp
    | cons qp qs ih =>
        simp only [List.map_cons, List.sum_cons, ih]
        have h : (⟨0, 0, qp.1, 0⟩ : MoritaAlg R A B P Q d) * idem d * ⟨0, qp.2, 0, 0⟩
            = ⟨0, 0, 0, d.g qp.1 qp.2⟩ := by ext <;> simp [idem]
        rw [h]
        ext <;> simp
  have h1 : idem d * idem d * idem d = idem d := by
    rw [mul_assoc, idem_idem d, idem_idem d]
  -- `1 = idem + oneSubIdem = idem*idem*idem + Σ (⟨0,0,q,0⟩ * idem * ⟨0,p,0,0⟩)`
  have key : (List.map (fun p => p.1 * idem d * p.2)
      ((idem d, idem d) :: l.map (fun qp => (⟨0, 0, qp.1, 0⟩, ⟨0, qp.2, 0, 0⟩)))).sum = 1 := by
    simp only [List.map_cons, List.sum_cons, h1, h2 l, hl]
    ext <;> simp [idem, oneSubIdem]
  exact Pierce.IsFull.of_list (idem d) key

/-- **`MoritaAlg.oneSubIdem` est plein dès que `f` est surjective.**

Autre moitié de la définition 1.4.3, à savoir `A(1-e)A = A` pour `e = (1 0; 0 0)` ; on utilise
`1 - e = oneSubIdem d = (0 0; 0 1)`. Elle se ramène à la surjectivité de `f : P ⊗_B Q → A`,
sous la forme « somme finie de produits » (cf. `EquivalenceContext.f_surj`), via :

* `(0 p; q 0) * (1-e) * (0 0; q' 0) = (f p q' 0; 0 0)`, qui fournit la composante (1,1) ; la
  somme sur la liste fournie par `f_surj 1` vaut `⟨Σ f pᵢ qᵢ, 0, 0, 0⟩ = ⟨1, 0, 0, 0⟩ = idem d` ;
* `(1-e) * (1-e) * (1-e) = 1-e`, qui fournit la composante (2,2).

Comme `1 = e + (1-e)`, l'unité est dans la fermeture additive des produits `a * (1-e) * b`. -/
theorem oneSubIdem_isFull_of_f_surj (d : MoritaContext R A B P Q)
    (hf : ∀ a : A, ∃ l : List (P × Q), (l.map fun pq => d.f pq.1 pq.2).sum = a) :
    Pierce.IsFull (oneSubIdem d) := by
  obtain ⟨l, hl⟩ := hf 1
  -- Somme des produits matriciels `(⟨0,p,q,0⟩, ⟨0,0,q,0⟩)` le long de la liste.
  -- (induction sur une variable générale `k`, car `hl` dépend de `l` ; la forme de `h2`
  --  reproduit exactement celle du but, avec `List.map` appliqué à `k.map`.)
  have h2 : ∀ k : List (P × Q),
      (List.map (fun p => p.1 * oneSubIdem d * p.2)
        (k.map (fun pq => (⟨0, pq.1, pq.2, 0⟩, ⟨0, 0, pq.2, 0⟩)))).sum
        = ⟨(k.map fun pq => d.f pq.1 pq.2).sum, 0, 0, 0⟩ := by
    intro k
    induction k with
    | nil => ext <;> simp
    | cons pq qs ih =>
        simp only [List.map_cons, List.sum_cons, ih]
        have h : (⟨0, pq.1, pq.2, 0⟩ : MoritaAlg R A B P Q d) * oneSubIdem d
            * ⟨0, 0, pq.2, 0⟩ = ⟨d.f pq.1 pq.2, 0, 0, 0⟩ := by ext <;> simp [oneSubIdem]
        rw [h]
        ext <;> simp
  have h1 : oneSubIdem d * oneSubIdem d * oneSubIdem d = oneSubIdem d := by
    rw [oneSubIdem_idem d, oneSubIdem_idem d]
  -- `1 = oneSubIdem + idem = oneSubIdem*oneSubIdem*oneSubIdem + Σ (⟨0,p,q,0⟩ * (1-e) * ⟨0,0,q,0⟩)`
  have key : (List.map (fun p => p.1 * oneSubIdem d * p.2)
      ((oneSubIdem d, oneSubIdem d) ::
        l.map (fun pq => (⟨0, pq.1, pq.2, 0⟩, ⟨0, 0, pq.2, 0⟩)))).sum = 1 := by
    simp only [List.map_cons, List.sum_cons, h1, h2 l, hl]
    ext <;> simp [idem, oneSubIdem]
  exact Pierce.IsFull.of_list (oneSubIdem d) key

end MoritaAlg

variable {R A B P Q : Type u} [CommRing R] [Ring A] [Algebra R A] [Ring B] [Algebra R B]
variable [AddCommGroup P] [Module R P] [Module A P] [Module Bᵐᵒᵖ P] [IsScalarTower R A P]
  [SMulCommClass A Bᵐᵒᵖ P]
variable [AddCommGroup Q] [Module R Q] [Module B Q] [Module Aᵐᵒᵖ Q] [IsScalarTower R B Q]
  [SMulCommClass B Aᵐᵒᵖ Q]

/-- **Direction 2 du théorème 1.4.4 du document** : toute donnée d'équivalence
(`MoritaContext` dont `f` et `g` sont surjectives) donne une algèbre de Morita.

Le foncteur `𝔐` du document envoie une donnée d'équivalence `(A, B, P, Q, f, g)` sur l'algèbre
pointée `(MoritaAlg R A B P Q d, e)` avec `e = (1 0; 0 0)` ; ce théorème vérifie que ce pointé
satisfait bien les deux conditions `AeA = A` et `A(1-e)A = A` de la définition 1.4.3.

La réciproque (théorème 1.4.4, direction « algèbre de Morita ⇒ donnée d'équivalence ») passe par
le foncteur `𝔓` et la décomposition de Pierce ; sa partie « surjectivité de `u` et `v` » est
formalisée dans `PierceSurj.lean` (`Pierce.surj_u`, `Pierce.surj_v`), mais le foncteur `𝔓` lui-même
exige la théorie des catégories de modules et n'est pas formalisé. -/
theorem moritaAlg_isMoritaAlgebra (h : EquivalenceContext R A B P Q) :
    IsMoritaAlgebra R (MoritaAlg R A B P Q h.toMoritaContext)
      (MoritaAlg.idem h.toMoritaContext) := by
  refine ⟨MoritaAlg.idem_isFull_of_g_surj h.toMoritaContext h.g_surj, ?_⟩
  rw [MoritaAlg.one_sub_idem h.toMoritaContext]
  exact MoritaAlg.oneSubIdem_isFull_of_f_surj h.toMoritaContext h.f_surj
