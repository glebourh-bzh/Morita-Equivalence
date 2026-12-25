/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/
import Mathlib.Algebra.Algebra.Opposite
import Moritaéquivalence.Basic

/-!
# Direction réciproque de la proposition 1.4.1

Proposition 1.4.1 du document : l'ensemble `((a p; q b))` muni de l'addition composante à
composante et du produit « matriciel » est une `R`-algèbre **si et seulement si** la donnée
`(A, B, P, Q, f, g)` est une donnée de pré-équivalence.

La direction « donnée de pré-équivalence ⇒ algèbre » est `MoritaAlg.instRing`
(`MoritaAlgebra.lean`). Ce fichier formalise la direction réciproque dans sa forme algébrique
accessible : **extraire les deux règles d'associativité** `(p·q)·p' = p·(q·p')` et
`(q·p)·q' = q·(p·q')` de l'associativité du produit matriciel.

On introduit `Mat4 A B P Q`, l'ensemble à quatre composantes *sans* paramètre de donnée, et
`mulMat f g`, le produit matriciel construit à partir de deux applications `f : P → Q → A` et
`g : Q → P → B`. En spécialisant l'associativité à des triplets convenables — `(0,p,0,0)`,
`(0,0,q,0)`, `(0,p',0,0)` pour la règle de gauche (lecture de la composante (1,2)) ;
`(0,0,q,0)`, `(0,p,0,0)`, `(0,q',0)` pour la règle de droite (lecture de la composante (2,1)) —
on obtient `assoc_left_of_mul_assoc` et `assoc_right_of_mul_assoc`. Le théorème
`toPreEquivalenceData` réassemble alors une `PreEquivalenceData` complète dès que `f` et `g`
satisfont les lois de bilinéarité/balancement (`BilinearData`) et que le produit matriciel est
associatif.

Les lois de `R`-centralité (`MoritaContext.central_P` / `central_Q`), nécessaires pour le niveau
« `R`-algèbre », restent des hypothèses distinctes : elles ne se déduisent pas de l'associativité
du produit matriciel.
-/

set_option linter.unusedSectionVars false

open MulOpposite

universe u

/-- L'ensemble `((a p; q b))` à quatre composantes, **sans** paramètre de donnée : c'est le
support sur lequel on définit le produit matriciel de la proposition 1.4.1. -/
@[ext] structure Mat4 (A B P Q : Type u)
    [Ring A] [Ring B]
    [AddCommGroup P] [Module A P] [Module Bᵐᵒᵖ P] [SMulCommClass A Bᵐᵒᵖ P]
    [AddCommGroup Q] [Module B Q] [Module Aᵐᵒᵖ Q] [SMulCommClass B Aᵐᵒᵖ Q] where
  /-- (1,1)-entry: element of `A`. -/
  aa : A
  /-- (1,2)-entry: element of `P`. -/
  pp : P
  /-- (2,1)-entry: element of `Q`. -/
  qq : Q
  /-- (2,2)-entry: element of `B`. -/
  bb : B

namespace Mat4

variable {A B P Q : Type u} [Ring A] [Ring B]
  [AddCommGroup P] [Module A P] [Module Bᵐᵒᵖ P] [SMulCommClass A Bᵐᵒᵖ P]
  [AddCommGroup Q] [Module B Q] [Module Aᵐᵒᵖ Q] [SMulCommClass B Aᵐᵒᵖ Q]

/-- The matrix-like product of §1.4 built from two maps `f : P → Q → A` and `g : Q → P → B`. -/
def mulMat (f : P → Q → A) (g : Q → P → B) :
    Mat4 A B P Q → Mat4 A B P Q → Mat4 A B P Q :=
  fun x y => ⟨x.aa * y.aa + f x.pp y.qq,
    x.aa • y.pp + op y.bb • x.pp,
    op y.aa • x.qq + x.bb • y.qq,
    g x.qq y.pp + x.bb * y.bb⟩

@[simp] theorem mulMat_aa (f : P → Q → A) (g : Q → P → B) (x y : Mat4 A B P Q) :
    (mulMat f g x y).aa = x.aa * y.aa + f x.pp y.qq := rfl
@[simp] theorem mulMat_pp (f : P → Q → A) (g : Q → P → B) (x y : Mat4 A B P Q) :
    (mulMat f g x y).pp = x.aa • y.pp + op y.bb • x.pp := rfl
@[simp] theorem mulMat_qq (f : P → Q → A) (g : Q → P → B) (x y : Mat4 A B P Q) :
    (mulMat f g x y).qq = op y.aa • x.qq + x.bb • y.qq := rfl
@[simp] theorem mulMat_bb (f : P → Q → A) (g : Q → P → B) (x y : Mat4 A B P Q) :
    (mulMat f g x y).bb = g x.qq y.pp + x.bb * y.bb := rfl

/-! ### Extraction of the two associativity rules -/

/-- The left associativity rule `(p·q)·p' = p·(q·p')` follows from associativity of the matrix
product, by reading the (1,2)-component of `x * (y * z) = (x * y) * z` for
`x = (0,p,0,0)`, `y = (0,0,q,0)`, `z = (0,p',0,0)`. -/
theorem assoc_left_of_mul_assoc {f : P → Q → A} {g : Q → P → B}
    (h_assoc : ∀ x y z : Mat4 A B P Q,
      mulMat f g x (mulMat f g y z) = mulMat f g (mulMat f g x y) z)
    (p : P) (q : Q) (p' : P) : f p q • p' = op (g q p') • p := by
  have h := h_assoc (⟨0, p, 0, 0⟩ : Mat4 A B P Q) (⟨0, 0, q, 0⟩) (⟨0, p', 0, 0⟩)
  have hpp := congrArg Mat4.pp h
  simp at hpp
  exact hpp.symm

/-- The right associativity rule `(q·p)·q' = q·(p·q')` follows from associativity of the matrix
product, by reading the (2,1)-component for `x = (0,0,q,0)`, `y = (0,p,0,0)`, `z = (0,q',0)`. -/
theorem assoc_right_of_mul_assoc {f : P → Q → A} {g : Q → P → B}
    (h_assoc : ∀ x y z : Mat4 A B P Q,
      mulMat f g x (mulMat f g y z) = mulMat f g (mulMat f g x y) z)
    (q : Q) (p : P) (q' : Q) : g q p • q' = op (f p q') • q := by
  have h := h_assoc (⟨0, 0, q, 0⟩ : Mat4 A B P Q) (⟨0, p, 0, 0⟩) (⟨0, 0, q', 0⟩)
  have hqq := congrArg Mat4.qq h
  simp at hqq
  exact hqq.symm

/-! ### Assembly of a pre-equivalence data -/

/-- The bilinearity and balancing laws of a pre-equivalence data, **except** the two
associativity rules (which are recovered from matrix associativity). -/
structure BilinearData (f : P → Q → A) (g : Q → P → B) where
  /-- `f` is additive in its first argument. -/
  f_add : ∀ p p' q, f (p + p') q = f p q + f p' q
  /-- `f` is additive in its second argument. -/
  f_add_right : ∀ p q q', f p (q + q') = f p q + f p q'
  /-- `g` is additive in its first argument. -/
  g_add : ∀ q q' p, g (q + q') p = g q p + g q' p
  /-- `g` is additive in its second argument. -/
  g_add_right : ∀ q p p', g q (p + p') = g q p + g q p'
  /-- Left `A`-linearity of `f`. -/
  f_smul_left : ∀ (a : A) p q, f (a • p) q = a * f p q
  /-- Right `A`-linearity of `f` (Q is a right A-module). -/
  f_smul_right : ∀ p (a : A) q, f p (op a • q) = f p q * a
  /-- Balancing of `f` over `B`. -/
  f_balanced : ∀ (b : B) p q, f (op b • p) q = f p (b • q)
  /-- Left `B`-linearity of `g`. -/
  g_smul_left : ∀ (b : B) q p, g (b • q) p = b * g q p
  /-- Right `B`-linearity of `g` (P is a right B-module). -/
  g_smul_right : ∀ q (b : B) p, g q (op b • p) = g q p * b
  /-- Balancing of `g` over `A`. -/
  g_balanced : ∀ (a : A) q p, g (op a • q) p = g q (a • p)

/-- **Direction réciproque de 1.4.1.** If `f` and `g` are bimodule morphisms (in the
element-wise sense, `BilinearData`) and the matrix product built from them is associative, then
`(A, B, P, Q, f, g)` is a pre-equivalence data: the two associativity rules are extracted from
matrix associativity. -/
def toPreEquivalenceData {f : P → Q → A} {g : Q → P → B} (h : BilinearData f g)
    (h_assoc : ∀ x y z : Mat4 A B P Q,
      mulMat f g x (mulMat f g y z) = mulMat f g (mulMat f g x y) z) :
    PreEquivalenceData A B P Q where
  f := f
  g := g
  f_add := h.f_add
  f_add_right := h.f_add_right
  g_add := h.g_add
  g_add_right := h.g_add_right
  f_smul_left := h.f_smul_left
  f_smul_right := h.f_smul_right
  f_balanced := h.f_balanced
  g_smul_left := h.g_smul_left
  g_smul_right := h.g_smul_right
  g_balanced := h.g_balanced
  assoc_left := assoc_left_of_mul_assoc h_assoc
  assoc_right := assoc_right_of_mul_assoc h_assoc

end Mat4
