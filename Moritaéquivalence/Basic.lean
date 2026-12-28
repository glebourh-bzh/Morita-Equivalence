/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/

import Mathlib.RingTheory.Morita.Basic
import Mathlib.Algebra.Algebra.Opposite

/-!
# R-Morita-équivalence

Formalization of the document `Morita_gauche.tex` (section 1).

Main definitions:
* notation `A ⊩[R] B` for `IsMoritaEquivalent R A B` (R-Morita equivalence);
* `PreEquivalenceData` : pre-equivalence data `(A, B, P, Q, f, g)`;
* `IsEquivalenceData` : equivalence data.
-/

open CategoryTheory

/-- Notation for R-Morita equivalence: `A ⊩[R] B` means that the categories of left
A-modules and left B-modules are R-linearly equivalent (section 1.2 of the document). -/
notation:50 A " ⊩[" R "] " B => IsMoritaEquivalent R A B

section MoritaEquivBasics
universe u
variable (R : Type*) [CommRing R]
variable (A B : Type u) [Ring A] [Algebra R A] [Ring B] [Algebra R B]

/-- 1.2: Morita equivalence is reflexive. -/
theorem morita_refl : A ⊩[R] A := .refl R A

/-- 1.2: Morita equivalence is symmetric. -/
theorem morita_symm (h : A ⊩[R] B) : B ⊩[R] A := .symm R h

/-- 1.2: Morita equivalence is transitive. -/
theorem morita_trans {C : Type u} [Ring C] [Algebra R C]
    (h : A ⊩[R] B) (h' : B ⊩[R] C) : A ⊩[R] C := .trans R h h'

/-- Isomorphic R-algebras are Morita equivalent. -/
theorem morita_of_algEquiv (f : A ≃ₐ[R] B) : A ⊩[R] B := .of_algEquiv R f

end MoritaEquivBasics

section PreEquivalence
variable (A B : Type*) [Ring A] [Ring B]

/-- Pre-equivalence data `(A, B, P, Q, f, g)` (section 1.3 of the document).

`P` is an `A`-`B` bimodule and `Q` a `B`-`A` bimodule. The maps `f` and `g` play the role of
bimodule morphisms `f : P ⊗_B Q → A` and `g : Q ⊗_A P → B`; since Mathlib provides no balanced
tensor product over a non-commutative ring, they are written element-wise, exactly as the
associativity rules of the document: `f p q = p · q` and `g q p = q · p`. -/
structure PreEquivalenceData
    (P Q : Type*)
    [AddCommGroup P] [Module A P] [Module Bᵐᵒᵖ P] [SMulCommClass A Bᵐᵒᵖ P]
    [AddCommGroup Q] [Module B Q] [Module Aᵐᵒᵖ Q] [SMulCommClass B Aᵐᵒᵖ Q] where
  /-- `f (p ⊗ q) = p · q`, value in `A`. -/
  f : P → Q → A
  /-- `g (q ⊗ p) = q · p`, value in `B`. -/
  g : Q → P → B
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
  f_smul_right : ∀ p (a : A) q, f p (MulOpposite.op a • q) = f p q * a
  /-- Balancing of `f` over `B`. -/
  f_balanced : ∀ (b : B) p q, f (MulOpposite.op b • p) q = f p (b • q)
  /-- Left `B`-linearity of `g`. -/
  g_smul_left : ∀ (b : B) q p, g (b • q) p = b * g q p
  /-- Right `B`-linearity of `g` (P is a right B-module). -/
  g_smul_right : ∀ q (b : B) p, g q (MulOpposite.op b • p) = g q p * b
  /-- Balancing of `g` over `A`. -/
  g_balanced : ∀ (a : A) q p, g (MulOpposite.op a • q) p = g q (a • p)
  /-- Associativity rule `(p · q) · p' = p · (q · p')`. -/
  assoc_left : ∀ p q p', f p q • p' = MulOpposite.op (g q p') • p
  /-- Associativity rule `(q · p) · q' = q · (p · q')`. -/
  assoc_right : ∀ q p q', g q p • q' = MulOpposite.op (f p q') • q

/-- Equivalence data: a pre-equivalence data where `f` and `g` are surjective, hence
isomorphisms (theorem 1.3.2 of the document).

Surjectivity is expressed as « finite sum of products », faithfully mirroring the document's
tensor product `P ⊗_B Q → A` (cf. `Morita_gauche.tex`, §1.3.2) : every element of `A` is a finite
sum `Σᵢ f (pᵢ) (qᵢ)`, not a single product. This matches `Pierce.surj_u` / `Pierce.surj_v`
(`PierceSurj.lean`), which provide exactly this decomposition. -/
structure IsEquivalenceData
    (P Q : Type*)
    [AddCommGroup P] [Module A P] [Module Bᵐᵒᵖ P] [SMulCommClass A Bᵐᵒᵖ P]
    [AddCommGroup Q] [Module B Q] [Module Aᵐᵒᵖ Q] [SMulCommClass B Aᵐᵒᵖ Q] extends
    PreEquivalenceData A B P Q where
  /-- `f` is surjective: every element of `A` is a finite sum `Σᵢ f (pᵢ) (qᵢ)`. -/
  f_surj : ∀ a : A, ∃ l : List (P × Q), (l.map fun pq => f pq.1 pq.2).sum = a
  /-- `g` is surjective: every element of `B` is a finite sum `Σⱼ g (qⱼ) (pⱼ)`. -/
  g_surj : ∀ b : B, ∃ l : List (Q × P), (l.map fun qp => g qp.1 qp.2).sum = b

end PreEquivalence
