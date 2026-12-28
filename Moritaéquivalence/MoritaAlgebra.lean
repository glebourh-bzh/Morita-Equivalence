/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/

import Mathlib.RingTheory.Morita.Basic
import Mathlib.Algebra.Algebra.Opposite
import Mathlib.Tactic.Abel
import Moritaéquivalence.Basic

/-!
# Algèbres de Morita

Formalization of §1.4 of `Morita_gauche.tex`.

To a pre-equivalence data `(A, B, P, Q, f, g)` one associates the set

```
( a  p )
( q  b )        with `a ∈ A`, `p ∈ P`, `q ∈ Q`, `b ∈ B`,
```

endowed with component-wise addition and the "matrix-like" product

```
( a  p )   ( a'  p' )   ( a a' + p·q'    a p' + p b' )
( q  b ) · ( q'  b' ) = ( q a' + b q'    q·p' + b b' )
```

Proposition 1.4.1 of the document: this set is an `R`-algebra if and only if the data is a
pre-equivalence data. We formalize the direction « pre-equivalence data ⇒ R-algebra » by
building the `Ring` and `Algebra R` instances on `MoritaAlg R A B P Q d`; the associativity of
the product is exactly the associativity rules `(p · q) · p' = p · (q · p')` and
`(q · p) · q' = q · (p · q')` of the data. The idempotent `e = (1 0; 0 0)` used in the
definition of Morita algebras (§1.4.3) is `MoritaAlg.idem`.

The category equivalences `R-peq ≃ R-alg*` (theorems 1.4.2 and 1.4.4, functors `𝔐` and
`𝔓`) are not formalized here; they would require the Pierce decomposition of a pointed
algebra and a substantial amount of category theory.
-/

open MulOpposite

set_option linter.style.longLine false
set_option linter.style.show false
set_option linter.style.missingEnd false

universe u

/-- `R`-Morita context: pre-equivalence data `(A, B, P, Q, f, g)` over a commutative ring `R`
such that `P` and `Q` are `R`-central bimodules, i.e. the `R`-action agrees whether it is
computed through `A` or through `B` (for `P`) and through `B` or through `A` (for `Q`).
This is the hypothesis « `$P$ est un `$A`-`$B`/`$R` bimodule »` of the document. -/
structure MoritaContext (R A B P Q : Type u)
    [CommRing R] [Ring A] [Algebra R A] [Ring B] [Algebra R B]
    [AddCommGroup P] [Module R P] [Module A P] [Module Bᵐᵒᵖ P] [IsScalarTower R A P]
    [SMulCommClass A Bᵐᵒᵖ P]
    [AddCommGroup Q] [Module R Q] [Module B Q] [Module Aᵐᵒᵖ Q] [IsScalarTower R B Q]
    [SMulCommClass B Aᵐᵒᵖ Q]
    extends PreEquivalenceData A B P Q where
  /-- The `R`-action on `P` is central: it is the same whether computed through `A` or through `B`. -/
  central_P : ∀ (r : R) (p : P), r • p = op (algebraMap R B r) • p
  /-- The `R`-action on `Q` is central: it is the same whether computed through `B` or through `A`. -/
  central_Q : ∀ (r : R) (q : Q), r • q = op (algebraMap R A r) • q

/-- L'algèbre de Morita associée à un contexte de Morita : l'ensemble `((a p; q b))` du §1.4 du
document, dont les composantes sont `a ∈ A` (1,1), `p ∈ P` (1,2), `q ∈ Q` (2,1) et `b ∈ B` (2,2). -/
@[ext] structure MoritaAlg (R A B P Q : Type u)
    [CommRing R] [Ring A] [Algebra R A] [Ring B] [Algebra R B]
    [AddCommGroup P] [Module R P] [Module A P] [Module Bᵐᵒᵖ P] [IsScalarTower R A P]
    [SMulCommClass A Bᵐᵒᵖ P]
    [AddCommGroup Q] [Module R Q] [Module B Q] [Module Aᵐᵒᵖ Q] [IsScalarTower R B Q]
    [SMulCommClass B Aᵐᵒᵖ Q]
    (d : MoritaContext R A B P Q) where
  /-- (1,1)-entry: element of `A`. -/
  aa : A
  /-- (1,2)-entry: element of `P`. -/
  pp : P
  /-- (2,1)-entry: element of `Q`. -/
  qq : Q
  /-- (2,2)-entry: element of `B`. -/
  bb : B

namespace MoritaAlg

variable {R A B P Q : Type u} [CommRing R] [Ring A] [Algebra R A] [Ring B] [Algebra R B]
variable {P Q : Type u} [AddCommGroup P] [Module R P] [Module A P] [Module Bᵐᵒᵖ P]
  [IsScalarTower R A P] [SMulCommClass A Bᵐᵒᵖ P]
variable [AddCommGroup Q] [Module R Q] [Module B Q] [Module Aᵐᵒᵖ Q] [IsScalarTower R B Q]
  [SMulCommClass B Aᵐᵒᵖ Q]
variable (d : MoritaContext R A B P Q)

instance instAdd : Add (MoritaAlg R A B P Q d) :=
  ⟨fun x y => ⟨x.aa + y.aa, x.pp + y.pp, x.qq + y.qq, x.bb + y.bb⟩⟩
instance instZero : Zero (MoritaAlg R A B P Q d) := ⟨⟨0, 0, 0, 0⟩⟩
instance instNeg : Neg (MoritaAlg R A B P Q d) := ⟨fun x => ⟨-x.aa, -x.pp, -x.qq, -x.bb⟩⟩
instance instOne : One (MoritaAlg R A B P Q d) := ⟨⟨1, 0, 0, 1⟩⟩
@[simp] theorem add_aa (x y : MoritaAlg R A B P Q d) : (x + y).aa = x.aa + y.aa := rfl
@[simp] theorem add_pp (x y : MoritaAlg R A B P Q d) : (x + y).pp = x.pp + y.pp := rfl
@[simp] theorem add_qq (x y : MoritaAlg R A B P Q d) : (x + y).qq = x.qq + y.qq := rfl
@[simp] theorem add_bb (x y : MoritaAlg R A B P Q d) : (x + y).bb = x.bb + y.bb := rfl
@[simp] theorem zero_aa : (0 : MoritaAlg R A B P Q d).aa = 0 := rfl
@[simp] theorem zero_pp : (0 : MoritaAlg R A B P Q d).pp = 0 := rfl
@[simp] theorem zero_qq : (0 : MoritaAlg R A B P Q d).qq = 0 := rfl
@[simp] theorem zero_bb : (0 : MoritaAlg R A B P Q d).bb = 0 := rfl
@[simp] theorem neg_aa (x : MoritaAlg R A B P Q d) : (-x).aa = -x.aa := rfl
@[simp] theorem neg_pp (x : MoritaAlg R A B P Q d) : (-x).pp = -x.pp := rfl
@[simp] theorem neg_qq (x : MoritaAlg R A B P Q d) : (-x).qq = -x.qq := rfl
@[simp] theorem neg_bb (x : MoritaAlg R A B P Q d) : (-x).bb = -x.bb := rfl
@[simp] theorem one_aa : (1 : MoritaAlg R A B P Q d).aa = 1 := rfl
@[simp] theorem one_pp : (1 : MoritaAlg R A B P Q d).pp = 0 := rfl
@[simp] theorem one_qq : (1 : MoritaAlg R A B P Q d).qq = 0 := rfl
@[simp] theorem one_bb : (1 : MoritaAlg R A B P Q d).bb = 1 := rfl

/-- The matrix-like product of §1.4:
`((a p; q b)) · ((a' p'; q' b')) = ((a a' + p·q', a p' + p b'), (q a' + b q', q·p' + b b'))`. -/
def mul (x y : MoritaAlg R A B P Q d) : MoritaAlg R A B P Q d :=
  ⟨x.aa * y.aa + d.f x.pp y.qq,
   x.aa • y.pp + op y.bb • x.pp,
   op y.aa • x.qq + x.bb • y.qq,
   d.g x.qq y.pp + x.bb * y.bb⟩

instance instMul : Mul (MoritaAlg R A B P Q d) := ⟨mul d⟩

@[simp] theorem mul_aa (x y : MoritaAlg R A B P Q d) : (x * y).aa = x.aa * y.aa + d.f x.pp y.qq := rfl
@[simp] theorem mul_pp (x y : MoritaAlg R A B P Q d) :
    (x * y).pp = x.aa • y.pp + op y.bb • x.pp := rfl
@[simp] theorem mul_qq (x y : MoritaAlg R A B P Q d) :
    (x * y).qq = op y.aa • x.qq + x.bb • y.qq := rfl
@[simp] theorem mul_bb (x y : MoritaAlg R A B P Q d) : (x * y).bb = d.g x.qq y.pp + x.bb * y.bb := rfl

/-- `f` vanishes when its second argument is zero. -/
@[simp] theorem f_zero_right (p : P) : d.f p 0 = 0 := by
  have h0 : d.f p 0 = d.f p 0 + d.f p 0 := by
    have := d.f_add_right p 0 0
    rwa [add_zero] at this
  have h1 : d.f p 0 + 0 = d.f p 0 + d.f p 0 := by rw [add_zero]; exact h0
  exact (add_left_cancel h1).symm

/-- `f` vanishes when its first argument is zero. -/
@[simp] theorem f_zero_left (q : Q) : d.f 0 q = 0 := by
  have h0 : d.f 0 q = d.f 0 q + d.f 0 q := by
    have := d.f_add 0 0 q
    rwa [zero_add] at this
  have h1 : d.f 0 q + 0 = d.f 0 q + d.f 0 q := by rw [add_zero]; exact h0
  exact (add_left_cancel h1).symm

/-- `g` vanishes when its second argument is zero. -/
@[simp] theorem g_zero_right (q : Q) : d.g q 0 = 0 := by
  have h0 : d.g q 0 = d.g q 0 + d.g q 0 := by
    have := d.g_add_right q 0 0
    rwa [add_zero] at this
  have h1 : d.g q 0 + 0 = d.g q 0 + d.g q 0 := by rw [add_zero]; exact h0
  exact (add_left_cancel h1).symm

/-- `g` vanishes when its first argument is zero. -/
@[simp] theorem g_zero_left (p : P) : d.g 0 p = 0 := by
  have h0 : d.g 0 p = d.g 0 p + d.g 0 p := by
    have := d.g_add 0 0 p
    rwa [zero_add] at this
  have h1 : d.g 0 p + 0 = d.g 0 p + d.g 0 p := by rw [add_zero]; exact h0
  exact (add_left_cancel h1).symm

/-! ### Additive structure -/

instance instAddCommGroup : AddCommGroup (MoritaAlg R A B P Q d) := by
  refine
  { sub := fun a b => a + -b
    nsmul := @nsmulRec (MoritaAlg R A B P Q d) ⟨0⟩ ⟨(· + ·)⟩
    zsmul := @zsmulRec (MoritaAlg R A B P Q d) ⟨0⟩ ⟨(· + ·)⟩ ⟨Neg.neg⟩
      (@nsmulRec (MoritaAlg R A B P Q d) ⟨0⟩ ⟨(· + ·)⟩)
    sub_eq_add_neg := fun _ _ => rfl
    add_assoc := ?_
    zero_add := ?_
    add_zero := ?_
    neg_add_cancel := ?_
    add_comm := ?_ } <;>
  intros <;>
  ext <;>
  simp [add_comm, add_left_comm]

@[simp] theorem sub_aa (x y : MoritaAlg R A B P Q d) : (x - y).aa = x.aa - y.aa := by
  simp [sub_eq_add_neg]
@[simp] theorem sub_pp (x y : MoritaAlg R A B P Q d) : (x - y).pp = x.pp - y.pp := by
  simp [sub_eq_add_neg]
@[simp] theorem sub_qq (x y : MoritaAlg R A B P Q d) : (x - y).qq = x.qq - y.qq := by
  simp [sub_eq_add_neg]
@[simp] theorem sub_bb (x y : MoritaAlg R A B P Q d) : (x - y).bb = x.bb - y.bb := by
  simp [sub_eq_add_neg]

@[simp] theorem nsmul_aa (n : ℕ) (x : MoritaAlg R A B P Q d) : (n • x).aa = n • x.aa := by
  induction n with
  | zero => simp
  | succ n ih => simp [add_smul, ih]
@[simp] theorem nsmul_pp (n : ℕ) (x : MoritaAlg R A B P Q d) : (n • x).pp = n • x.pp := by
  induction n with
  | zero => simp
  | succ n ih => simp [add_smul, ih]
@[simp] theorem nsmul_qq (n : ℕ) (x : MoritaAlg R A B P Q d) : (n • x).qq = n • x.qq := by
  induction n with
  | zero => simp
  | succ n ih => simp [add_smul, ih]
@[simp] theorem nsmul_bb (n : ℕ) (x : MoritaAlg R A B P Q d) : (n • x).bb = n • x.bb := by
  induction n with
  | zero => simp
  | succ n ih => simp [add_smul, ih]

/-! ### Casts from `ℕ` and `ℤ` -/

def natCastFn (n : ℕ) : MoritaAlg R A B P Q d := ⟨(n : A), 0, 0, (n : B)⟩
def intCastFn (n : ℤ) : MoritaAlg R A B P Q d := ⟨(n : A), 0, 0, (n : B)⟩

@[simp] theorem natCastFn_aa (n : ℕ) : (natCastFn d n).aa = (n : A) := rfl
@[simp] theorem natCastFn_pp (n : ℕ) : (natCastFn d n).pp = 0 := rfl
@[simp] theorem natCastFn_qq (n : ℕ) : (natCastFn d n).qq = 0 := rfl
@[simp] theorem natCastFn_bb (n : ℕ) : (natCastFn d n).bb = (n : B) := rfl

@[simp] theorem intCastFn_aa (n : ℤ) : (intCastFn d n).aa = (n : A) := rfl
@[simp] theorem intCastFn_pp (n : ℤ) : (intCastFn d n).pp = 0 := rfl
@[simp] theorem intCastFn_qq (n : ℤ) : (intCastFn d n).qq = 0 := rfl
@[simp] theorem intCastFn_bb (n : ℤ) : (intCastFn d n).bb = (n : B) := rfl

instance instAddGroupWithOne : AddGroupWithOne (MoritaAlg R A B P Q d) where
  intCast n := intCastFn d n
  natCast n := natCastFn d n
  natCast_zero := by
    ext <;> simp
  natCast_succ := by
    intro n
    ext <;> simp [Nat.cast_succ]
  intCast_ofNat := by
    intro n
    show intCastFn d (Int.ofNat n) = natCastFn d n
    ext <;> simp
  intCast_negSucc := by
    intro n
    show intCastFn d (Int.negSucc n) = -natCastFn d (n + 1)
    ext <;> simp [Int.negSucc_eq]

/-! ### Ring structure -/

private theorem smul_set_A (r : R) (p : P) : algebraMap R A r • p = r • p := by
  have h : r • (1 : A) = algebraMap R A r := by
    rw [Algebra.smul_def, mul_one]
  rw [← h, IsScalarTower.smul_assoc, one_smul]

private theorem smul_set_B (r : R) (q : Q) : algebraMap R B r • q = r • q := by
  have h : r • (1 : B) = algebraMap R B r := by
    rw [Algebra.smul_def, mul_one]
  rw [← h, IsScalarTower.smul_assoc, one_smul]

private theorem mul_assoc_aa (x y z : MoritaAlg R A B P Q d) :
    (x * y * z).aa = (x * (y * z)).aa := by
  simp [mul_aa, mul_pp, mul_qq, d.f_add, d.f_add_right, d.f_smul_left, d.f_smul_right,
    d.f_balanced, add_mul, mul_add, mul_assoc, add_comm, add_left_comm]
  abel

private theorem mul_assoc_pp (x y z : MoritaAlg R A B P Q d) :
    (x * y * z).pp = (x * (y * z)).pp := by
  simp [mul_aa, mul_pp, mul_bb, d.assoc_left, add_smul, smul_add, smul_smul, smul_comm,
    op_mul, add_comm, add_left_comm]
  abel

private theorem mul_assoc_qq (x y z : MoritaAlg R A B P Q d) :
    (x * y * z).qq = (x * (y * z)).qq := by
  simp [mul_aa, mul_qq, d.assoc_right, add_smul, smul_add, smul_smul, smul_comm,
    op_mul, add_comm, add_left_comm]
  abel

private theorem mul_assoc_bb (x y z : MoritaAlg R A B P Q d) :
    (x * y * z).bb = (x * (y * z)).bb := by
  simp [mul_qq, mul_pp, mul_bb, d.g_add, d.g_add_right, d.g_smul_left, d.g_smul_right,
    d.g_balanced, add_mul, mul_add, mul_assoc, add_comm, add_left_comm]
  abel

theorem mul_assoc' (x y z : MoritaAlg R A B P Q d) : x * y * z = x * (y * z) := by
  ext
  · exact mul_assoc_aa d x y z
  · exact mul_assoc_pp d x y z
  · exact mul_assoc_qq d x y z
  · exact mul_assoc_bb d x y z

instance instRing : Ring (MoritaAlg R A B P Q d) where
  npow := @npowRec (MoritaAlg R A B P Q d) ⟨1⟩ ⟨(· * ·)⟩
  left_distrib := by
    intro x y z
    ext <;> simp [mul_add, add_smul, smul_add, d.f_add_right, d.g_add_right] <;> abel
  right_distrib := by
    intro x y z
    ext <;> simp [add_mul, add_smul, smul_add, d.f_add, d.g_add] <;> abel
  zero_mul := by
    intro x
    ext <;> simp [MoritaAlg.f_zero_left, MoritaAlg.g_zero_left]
  mul_zero := by
    intro x
    ext <;> simp [MoritaAlg.f_zero_right, MoritaAlg.g_zero_right]
  mul_assoc := mul_assoc' d
  one_mul := by
    intro x
    ext <;> simp
  mul_one := by
    intro x
    ext <;> simp

/-! ### `R`-algebra structure -/

private def algebraMapMoritaAlg : R →+* MoritaAlg R A B P Q d where
  toFun := fun r => ⟨algebraMap R A r, 0, 0, algebraMap R B r⟩
  map_one' := by ext <;> simp
  map_mul' := by intros; ext <;> simp
  map_zero' := by ext <;> simp
  map_add' := by intros; ext <;> simp

@[simp] private theorem algebraMapMoritaAlg_aa (r : R) : (algebraMapMoritaAlg d r).aa = algebraMap R A r := rfl
@[simp] private theorem algebraMapMoritaAlg_pp (r : R) : (algebraMapMoritaAlg d r).pp = 0 := rfl
@[simp] private theorem algebraMapMoritaAlg_qq (r : R) : (algebraMapMoritaAlg d r).qq = 0 := rfl
@[simp] private theorem algebraMapMoritaAlg_bb (r : R) : (algebraMapMoritaAlg d r).bb = algebraMap R B r := rfl

instance instSMul : SMul R (MoritaAlg R A B P Q d) :=
  ⟨fun r x => ⟨r • x.aa, r • x.pp, r • x.qq, r • x.bb⟩⟩

@[simp] theorem smul_aa (r : R) (x : MoritaAlg R A B P Q d) : (r • x).aa = r • x.aa := rfl
@[simp] theorem smul_pp (r : R) (x : MoritaAlg R A B P Q d) : (r • x).pp = r • x.pp := rfl
@[simp] theorem smul_qq (r : R) (x : MoritaAlg R A B P Q d) : (r • x).qq = r • x.qq := rfl
@[simp] theorem smul_bb (r : R) (x : MoritaAlg R A B P Q d) : (r • x).bb = r • x.bb := rfl

instance instAlgebra : Algebra R (MoritaAlg R A B P Q d) where
  toSMul := instSMul d
  algebraMap := algebraMapMoritaAlg d
  commutes' := by
    intro r x
    ext <;>
    simp [d.central_P, d.central_Q, Algebra.commutes, smul_zero]
  smul_def' := by
    intro r x
    ext <;>
    simp [d.central_P, d.central_Q, Algebra.smul_def, Algebra.commutes, smul_zero]

end MoritaAlg
