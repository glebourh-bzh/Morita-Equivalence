/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/
import Mathlib.CategoryTheory.Equivalence
import Mathlib.Tactic.NoncommRing
import Moritaéquivalence.Category
import Moritaéquivalence.Pierce
import Moritaéquivalence.Corner

/-!
# Les foncteurs 𝔐 et 𝔓 et l'équivalence du théorème 1.4.2 (§1.4.2)

Ce fichier formalise les deux foncteurs du théorème 1.4.2 du document et l'équivalence de
catégories inconditionnelle

```
R-𝔭𝔢𝔮  ≃  R-𝔞𝔩𝔤*
```

entre la catégorie des données de pré-équivalence (`PreEqCat R`, `Category.lean`) et la
catégorie des algèbres pointées (`PointedAlgCat R`, `Category.lean`).

* **𝔐** (`MoritaFunctor : PreEqCat R ⥤ PointedAlgCat R`) envoie une donnée de pré-équivalence
  `S = (A, B, P, Q, f, g)` sur l'algèbre pointée `(MoritaAlg(d_S), e)` où `e = (1 0; 0 0)` est
  `MoritaAlg.idem` (§1.4.2). Sur les morphismes, `ω = (ω_A, ω_B, ω_P, ω_Q)` est envoyé sur la
  matrice `(ω_A ω_P; ω_Q ω_B)`.

* **𝔓** (`PierceFunctor : PointedAlgCatStd R ⥤ PreEqCat R`) envoie une algèbre pointée `(A, e)` sur
  la donnée de Pierce `𝔓(A, e) = (eAe, (1-e)A(1-e), eA(1-e), (1-e)Ae, u, v)` où les quatre
  composantes sont les coins et composantes croisées de la décomposition de Pierce (`Corner.lean`,
  `eAf`/`fAe` ci-dessous) et `u`, `v` les produits croisés (`Pierce.mul_cross`). La construction
  ci-dessous généralise à deux idempotents `e`, `f` indépendants (`piercePreEqCat`) ; la version
  sur les objets est `pierceObj` (univers standards, cf. `PointedAlgCatStd`). Sur les morphismes,
  `φ : (A, e) → (A', e')` est envoyé sur le quadruple des restrictions
  `(φ|_{eAe}, φ|_{(1-e)A(1-e)}, φ|_{eA(1-e)}, φ|_{(1-e)Ae})` (`PierceMap`, avec
  `cornerMapRingHom`, `eAfMap`, `fAeMap`).

L'équivalence (`moritaEquivalence`) est construite via les isomorphismes unit/counit :
l'unité `S ≅ 𝔓(𝔐(S))` redonne les composantes de `S` comme coins de l'algèbre de Morita
(`MoritaAlg.idem_mul_mul_idem` etc.), et le counit `𝔐(𝔓(T)) ≅ T` est la décomposition de Pierce.
-/

open CategoryTheory MulOpposite

set_option linter.unusedSectionVars false
-- Les linters de style (setOption, flexible, longDeclaration) sont désactivés pour ce fichier.
set_option linter.style.setOption false
set_option linter.flexible false
set_option linter.longDeclaration false

universe u

namespace MoritaEq

variable {R : Type u} [CommRing R]

/-! ### Le foncteur 𝔐 : `PreEqCat R ⥤ PointedAlgCat R` (§1.4.2) -/

section MoritaFunctor

variable {S T : PreEqCat R}

/-- `ω_P` envoie `0` sur `0` : conséquence de l'additivité (`wP (0 + 0) = wP 0 + wP 0`). -/
theorem wP_map_zero (ω : PreEqHom R S T) : ω.wP 0 = 0 := by
  have h : ω.wP 0 = ω.wP 0 + ω.wP 0 := by
    have := ω.wP_add (0 : S.P) (0 : S.P)
    rwa [add_zero] at this
  have h' := congrArg (fun t => t - ω.wP 0) h
  simp at h'
  exact h'.symm

/-- `ω_Q` envoie `0` sur `0` : conséquence de l'additivité. -/
theorem wQ_map_zero (ω : PreEqHom R S T) : ω.wQ 0 = 0 := by
  have h : ω.wQ 0 = ω.wQ 0 + ω.wQ 0 := by
    have := ω.wQ_add (0 : S.Q) (0 : S.Q)
    rwa [add_zero] at this
  have h' := congrArg (fun t => t - ω.wQ 0) h
  simp at h'
  exact h'.symm

/-- **Algèbres pointées « standards »** : les objets de `PointedAlgCat R` dont le carrier vit
dans l'univers de `R` — les seuls objets manipulés dans la thèse (§1.4.2). L'annotation d'univers
`.{u, u}` fixe le carrier dans `Type u`, ce qui permet d'appliquer `piercePreEqCat` (dont les
quatre composantes vivent dans `Type u`) et de spécialiser `MoritaFunctor` : le théorème 1.4.2
s'énonce alors `PreEqCat R ≌ PointedAlgCatStd R`. -/
abbrev PointedAlgCatStd (R : Type u) [CommRing R] : Type (u + 1) :=
  PointedAlgCat.{u, u} R

/-- **Le foncteur 𝔐 sur les objets** (§1.4.2) : à une donnée de pré-équivalence `S` on associe
l'algèbre pointée `(MoritaAlg(d_S), e)` où `e = MoritaAlg.idem` est l'idempotent `(1 0; 0 0)`
du §1.4.3. -/
@[reducible]
def MObj (S : PreEqCat R) : PointedAlgCatStd R where
  carrier := MoritaAlg R S.A S.B S.P S.Q S.d
  e := MoritaAlg.idem S.d
  e_idem := MoritaAlg.idem_idem S.d

/-- **Le foncteur 𝔐 sur les morphismes** (§1.4.2) : `ω = (ω_A, ω_B, ω_P, ω_Q)` est envoyé sur la
matrice `(ω_A ω_P; ω_Q ω_B)`, c'est-à-dire `(a p; q b) ↦ (ω_A a  ω_P p; ω_Q q  ω_B b)`. -/
def MMap (ω : PreEqHom R S T) : MObj S ⟶ MObj T where
  hom :=
    { toFun := fun x => ⟨ω.wA x.aa, ω.wP x.pp, ω.wQ x.qq, ω.wB x.bb⟩
      map_one' := by
        ext <;> simp [ω.wA.map_one, ω.wB.map_one, wP_map_zero ω, wQ_map_zero ω]
      map_mul' := by
        intro x y
        ext <;>
        simp [MoritaAlg.mul_aa, MoritaAlg.mul_pp, MoritaAlg.mul_qq, MoritaAlg.mul_bb,
          ω.wA.map_mul, ω.wB.map_mul, ω.map_f, ω.map_g,
          ω.wP_add, ω.wP_smulA, ω.wP_smulB, ω.wQ_add, ω.wQ_smulA, ω.wQ_smulB]
      map_zero' := by
        ext <;> simp [ω.wA.map_zero, ω.wB.map_zero, wP_map_zero ω, wQ_map_zero ω]
      map_add' := by
        intro x y
        ext <;> simp [ω.wA.map_add, ω.wB.map_add, ω.wP_add, ω.wQ_add] }
  map_e := by
    ext <;> simp [MObj, ω.wA.map_one, ω.wB.map_zero, wP_map_zero ω, wQ_map_zero ω]

/-- **Le foncteur 𝔐** du théorème 1.4.2 : `𝔐 : R-𝔭𝔢𝔮 ⥤ R-𝔞𝔩𝔤*`. -/
def MoritaFunctor : PreEqCat R ⥤ PointedAlgCatStd R where
  obj := MObj
  map := MMap
  map_id := by
    intro S
    apply PointedAlgebraHom.ext
    apply RingHom.ext
    intro x
    simp [MMap, MObj]
  map_comp := by
    intro S T U ω ζ
    apply PointedAlgebraHom.ext
    apply RingHom.ext
    intro x
    simp [MMap, MObj]

end MoritaFunctor

/-! ### Le foncteur 𝔓 : l'objet de Pierce d'une algèbre pointée (§1.4.2) -/

section PierceContext

variable {A : Type u} [Ring A] [Algebra R A]
variable (e f : A) (he : e * e = e) (hf : f * f = f)

/-! #### Les quatre composantes de la décomposition de Pierce -/

/-- La composante `eA f` : les `x` de `A` tels que `e * x * f = x`. Fournit `AddCommGroup` et
`Module R` gratuitement. Les idempotents `e`, `f` sont des arguments explicites (et `_he`, `_hf`
aussi, bien que non utilisés ici) pour que les instances ci-dessous soient inférables par la
synthèse de types : `_he`/`_hf` doivent apparaître dans le type de retour. -/
def eAf (e f : A) (_he : e * e = e) (_hf : f * f = f) : Submodule R A where
  carrier := {x | e * x * f = x}
  add_mem' := by
    intro x y hx hy
    simp only [Set.mem_ofPred_eq] at hx hy ⊢
    calc e * (x + y) * f
        = e * x * f + e * y * f := by noncomm_ring
      _ = x + y := by rw [hx, hy]
  zero_mem' := by
    simp
  smul_mem' := by
    intro r x hx
    simp only [Set.mem_ofPred_eq] at hx ⊢
    rw [Algebra.smul_def]
    calc e * (algebraMap R A r * x) * f
        = algebraMap R A r * e * x * f := by
          rw [← mul_assoc, (Algebra.commutes r e).symm]
      _ = algebraMap R A r * (e * x * f) := by noncomm_ring
      _ = algebraMap R A r * x := by rw [hx]

/-- La composante `fA e` : les `x` de `A` tels que `f * x * e = x`. Fournit `AddCommGroup` et
`Module R` gratuitement. -/
def fAe (e f : A) (_he : e * e = e) (_hf : f * f = f) : Submodule R A where
  carrier := {x | f * x * e = x}
  add_mem' := by
    intro x y hx hy
    simp only [Set.mem_ofPred_eq] at hx hy ⊢
    calc f * (x + y) * e
        = f * x * e + f * y * e := by noncomm_ring
      _ = x + y := by rw [hx, hy]
  zero_mem' := by
    simp
  smul_mem' := by
    intro r x hx
    simp only [Set.mem_ofPred_eq] at hx ⊢
    rw [Algebra.smul_def]
    calc f * (algebraMap R A r * x) * e
        = algebraMap R A r * f * x * e := by
          rw [← mul_assoc, (Algebra.commutes r f).symm]
      _ = algebraMap R A r * (f * x * e) := by noncomm_ring
      _ = algebraMap R A r * x := by rw [hx]

/-- **Coercition** : un élément de `eAf` est un élément de `A`. -/
instance : CoeOut ↥(eAf (R := R) e f he hf) A where coe x := (x : A)

/-- **Coercition** : un élément de `fAe` est un élément de `A`. -/
instance : CoeOut ↥(fAe (R := R) e f he hf) A where coe x := (x : A)

/-! #### Action à gauche de l'anneau-coin `eAe` sur la composante `eA(1-e)` -/

/-- Module à gauche de l'anneau-coin `eAe` sur la composante `eA f` : `c • p = c * p`. -/
instance instModuleCornerP : Module (Pierce.corner e he) ↥(eAf (R := R) e f he hf) where
  smul c p := ⟨(c : A) * (p : A), by
    have hc1 : e * (c : A) = (c : A) := Pierce.corner_left_mul he c
    have hp : e * (p : A) * f = (p : A) := p.property
    calc e * ((c : A) * (p : A)) * f
        = e * (c : A) * ((p : A) * f) := by noncomm_ring
      _ = (c : A) * ((p : A) * f) := by rw [hc1]
      _ = (c : A) * (p : A) := by rw [Pierce.right_of hf hp]⟩
  one_smul := by
    intro p
    apply Subtype.ext
    change e * (p : A) = (p : A)
    exact Pierce.left_of he p.property
  mul_smul := by
    intro c₁ c₂ p
    apply Subtype.ext
    change ((c₁ * c₂ : Pierce.corner e he) : A) * (p : A) = (c₁ : A) * ((c₂ : A) * (p : A))
    rw [Pierce.corner.coe_mul]
    noncomm_ring
  smul_add := by
    intro c p₁ p₂
    apply Subtype.ext
    change (c : A) * ((p₁ : A) + (p₂ : A)) = (c : A) * (p₁ : A) + (c : A) * (p₂ : A)
    exact mul_add _ _ _
  smul_zero := by
    intro c
    apply Subtype.ext
    change (c : A) * (0 : A) = 0
    exact mul_zero _
  add_smul := by
    intro c₁ c₂ p
    apply Subtype.ext
    change ((c₁ + c₂ : Pierce.corner e he) : A) * (p : A)
      = (c₁ : A) * (p : A) + (c₂ : A) * (p : A)
    rw [Pierce.corner.coe_add]
    exact add_mul _ _ _
  zero_smul := by
    intro p
    apply Subtype.ext
    change ((0 : Pierce.corner e he) : A) * (p : A) = 0
    rw [Pierce.corner.coe_zero]
    exact zero_mul _
/-- L'action à droite de `fAf` sur `eA f` : `op c • p = p * c`.
Extraite en `def` pour être partagée entre les instances `SMul` et `Module` :
leurs `smul` sont ainsi défaut-égaux (aucun diamant).
`@[reducible]` : indispensable pour que `rfl`/`show`/`dsimp` voient à travers `•`. -/
@[reducible]
def cornerPBop_smul :
    (Pierce.corner f hf)ᵐᵒᵖ →
      ↥(eAf (R := R) e f he hf) → ↥(eAf (R := R) e f he hf) :=
  fun c p => ⟨(p : A) * (c.unop : A), by
    have hpe : e * (p : A) = (p : A) := Pierce.left_of he p.property
    have hcf : (c.unop : A) * f = (c.unop : A) := Pierce.corner_right_mul hf c.unop
    calc e * ((p : A) * (c.unop : A)) * f
        = (e * (p : A)) * ((c.unop : A) * f) := by noncomm_ring
      _ = (p : A) * ((c.unop : A) * f) := by rw [hpe]
      _ = (p : A) * (c.unop : A) := by rw [hcf]⟩

/-- `SMul` explicite de l'action à droite : contourne l'échec de la dérivation
automatique `Module → SMul` pour `MulOpposite` d'un sous-`SetLike`. -/
instance instSMulCornerPBop :
    SMul (Pierce.corner f hf)ᵐᵒᵖ
      ↥(eAf (R := R) e f he hf) where
  smul := cornerPBop_smul e f he hf

/-- Module à droite de l'anneau-coin `fAf` sur la composante `eA f` :
`op c • p = p * c`. -/
instance instModuleCornerPBop :
    Module (Pierce.corner f hf)ᵐᵒᵖ
      ↥(eAf (R := R) e f he hf) where
  smul := cornerPBop_smul e f he hf
  one_smul p := by
    apply Subtype.ext
    change (p : A) * f = (p : A)
    exact Pierce.right_of hf p.property
  mul_smul c₁ c₂ p := by
    apply Subtype.ext
    change (p : A) * ((c₁ * c₂).unop : A) = (p : A) * (c₂.unop : A) * (c₁.unop : A)
    rw [MulOpposite.unop_mul, Pierce.corner.coe_mul]
    noncomm_ring
  smul_add c p₁ p₂ := by
    apply Subtype.ext
    change ((p₁ : A) + (p₂ : A)) * (c.unop : A)
      = (p₁ : A) * (c.unop : A) + (p₂ : A) * (c.unop : A)
    exact add_mul _ _ _
  smul_zero c := by
    apply Subtype.ext
    change (0 : A) * (c.unop : A) = 0
    exact zero_mul _
  add_smul c₁ c₂ p := by
    apply Subtype.ext
    change (p : A) * ((c₁ + c₂).unop : A)
      = (p : A) * (c₁.unop : A) + (p : A) * (c₂.unop : A)
    rw [MulOpposite.unop_add, Pierce.corner.coe_add]
    exact mul_add _ _ _
  zero_smul p := by
    apply Subtype.ext
    change (p : A) * (0 : A) = 0
    exact mul_zero _

/-! #### Actions à droite de `eAe` et à gauche de `(1-e)A(1-e)` sur la composante `(1-e)Ae` -/

/-- L'action à droite de l'anneau-coin `eAe` sur la composante `(1-e)Ae` : `op c • q = q * c`.
Extraite en `def` pour être partagée entre les instances `SMul` et `Module` (même motif que
`cornerPBop_smul`). -/
@[reducible]
def cornerAopQ_smul :
    (Pierce.corner e he)ᵐᵒᵖ → ↥(fAe (R := R) e f he hf) → ↥(fAe (R := R) e f he hf) :=
  fun c q => ⟨(q : A) * (c.unop : A), by
    have hq1 : f * (q : A) = (q : A) := Pierce.left_of hf q.property
    have hc2 : (c.unop : A) * e = (c.unop : A) := Pierce.corner_right_mul he c.unop
    calc f * ((q : A) * (c.unop : A)) * e
        = (f * (q : A)) * ((c.unop : A) * e) := by noncomm_ring
      _ = (f * (q : A)) * (c.unop : A) := by rw [hc2]
      _ = (q : A) * (c.unop : A) := by rw [hq1]⟩

/-- `SMul` explicite de l'action à droite de `eAe` sur `(1-e)Ae` (cf. `instSMulCornerPBop`). -/
instance instSMulCornerAopQ :
    SMul (Pierce.corner e he)ᵐᵒᵖ ↥(fAe (R := R) e f he hf) where
  smul := cornerAopQ_smul e f he hf

/-- Module à droite de l'anneau-coin `eAe` sur la composante `fA e` : `op c • q = q * c`. -/
instance instModuleCornerAopQ :
    Module (Pierce.corner e he)ᵐᵒᵖ ↥(fAe (R := R) e f he hf) where
  smul := cornerAopQ_smul e f he hf
  one_smul q := by
    apply Subtype.ext
    change (q : A) * e = (q : A)
    exact Pierce.right_of he q.property
  mul_smul c₁ c₂ q := by
    apply Subtype.ext
    change (q : A) * ((c₁ * c₂).unop : A) = (q : A) * (c₂.unop : A) * (c₁.unop : A)
    rw [MulOpposite.unop_mul, Pierce.corner.coe_mul]
    noncomm_ring
  smul_add c q₁ q₂ := by
    apply Subtype.ext
    change ((q₁ : A) + (q₂ : A)) * (c.unop : A)
      = (q₁ : A) * (c.unop : A) + (q₂ : A) * (c.unop : A)
    exact add_mul _ _ _
  smul_zero c := by
    apply Subtype.ext
    change (0 : A) * (c.unop : A) = 0
    exact zero_mul _
  add_smul c₁ c₂ q := by
    apply Subtype.ext
    change (q : A) * ((c₁ + c₂).unop : A)
      = (q : A) * (c₁.unop : A) + (q : A) * (c₂.unop : A)
    rw [MulOpposite.unop_add, Pierce.corner.coe_add]
    exact mul_add _ _ _
  zero_smul q := by
    apply Subtype.ext
    change (q : A) * (0 : A) = 0
    exact mul_zero _

/-- Module à gauche de l'anneau-coin `fAf` sur la composante `fA e` : `b • q = b * q`. -/
instance instModuleCornerBQ :
    Module (Pierce.corner f hf) ↥(fAe (R := R) e f he hf) where
  smul b q := ⟨(b : A) * (q : A), by
    have hb1 : f * (b : A) = (b : A) := Pierce.corner_left_mul hf b
    have hq : f * (q : A) * e = (q : A) := q.property
    have hcross : (b : A) * (f * (q : A) * e) = (b : A) * (q : A) * e := by
      calc (b : A) * (f * (q : A) * e)
          = (b : A) * f * (q : A) * e := by noncomm_ring
        _ = (b : A) * (q : A) * e := by rw [Pierce.corner_right_mul hf b]
    calc f * ((b : A) * (q : A)) * e
        = (f * (b : A)) * ((q : A) * e) := by noncomm_ring
      _ = (b : A) * ((q : A) * e) := by rw [hb1]
      _ = (b : A) * (q : A) * e := by noncomm_ring
      _ = (b : A) * (f * (q : A) * e) := by rw [hcross]
      _ = (b : A) * (q : A) := by rw [hq]⟩
  one_smul := by
    intro q
    apply Subtype.ext
    change f * (q : A) = (q : A)
    exact Pierce.left_of hf q.property
  mul_smul := by
    intro b₁ b₂ q
    apply Subtype.ext
    change ((b₁ * b₂ : Pierce.corner f hf) : A) * (q : A)
      = (b₁ : A) * ((b₂ : A) * (q : A))
    rw [Pierce.corner.coe_mul]
    noncomm_ring
  smul_add := by
    intro b q₁ q₂
    apply Subtype.ext
    change (b : A) * ((q₁ : A) + (q₂ : A)) = (b : A) * (q₁ : A) + (b : A) * (q₂ : A)
    exact mul_add _ _ _
  smul_zero := by
    intro b
    apply Subtype.ext
    change (b : A) * (0 : A) = 0
    exact mul_zero _
  add_smul := by
    intro b₁ b₂ q
    apply Subtype.ext
    change ((b₁ + b₂ : Pierce.corner f hf) : A) * (q : A)
      = (b₁ : A) * (q : A) + (b₂ : A) * (q : A)
    rw [Pierce.corner.coe_add]
    exact add_mul _ _ _
  zero_smul := by
    intro q
    apply Subtype.ext
    change ((0 : Pierce.corner f hf) : A) * (q : A) = 0
    rw [Pierce.corner.coe_zero]
    exact zero_mul _
instance instIsScalarTowerCornerP :
    IsScalarTower R (Pierce.corner e he) ↥(eAf (R := R) e f he hf) where
  smul_assoc r a p := by
    apply Subtype.ext
    change (algebraMap R A r * (a : A)) * (p : A) = r • ((a : A) * (p : A))
    rw [Algebra.smul_def]
    noncomm_ring

/-- Les actions à gauche de `eAe` et à droite de `fAf` sur `eA f` commutent. -/
instance instSMulCommClassCornerP :
    SMulCommClass (Pierce.corner e he)
      (Pierce.corner f hf)ᵐᵒᵖ
      ↥(eAf (R := R) e f he hf) where
  smul_comm c b p := by
    apply Subtype.ext
    change (c : A) * ((p : A) * (b.unop : A)) = (c : A) * (p : A) * (b.unop : A)
    noncomm_ring

instance instIsScalarTowerCornerQ :
    IsScalarTower R (Pierce.corner f hf)
      ↥(fAe (R := R) e f he hf) where
  smul_assoc r b q := by
    apply Subtype.ext
    change (algebraMap R A r * (b : A)) * (q : A) = r • ((b : A) * (q : A))
    rw [Algebra.smul_def]
    noncomm_ring

/-- Les actions à gauche de `fAf` et à droite de `eAe` sur `fA e` commutent. -/
instance instSMulCommClassCornerQ :
    SMulCommClass (Pierce.corner f hf)
      (Pierce.corner e he)ᵐᵒᵖ ↥(fAe (R := R) e f he hf) where
  smul_comm b c q := by
    apply Subtype.ext
    change (b : A) * ((q : A) * (c.unop : A)) = (b : A) * (q : A) * (c.unop : A)
    noncomm_ring

/-! #### Réduction des coercitions des actions de module vers l'anneau ambiant

Ces quatre lemmes traduisent, au niveau de l'anneau ambiant `A`, les actions de module qui
interviennent dans la multiplication de `MoritaAlg` (composantes `.pp` et `.qq`). Ils sont tous
démontrés par `rfl` car chaque action est définie composante par composante comme une multiplication
dans `A` (cf. `instModuleCornerP`, `cornerPBop_smul`, `cornerAopQ_smul`, `instModuleCornerBQ`).
Ils servant notamment à vérifier que le counit `counitMap` est multiplicatif (`map_mul'`). -/

/-- Coercition de l'action à gauche de `eAe` sur `eAf` : `(c • p : A) = (c : A) * (p : A)`. -/
theorem coe_smul_cornerP (c : Pierce.corner e he) (p : ↥(eAf (R := R) e f he hf)) :
    (c • p : A) = (c : A) * (p : A) := rfl

/-- Coercition de l'action à droite de `fAf` sur `eAf` : `(op c • p : A) = (p : A) * (c : A)`. -/
theorem coe_smul_cornerPBop (c : (Pierce.corner f hf)ᵐᵒᵖ) (p : ↥(eAf (R := R) e f he hf)) :
    (c • p : A) = (p : A) * (c.unop : A) := rfl

/-- Coercition de l'action à droite de `eAe` sur `fAe` : `(op c • q : A) = (q : A) * (c : A)`. -/
theorem coe_smul_cornerAopQ (c : (Pierce.corner e he)ᵐᵒᵖ) (q : ↥(fAe (R := R) e f he hf)) :
    (c • q : A) = (q : A) * (c.unop : A) := rfl

/-- Coercition de l'action à gauche de `fAf` sur `fAe` : `(b • q : A) = (b : A) * (q : A)`. -/
theorem coe_smul_cornerBQ (b : Pierce.corner f hf) (q : ↥(fAe (R := R) e f he hf)) :
    (b • q : A) = (b : A) * (q : A) := rfl

/-- La coercition `eAf → A` est additive : `(u + v : A) = (u : A) + (v : A)`. -/
theorem coe_add_eAf (u v : ↥(eAf (R := R) e f he hf)) :
    ((u + v : ↥(eAf (R := R) e f he hf)) : A) = (u : A) + (v : A) := rfl

/-- La coercition `fAe → A` est additive : `(u + v : A) = (u : A) + (v : A)`. -/
theorem coe_add_fAe (u v : ↥(fAe (R := R) e f he hf)) :
    ((u + v : ↥(fAe (R := R) e f he hf)) : A) = (u : A) + (v : A) := rfl

/-- **Contexte de Morita de la décomposition de Pierce** (théorème 1.4.2) : pour deux idempotents
`e`, `f` d'une algèbre `A`, les bimodules `P = eAf` et `Q = fAe` sont munis des produits croisés
`f p q = p * q ∈ eAe` et `g q p = q * p ∈ fAf`. -/
noncomputable def pierceData : MoritaContext R (Pierce.corner e he)
    (Pierce.corner f hf)
    ↥(eAf (R := R) e f he hf) ↥(fAe (R := R) e f he hf) where
  f p q := Pierce.cornerMk he ((p : A) * (q : A))
    (Pierce.left_of he (Pierce.mul_cross he he p.property q.property))
    (Pierce.right_of he (Pierce.mul_cross he he p.property q.property))
  g q p := Pierce.cornerMk hf ((q : A) * (p : A))
    (Pierce.left_of hf (Pierce.mul_cross hf hf q.property p.property))
    (Pierce.right_of hf (Pierce.mul_cross hf hf q.property p.property))
  f_add := by
    intro p p' q
    apply Subtype.ext
    change ((p : A) + (p' : A)) * (q : A) = (p : A) * (q : A) + (p' : A) * (q : A)
    exact add_mul _ _ _
  f_add_right := by
    intro p q q'
    apply Subtype.ext
    change (p : A) * ((q : A) + (q' : A)) = (p : A) * (q : A) + (p : A) * (q' : A)
    exact mul_add _ _ _
  g_add := by
    intro q q' p
    apply Subtype.ext
    change ((q : A) + (q' : A)) * (p : A) = (q : A) * (p : A) + (q' : A) * (p : A)
    exact add_mul _ _ _
  g_add_right := by
    intro q p p'
    apply Subtype.ext
    change (q : A) * ((p : A) + (p' : A)) = (q : A) * (p : A) + (q : A) * (p' : A)
    exact mul_add _ _ _
  f_smul_left := by
    intro a p q
    apply Subtype.ext
    change ((a : A) * (p : A)) * (q : A) = (a : A) * ((p : A) * (q : A))
    exact mul_assoc _ _ _
  f_smul_right := by
    intro p a q
    apply Subtype.ext
    change (p : A) * ((q : A) * (a : A)) = ((p : A) * (q : A)) * (a : A)
    exact (mul_assoc _ _ _).symm
  f_balanced := by
    intro b p q
    apply Subtype.ext
    change ((p : A) * (b : A)) * (q : A) = (p : A) * ((b : A) * (q : A))
    exact mul_assoc _ _ _
  g_smul_left := by
    intro b q p
    apply Subtype.ext
    change ((b : A) * (q : A)) * (p : A) = (b : A) * ((q : A) * (p : A))
    exact mul_assoc _ _ _
  g_smul_right := by
    intro q b p
    apply Subtype.ext
    change (q : A) * ((p : A) * (b : A)) = ((q : A) * (p : A)) * (b : A)
    exact (mul_assoc _ _ _).symm
  g_balanced := by
    intro a q p
    apply Subtype.ext
    change ((q : A) * (a : A)) * (p : A) = (q : A) * ((a : A) * (p : A))
    exact mul_assoc _ _ _
  assoc_left := by
    intro p q p'
    apply Subtype.ext
    change ((p : A) * (q : A)) * (p' : A) = (p : A) * ((q : A) * (p' : A))
    exact mul_assoc _ _ _
  assoc_right := by
    intro q p q'
    apply Subtype.ext
    change ((q : A) * (p : A)) * (q' : A) = (q : A) * ((p : A) * (q' : A))
    exact mul_assoc _ _ _
  central_P := by
    intro r p
    apply Subtype.ext
    change r • (p : A) = (p : A) * (algebraMap R A r * f)
    rw [Algebra.smul_def]
    have hp : (p : A) * f = (p : A) := Pierce.right_of hf p.property
    calc algebraMap R A r * (p : A)
        = (p : A) * algebraMap R A r := Algebra.commutes r _
      _ = ((p : A) * f) * algebraMap R A r := by rw [hp]
      _ = (p : A) * (f * algebraMap R A r) := by rw [mul_assoc]
      _ = (p : A) * (algebraMap R A r * f) := by rw [← Algebra.commutes r f]
  central_Q := by
    intro r q
    apply Subtype.ext
    change r • (q : A) = (q : A) * (algebraMap R A r * e)
    rw [Algebra.smul_def]
    calc algebraMap R A r * (q : A)
        = algebraMap R A r * ((q : A) * e) := by rw [Pierce.right_of he q.property]
      _ = (algebraMap R A r * (q : A)) * e := by rw [← mul_assoc]
      _ = ((q : A) * algebraMap R A r) * e := by rw [Algebra.commutes r (q : A)]
      _ = (q : A) * (algebraMap R A r * e) := by rw [mul_assoc]

/-- Coercition du produit croisé `f` de `pierceData` : `(d.f p q : A) = (p : A) * (q : A)`. -/
theorem pierceData_coe_f (p : ↥(eAf (R := R) e f he hf)) (q : ↥(fAe (R := R) e f he hf)) :
    ((pierceData e f he hf).f p q : A) = (p : A) * (q : A) := rfl

/-- Coercition du produit croisé `g` de `pierceData` : `(d.g q p : A) = (q : A) * (p : A)`. -/
theorem pierceData_coe_g (q : ↥(fAe (R := R) e f he hf)) (p : ↥(eAf (R := R) e f he hf)) :
    ((pierceData e f he hf).g q p : A) = (q : A) * (p : A) := rfl

/-- L'objet de `R-𝔭𝔢𝔮` associé à deux idempotents `(A, e, f)` par la décomposition de Pierce
(théorème 1.4.2) : `𝔓(A, e, f) = (eAe, fAf, eAf, fAe, u, v)`.

`@[reducible]` est nécessaire pour que les projections `(piercePreEqCat e f he hf).A` se réduisent
vers `Pierce.corner e he` (et idem pour `.P`, `.Q`) lors de la synthèse des coercitions `CoeOut`
des coins vers l'anneau ambiant — sans quoi le counit `counitMap` ne type-check pas. -/
@[reducible]
noncomputable def piercePreEqCat : PreEqCat R where
  A := Pierce.corner e he
  B := Pierce.corner f hf
  P := ↥(eAf (R := R) e f he hf)
  Q := ↥(fAe (R := R) e f he hf)
  ringA := inferInstance
  algA := inferInstance
  ringB := inferInstance
  algB := inferInstance
  addP := inferInstance
  modRP := inferInstance
  modAP := inferInstance
  modBopP := inferInstance
  towerP := inferInstance
  commP := inferInstance
  addQ := inferInstance
  modRQ := inferInstance
  modBQ := inferInstance
  modAopQ := inferInstance
  towerQ := inferInstance
  commQ := inferInstance
  d := pierceData e f he hf

end PierceContext

/-! ### Algèbres pointées « standards » et 𝔓 sur les objets (§1.4.2) -/

section PierceObj

/-- **Le foncteur 𝔓 sur les objets** (§1.4.2) : à une algèbre pointée `(A, e)` on associe la
donnée de Pierce
`𝔓(A, e) = (eAe, (1-e)A(1-e), eA(1-e), (1-e)Ae, u, v)`.
C'est la spécialisation de `piercePreEqCat` au second idempotent `f = 1 - e`.

`@[reducible]` (avec `piercePreEqCat`) pour que les composantes de `pierceObj T` se réduisent vers
les coins/submodules de Pierce, permettant les coercions vers `T.carrier` dans le counit. -/
@[reducible]
noncomputable def pierceObj (T : PointedAlgCatStd R) : PreEqCat R :=
  piercePreEqCat T.e (1 - T.e) T.e_idem (Pierce.oneSubE_idem T.e T.e_idem)

end PierceObj

/-! ### Le foncteur 𝔓 : `PointedAlgCatStd R ⥤ PreEqCat R` (§1.4.2) -/

section PierceFunctor

variable {T T' T'' : PointedAlgCatStd R}

/-- **Le morphisme d'anneaux entre coins** induit par un morphisme d'anneaux préservant les
idempotents : `c ↦ φ c` de `eAe` vers `fBf`. C'est la restriction de `φ` au coin : l'unité `e` du
coin source va sur l'unité `f` du coin cible, car `φ e = f`. Les coins sont portés par
`{x | e * x * e = x}` (`Pierce.corner`) et la restriction est bien un morphisme d'anneaux. -/
noncomputable def cornerMapRingHom {A B : Type u} [Ring A] [Ring B]
    (φ : A →+* B) (e : A) (he : e * e = e) (f : B) (hf : f * f = f) (hφ : φ e = f) :
    Pierce.corner e he →+* Pierce.corner f hf where
  toFun c := Pierce.cornerMk hf (φ c)
    (by
      calc f * φ c
          = φ e * φ c := by rw [← hφ]
        _ = φ (e * c) := (φ.map_mul _ _).symm
        _ = φ c := by rw [Pierce.corner_left_mul he c])
    (by
      calc φ c * f
          = φ c * φ e := by rw [← hφ]
        _ = φ (c * e) := (φ.map_mul _ _).symm
        _ = φ c := by rw [Pierce.corner_right_mul he c])
  map_one' := by
    apply Subtype.ext
    exact hφ
  map_mul' := by
    intro c₁ c₂
    apply Subtype.ext
    exact φ.map_mul _ _
  map_zero' := by
    apply Subtype.ext
    exact φ.map_zero
  map_add' := by
    intro c₁ c₂
    apply Subtype.ext
    exact φ.map_add _ _

/-- L'application entre les composantes `eA(1-e)` induite par un morphisme d'algèbres pointées :
`p ↦ φ p`. La compatibilité `eA(1-e)` se préserve car `φ e = e'` et `φ (1 - e) = 1 - e'`. -/
noncomputable def eAfMap (φ : T ⟶ T') :
    ↥(eAf (R := R) T.e (1 - T.e) T.e_idem (Pierce.oneSubE_idem T.e T.e_idem)) →
      ↥(eAf (R := R) T'.e (1 - T'.e) T'.e_idem (Pierce.oneSubE_idem T'.e T'.e_idem)) :=
  fun p => ⟨φ.hom p, by
    have hme : φ.hom T.e = T'.e := φ.map_e
    have h1me : φ.hom (1 - T.e) = 1 - T'.e := by
      rw [φ.hom.map_sub, φ.hom.map_one, hme]
    calc T'.e * φ.hom p * (1 - T'.e)
        = φ.hom T.e * φ.hom p * φ.hom (1 - T.e) := by
            rw [← h1me, ← hme]
      _ = φ.hom (T.e * p * (1 - T.e)) := by rw [φ.hom.map_mul, φ.hom.map_mul]
      _ = φ.hom p := by rw [p.property]⟩

/-- L'application entre les composantes `(1-e)Ae` induite par un morphisme d'algèbres pointées :
`q ↦ φ q`. -/
noncomputable def fAeMap (φ : T ⟶ T') :
    ↥(fAe (R := R) T.e (1 - T.e) T.e_idem (Pierce.oneSubE_idem T.e T.e_idem)) →
      ↥(fAe (R := R) T'.e (1 - T'.e) T'.e_idem (Pierce.oneSubE_idem T'.e T'.e_idem)) :=
  fun q => ⟨φ.hom q, by
    have hme : φ.hom T.e = T'.e := φ.map_e
    have h1me : φ.hom (1 - T.e) = 1 - T'.e := by
      rw [φ.hom.map_sub, φ.hom.map_one, hme]
    calc (1 - T'.e) * φ.hom q * T'.e
        = φ.hom (1 - T.e) * φ.hom q * φ.hom T.e := by
            rw [← h1me, ← hme]
      _ = φ.hom ((1 - T.e) * q * T.e) := by rw [φ.hom.map_mul, φ.hom.map_mul]
      _ = φ.hom q := by rw [q.property]⟩

/-- **Le foncteur 𝔓 sur les morphismes** (§1.4.2) : `φ : (A, e) → (A', e')` est envoyé sur le
quadruple des restrictions `(φ|_{eAe}, φ|_{(1-e)A(1-e)}, φ|_{eA(1-e)}, φ|_{(1-e)Ae})`, c'est-à-dire
sur `PreEqHom.mk (cornerMapRingHom φ) (cornerMapRingHom φ) (eAfMap φ) (fAeMap φ)`. -/
noncomputable def PierceMap (φ : T ⟶ T') : pierceObj T ⟶ pierceObj T' where
  wA := cornerMapRingHom φ.hom T.e T.e_idem T'.e T'.e_idem φ.map_e
  wB := cornerMapRingHom φ.hom (1 - T.e) (Pierce.oneSubE_idem T.e T.e_idem)
    (1 - T'.e) (Pierce.oneSubE_idem T'.e T'.e_idem)
    (by
      have hme : φ.hom T.e = T'.e := φ.map_e
      rw [φ.hom.map_sub, φ.hom.map_one, hme])
  wP := eAfMap φ
  wQ := fAeMap φ
  wP_add := fun p p' => by
    apply Subtype.ext
    exact φ.hom.map_add _ _
  wP_smulA := fun a p => by
    apply Subtype.ext
    exact φ.hom.map_mul _ _
  wP_smulB := fun b p => by
    apply Subtype.ext
    exact φ.hom.map_mul _ _
  wQ_add := fun q q' => by
    apply Subtype.ext
    exact φ.hom.map_add _ _
  wQ_smulB := fun b q => by
    apply Subtype.ext
    exact φ.hom.map_mul _ _
  wQ_smulA := fun a q => by
    apply Subtype.ext
    exact φ.hom.map_mul _ _
  map_f := fun p q => by
    apply Subtype.ext
    exact φ.hom.map_mul _ _
  map_g := fun q p => by
    apply Subtype.ext
    exact φ.hom.map_mul _ _

/-- **Le foncteur 𝔓** du théorème 1.4.2 : `𝔓 : R-𝔞𝔩𝔤* ⥤ R-𝔭𝔢𝔮`. À une algèbre pointée `(A, e)`
on associe la donnée de Pierce `𝔓(A, e) = (eAe, (1-e)A(1-e), eA(1-e), (1-e)Ae, u, v)`
(`pierceObj`) ; un morphisme `φ : (A, e) → (A', e')` est envoyé sur `PierceMap φ`. -/
noncomputable def PierceFunctor : PointedAlgCatStd R ⥤ PreEqCat R where
  obj := pierceObj
  map := PierceMap
  map_id := by
    intro X
    apply PreEqHom.ext
    · apply RingHom.ext
      intro c
      apply Subtype.ext
      rfl
    · apply RingHom.ext
      intro c
      apply Subtype.ext
      rfl
    · funext p
      apply Subtype.ext
      rfl
    · funext q
      apply Subtype.ext
      rfl
  map_comp := by
    intro S S' S'' φ ψ
    apply PreEqHom.ext
    · apply RingHom.ext
      intro c
      apply Subtype.ext
      rfl
    · apply RingHom.ext
      intro c
      apply Subtype.ext
      rfl
    · funext p
      apply Subtype.ext
      rfl
    · funext q
      apply Subtype.ext
      rfl

end PierceFunctor

/-- **Produit orthogonal de deux pièces de Pierce.** Si `u` est absorbé par `L₁ * · * R₁`
(`L₁ * u * R₁ = u`) et `v` par `L₂ * · * R₂` (`L₂ * v * R₂ = v`), et si les pièces sont
orthogonales (`R₁ * L₂ = 0`), alors `u * v = 0`. C'est le mécanisme commun aux huit termes
croisés qui s'annulent dans la multiplicativité du counit. -/
theorem pierce_mul_orthogonal {M : Type u} [Ring M]
    {L₁ R₁ L₂ R₂ u v : M}
    (hu : L₁ * u * R₁ = u) (hv : L₂ * v * R₂ = v) (horth : R₁ * L₂ = 0) :
    u * v = 0 := by
  calc u * v = (L₁ * u * R₁) * (L₂ * v * R₂) := by rw [hu, hv]
    _ = L₁ * u * (R₁ * L₂) * v * R₂ := by noncomm_ring
    _ = L₁ * u * 0 * v * R₂ := by rw [horth]
    _ = 0 := by noncomm_ring

/-- **Annulation d'une pièce de Pierce par orthogonalité.** Si `u` est absorbé par le couple
`L' × R'` (`u = L' * u * R'`) et si le couple `L × L'` ou le couple `R' × R` est orthogonal, alors
`L * u * R = 0`. C'est le mécanisme commun aux termes croisés qui s'annulent dans la
multiplicativité du counit et dans `hom_inv_id`. -/
theorem pierce_annihilate {M : Type u} [Ring M]
    {L L' R R' u : M}
    (hu : u = L' * u * R') (horth : L * L' = 0 ∨ R' * R = 0) :
    L * u * R = 0 := by
  calc L * u * R = L * (L' * u * R') * R := by rw [← hu]
    _ = (L * L') * u * (R' * R) := by noncomm_ring
    _ = 0 := by
        rcases horth with h | h
        · rw [h]
          simp
        · rw [h]
          simp

/-! ### Le counit de l'adjonction `𝔐 ⊣ 𝔓` : `ε_T : 𝔐(𝔓(T)) ≅ T` (§1.4.2) -/

section Counit

variable {T : PointedAlgCatStd R}

/-- **Instances d'algèbres sur les composantes de `𝔓(T)`.** `(pierceObj T).A` se réduit à
`Pierce.corner T.e T.e_idem` et `(pierceObj T).B` à `Pierce.corner (1 - T.e) _`, mais cette
réduction n'a pas lieu lors de la synthèse d'instances (transparence `instances`) : sans ces ponts
explicites, `Algebra R (pierceObj T).A` n'est pas synthétisable et `MoritaAlg R (pierceObj T).A …`
échoue. -/
noncomputable instance pierceObjAlgebraA (T : PointedAlgCatStd R) : Algebra R (pierceObj T).A :=
  Pierce.cornerAlgebra T.e T.e_idem
noncomputable instance pierceObjAlgebraB (T : PointedAlgCatStd R) : Algebra R (pierceObj T).B :=
  Pierce.cornerAlgebra (1 - T.e) (Pierce.oneSubE_idem T.e T.e_idem)

/-- Coercition explicite d'un élément du coin `Pierce.corner e he` vers l'anneau ambiant `M`.
Utile pour forcer la réduction d'une projection de structure lors de la synthèse de coercion. -/
noncomputable def coeCorner {M : Type u} [Ring M] {e : M} (he : e * e = e) :
    Pierce.corner e he → M := fun x => (x : M)

/-- **Le counit de l'adjonction `𝔐 ⊣ 𝔓`** (§1.4.2, théorème 1.4.2) : `ε_T : 𝔐(𝔓(T)) ≅ T`.

L'application envoie `x = (a p; q b) ∈ MoritaAlg(𝔓(T))` — dont les quatre entrées vivent dans les
coins de la décomposition de Pierce de `T` — sur `a + p + q + b ∈ T`. C'est la somme des quatre
composantes, qui redonne exactement `T` (c'est l'isomorphisme de décomposition de Pierce, cf.
`Pierce.decomposition` et `MoritaAlg.pierce_decomposition`).

L'inverse envoie `x ∈ T` sur les quatre composantes `e·x·e`, `e·x·(1-e)`, `(1-e)·x·e`,
`(1-e)·x·(1-e)`. La composée `ε ∘ η` vaut l'identité (les quatre produits recomposent tout élément :
`MoritaAlg.pierce_sum`).

Les quatre composantes de `𝔓(T)` vivent dans des types différents (`corner e he`,
`corner (1-e) (1-e)`, `eAf`, `fAe`) ; on utilise les coercitions `Subtype.val` pour les ramener
dans `T.carrier`. -/
noncomputable def counitMap : MObj (pierceObj T) ⟶ T where
  hom :=
    { toFun := fun x =>
        coeCorner T.e_idem x.aa + (x.pp : T.carrier) + (x.qq : T.carrier) +
          coeCorner (Pierce.oneSubE_idem T.e T.e_idem) x.bb
      map_one' := by
        simp [coeCorner, Pierce.corner.coe_one]
      map_mul' := by
        intro x y
        simp only [MoritaAlg.mul_aa, MoritaAlg.mul_pp, MoritaAlg.mul_qq, MoritaAlg.mul_bb,
          pierceData_coe_f, pierceData_coe_g, coe_add_eAf, coe_add_fAe,
          Pierce.corner.coe_mul, Pierce.corner.coe_add, coeCorner]
        -- Réécriture des quatre termes smul (définissonnels, prouvés par rfl)
        have h1 : (↑(x.aa • y.pp) : T.carrier) = (coeCorner T.e_idem x.aa) * (y.pp : T.carrier) :=
          rfl
        have h2 : (↑(MulOpposite.op y.bb • x.pp) : T.carrier) =
            (x.pp : T.carrier) * (coeCorner (Pierce.oneSubE_idem T.e T.e_idem) y.bb) := rfl
        have h3 : (↑(MulOpposite.op y.aa • x.qq) : T.carrier) =
            (x.qq : T.carrier) * (coeCorner T.e_idem y.aa) := rfl
        have h4 : (↑(x.bb • y.qq) : T.carrier) =
            (coeCorner (Pierce.oneSubE_idem T.e T.e_idem) x.bb) * (y.qq : T.carrier) := rfl
        rw [h1, h2, h3, h4]
        simp only [coeCorner]
        -- Les faits d'absorption des quatre composantes de Pierce (x et y)
        have haa : T.e * (coeCorner T.e_idem x.aa) * T.e = coeCorner T.e_idem x.aa :=
          Pierce.corner.e_mul_e T.e_idem x.aa
        have haa' : T.e * (coeCorner T.e_idem y.aa) * T.e = coeCorner T.e_idem y.aa :=
          Pierce.corner.e_mul_e T.e_idem y.aa
        have hpp : T.e * (x.pp : T.carrier) * (1 - T.e) = (x.pp : T.carrier) := x.pp.property
        have hpp' : T.e * (y.pp : T.carrier) * (1 - T.e) = (y.pp : T.carrier) := y.pp.property
        have hqq : (1 - T.e) * (x.qq : T.carrier) * T.e = (x.qq : T.carrier) := x.qq.property
        have hqq' : (1 - T.e) * (y.qq : T.carrier) * T.e = (y.qq : T.carrier) := y.qq.property
        have hbb : (1 - T.e) * (coeCorner (Pierce.oneSubE_idem T.e T.e_idem) x.bb) * (1 - T.e) =
            coeCorner (Pierce.oneSubE_idem T.e T.e_idem) x.bb :=
          Pierce.corner.e_mul_e (Pierce.oneSubE_idem T.e T.e_idem) x.bb
        have hbb' : (1 - T.e) * (coeCorner (Pierce.oneSubE_idem T.e T.e_idem) y.bb) * (1 - T.e) =
            coeCorner (Pierce.oneSubE_idem T.e T.e_idem) y.bb :=
          Pierce.corner.e_mul_e (Pierce.oneSubE_idem T.e T.e_idem) y.bb
        -- Orthogonalité : e * (1-e) = 0 et (1-e) * e = 0
        have he1e : T.e * (1 - T.e) = 0 := by
          rw [mul_sub, mul_one, T.e_idem]
          abel
        have h1ee : (1 - T.e) * T.e = 0 := by
          rw [sub_mul, one_mul, T.e_idem]
          abel
        -- Les 8 termes croisés s'annulent par orthogonalité de Pierce
        have hc1 : (coeCorner T.e_idem x.aa) * (y.qq : T.carrier) = 0 :=
          pierce_mul_orthogonal haa hqq' he1e
        have hc2 : (coeCorner T.e_idem x.aa) *
            (coeCorner (Pierce.oneSubE_idem T.e T.e_idem) y.bb) = 0 :=
          pierce_mul_orthogonal haa hbb' he1e
        have hc3 : (x.pp : T.carrier) * (coeCorner T.e_idem y.aa) = 0 :=
          pierce_mul_orthogonal hpp haa' h1ee
        have hc4 : (x.pp : T.carrier) * (y.pp : T.carrier) = 0 :=
          pierce_mul_orthogonal hpp hpp' h1ee
        have hc5 : (x.qq : T.carrier) * (y.qq : T.carrier) = 0 :=
          pierce_mul_orthogonal hqq hqq' he1e
        have hc6 : (x.qq : T.carrier) *
            (coeCorner (Pierce.oneSubE_idem T.e T.e_idem) y.bb) = 0 :=
          pierce_mul_orthogonal hqq hbb' he1e
        have hc7 : (coeCorner (Pierce.oneSubE_idem T.e T.e_idem) x.bb) *
            (coeCorner T.e_idem y.aa) = 0 :=
          pierce_mul_orthogonal hbb haa' h1ee
        have hc8 : (coeCorner (Pierce.oneSubE_idem T.e T.e_idem) x.bb) * (y.pp : T.carrier) = 0 :=
          pierce_mul_orthogonal hbb hpp' h1ee
        -- Le RHS expand en 16 termes ; les 8 croisés sont nuls, il reste les 8 diagonaux = LHS
        symm
        calc (coeCorner T.e_idem x.aa + (x.pp : T.carrier) + (x.qq : T.carrier) +
              coeCorner (Pierce.oneSubE_idem T.e T.e_idem) x.bb) *
            (coeCorner T.e_idem y.aa + (y.pp : T.carrier) + (y.qq : T.carrier) +
              coeCorner (Pierce.oneSubE_idem T.e T.e_idem) y.bb)
            = (coeCorner T.e_idem x.aa) * (coeCorner T.e_idem y.aa) +
              (coeCorner T.e_idem x.aa) * (y.pp : T.carrier) +
              (coeCorner T.e_idem x.aa) * (y.qq : T.carrier) +
              (coeCorner T.e_idem x.aa) * (coeCorner (Pierce.oneSubE_idem T.e T.e_idem) y.bb) +
              (x.pp : T.carrier) * (coeCorner T.e_idem y.aa) +
              (x.pp : T.carrier) * (y.pp : T.carrier) +
              (x.pp : T.carrier) * (y.qq : T.carrier) +
              (x.pp : T.carrier) * (coeCorner (Pierce.oneSubE_idem T.e T.e_idem) y.bb) +
              (x.qq : T.carrier) * (coeCorner T.e_idem y.aa) +
              (x.qq : T.carrier) * (y.pp : T.carrier) +
              (x.qq : T.carrier) * (y.qq : T.carrier) +
              (x.qq : T.carrier) * (coeCorner (Pierce.oneSubE_idem T.e T.e_idem) y.bb) +
              (coeCorner (Pierce.oneSubE_idem T.e T.e_idem) x.bb) * (coeCorner T.e_idem y.aa) +
              (coeCorner (Pierce.oneSubE_idem T.e T.e_idem) x.bb) * (y.pp : T.carrier) +
              (coeCorner (Pierce.oneSubE_idem T.e T.e_idem) x.bb) * (y.qq : T.carrier) +
              (coeCorner (Pierce.oneSubE_idem T.e T.e_idem) x.bb) *
                (coeCorner (Pierce.oneSubE_idem T.e T.e_idem) y.bb) := by
              noncomm_ring
          _ = (coeCorner T.e_idem x.aa) * (coeCorner T.e_idem y.aa) +
              (x.pp : T.carrier) * (y.qq : T.carrier) +
              ((coeCorner T.e_idem x.aa) * (y.pp : T.carrier) +
               (x.pp : T.carrier) * (coeCorner (Pierce.oneSubE_idem T.e T.e_idem) y.bb)) +
              ((x.qq : T.carrier) * (coeCorner T.e_idem y.aa) +
               (coeCorner (Pierce.oneSubE_idem T.e T.e_idem) x.bb) * (y.qq : T.carrier)) +
              ((x.qq : T.carrier) * (y.pp : T.carrier) +
               (coeCorner (Pierce.oneSubE_idem T.e T.e_idem) x.bb) *
                 (coeCorner (Pierce.oneSubE_idem T.e T.e_idem) y.bb)) := by
              simp only [hc1, hc2, hc3, hc4, hc5, hc6, hc7, hc8]
              abel
      map_zero' := by
        simp [coeCorner, Pierce.corner.coe_zero]
      map_add' := by
        intro x y
        simp [coeCorner, Pierce.corner.coe_add,
          MoritaAlg.add_aa, MoritaAlg.add_pp, MoritaAlg.add_qq, MoritaAlg.add_bb]
        abel }
  map_e := by
    simp [pierceObj, piercePreEqCat, coeCorner,
      Pierce.corner.coe_one, Pierce.corner.coe_zero]

/-- **L'inverse du counit** : `T → 𝔐(𝔓(T))`, envoyant `x` sur ses quatre composantes de Pierce
`e·x·e`, `e·x·(1-e)`, `(1-e)·x·e`, `(1-e)·x·(1-e)`, vues comme éléments de `MoritaAlg(𝔓(T))`. -/
noncomputable def counitInv : T ⟶ MObj (pierceObj T) where
  hom :=
    { toFun := fun x =>
        ⟨ Pierce.cornerMk T.e_idem (T.e * x * T.e)
            (by
              calc T.e * (T.e * x * T.e)
                  = T.e * T.e * x * T.e := by noncomm_ring
                _ = T.e * x * T.e := by simp [T.e_idem])
            (by
              calc (T.e * x * T.e) * T.e
                  = T.e * x * (T.e * T.e) := by noncomm_ring
                _ = T.e * x * T.e := by simp [T.e_idem]),
          ⟨T.e * x * (1 - T.e), by
            calc T.e * (T.e * x * (1 - T.e)) * (1 - T.e)
                = T.e * T.e * x * ((1 - T.e) * (1 - T.e)) := by noncomm_ring
              _ = T.e * x * (1 - T.e) := by
                  simp [T.e_idem, Pierce.oneSubE_idem T.e T.e_idem]⟩,
          ⟨(1 - T.e) * x * T.e, by
            calc (1 - T.e) * ((1 - T.e) * x * T.e) * T.e
                = ((1 - T.e) * (1 - T.e)) * x * (T.e * T.e) := by noncomm_ring
              _ = (1 - T.e) * x * T.e := by
                  simp [T.e_idem, Pierce.oneSubE_idem T.e T.e_idem]⟩,
          Pierce.cornerMk (Pierce.oneSubE_idem T.e T.e_idem) ((1 - T.e) * x * (1 - T.e))
            (by
              calc (1 - T.e) * ((1 - T.e) * x * (1 - T.e))
                  = ((1 - T.e) * (1 - T.e)) * x * (1 - T.e) := by noncomm_ring
                _ = (1 - T.e) * x * (1 - T.e) := by
                    simp [Pierce.oneSubE_idem T.e T.e_idem])
            (by
              calc ((1 - T.e) * x * (1 - T.e)) * (1 - T.e)
                  = (1 - T.e) * x * ((1 - T.e) * (1 - T.e)) := by noncomm_ring
                _ = (1 - T.e) * x * (1 - T.e) := by
                    simp [Pierce.oneSubE_idem T.e T.e_idem]) ⟩
      map_one' := by
        simp [T.e_idem, Pierce.oneSubE_idem T.e T.e_idem, mul_one]
        congr 1
        · have h : T.e * (1 - T.e) = 0 := by
            rw [mul_sub, mul_one, T.e_idem]
            abel
          exact Subtype.ext h
        · have h : (1 - T.e) * T.e = 0 := by
            rw [sub_mul, one_mul, T.e_idem]
            abel
          exact Subtype.ext h
      map_mul' := by
        intro x y
        -- Orthogonalité de Pierce
        have he1e : T.e * (1 - T.e) = 0 := by
          rw [mul_sub, mul_one, T.e_idem]
          abel
        have h1ee : (1 - T.e) * T.e = 0 := by
          rw [sub_mul, one_mul, T.e_idem]
          abel
        have hsum : T.e + (1 - T.e) = 1 := by abel
        ext
        · apply Subtype.ext
          simp [Pierce.corner.coe_mul T.e_idem, Pierce.corner.coe_add T.e_idem,
            pierceData_coe_f]
          have hc1 : T.e * x * T.e * ((1 - T.e) * y * T.e) = 0 := by
            calc T.e * x * T.e * ((1 - T.e) * y * T.e)
                = T.e * x * (T.e * (1 - T.e)) * y * T.e := by noncomm_ring
              _ = T.e * x * 0 * y * T.e := by rw [he1e]
              _ = 0 := by noncomm_ring
          have hc2 : T.e * x * (1 - T.e) * (T.e * y * T.e) = 0 := by
            calc T.e * x * (1 - T.e) * (T.e * y * T.e)
                = T.e * x * ((1 - T.e) * T.e) * y * T.e := by noncomm_ring
              _ = T.e * x * 0 * y * T.e := by rw [h1ee]
              _ = 0 := by noncomm_ring
          have hx : T.e * x = T.e * x * T.e + T.e * x * (1 - T.e) := by
            calc T.e * x = T.e * x * 1 := by rw [mul_one]
              _ = T.e * x * (T.e + (1 - T.e)) := by rw [hsum]
              _ = T.e * x * T.e + T.e * x * (1 - T.e) := by rw [mul_add]
          have hy : y * T.e = T.e * y * T.e + (1 - T.e) * y * T.e := by
            calc y * T.e = 1 * y * T.e := by rw [one_mul]
              _ = (T.e + (1 - T.e)) * y * T.e := by rw [hsum]
              _ = T.e * y * T.e + (1 - T.e) * y * T.e := by noncomm_ring
          calc T.e * (x * y) * T.e
              = (T.e * x) * (y * T.e) := by noncomm_ring
            _ = (T.e * x * T.e + T.e * x * (1 - T.e)) *
                (T.e * y * T.e + (1 - T.e) * y * T.e) := by rw [← hx, ← hy]
            _ = T.e * x * T.e * (T.e * y * T.e) + T.e * x * T.e * ((1 - T.e) * y * T.e) +
                T.e * x * (1 - T.e) * (T.e * y * T.e) +
                T.e * x * (1 - T.e) * ((1 - T.e) * y * T.e) := by noncomm_ring
            _ = T.e * x * T.e * (T.e * y * T.e) +
                T.e * x * (1 - T.e) * ((1 - T.e) * y * T.e) := by rw [hc1, hc2]; abel
        · change T.e * (x * y) * (1 - T.e) =
            (T.e * x * T.e) * (T.e * y * (1 - T.e)) +
              (T.e * x * (1 - T.e)) * ((1 - T.e) * y * (1 - T.e))
          have hx : T.e * x = T.e * x * T.e + T.e * x * (1 - T.e) := by
            calc T.e * x = T.e * x * 1 := by rw [mul_one]
              _ = T.e * x * (T.e + (1 - T.e)) := by rw [hsum]
              _ = T.e * x * T.e + T.e * x * (1 - T.e) := by rw [mul_add]
          have hy' : y * (1 - T.e) = T.e * y * (1 - T.e) + (1 - T.e) * y * (1 - T.e) := by
            calc y * (1 - T.e) = 1 * y * (1 - T.e) := by rw [one_mul]
              _ = (T.e + (1 - T.e)) * y * (1 - T.e) := by rw [hsum]
              _ = T.e * y * (1 - T.e) + (1 - T.e) * y * (1 - T.e) := by noncomm_ring
          have hc1 : (T.e * x * T.e) * ((1 - T.e) * y * (1 - T.e)) = 0 := by
            calc (T.e * x * T.e) * ((1 - T.e) * y * (1 - T.e))
                = T.e * x * (T.e * (1 - T.e)) * y * (1 - T.e) := by noncomm_ring
              _ = T.e * x * 0 * y * (1 - T.e) := by rw [he1e]
              _ = 0 := by noncomm_ring
          have hc2 : (T.e * x * (1 - T.e)) * (T.e * y * (1 - T.e)) = 0 := by
            calc (T.e * x * (1 - T.e)) * (T.e * y * (1 - T.e))
                = T.e * x * ((1 - T.e) * T.e) * y * (1 - T.e) := by noncomm_ring
              _ = T.e * x * 0 * y * (1 - T.e) := by rw [h1ee]
              _ = 0 := by noncomm_ring
          calc T.e * (x * y) * (1 - T.e)
              = (T.e * x) * (y * (1 - T.e)) := by noncomm_ring
            _ = (T.e * x * T.e + T.e * x * (1 - T.e)) *
                (T.e * y * (1 - T.e) + (1 - T.e) * y * (1 - T.e)) := by rw [← hx, ← hy']
            _ = (T.e * x * T.e) * (T.e * y * (1 - T.e)) +
                (T.e * x * T.e) * ((1 - T.e) * y * (1 - T.e)) +
                (T.e * x * (1 - T.e)) * (T.e * y * (1 - T.e)) +
                (T.e * x * (1 - T.e)) * ((1 - T.e) * y * (1 - T.e)) := by noncomm_ring
            _ = (T.e * x * T.e) * (T.e * y * (1 - T.e)) +
                (T.e * x * (1 - T.e)) * ((1 - T.e) * y * (1 - T.e)) := by rw [hc1, hc2]; abel
        · change (1 - T.e) * (x * y) * T.e =
            ((1 - T.e) * x * T.e) * (T.e * y * T.e) +
              ((1 - T.e) * x * (1 - T.e)) * ((1 - T.e) * y * T.e)
          have hx' : (1 - T.e) * x = (1 - T.e) * x * T.e + (1 - T.e) * x * (1 - T.e) := by
            calc (1 - T.e) * x = (1 - T.e) * x * 1 := by rw [mul_one]
              _ = (1 - T.e) * x * (T.e + (1 - T.e)) := by rw [hsum]
              _ = (1 - T.e) * x * T.e + (1 - T.e) * x * (1 - T.e) := by rw [mul_add]
          have hy : y * T.e = T.e * y * T.e + (1 - T.e) * y * T.e := by
            calc y * T.e = 1 * y * T.e := by rw [one_mul]
              _ = (T.e + (1 - T.e)) * y * T.e := by rw [hsum]
              _ = T.e * y * T.e + (1 - T.e) * y * T.e := by noncomm_ring
          have hc1 : ((1 - T.e) * x * T.e) * ((1 - T.e) * y * T.e) = 0 := by
            calc ((1 - T.e) * x * T.e) * ((1 - T.e) * y * T.e)
                = (1 - T.e) * x * (T.e * (1 - T.e)) * y * T.e := by noncomm_ring
              _ = (1 - T.e) * x * 0 * y * T.e := by rw [he1e]
              _ = 0 := by noncomm_ring
          have hc2 : ((1 - T.e) * x * (1 - T.e)) * (T.e * y * T.e) = 0 := by
            calc ((1 - T.e) * x * (1 - T.e)) * (T.e * y * T.e)
                = (1 - T.e) * x * ((1 - T.e) * T.e) * y * T.e := by noncomm_ring
              _ = (1 - T.e) * x * 0 * y * T.e := by rw [h1ee]
              _ = 0 := by noncomm_ring
          calc (1 - T.e) * (x * y) * T.e
              = ((1 - T.e) * x) * (y * T.e) := by noncomm_ring
            _ = ((1 - T.e) * x * T.e + (1 - T.e) * x * (1 - T.e)) *
                (T.e * y * T.e + (1 - T.e) * y * T.e) := by rw [← hx', ← hy]
            _ = ((1 - T.e) * x * T.e) * (T.e * y * T.e) +
                ((1 - T.e) * x * T.e) * ((1 - T.e) * y * T.e) +
                ((1 - T.e) * x * (1 - T.e)) * (T.e * y * T.e) +
                ((1 - T.e) * x * (1 - T.e)) * ((1 - T.e) * y * T.e) := by noncomm_ring
            _ = ((1 - T.e) * x * T.e) * (T.e * y * T.e) +
                ((1 - T.e) * x * (1 - T.e)) * ((1 - T.e) * y * T.e) := by rw [hc1, hc2]; abel
        · apply Subtype.ext
          simp [MoritaAlg.mul_bb, pierceData_coe_g, Pierce.cornerMk_val,
            Pierce.corner.coe_add (Pierce.oneSubE_idem T.e T.e_idem),
            Pierce.corner.coe_mul (Pierce.oneSubE_idem T.e T.e_idem)]
          have hx' : (1 - T.e) * x = (1 - T.e) * x * T.e + (1 - T.e) * x * (1 - T.e) := by
            calc (1 - T.e) * x = (1 - T.e) * x * 1 := by rw [mul_one]
              _ = (1 - T.e) * x * (T.e + (1 - T.e)) := by rw [hsum]
              _ = (1 - T.e) * x * T.e + (1 - T.e) * x * (1 - T.e) := by rw [mul_add]
          have hy' : y * (1 - T.e) = T.e * y * (1 - T.e) + (1 - T.e) * y * (1 - T.e) := by
            calc y * (1 - T.e) = 1 * y * (1 - T.e) := by rw [one_mul]
              _ = (T.e + (1 - T.e)) * y * (1 - T.e) := by rw [hsum]
              _ = T.e * y * (1 - T.e) + (1 - T.e) * y * (1 - T.e) := by noncomm_ring
          have hc1 : ((1 - T.e) * x * T.e) * ((1 - T.e) * y * (1 - T.e)) = 0 := by
            calc ((1 - T.e) * x * T.e) * ((1 - T.e) * y * (1 - T.e))
                = (1 - T.e) * x * (T.e * (1 - T.e)) * y * (1 - T.e) := by noncomm_ring
              _ = (1 - T.e) * x * 0 * y * (1 - T.e) := by rw [he1e]
              _ = 0 := by noncomm_ring
          have hc2 : ((1 - T.e) * x * (1 - T.e)) * (T.e * y * (1 - T.e)) = 0 := by
            calc ((1 - T.e) * x * (1 - T.e)) * (T.e * y * (1 - T.e))
                = (1 - T.e) * x * ((1 - T.e) * T.e) * y * (1 - T.e) := by noncomm_ring
              _ = (1 - T.e) * x * 0 * y * (1 - T.e) := by rw [h1ee]
              _ = 0 := by noncomm_ring
          calc (1 - T.e) * (x * y) * (1 - T.e)
              = ((1 - T.e) * x) * (y * (1 - T.e)) := by noncomm_ring
            _ = ((1 - T.e) * x * T.e + (1 - T.e) * x * (1 - T.e)) *
                (T.e * y * (1 - T.e) + (1 - T.e) * y * (1 - T.e)) := by rw [← hx', ← hy']
            _ = ((1 - T.e) * x * T.e) * (T.e * y * (1 - T.e)) +
                ((1 - T.e) * x * T.e) * ((1 - T.e) * y * (1 - T.e)) +
                ((1 - T.e) * x * (1 - T.e)) * (T.e * y * (1 - T.e)) +
                ((1 - T.e) * x * (1 - T.e)) * ((1 - T.e) * y * (1 - T.e)) := by noncomm_ring
            _ = ((1 - T.e) * x * T.e) * (T.e * y * (1 - T.e)) +
                ((1 - T.e) * x * (1 - T.e)) * ((1 - T.e) * y * (1 - T.e)) := by rw [hc1, hc2]; abel
      map_zero' := by
        ext <;> simp
        · exact Subtype.ext rfl
        · exact Subtype.ext rfl
      map_add' := by
        intro x y
        ext <;> simp
        · apply Subtype.ext
          simp [Pierce.corner.coe_add T.e_idem]
          noncomm_ring
        · noncomm_ring
        · noncomm_ring
        · apply Subtype.ext
          simp [Pierce.corner.coe_add (Pierce.oneSubE_idem T.e T.e_idem)]
          noncomm_ring }
  map_e := by
    have he1e : T.e * (1 - T.e) = 0 := by
      rw [mul_sub, mul_one, T.e_idem]
      abel
    have h1ee : (1 - T.e) * T.e = 0 := by
      rw [sub_mul, one_mul, T.e_idem]
      abel
    apply MoritaAlg.ext
    all_goals simp
    · apply Subtype.ext
      simp [T.e_idem, Pierce.corner.coe_one]
    · apply Subtype.ext
      simp [he1e, T.e_idem]
    · apply Subtype.ext
      simp [h1ee]
    · apply Subtype.ext
      simp [h1ee, Pierce.corner.coe_zero]

/-- **Le counit de l'adjonction** : `ε : 𝔐(𝔓(T)) ≅ T`, composante de l'équivalence
`PreEqCat R ≌ PointedAlgCatStd R` du théorème 1.4.2. -/
noncomputable def counit (T : PointedAlgCatStd R) : MObj (pierceObj T) ≅ T where
  hom := counitMap (T := T)
  inv := counitInv (T := T)
  hom_inv_id := by
    apply PointedAlgebraHom.ext
    simp only [PointedAlgCat.comp_hom, PointedAlgCat.id_hom]
    apply RingHom.ext
    intro x
    simp only [RingHom.comp_apply, RingHom.id_apply]
    -- Les quatre composantes de Pierce de `x` : chacune est absorbée par son propre couple
    -- d'idempotents (`e·x·e = x` pour `aa`, `e·x·(1-e) = x` pour `pp`, etc.).
    have ha : T.e * (↑x.aa : T.carrier) * T.e = (↑x.aa : T.carrier) :=
      Pierce.corner.e_mul_e T.e_idem x.aa
    have hp : T.e * (↑x.pp : T.carrier) * (1 - T.e) = (↑x.pp : T.carrier) := x.pp.property
    have hq : (1 - T.e) * (↑x.qq : T.carrier) * T.e = (↑x.qq : T.carrier) := x.qq.property
    have hb : (1 - T.e) * (↑x.bb : T.carrier) * (1 - T.e) = (↑x.bb : T.carrier) :=
      Pierce.corner.e_mul_e (Pierce.oneSubE_idem T.e T.e_idem) x.bb
    -- Orthogonalité de Pierce : `e * (1-e) = 0` et `(1-e) * e = 0`.
    have he1e : T.e * (1 - T.e) = 0 := by
      rw [mul_sub, mul_one, T.e_idem]
      abel
    have h1ee : (1 - T.e) * T.e = 0 := by
      rw [sub_mul, one_mul, T.e_idem]
      abel
    -- Les douze termes croisés : une composante de Pierce multipliée par un couple
    -- d'idempotents orthogonal au sien disparaît (`pierce_annihilate`).
    have z_ee_p : T.e * (↑x.pp : T.carrier) * T.e = 0 :=
      pierce_annihilate hp.symm (Or.inr h1ee)
    have z_ee_q : T.e * (↑x.qq : T.carrier) * T.e = 0 :=
      pierce_annihilate hq.symm (Or.inl he1e)
    have z_ee_b : T.e * (↑x.bb : T.carrier) * T.e = 0 :=
      pierce_annihilate hb.symm (Or.inl he1e)
    have z_e1e_a : T.e * (↑x.aa : T.carrier) * (1 - T.e) = 0 :=
      pierce_annihilate ha.symm (Or.inr he1e)
    have z_e1e_q : T.e * (↑x.qq : T.carrier) * (1 - T.e) = 0 :=
      pierce_annihilate hq.symm (Or.inl he1e)
    have z_e1e_b : T.e * (↑x.bb : T.carrier) * (1 - T.e) = 0 :=
      pierce_annihilate hb.symm (Or.inl he1e)
    have z_1ee_a : (1 - T.e) * (↑x.aa : T.carrier) * T.e = 0 :=
      pierce_annihilate ha.symm (Or.inl h1ee)
    have z_1ee_p : (1 - T.e) * (↑x.pp : T.carrier) * T.e = 0 :=
      pierce_annihilate hp.symm (Or.inl h1ee)
    have z_1ee_b : (1 - T.e) * (↑x.bb : T.carrier) * T.e = 0 :=
      pierce_annihilate hb.symm (Or.inr h1ee)
    have z_1e1e_a : (1 - T.e) * (↑x.aa : T.carrier) * (1 - T.e) = 0 :=
      pierce_annihilate ha.symm (Or.inl h1ee)
    have z_1e1e_p : (1 - T.e) * (↑x.pp : T.carrier) * (1 - T.e) = 0 :=
      pierce_annihilate hp.symm (Or.inl h1ee)
    have z_1e1e_q : (1 - T.e) * (↑x.qq : T.carrier) * (1 - T.e) = 0 :=
      pierce_annihilate hq.symm (Or.inr he1e)
    apply MoritaAlg.ext
    · -- `aa` : `e * (a + p + q + b) * e = a`
      apply Subtype.ext
      simp only [counitInv, counitMap, coeCorner]
      simp
      calc T.e * (↑x.aa + ↑x.pp + ↑x.qq + ↑x.bb) * T.e
          = T.e * (↑x.aa : T.carrier) * T.e + T.e * (↑x.pp : T.carrier) * T.e +
              T.e * (↑x.qq : T.carrier) * T.e + T.e * (↑x.bb : T.carrier) * T.e := by
            noncomm_ring
        _ = ↑x.aa := by rw [z_ee_p, z_ee_q, z_ee_b, ha]; abel
    · -- `pp` : `e * (a + p + q + b) * (1-e) = p`
      apply Subtype.ext
      simp only [counitInv, counitMap, coeCorner]
      simp
      calc T.e * (↑x.aa + ↑x.pp + ↑x.qq + ↑x.bb) * (1 - T.e)
          = T.e * (↑x.aa : T.carrier) * (1 - T.e) +
              T.e * (↑x.pp : T.carrier) * (1 - T.e) +
              T.e * (↑x.qq : T.carrier) * (1 - T.e) +
              T.e * (↑x.bb : T.carrier) * (1 - T.e) := by noncomm_ring
        _ = ↑x.pp := by rw [z_e1e_a, hp, z_e1e_q, z_e1e_b]; abel
    · -- `qq` : `(1-e) * (a + p + q + b) * e = q`
      apply Subtype.ext
      simp only [counitInv, counitMap, coeCorner]
      simp
      calc (1 - T.e) * (↑x.aa + ↑x.pp + ↑x.qq + ↑x.bb) * T.e
          = (1 - T.e) * (↑x.aa : T.carrier) * T.e +
              (1 - T.e) * (↑x.pp : T.carrier) * T.e +
              (1 - T.e) * (↑x.qq : T.carrier) * T.e +
              (1 - T.e) * (↑x.bb : T.carrier) * T.e := by noncomm_ring
        _ = ↑x.qq := by rw [z_1ee_a, z_1ee_p, hq, z_1ee_b]; abel
    · -- `bb` : `(1-e) * (a + p + q + b) * (1-e) = b`
      apply Subtype.ext
      simp only [counitInv, counitMap, coeCorner]
      simp
      calc (1 - T.e) * (↑x.aa + ↑x.pp + ↑x.qq + ↑x.bb) * (1 - T.e)
          = (1 - T.e) * (↑x.aa : T.carrier) * (1 - T.e) +
              (1 - T.e) * (↑x.pp : T.carrier) * (1 - T.e) +
              (1 - T.e) * (↑x.qq : T.carrier) * (1 - T.e) +
              (1 - T.e) * (↑x.bb : T.carrier) * (1 - T.e) := by noncomm_ring
        _ = ↑x.bb := by rw [z_1e1e_a, z_1e1e_p, z_1e1e_q, hb]; abel
  inv_hom_id := by
    apply PointedAlgebraHom.ext
    simp only [PointedAlgCat.comp_hom, PointedAlgCat.id_hom]
    ext x
    simp only [RingHom.comp_apply, RingHom.id_apply]
    simp [counitMap, counitInv, coeCorner, Pierce.cornerMk_val]
    exact Pierce.decomposition T.e x

end Counit

end MoritaEq
