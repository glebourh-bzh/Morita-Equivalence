/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/

import Mathlib.Tactic.NoncommRing
import Mathlib.RingTheory.Idempotents
import Mathlib.Algebra.Ring.Subring.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Moritaéquivalence.Pierce

/-!
# L'anneau-coin `eMe` et le centre (§1.1, §2.1 du document)

Soit `e` un idempotent d'un anneau `M`. La composante `eMe` de la décomposition de Pierce porte
une structure de **sous-anneau de `M` d'unité `e`** (et non `1`) : c'est l'anneau-coin `eMe`.

**Résolution du foyer C de `COUVERTURE.md`.** L'obstacle était que `eMe = {x : M | e*x*e = x}`
n'est pas un sous-anneau de `M` au sens de Mathlib (`Subring`), car son élément neutre est `e` et
non `1`. On contourne le problème en utilisant la construction Mathlib
`IsIdempotentElem.Corner` (défini dans `Mathlib/RingTheory/Idempotents.lean`), qui fournit
directement un type porté par `{x : M | e*x*e = x}` muni d'une instance `Ring` dont l'unité est `e`.

On montre (§2.1, proposition 2.1.1) que pour une algèbre de Morita `(M, e)` (c'est-à-dire
`Pierce.IsFull e`), l'application `m ↦ e*m*e` induit un **isomorphisme injectif**
`Z(M) ≃ Z(eMe)` entre les centres.
-/

universe u

namespace Pierce

variable {M : Type u} [Ring M]

/-! ### L'anneau-coin -/

/-- **L'anneau-coin `eMe`.**

Type porté par `{x : M | e * x * e = x}`, muni (via `IsIdempotentElem.Corner`) d'une structure de
`Ring` dont l'unité est `e`. C'est la traduction fidèle du « sous-anneau de `M` d'unité `e` » du
§1.1 du document, et la résolution de l'obstacle « `eMe` n'est pas un sous-anneau de `M` »
(foyer C de `COUVERTURE.md`). -/
abbrev corner (e : M) (he : e * e = e) : Type u :=
  (isIdempotentElem_iff.mpr he : IsIdempotentElem e).Corner

/-- Coercition de l'anneau-coin vers `M`. -/
instance (e : M) (he : e * e = e) : CoeOut (corner e he) M := ⟨Subtype.val⟩

/-- L'anneau-coin est un anneau (son unité est `e`, fournie par `IsIdempotentElem.Corner`). -/
instance (e : M) (he : e * e = e) : Ring (corner e he) := inferInstance

namespace corner

variable {e : M} (he : e * e = e)

/-- L'unité de l'anneau-coin est `e`. -/
theorem coe_one : ((1 : corner e he) : M) = e := rfl

/-- L'addition est celle de `M`. -/
theorem coe_add (x y : corner e he) : ((x + y : corner e he) : M) = (x : M) + (y : M) := rfl

/-- La multiplication est celle de `M`. -/
theorem coe_mul (x y : corner e he) : ((x * y : corner e he) : M) = (x : M) * (y : M) := rfl

/-- L'opposé est celui de `M`. -/
theorem coe_neg (x : corner e he) : ((-x : corner e he) : M) = -(x : M) := rfl

/-- Le neutre additif est celui de `M`. -/
theorem coe_zero : ((0 : corner e he) : M) = 0 := rfl

/-- Caractérisation interne : tout élément `x` de l'anneau-coin vérifie `e * x * e = x`. -/
theorem e_mul_e (x : corner e he) : e * (x : M) * e = (x : M) := by
  have h := (Subsemigroup.mem_corner_iff (isIdempotentElem_iff.mpr he)).mp x.property
  rw [h.1, h.2]
end corner

/-! ### Lien avec la composante `eAe` de la décomposition de Pierce -/

/-- L'anneau-coin `eMe` est équivalent au sous-type `{x : M | e * x * e = x}`, c'est-à-dire à la
composante `Pierce.eAe e` de la décomposition de Pierce (§1.4.2). -/
def cornerEquiv (e : M) (he : e * e = e) : corner e he ≃ {x : M // eAe e x} where
  toFun x := ⟨(x : M), corner.e_mul_e he x⟩
  invFun y := ⟨(y : M), by
    rw [Subsemigroup.mem_corner_iff (isIdempotentElem_iff.mpr he)]
    exact ⟨left_of he y.property, right_of he y.property⟩⟩
  left_inv x := Subtype.ext rfl
  right_inv y := Subtype.ext rfl

/-! ### §2.1 : le centre de l'anneau-coin (proposition 2.1.1) -/

/-- **§2.1, proposition 2.1.1 (injectivité).**

Pour une algèbre de Morita `(M, e)` (c'est-à-dire `Pierce.IsFull e`), l'application
`m ↦ e * m * e` est injective sur le centre de `M` : si `m` est central et `e * m * e = 0` alors
`m = 0`.

*Preuve.* Si `m` est central, `e * m * e = e * (m * e) = e * (e * m) = (e * e) * m = e * m`, donc
`e * m * e = 0` entraîne `e * m = 0`. Or `IsFull e` fournit `1 = Σ aᵢ * e * bᵢ`; comme `m` est
central, `(a * e * b) * m = a * e * (m * b) = a * e * (b * m)`... en fait
`(a * e * b) * m = a * (e * m) * b = 0`. L'ensemble `{y | y * m = 0}` est un sous-monoïde additif
contenant tous les générateurs `a * e * b`, donc contient leur fermeture, donc contient `1`, d'où
`m = 1 * m = 0`. -/
theorem centerMap_injective (e : M) (he : e * e = e) (hfull : IsFull e)
    {m : M} (hm : ∀ x : M, m * x = x * m) (h : e * m * e = 0) : m = 0 := by
  -- `e * m * e = e * m` car `m` est central
  have hem : e * m = 0 := by
    have key : e * m * e = e * m := by
      calc e * m * e = e * (m * e) := by rw [mul_assoc]
        _ = e * (e * m) := by rw [hm e]
        _ = (e * e) * m := by rw [← mul_assoc]
        _ = e * m := by rw [he]
    rw [← key, h]
  -- `f : y ↦ y * m` est un morphisme de sous-monoïdes additifs
  let f : M →+ M :=
    { toFun := fun y => y * m,
      map_zero' := by simp,
      map_add' := fun x y => add_mul x y m }
  -- chaque générateur `a * e * b` tombe dans `ker f`
  have hgen : ∀ y ∈ {x : M | ∃ a b : M, x = a * e * b}, f y = 0 := by
    intro y hy
    obtain ⟨a, b, rfl⟩ := hy
    change a * e * b * m = 0
    calc a * e * b * m = a * e * (b * m) := by rw [mul_assoc]
      _ = a * e * (m * b) := by rw [hm b]
      _ = a * (e * m) * b := by simp only [mul_assoc]
      _ = a * 0 * b := by rw [hem]
      _ = 0 := by simp
  -- `ker f` est un sous-monoïde additif contenant les générateurs, donc leur fermeture
  have hle : AddSubmonoid.closure {x : M | ∃ a b : M, x = a * e * b} ≤
      (AddMonoidHom.ker f).toAddSubmonoid :=
    AddSubmonoid.closure_le.mpr (fun y hy => AddMonoidHom.mem_ker.mpr (hgen y hy))
  rw [IsFull] at hfull
  -- `1` est dans la fermeture, donc dans `ker f`, donc `f 1 = m = 0`
  have hker : f 1 = 0 := AddMonoidHom.mem_ker.mp (hle hfull)
  have hfm : f 1 = m := by simp [f]
  rw [hfm] at hker
  exact hker

/-! ### Surjectivité : le centre de `eMe` se relève dans le centre de `M` (§2.1.1) -/

/-- **§2.1, proposition 2.1.1 (centralité de `g`).**

Pour une décomposition complète `1 = Σᵢ mᵢ * e * μᵢ`, l'application
`g(x) = Σᵢ mᵢ * x * μᵢ` envoie tout élément `x` de `M` satisfaisant `e * x = x`, `x * e = x`
et central sur les blocs `e * a * e` dans le **centre** de `M`. C'est la surjectivité de la
restriction `m ↦ e * m * e` entre les centres.

*Preuve.* On insère `1 = Σⱼ mⱼ * e * μⱼ` à droite de `e * μᵢ * y` pour former le bloc
`e * μᵢ * y * mⱼ * e ∈ eMe`, dont la centralité de `z` déplace `e * z`. La somme double se
factorise via `Σᵢ mᵢ * e * μᵢ = 1`. -/
theorem centerMap_mem_center (e : M) (he : e * e = e)
    {ι : Type} (s : Finset ι) (m μ : ι → M) (hdecomp : ∑ i ∈ s, m i * e * μ i = 1)
    (z : M) (hz : e * z = z) (hze : z * e = z)
    (hzc : ∀ a : M, z * (e * a * e) = (e * a * e) * z) :
    (∑ i ∈ s, m i * z * μ i) ∈ Subring.center M := by
  rw [Subring.mem_center_iff]
  intro y
  symm
  -- `e * z * e = e * z` car `z * e = z`
  have hze' : e * z * e = e * z := by
    calc e * z * e = e * (z * e) := by rw [mul_assoc]
      _ = e * z := by rw [hze]
  -- le bloc `e * μ i * y * m j * e` appartient à `eMe`, donc `e * z` y est central
  have key : ∀ i j : ι,
      m i * (e * z) * (e * μ i * y * m j * e) * μ j =
      m i * (e * μ i * y * m j * e) * (e * z) * μ j := by
    intro i j
    have h1 : (e * z) * (e * μ i * y * m j * e) = (e * μ i * y * m j * e) * (e * z) := by
      have h2 : e * μ i * y * m j * e = e * (μ i * y * m j) * e := by
        rw [← mul_assoc, ← mul_assoc]
      rw [h2]
      have h3 : z * (e * (μ i * y * m j) * e) = (e * (μ i * y * m j) * e) * z :=
        hzc (μ i * y * m j)
      calc (e * z) * (e * (μ i * y * m j) * e)
          = e * (z * (e * (μ i * y * m j) * e)) := by rw [mul_assoc]
        _ = e * ((e * (μ i * y * m j) * e) * z) := by rw [h3]
        _ = (e * (e * (μ i * y * m j) * e)) * z := by rw [← mul_assoc, ← mul_assoc]
        _ = (e * (μ i * y * m j) * e) * z := by
                rw [show e * (e * (μ i * y * m j) * e) = e * (μ i * y * m j) * e from by
                      have h : e * (e * (μ i * y * m j)) = (e * e) * (μ i * y * m j) := by
                        rw [← mul_assoc]
                      calc e * (e * (μ i * y * m j) * e)
                          = (e * (e * (μ i * y * m j))) * e := by rw [← mul_assoc]
                        _ = ((e * e) * (μ i * y * m j)) * e := by rw [h]
                        _ = (e * (μ i * y * m j)) * e := by rw [he]]
        _ = (e * (μ i * y * m j) * e) * (e * z) := by rw [hz]
    calc m i * (e * z) * (e * μ i * y * m j * e) * μ j
        = m i * ((e * z) * (e * μ i * y * m j * e)) * μ j := by noncomm_ring
      _ = m i * ((e * μ i * y * m j * e) * (e * z)) * μ j := by rw [h1]
      _ = m i * (e * μ i * y * m j * e) * (e * z) * μ j := by noncomm_ring
  -- `z = e * z * e` car `e * z = z` et `z * e = z`
  have hzee : z = e * z * e := by
    calc z = e * z := by rw [hz]
      _ = e * z * e := by rw [hze']
  calc (∑ i ∈ s, m i * z * μ i) * y
      = ∑ i ∈ s, m i * z * μ i * y := by rw [Finset.sum_mul]
    _ = ∑ i ∈ s, ∑ j ∈ s, m i * (e * z) * (e * μ i * y * m j * e) * μ j := by
          refine Finset.sum_congr rfl (fun i _ => ?_)
          -- `m i * z * μ i * y = m i * (e*z) * (e*μi*y*mj*e) * μj`
          have hy : e * μ i * y = ∑ j ∈ s, e * μ i * y * m j * e * μ j := by
            calc e * μ i * y
                = e * μ i * y * 1 := by rw [mul_one]
              _ = e * μ i * y * (∑ j ∈ s, m j * e * μ j) := by rw [hdecomp]
              _ = ∑ j ∈ s, e * μ i * y * (m j * e * μ j) := by rw [Finset.mul_sum]
              _ = ∑ j ∈ s, e * μ i * y * m j * e * μ j := by
                    refine Finset.sum_congr rfl (fun j _ => by noncomm_ring)
          calc m i * z * μ i * y
              = m i * (e * z * e) * μ i * y := by conv => lhs; rw [hzee]
            _ = m i * (e * z) * (e * μ i) * y := by noncomm_ring
            _ = m i * (e * z) * (e * μ i * y) := by noncomm_ring
            _ = m i * (e * z) * (∑ j ∈ s, e * μ i * y * m j * e * μ j) := by
                  conv => lhs; rw [hy]
            _ = ∑ j ∈ s, m i * (e * z) * (e * μ i * y * m j * e * μ j) := by
                  rw [Finset.mul_sum]
            _ = ∑ j ∈ s, m i * (e * z) * (e * μ i * y * m j * e) * μ j := by
                  refine Finset.sum_congr rfl (fun j _ => by noncomm_ring)
    _ = ∑ i ∈ s, ∑ j ∈ s, m i * (e * μ i * y * m j * e) * (e * z) * μ j := by
          refine Finset.sum_congr rfl (fun i _ => ?_)
          refine Finset.sum_congr rfl (fun j _ => key i j)
    _ = ∑ i ∈ s, ∑ j ∈ s, m i * (e * μ i * y * m j * e) * z * μ j := by
          refine Finset.sum_congr rfl (fun i _ => ?_)
          refine Finset.sum_congr rfl (fun j _ => by rw [hz])
    _ = ∑ j ∈ s, (∑ i ∈ s, m i * e * μ i) * (y * m j * e * z * μ j) := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl (fun j _ => ?_)
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl (fun i _ => by noncomm_ring)
    _ = ∑ j ∈ s, 1 * (y * m j * e * z * μ j) := by
          refine Finset.sum_congr rfl (fun j _ => by rw [hdecomp])
    _ = ∑ j ∈ s, y * m j * e * z * μ j := by
          refine Finset.sum_congr rfl (fun j _ => by simp)
    _ = ∑ j ∈ s, y * m j * (e * z) * μ j := by
          refine Finset.sum_congr rfl (fun j _ => by noncomm_ring)
    _ = ∑ j ∈ s, y * m j * z * μ j := by
          refine Finset.sum_congr rfl (fun j _ => by
            rw [show e * z = z from hz])
    _ = y * ∑ j ∈ s, m j * z * μ j := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl (fun j _ => by noncomm_ring)

/-- **§2.1, proposition 2.1.1 (section de la restriction).**

Avec les mêmes hypothèses, `e * g(z) * e = z` : l'application `g(z) = Σᵢ mᵢ * z * μᵢ` est une
section de la restriction `m ↦ e * m * e` du centre de `M` au centre de l'anneau-coin `eMe`.

*Preuve.* On développe `e * g(z) * e = Σᵢ e * mᵢ * z * μᵢ * e`, on insère `e` devant `z`
(`z = e * z`), on commute `z` à travers le bloc `e * mᵢ * e ∈ eMe` (centralité), puis on factorise
`(z * e) * (Σᵢ mᵢ * e * μᵢ) * e = (z * e) * 1 * e = z`. -/
theorem centerMap_e_mul_e (e : M) (he : e * e = e)
    {ι : Type} (s : Finset ι) (m μ : ι → M) (hdecomp : ∑ i ∈ s, m i * e * μ i = 1)
    (z : M) (hz : e * z = z) (hze : z * e = z)
    (hzc : ∀ a : M, z * (e * a * e) = (e * a * e) * z) :
    e * (∑ i ∈ s, m i * z * μ i) * e = z := by
  have hterm : ∀ i : ι, e * m i * z * μ i * e = z * e * m i * e * μ i * e := by
    intro i
    have h1 : e * m i * z = (e * m i * e) * z := by
      conv => lhs; rw [← hz]
      noncomm_ring
    calc e * m i * z * μ i * e
        = ((e * m i * e) * z) * μ i * e := by rw [h1]
      _ = (z * (e * m i * e)) * μ i * e := by rw [hzc (m i)]
      _ = z * e * m i * e * μ i * e := by noncomm_ring
  calc e * (∑ i ∈ s, m i * z * μ i) * e
      = ∑ i ∈ s, e * (m i * z * μ i) * e := by rw [Finset.mul_sum, Finset.sum_mul]
    _ = ∑ i ∈ s, e * m i * z * μ i * e := by
          refine Finset.sum_congr rfl (fun i _ => by noncomm_ring)
    _ = ∑ i ∈ s, z * e * m i * e * μ i * e := by
          refine Finset.sum_congr rfl (fun i _ => hterm i)
    _ = ∑ i ∈ s, (z * e) * (m i * e * μ i) * e := by
          refine Finset.sum_congr rfl (fun i _ => by noncomm_ring)
    _ = (z * e) * (∑ i ∈ s, m i * e * μ i) * e := by
          rw [← Finset.sum_mul, ← Finset.mul_sum]
    _ = (z * e) * 1 * e := by rw [hdecomp]
    _ = z * e * e := by simp
    _ = z := by rw [mul_assoc, he]; exact hze

/-- **§2.1, proposition 2.1.1 (version anneau-coin).**

Pour `z` central dans l'anneau-coin `eMe` et une décomposition complète `1 = Σᵢ mᵢ * e * μᵢ`,
`g(z) = Σᵢ mᵢ * z * μᵢ` est central dans `M` et vérifie `e * g(z) * e = z`.
Les hypothèses `e * z = z`, `z * e = z` et la centralité sur les blocs `e * a * e` sont
déduites de la structure d'anneau-coin. -/
theorem corner_centerMap (e : M) (he : e * e = e)
    {ι : Type} (s : Finset ι) (m μ : ι → M) (hdecomp : ∑ i ∈ s, m i * e * μ i = 1)
    (z : corner e he) (hzcen : ∀ x : corner e he, (z : M) * (x : M) = (x : M) * (z : M)) :
    (∑ i ∈ s, m i * (z : M) * μ i) ∈ Subring.center M ∧
      e * (∑ i ∈ s, m i * (z : M) * μ i) * e = (z : M) := by
  have hcee : e * (z : M) * e = (z : M) := corner.e_mul_e he z
  have hz : e * (z : M) = (z : M) := left_of he hcee
  have hze : (z : M) * e = (z : M) := right_of he hcee
  have hzc : ∀ a : M, (z : M) * (e * a * e) = (e * a * e) * (z : M) := by
    intro a
    exact hzcen ⟨e * a * e, ⟨a, rfl⟩⟩
  exact ⟨centerMap_mem_center e he s m μ hdecomp (z : M) hz hze hzc,
         centerMap_e_mul_e e he s m μ hdecomp (z : M) hz hze hzc⟩

/-! ### Structure d'algèbre sur l'anneau-coin `eMe` -/

section AlgebraCorner

variable {R : Type u} [CommRing R] {A : Type u} [Ring A] [Algebra R A]

/-- Construire un élément de l'anneau-coin à partir des conditions d'absorption bilatérales
`e * x = x` et `x * e = x`. -/
def cornerMk {e : A} (he : e * e = e) (x : A) (h1 : e * x = x) (h2 : x * e = x) : corner e he :=
  ⟨x, (Subsemigroup.mem_corner_iff (isIdempotentElem_iff.mpr he)).mpr ⟨h1, h2⟩⟩

@[simp] theorem cornerMk_val {e : A} (he : e * e = e) (x : A) (h1 : e * x = x) (h2 : x * e = x) :
    (cornerMk he x h1 h2 : A) = x := rfl

theorem corner_left_mul {e : A} (he : e * e = e) (x : corner e he) : e * (x : A) = (x : A) :=
  left_of he (corner.e_mul_e he x)

theorem corner_right_mul {e : A} (he : e * e = e) (x : corner e he) : (x : A) * e = (x : A) :=
  right_of he (corner.e_mul_e he x)

/-- L'application `r ↦ algebraMap r * e` est un homomorphisme d'anneaux de `R`
vers l'anneau-coin. -/
noncomputable def cornerAlgMapFn (e : A) (he : e * e = e) (r : R) : corner e he :=
  cornerMk he (algebraMap R A r * e)
    (by
      calc e * (algebraMap R A r * e)
          = (e * algebraMap R A r) * e := by rw [mul_assoc]
        _ = (algebraMap R A r * e) * e := by rw [Algebra.commutes]
        _ = algebraMap R A r * (e * e) := by rw [mul_assoc]
        _ = algebraMap R A r * e := by rw [he])
    (by
      calc (algebraMap R A r * e) * e
          = algebraMap R A r * (e * e) := by rw [mul_assoc]
        _ = algebraMap R A r * e := by rw [he])

@[simp] theorem cornerAlgMapFn_coe (e : A) (he : e * e = e) (r : R) :
    (cornerAlgMapFn e he r : A) = algebraMap R A r * e := rfl

/-- L'homomorphisme d'anneaux `R →+* eMe` défini par `r ↦ algebraMap r * e`. -/
noncomputable def cornerAlgMap (e : A) (he : e * e = e) : R →+* corner e he where
  toFun := cornerAlgMapFn e he
  map_one' := by
    apply Subtype.ext
    change (algebraMap R A 1 * e : A) = e
    calc algebraMap R A 1 * e = 1 * e := by rw [map_one]
      _ = e := one_mul e
  map_mul' := by
    intro r s
    apply Subtype.ext
    change (algebraMap R A (r * s) * e : A) = (algebraMap R A r * e) * (algebraMap R A s * e)
    have h : (algebraMap R A r * e) * (algebraMap R A s * e) =
        algebraMap R A r * algebraMap R A s * e := by
      calc (algebraMap R A r * e) * (algebraMap R A s * e)
          = algebraMap R A r * (e * (algebraMap R A s * e)) := by rw [mul_assoc]
        _ = algebraMap R A r * (e * (e * algebraMap R A s)) := by
            rw [show e * (algebraMap R A s * e) = e * (e * algebraMap R A s) from by
              rw [Algebra.commutes s e]]
        _ = algebraMap R A r * ((e * e) * algebraMap R A s) := by rw [mul_assoc]
        _ = algebraMap R A r * (e * algebraMap R A s) := by rw [he]
        _ = (algebraMap R A r * e) * algebraMap R A s := by rw [mul_assoc]
        _ = algebraMap R A r * (e * algebraMap R A s) := by rw [mul_assoc]
        _ = algebraMap R A r * (algebraMap R A s * e) := by rw [Algebra.commutes s e]
        _ = algebraMap R A r * algebraMap R A s * e := by rw [← mul_assoc]
    calc algebraMap R A (r * s) * e
        = (algebraMap R A r * algebraMap R A s) * e := by rw [map_mul]
      _ = algebraMap R A r * algebraMap R A s * e := by rw [mul_assoc]
      _ = (algebraMap R A r * e) * (algebraMap R A s * e) := by rw [← h]
  map_zero' := by
    apply Subtype.ext
    change (algebraMap R A 0 * e : A) = 0
    calc algebraMap R A 0 * e = 0 * e := by rw [map_zero]
      _ = 0 := zero_mul e
  map_add' := by
    intro r s
    apply Subtype.ext
    change (algebraMap R A (r + s) * e : A) = (algebraMap R A r * e) + (algebraMap R A s * e)
    calc algebraMap R A (r + s) * e
        = (algebraMap R A r + algebraMap R A s) * e := by rw [map_add]
      _ = (algebraMap R A r * e) + (algebraMap R A s * e) := by rw [add_mul]

theorem cornerAlgMap_coe (e : A) (he : e * e = e) (r : R) :
    (cornerAlgMap e he r : A) = algebraMap R A r * e := rfl

/-- L'action scalaire de `R` sur l'anneau-coin `eMe` définie par `r • x = algebraMap r * x`. -/
noncomputable def cornerSMul (e : A) (he : e * e = e) (r : R) (x : corner e he) : corner e he :=
  cornerMk he (algebraMap R A r * (x : A))
    (by
      calc e * (algebraMap R A r * (x : A))
          = (e * algebraMap R A r) * (x : A) := by rw [mul_assoc]
        _ = (algebraMap R A r * e) * (x : A) := by rw [Algebra.commutes]
        _ = algebraMap R A r * (e * (x : A)) := by rw [← mul_assoc]
        _ = algebraMap R A r * (x : A) := by rw [corner_left_mul he x])
    (by
      calc (algebraMap R A r * (x : A)) * e
          = algebraMap R A r * ((x : A) * e) := by rw [mul_assoc]
        _ = algebraMap R A r * (x : A) := by rw [corner_right_mul he x])

@[simp] theorem cornerSMul_coe (e : A) (he : e * e = e) (r : R) (x : corner e he) :
    (cornerSMul e he r x : A) = algebraMap R A r * (x : A) := rfl

noncomputable instance cornerAlgebra (e : A) (he : e * e = e) : Algebra R (corner e he) where
  smul := cornerSMul e he
  algebraMap := cornerAlgMap e he
  smul_def' := by
    intro r x
    apply Subtype.ext
    change (algebraMap R A r * (x : A) : A) = (algebraMap R A r * e) * (x : A)
    calc algebraMap R A r * (x : A)
        = algebraMap R A r * (e * (x : A)) :=
          congrArg (algebraMap R A r * ·) (corner_left_mul he x).symm
        _ = (algebraMap R A r * e) * (x : A) := by rw [← mul_assoc]
  commutes' := by
    intro r x
    apply Subtype.ext
    change (algebraMap R A r * e) * (x : A) = (x : A) * (algebraMap R A r * e)
    have hx1 : e * (x : A) = (x : A) := corner_left_mul he x
    have hx2 : (x : A) * e = (x : A) := corner_right_mul he x
    have hce : e * algebraMap R A r = algebraMap R A r * e := (Algebra.commutes r e).symm
    calc (algebraMap R A r * e) * (x : A)
        = algebraMap R A r * (e * (x : A)) := by rw [mul_assoc]
      _ = algebraMap R A r * (x : A) := by rw [hx1]
      _ = (x : A) * algebraMap R A r := by rw [Algebra.commutes]
      _ = (x : A) * (e * algebraMap R A r) := by
          rw [← mul_assoc, hx2]
      _ = (x : A) * (algebraMap R A r * e) := by rw [hce]

end AlgebraCorner

/-! ### Les actions des coins de Pierce sur l'anneau ambiant et leurs classes d'action

Chacun des coins `eMe` et `(1-e)M(1-e)` agit à gauche et à droite sur l'anneau ambiant `A` par
multiplication. Ce sont de simples actions (`SMul`) : l'unité `e` d'un coin n'est pas `1`, donc
ces actions ne sont pas unitaires et ne s'élèvent pas en modules. Les vraies structures
bimodules portées par les composantes de Pierce (`eA(1-e)` et `(1-e)Ae`) sont construites dans
`Foncteurs.lean` à partir de ces actions. -/

section ModuleActions

variable {A : Type u} [Ring A] (e : A) (he : e * e = e)

/-- L'action à gauche du coin `eMe` sur l'anneau ambiant `A` : `c • a = c * a`. -/
instance instSMulCornerA : SMul (corner e he) A where
  smul c a := (c : A) * a

/-- L'action à droite du coin `eMe` sur l'anneau ambiant `A` : `op c • a = a * c`. -/
instance instSMulCornerAOp : SMul (corner e he)ᵐᵒᵖ A where
  smul c a := a * (c.unop : A)

/-- L'action à gauche du coin `(1-e)A(1-e)` sur l'anneau ambiant `A` : `c • a = c * a`. -/
instance instSMulCornerOneSubEA : SMul (corner (1 - e) (oneSubE_idem e he)) A where
  smul c a := (c : A) * a

/-- L'action à droite du coin `(1-e)A(1-e)` sur l'anneau ambiant `A` : `op c • a = a * c`. -/
instance instSMulCornerOneSubEAOp : SMul (corner (1 - e) (oneSubE_idem e he))ᵐᵒᵖ A where
  smul c a := a * (c.unop : A)

/-- Les actions à gauche de `eMe` et à droite de `(1-e)A(1-e)` sur `A` commutent. -/
instance instSMulCommClassCornerCornerOneSubE :
    SMulCommClass (corner e he) (corner (1 - e) (oneSubE_idem e he))ᵐᵒᵖ A where
  smul_comm c b a := by
    change (c : A) * ((a : A) * (b.unop : A)) = (c : A) * (a : A) * (b.unop : A)
    exact (mul_assoc _ _ _).symm

/-- Les actions à gauche de `(1-e)A(1-e)` et à droite de `eMe` sur `A` commutent. -/
instance instSMulCommClassCornerOneSubECorner :
    SMulCommClass (corner (1 - e) (oneSubE_idem e he)) (corner e he)ᵐᵒᵖ A where
  smul_comm b c a := by
    change (b : A) * ((a : A) * (c.unop : A)) = (b : A) * (a : A) * (c.unop : A)
    exact (mul_assoc _ _ _).symm

end ModuleActions

end Pierce
