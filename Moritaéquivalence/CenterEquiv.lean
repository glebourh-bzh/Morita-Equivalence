/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/

import Moritaéquivalence.Corner
import Moritaéquivalence.PierceSurj

/-!
# Isomorphisme des centres `Z(M) ≃+* Z(eMe)` (§2.1.1 du document)

Pour un idempotent plein `e` d'un anneau `M`, l'application `c ↦ e * c` induit un isomorphisme
d'anneaux `Z(M) ≃+* Z(eMe)` entre les centres. Son inverse envoie `z ↦ Σᵢ mᵢ * z * μᵢ` via la
décomposition complète `1 = Σᵢ mᵢ * e * μᵢ` fournie par `IsFull e`.
-/

universe u

namespace Pierce

variable {M : Type u} [Ring M]

/-- Pour un élément central `c` de `M`, `e * c` est dans l'anneau-coin. -/
noncomputable def mem_corner_of_center (e : M) (he : e * e = e) {c : M}
    (hc : ∀ g : M, g * c = c * g) : corner e he := by
  refine Subtype.mk (e * c) ?_
  rw [Subsemigroup.mem_corner_iff (isIdempotentElem_iff.mpr he)]
  refine ⟨?_, ?_⟩
  · calc e * (e * c) = (e * e) * c := by rw [mul_assoc]
    _ = e * c := by rw [he]
  · calc (e * c) * e = e * (c * e) := by rw [mul_assoc]
    _ = e * (e * c) := by rw [hc e]
    _ = (e * e) * c := by rw [mul_assoc]
    _ = e * c := by rw [he]

@[simp] theorem mem_corner_of_center_coe (e : M) (he : e * e = e) {c : M}
    (hc : ∀ g : M, g * c = c * g) : (mem_corner_of_center e he hc : M) = e * c := rfl

/-- Un élément central de `M`, vu via `e * ·`, est central dans l'anneau-coin. -/
theorem mem_corner_of_center_central (e : M) (he : e * e = e) {c : M}
    (hc : ∀ g : M, g * c = c * g) :
    ∀ x : corner e he, (mem_corner_of_center e he hc) * x = x * (mem_corner_of_center e he hc) := by
  intro x
  have key : (e * c) * (x : M) = (x : M) * (e * c) := by
    calc (e * c) * (x : M) = e * (c * (x : M)) := by rw [mul_assoc]
      _ = e * ((x : M) * c) := by rw [hc (x : M)]
      _ = (e * (x : M)) * c := by rw [← mul_assoc]
      _ = (x : M) * c := by rw [left_of he (corner.e_mul_e he x)]
      _ = (x : M) * (e * c) := by rw [← mul_assoc, right_of he (corner.e_mul_e he x)]
  apply Subtype.ext
  exact_mod_cast key

/-- Aplatit la double coercion pour `z : Subring.center (corner e he)`. -/
theorem corner_cen (e : M) (he : e * e = e) (z : Subring.center (corner e he)) :
    ∀ x : corner e he, ((z : corner e he) : M) * (x : M) = (x : M) * ((z : corner e he) : M) := by
  intro x
  have h := (Subring.mem_center_iff.mp z.property x).symm
  have hM : (((z : corner e he) * x : corner e he) : M)
      = ((x * (z : corner e he) : corner e he) : M) :=
    congrArg _ h
  simpa [corner.coe_mul he] using hM

/-- **§2.1.1 : isomorphisme `Z(M) ≃+* Z(eMe)` pour `e` plein.**

La map `f : Z(M) → Z(eMe)` envoie `c ↦ e * c` (dans l'anneau-coin) et son inverse
`g : Z(eMe) → Z(M)` envoie `z ↦ Σᵢ mᵢ * z * μᵢ` via la décomposition complète
`1 = Σᵢ mᵢ * e * μᵢ`. -/
noncomputable def centerCornerEquiv (e : M) (he : e * e = e) (hfull : IsFull e) :
    Subring.center M ≃+* Subring.center (corner e he) := by
  classical
  choose n m μ hdecomp using hfull.exists_finset_decomp
  let f : (Subring.center M) → (Subring.center (corner e he)) := fun c =>
    ⟨mem_corner_of_center e he (Subring.mem_center_iff.mp c.property),
      Subring.mem_center_iff.mpr (fun x =>
        (mem_corner_of_center_central e he (Subring.mem_center_iff.mp c.property) x).symm)⟩
  let g : (Subring.center (corner e he)) → (Subring.center M) := fun z =>
    ⟨∑ i : Fin n, m i * (z : M) * μ i,
      (corner_centerMap e he (Finset.univ : Finset (Fin n)) m μ hdecomp (z : corner e he)
        (corner_cen e he z)).1⟩
  have hleft : Function.LeftInverse g f := by
    intro c
    apply Subtype.ext
    simp only [g, f, mem_corner_of_center_coe]
    have hcen : ∀ g : M, g * (c : M) = (c : M) * g := Subring.mem_center_iff.mp c.property
    calc ∑ i : Fin n, m i * (e * (c : M)) * μ i
        = ∑ i : Fin n, m i * e * (c : M) * μ i := by
            refine Finset.sum_congr rfl (fun i _ => ?_)
            noncomm_ring
      _ = ∑ i : Fin n, m i * e * μ i * (c : M) := by
            refine Finset.sum_congr rfl (fun i _ => ?_)
            have hci : (c : M) * μ i = μ i * (c : M) := (hcen (μ i)).symm
            calc m i * e * (c : M) * μ i = m i * e * ((c : M) * μ i) := by noncomm_ring
              _ = m i * e * (μ i * (c : M)) := by rw [hci]
              _ = m i * e * μ i * (c : M) := by noncomm_ring
      _ = (∑ i : Fin n, m i * e * μ i) * (c : M) := by rw [← Finset.sum_mul]
      _ = 1 * (c : M) := by rw [hdecomp]
      _ = (c : M) := by simp
  have hright : Function.RightInverse g f := by
    intro z
    apply Subtype.ext
    apply Subtype.ext
    simp only [f, mem_corner_of_center_coe]
    have hcenM : ∀ x : M, x * (↑(g z) : M) = (↑(g z) : M) * x :=
      Subring.mem_center_iff.mp (g z).property
    have hcee : e * (↑(g z) : M) * e = e * (↑(g z) : M) := by
      have hswap : (↑(g z) : M) * e = e * (↑(g z) : M) := (hcenM e).symm
      calc e * (↑(g z) : M) * e = e * ((↑(g z) : M) * e) := by noncomm_ring
        _ = e * (e * (↑(g z) : M)) := by rw [hswap]
        _ = e * (↑(g z) : M) := by rw [← mul_assoc, he]
    have h2 : e * (↑(g z) : M) * e = ↑↑z := by
      have hsum : (↑(g z) : M) = ∑ i : Fin n, m i * (↑↑z : M) * μ i := rfl
      rw [hsum]
      exact (corner_centerMap e he (Finset.univ : Finset (Fin n)) m μ hdecomp (z : corner e he)
        (corner_cen e he z)).2
    calc e * (↑(g z) : M) = e * (↑(g z) : M) * e := hcee.symm
      _ = ↑↑z := h2
  let equiv : (Subring.center M) ≃ (Subring.center (corner e he)) :=
    { toFun := f, invFun := g, left_inv := hleft, right_inv := hright }
  have hmul : ∀ c₁ c₂ : Subring.center M, f (c₁ * c₂) = f c₁ * f c₂ := by
    intro c₁ c₂
    apply Subtype.ext
    apply Subtype.ext
    simp only [f, Subring.coe_mul, corner.coe_mul, mem_corner_of_center_coe]
    have hc₁ : ∀ g, g * (c₁ : M) = (c₁ : M) * g := Subring.mem_center_iff.mp c₁.property
    have hA : e * (c₁ : M) * e = e * (c₁ : M) := by
      calc e * (c₁ : M) * e = e * ((c₁ : M) * e) := by noncomm_ring
        _ = e * (e * (c₁ : M)) := by rw [hc₁ e]
        _ = e * (c₁ : M) := by rw [← mul_assoc, he]
    have hstep : (e * (c₁ : M)) * (e * (c₂ : M)) = e * ((c₁ : M) * (c₂ : M)) := by
      calc (e * (c₁ : M)) * (e * (c₂ : M))
          = (e * (c₁ : M) * e) * (c₂ : M) := by noncomm_ring
        _ = (e * (c₁ : M)) * (c₂ : M) := by rw [hA]
        _ = e * ((c₁ : M) * (c₂ : M)) := by rw [mul_assoc]
    exact hstep.symm
  have hadd : ∀ c₁ c₂ : Subring.center M, f (c₁ + c₂) = f c₁ + f c₂ := by
    intro c₁ c₂
    apply Subtype.ext
    apply Subtype.ext
    simp only [f, Subring.coe_add, corner.coe_add, mem_corner_of_center_coe]
    exact mul_add e (c₁ : M) (c₂ : M)
  exact RingEquiv.mk equiv hmul hadd

end Pierce
