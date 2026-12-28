/-
Copyright (c) 2026 GLB. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gilles Le Bourhis
-/

import Mathlib.Algebra.FiveLemma
import Mathlib.Algebra.Category.ModuleCat.Abelian
import Mathlib.CategoryTheory.Abelian.DiagramLemmas.Four

/-!
# Le lemme des cinq pour les A-modules à gauche

Traduction dans le projet du lemme des cinq (`Mathlib/Algebra/FiveLemma.lean`, Christian Merten),
spécialisé à la catégorie des **A-modules à gauche**, `A` étant un anneau **non nécessairement
commutatif** — le cadre des équivalences de Morita.

On considère le diagramme commutatif aux lignes exactes

```
M₁ --f₁--> M₂ --f₂--> M₃ --f₃--> M₄ --f₄--> M₅
 |          |          |          |          |
 i₁         i₂         i₃         i₄         i₅
 |          |          |          |          |
 v          v          v          v          v
 N₁ --g₁--> N₂ --g₂--> N₃ --g₃--> N₄ --g₄--> N₅
```

## Résultats

* `fiveLemma` : version « unbundled » pour des morphismes A-linéaires, avec exactitude au sens
  de `Function.Exact` (c'est-à-dire `Set.range f = Set.preimage g {0}`) : si `i₁` est surjectif,
  `i₂` et `i₄` bijectifs et `i₅` injectif, alors `i₃` est bijectif ;
* `fiveLemma_moduleCat` : version catégorique dans la catégorie abélienne `ModuleCat A` des
  A-modules à gauche, corollaire direct du lemme des cinq de Mathlib pour les catégories
  abéliennes, `CategoryTheory.Abelian.isIso_of_epi_of_isIso_of_isIso_of_mono`.

## Lien avec Mathlib

La version Mathlib pour les modules (`LinearMap.bijective_of_surjective_of_bijective_of_bijective_of_injective`,
dans `Mathlib/Algebra/FiveLemma.lean`) exige `[CommRing R]`. Notre démonstration passe par la
version `AddMonoidHom` du même fichier, qui ne requiert qu'une structure de **groupe additif** :
les A-modules à gauche sont des groupes additifs et tout morphisme A-linéaire est en particulier
un morphisme de groupes additifs (`LinearMap.toAddMonoidHom`). La commutativité de `A` n'intervient
nulle part — d'où la généralité `[Ring A]`, indispensable au contexte de Morita.

Les lemmes quatre correspondants (`surjective_of_...`, `injective_of_...`) pour un anneau non
commutatif se déduisent de la même manière des versions `AddMonoidHom` de
`Mathlib.Algebra.FiveLemma`.
-/

open CategoryTheory ComposableArrows

universe u

/-! ### 1. Version unbundled : morphismes A-linéaires entre A-modules à gauche -/

section FiveLemmaModules

variable {A : Type*} [Ring A]
variable {M₁ M₂ M₃ M₄ M₅ N₁ N₂ N₃ N₄ N₅ : Type*}
variable [AddCommGroup M₁] [AddCommGroup M₂] [AddCommGroup M₃] [AddCommGroup M₄] [AddCommGroup M₅]
variable [Module A M₁] [Module A M₂] [Module A M₃] [Module A M₄] [Module A M₅]
variable [AddCommGroup N₁] [AddCommGroup N₂] [AddCommGroup N₃] [AddCommGroup N₄] [AddCommGroup N₅]
variable [Module A N₁] [Module A N₂] [Module A N₃] [Module A N₄] [Module A N₅]

/-- **Le lemme des cinq** pour les A-modules à gauche (`A` un anneau, non nécessairement
commutatif).

Pour le diagramme commutatif aux lignes exactes, voir le docstring du fichier. Si `i₁` est
surjectif, `i₂` et `i₄` bijectifs et `i₅` injectif, alors `i₃` est bijectif.

Démonstration : on oublie la structure de `A`-module pour ne garder que la structure de groupe
additif (`LinearMap.toAddMonoidHom`), puis on applique
`AddMonoidHom.bijective_of_surjective_of_bijective_of_bijective_of_injective`
(`Mathlib/Algebra/FiveLemma.lean`). -/
theorem fiveLemma
    (f₁ : M₁ →ₗ[A] M₂) (f₂ : M₂ →ₗ[A] M₃) (f₃ : M₃ →ₗ[A] M₄) (f₄ : M₄ →ₗ[A] M₅)
    (g₁ : N₁ →ₗ[A] N₂) (g₂ : N₂ →ₗ[A] N₃) (g₃ : N₃ →ₗ[A] N₄) (g₄ : N₄ →ₗ[A] N₅)
    (i₁ : M₁ →ₗ[A] N₁) (i₂ : M₂ →ₗ[A] N₂) (i₃ : M₃ →ₗ[A] N₃) (i₄ : M₄ →ₗ[A] N₄)
    (i₅ : M₅ →ₗ[A] N₅)
    (hc₁ : g₁.comp i₁ = i₂.comp f₁) (hc₂ : g₂.comp i₂ = i₃.comp f₂)
    (hc₃ : g₃.comp i₃ = i₄.comp f₃) (hc₄ : g₄.comp i₄ = i₅.comp f₄)
    (hf₁ : Function.Exact f₁ f₂) (hf₂ : Function.Exact f₂ f₃) (hf₃ : Function.Exact f₃ f₄)
    (hg₁ : Function.Exact g₁ g₂) (hg₂ : Function.Exact g₂ g₃) (hg₃ : Function.Exact g₃ g₄)
    (hi₁ : Function.Surjective i₁) (hi₂ : Function.Bijective i₂)
    (hi₄ : Function.Bijective i₄) (hi₅ : Function.Injective i₅) :
    Function.Bijective i₃ :=
  AddMonoidHom.bijective_of_surjective_of_bijective_of_bijective_of_injective
    f₁.toAddMonoidHom f₂.toAddMonoidHom f₃.toAddMonoidHom f₄.toAddMonoidHom
    g₁.toAddMonoidHom g₂.toAddMonoidHom g₃.toAddMonoidHom g₄.toAddMonoidHom
    i₁.toAddMonoidHom i₂.toAddMonoidHom i₃.toAddMonoidHom i₄.toAddMonoidHom i₅.toAddMonoidHom
    (AddMonoidHom.ext fun x ↦ congr($hc₁ x))
    (AddMonoidHom.ext fun x ↦ congr($hc₂ x))
    (AddMonoidHom.ext fun x ↦ congr($hc₃ x))
    (AddMonoidHom.ext fun x ↦ congr($hc₄ x))
    hf₁ hf₂ hf₃ hg₁ hg₂ hg₃ hi₁ hi₂ hi₄ hi₅

end FiveLemmaModules

/-! ### 2. Version catégorique : la catégorie abélienne `ModuleCat A` -/

section FiveLemmaModuleCat

variable {A : Type u} [Ring A]

/-- **Le lemme des cinq** dans la catégorie abélienne `ModuleCat A` des A-modules à gauche.

Pour un morphisme `φ` entre deux suites exactes (`ComposableArrows.Exact`) de cinq objets dans
`ModuleCat A` : si `app' φ 0` est un épimorphisme, `app' φ 1` et `app' φ 3` des isomorphismes
et `app' φ 4` un monomorphisme, alors `app' φ 2` est un isomorphisme.

Corollaire direct du lemme des cinq de Mathlib pour les catégories abéliennes,
`CategoryTheory.Abelian.isIso_of_epi_of_isIso_of_isIso_of_mono`, via l'instance
`ModuleCat.abelian : Abelian (ModuleCat A)`. -/
theorem fiveLemma_moduleCat {R₁ R₂ : ComposableArrows (ModuleCat.{u} A) 4}
    (hR₁ : R₁.Exact) (hR₂ : R₂.Exact) (φ : R₁ ⟶ R₂)
    (h₀ : Epi (app' φ 0)) (h₁ : IsIso (app' φ 1))
    (h₃ : IsIso (app' φ 3)) (h₄ : Mono (app' φ 4)) :
    IsIso (app' φ 2) :=
  CategoryTheory.Abelian.isIso_of_epi_of_isIso_of_isIso_of_mono hR₁ hR₂ φ h₀ h₁ h₃ h₄

end FiveLemmaModuleCat