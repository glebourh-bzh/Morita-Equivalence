# MEMO — Inventaire des définitions, théorèmes et résultats

> **Projet** : `Morita-Equivalence` — formalisation Lean 4 + Mathlib de l'équivalence de Morita
> (document `Moritaéquivalence/Morita_gauche.tex`), auteur : Gilles Le Bourhis (2026).
> **Racine du projet** : `Moritaéquivalence/` ; fichier racine d'import : `Moritaéquivalence.lean`.
> Chaque ligne indique le résultat (définition, structure, classe, instance, théorème) et son
> fichier contenant. Les noms sont donnés tels qu'ils apparaissent dans Lean.

## Table des matières

1. [Équivalence de Morita — base (§1.2)](#1-équivalence-de-morita--base)
2. [R-foncteurs (§1.1)](#2-r-foncteurs)
3. [Centres des R-algèbres (§2)](#3-centres-des-r-algèbres)
4. [Algèbre de Morita matricielle `MoritaAlg`](#4-algèbre-de-morita-matricielle-moritaalg)
5. [Décomposition de Pierce](#5-décomposition-de-pierce)
6. [Surjectivité de Pierce (`surj_u`, `surj_v`)](#6-surjectivité-de-pierce)
7. [Anneau-coin `eMe` et centre (§2.1)](#7-anneau-coin-eme-et-centre-s21)
8. [Isomorphisme des centres (§2.1.1)](#8-isomorphisme-des-centres)
9. [Direction réciproque de 1.4.1](#9-direction-réciproque-de-141)
10. [Algèbres pointées `PointedAlgebra`](#10-algèbres-pointées-pointedalgebra)
11. [Catégories `R-𝔢𝔮` et `R-𝔐𝔬𝔯` (§1.4.1)](#11-catégories-r-eq-et-r-mor)
12. [Équivalence catégorique (assemblage 1.4.4)](#12-équivalence-catégorique-assemblage-144)
13. [Foncteurs 𝔐 et 𝔓 (§1.4.2)](#13-foncteurs-𝔐-et-𝔓-s142)
14. [Bimodules sur `R`](#14-bimodules-sur-r)
15. [Modules projectifs](#15-modules-projectifs)
16. [Produit tensoriel balancé](#16-produit-tensoriel-balancé)
17. [Produit tensoriel « rectangulaire »](#17-produit-tensoriel-rectangulaire)
18. [Catégorie des bimodules](#18-catégorie-des-bimodules)
19. [Associativité du produit tensoriel balancé](#19-associativité-du-produit-tensoriel-balancé)
20. [Unités du produit tensoriel balancé](#20-unités-du-produit-tensoriel-balancé)
21. [Bimodules inversibles et fidèle projectivité](#21-bimodules-inversibles-et-fidèle-projectivité)
22. [Algèbres séparables projectives](#22-algèbres-séparables-projectives)
23. [Produit tensoriel « unilatéral » et foncteur de tensorisation](#23-produit-tensoriel-unilatéral-et-foncteur-de-tensorisation)
24. [Proposition 2.1 — `F(A)` est un `(B,A)/R`-bimodule](#24-proposition-21--fa-est-un-barerbimodule)
25. [Théorème d'Eilenberg–Watts (cas covariant)](#25-théorème-deilenbergwatts-cas-covariant)
26. [Lemme des cinq](#26-lemme-des-cinq)
27. [Récapitulatif — état du projet](#27-récapitulatif--état-du-projet)

---

## 1. Équivalence de Morita — base

**Fichier : `Moritaéquivalence/Basic.lean`** (106 lignes)

Formalisation de la section 1 du document `Morita_gauche.tex`. S'appuie sur
`Mathlib.RingTheory.Morita.Basic` (`IsMoritaEquivalent`).

### Notation

| Résultat | Statement | Ligne |
|---|---|---|
| notation `A ⊩[R] B` | `IsMoritaEquivalent R A B` — les catégories de `A`-modules à gauche et de `B`-modules à gauche sont R-linéairement équivalentes (§1.2) | 25 |

### Théorèmes (§1.2 — l'équivalence de Morita est une relation d'équivalence)

| Résultat | Statement | Ligne |
|---|---|---|
| `morita_refl` | `A ⊩[R] A` (réflexivité) | 33 |
| `morita_symm` | `A ⊩[R] B → B ⊩[R] A` (symétrie) | 36 |
| `morita_trans` | `A ⊩[R] B → B ⊩[R] C → A ⊩[R] C` (transitivité) | 39 |
| `morita_of_algEquiv` | `A ≃ₐ[R] B → A ⊩[R] B` (algèbres isomorphes ⇒ Morita équivalentes) | 43 |

### Structures (§1.3 — données d'équivalence)

| Résultat | Statement | Ligne |
|---|---|---|
| `PreEquivalenceData A B P Q` | Données de pré-équivalence `(A, B, P, Q, f, g)` : `P` est un `(A,B)`-bimodule, `Q` un `(B,A)`-bimodule, `f : P → Q → A` et `g : Q → P → B` écrits élément-par-élément (Mathlib n'a pas de produit tensoriel balancé sur anneau non commutatif à l'époque), avec additivité (`f_add`, `f_add_right`, `g_add`, `g_add_right`), linéarités (`f_smul_left`, `f_smul_right`, `g_smul_left`, `g_smul_right`), équilibrages (`f_balanced`, `g_balanced`) et règles d'associativité (`assoc_left`, `assoc_right`) | 56 |
| `IsEquivalenceData A B P Q` | Pré-équivalence data avec `f` et `g` surjectifs (« somme finie de produits », fidèle au tenseur `P ⊗_B Q → A` de §1.3.2) ; the 1.3.2 : ce sont des isomorphismes | 96 |
## 2. R-foncteurs

**Fichier : `Moritaéquivalence/RFoncteur.lean`** (117 lignes)

§1.1 du document : `R`-foncteurs et `R`-équivalences de catégories.

### Définitions

| Résultat | Statement | Ligne |
|---|---|---|
| `IsRFoncteur R F` | Un foncteur `F : 𝔐𝔬𝔡-A ⥤ 𝔐𝔬𝔡-B` est un **R-foncteur** si les morphismes `Hom_A(X,Y) → Hom_B(F X, F Y)` sont R-linéaires — c'est exactement `Functor.Linear R F` (§1.1) | 52 |

### Théorèmes — stabilité (§1.1)

| Résultat | Statement | Ligne |
|---|---|---|
| `isRFoncteur_id` | Le foncteur identité est un R-foncteur | 56 |
| `isRFoncteur_comp` | Le composé de deux R-foncteurs est un R-foncteur | 61 |
| `isRFoncteur_iff_map_id` | Un R-foncteur est déterminé par son action sur les identités : `F.map (r • 𝟙 X) = r • 𝟙 (F.obj X)` | 70 |

### Théorèmes — R-équivalences (§1.2)

| Résultat | Statement | Ligne |
|---|---|---|
| `morita_iff_exists_REquivalence` | **Théorème-pont** : `A ⊩[R] B ↔ ∃ e : ModuleCat A ≌ ModuleCat B, IsRFoncteur R e.functor` — traduit la définition du document en `IsMoritaEquivalent` de Mathlib | 90 |
| `isRFoncteur_of_morita` | Dans une R-équivalence, le foncteur direct est un R-foncteur | 101 |
| `isRFoncteur_inverse_of_morita` | Le foncteur inverse d'une R-équivalence est aussi un R-foncteur | 107 |
| `morita_symm'` | Réciproque d'une R-équivalence (via `MoritaEquivalence.symm`) | 114 |

---

## 3. Centres des R-algèbres

**Fichier : `Moritaéquivalence/Centres.lean`** (65 lignes)

§2 du document : centre d'une R-algèbre.

| Résultat | Statement | Ligne |
|---|---|---|
| `algebra_center_eq_top_iff` | Caractérisation : `Subring.center A = ⊤ ↔ ∀ x y : A, x * y = y * x` | 37 |
| `algebra_center_eq_top` | Si `A` est commutatif (`CommSemiring`), son centre est tout `A` | 55 |
| `algebra_center_eq_top_of_mul_comm` | Variante pour `Ring` avec hypothèse de commutativité globale | 61 |

---

## 4. Algèbre de Morita matricielle `MoritaAlg`

**Fichier : `Moritaéquivalence/MoritaAlgebra.lean`** (340 lignes)

L'anneau des « matrices 2×2 » `((a p; q b))` de Morita, avec `a ∈ A`, `b ∈ B`, `p ∈ P`,
`q ∈ Q`, construit à partir d'un contexte `MoritaContext`.

### Structures

| Résultat | Statement | Ligne |
|---|---|---|
| `MoritaContext R A B P Q` | Contexte de Morita : `A`, `B` des R-algèbres, `P` un `(A,B)`-bimodule, `Q` un `(B,A)`-bimodule, avec les données `f : P → Q → A` et `g : Q → P → B` (élément-par-élément) et leurs lois | 55 |

### Éléments de `MoritaAlg R A B P Q d`

| Résultat | Statement | Ligne |
|---|---|---|
| `instAdd`, `instZero`, `instNeg`, `instOne` | Structure additive, zéro, opposé et unité de `MoritaAlg` (élément `⟨(a; p; q; b)⟩`) | 94–98 |
| `mul` | Multiplication matricielle `((a p; q b)) × ((a' p'; q' b'))` (blocs `aa' + f p q'`, etc.) | 118 |
| `instMul` | Instance `Mul` | 124 |
| `instAddCommGroup` | Instance `AddCommGroup` | 167 |
| `natCastFn`, `intCastFn`, `instAddGroupWithOne` | Casts ℕ/ℤ (`⟨(n : A), 0, 0, (n : B)⟩`) et instance `AddGroupWithOne` | 211–224 |
| `mul_assoc'` | **Associativité** de la multiplication (quatre lois privées `mul_assoc_aa/pp/qq/bb`, l. 253–271, combinées) | 277 |
| `instRing` | **Instance `Ring`** — `MoritaAlg` est un anneau | 284 |
| `algebraMapMoritaAlg`, `instSMul`, `instAlgebra` | Structure de R-algèbre : `algebraMap r = ⟨r,0,0,r⟩`, instance `Algebra R (MoritaAlg …)` | 308–328 |

---

## 5. Décomposition de Pierce

**Fichier : `Moritaéquivalence/Pierce.lean`** (179 lignes)

Namespace `Pierce`. Décomposition de Pierce d'un anneau par un idempotent `e`, et les règles
de fermeture des quatre coins.

### Définitions — les quatre coins

| Résultat | Statement | Ligne |
|---|---|---|
| `Pierce.eAe e x` | `e * x * e = x` — coin `eAe` | 48 |
| `Pierce.eA1e e x` | `e * x * (1 - e) = x` — coin `eA1e` | 51 |
| `Pierce.A1eA e x` | `(1 - e) * x * e = x` — coin `A1eA` | 54 |
| `Pierce.A1eA1 e x` | `(1 - e) * x * (1 - e) = x` — coin `A1eA1` | 58 |

### Théorèmes — idempotents et absorption

| Résultat | Statement | Ligne |
|---|---|---|
| `oneSubE_idem` | `e * e = e → (1 - e) * (1 - e) = 1 - e` | 63 |
| `decomposition` | Tout `x` se décompose : `x = e*x*e + e*x*(1-e) + (1-e)*x*e + (1-e)*x*(1-e)` | 69 |
| `left_of` | `L * z * R = z → L * z = z` (L idempotent) | 76 |
| `right_of` | `L * z * R = z → z * R = z` (R idempotent) | 83 |
| `mul_of` | Produit de deux éléments de coins compatibles | 92 |

### Théorèmes — règles de fermeture des produits

| Résultat | Statement | Ligne |
|---|---|---|
| `mul_eAe` | `eAe × eAe → eAe` | 101 |
| `mul_cross` | Règle générale de produit croisé de coins | 111 |
| `mul_eA1e_A1eA` | `eA1e × A1eA → eAe` | 119 |
| `mul_A1eA_eA1e` | `A1eA × eA1e → A1eA1` | 124 |
| `mul_A1eA1` | `A1eA1 × A1eA1 → A1eA1` | 129 |

### `Pierce.IsFull` — idempotents « pleins »

| Résultat | Statement | Ligne |
|---|---|---|
| `Pierce.IsFull e` | `e` est **plein** : `1 ∈ AddSubmonoid.closure {x | ∃ a b, x = a * e * b}` | 140 |
| `IsFull.of_two` | `a₁ * e * b₁ + a₂ * e * b₂ = 1 → IsFull e` (cas de deux termes) | 146 |
| `IsFull.of_sum` | Somme finie de produits `= 1 → IsFull e` | 153 |
| `IsFull.of_list` | Version liste : décomposition le long d'une `List (M × M)` | 165 |

---

## 6. Surjectivité de Pierce

**Fichier : `Moritaéquivalence/PierceSurj.lean`** (242 lignes)

Surjectivité des produits croisés pour un idempotent plein : ponts entre `IsFull` et les
données de Morita.

| Résultat | Statement | Ligne |
|---|---|---|
| `IsFull.exists_list` | `IsFull e` fournit une liste `l : List (M × M)` avec `∑ a * e * b = 1` | 76 |
| `IsFull.exists_finset_decomp` | Version `Finset` : `1 = ∑ i ∈ s, m i * e * μ i` | 86 |
| `Pierce.surj_u` | **Surjectivité de `u`** : si `1 - e` est plein, tout `x ∈ eAe` est une somme finie `Σ aᵢ * bᵢ` avec `aᵢ ∈ eA1e`, `bᵢ ∈ A1eA` | 110 |
| `Pierce.surj_v` | **Surjectivité de `v`** : si `e` est plein, tout `x ∈ A1eA1` est une somme finie `Σ aⱼ * bⱼ` avec `aⱼ ∈ A1eA`, `bⱼ ∈ eA1e` | 168 |
| `Pierce.morita_isEquivalenceData` | Les deux surjectivités `u`/`v` simultanément (`IsFull e ∧ IsFull (1 - e)`) | 232 |

---

## 7. Anneau-coin `eMe` et centre (§2.1)

**Fichier : `Moritaéquivalence/Corner.lean`** (472 lignes)

Namespace `Pierce` pour l'anneau-coin ; §2.1 du document : le centre de l'anneau-coin
(proposition 2.1.1).

### L'anneau-coin `Pierce.corner e he`

| Résultat | Statement | Ligne |
|---|---|---|
| `Pierce.corner e he` | **Anneau-coin** `eMe = {x : M // e * x * e = x}` (sous-anneau de `M`) | 46 |
| `CoeOut (corner e he) M` | Coercition de l'anneau-coin vers `M` | 50 |
| instance `Ring (corner e he)` | L'anneau-coin est un anneau (instance par `inferInstance`) | 53 |
| `coe_one`, `coe_add`, `coe_mul`, `coe_neg`, `coe_zero` | Compatibilité des opérations avec la coercition (`((1 : corner e he) : M) = e`, etc.) | 60–72 |
| `Pierce.corner.e_mul_e` | Pour `x` dans l'anneau-coin : `e * (x : M) * e = (x : M)` | 75 |
| `Pierce.cornerEquiv` | Isomorphisme `corner e he ≃ {x : M // eAe e x}` | 84 |

### §2.1, proposition 2.1.1 — injectivité et surjectivité de `m ↦ e * m * e` sur les centres

| Résultat | Statement | Ligne |
|---|---|---|
| `centerMap_injective` | **Injectivité** : si `e` est plein (`IsFull e`), `m` central et `e * m * e = 0` alors `m = 0`. Preuve : `e * m * e = e * m` (centralité), puis `{y | y * m = 0}` est un sous-monoïde additif contenant les générateurs `a * e * b`, donc `1`, donc `m = 0` | 106 |
| `centerMap_mem_center` | **Centralité de `g`** : pour `1 = Σᵢ mᵢ * e * μᵢ` et `z` central sur les blocs `e * a * e` avec `e * z = z`, `z * e = z`, l'application `g(z) = Σᵢ mᵢ * z * μᵢ` est dans le **centre** de `M` | 154 |
| `centerMap_e_mul_e` | **Section de la restriction** : avec les mêmes hypothèses, `e * g(z) * e = z` | 252 |
| `corner_centerMap` | **Version anneau-coin** : pour `z` central dans `eMe`, `g(z)` est central dans `M` et `e * g(z) * e = z` (combine les deux précédents) | 286 |

### Structure d'algèbre sur l'anneau-coin

| Résultat | Statement | Ligne |
|---|---|---|
| `cornerMk` | Construit un élément de `corner e he` à partir de `x` avec `e * x = x` et `x * e = x` | 308 |
| `corner_left_mul`, `corner_right_mul` | `e * (x : A) = (x : A)` et `(x : A) * e = (x : A)` pour `x` dans l'anneau-coin | 314–317 |
| `cornerAlgMapFn`, `cornerAlgMap`, `cornerAlgMap_coe` | `algebraMap R (corner e he)` : `r ↦ ⟨algebraMap R A r, …⟩` et sa coercition | 322–380 |
| `cornerSMul`, instance `cornerAlgebra` | **Instance `Algebra R (corner e he)`** — l'anneau-coin est une R-algèbre | 384–400 |
| `instSMulCornerA`, `instSMulCornerAOp`, `instSMulCornerOneSubEA`, `instSMulCornerOneSubEAOp` | Actions de `corner e he`, `(corner e he)ᵐᵒᵖ`, `corner (1-e)`, `(corner (1-e))ᵐᵒᵖ` sur `A` | 441–453 |
| `instSMulCommClassCornerCornerOneSubE`, `instSMulCommClassCornerOneSubECorner` | Classes de commutation des actions coin/`1-e` sur `A` | 457–464 |

---

## 8. Isomorphisme des centres

**Fichier : `Moritaéquivalence/CenterEquiv.lean`** (144 lignes)

§2.1.1 du document : isomorphisme entre le centre de `M` et le centre de l'anneau-coin `eMe`
pour `e` plein (proposition 2.1.1, version isomorphisme).

| Résultat | Statement | Ligne |
|---|---|---|
| `mem_corner_of_center` | Tout élément central `c` de `M` appartient à l'anneau-coin `corner e he` (quand `e` est plein) | 25 |
| `mem_corner_of_center_central` | La restriction d'un élément central de `M` à l'anneau-coin est centrale dans l'anneau-coin | 41 |
| `corner_cen` | Réciproquement, un élément central de l'anneau-coin se relate | 55 |
| `centerCornerEquiv` | **Isomorphisme `Z(M) ≃+* Z(eMe)`** pour `e` plein — pont entre centres (prop. 2.1.1) | 69 |

---

## 9. Direction réciproque de 1.4.1

**Fichier : `Moritaéquivalence/Converse.lean`** (154 lignes)

Direction réciproque du §1.4.1 du document : extraire les règles d'associativité de
`PreEquivalenceData` à partir de l'associativité matricielle dans `MoritaAlg`.

| Résultat | Statement | Ligne |
|---|---|---|
| `mulMat f g` | Produit matriciel `((a p; q b)) × ((a' p'; q' b'))` écrit à partir de `f` et `g` seuls (sans contexte complet) | 64 |
| `assoc_left_of_mul_assoc` | Règle `(p · q) · p' = p · (q · p')` déduite de l'associativité matricielle (bloc `aa`) | 85 |
| `assoc_right_of_mul_assoc` | Règle `(q · p) · q' = q · (p · q')` déduite de l'associativité matricielle (bloc `bb`) | 96 |
| `BilinearData f g` | Données bilinéaires : `f`, `g` additives, linéaires, équilibrées (extraction des lois de `PreEquivalenceData`) | 109 |
| `toPreEquivalenceData` | Conversion : `BilinearData f g → PreEquivalenceData A B P Q` (direction réciproque complète) | 135 |

---

## 10. Algèbres pointées `PointedAlgebra`

**Fichier : `Moritaéquivalence/Pointed.lean`** (285 lignes)

Structures d'algèbres pointées `(A, e)`, algèbres de Morita, et décomposition de Pierce
interne à `MoritaAlg`.

### Structures

| Résultat | Statement | Ligne |
|---|---|---|
| `PointedAlgebra R A` | Algèbre pointée : une R-algèbre `A` + un idempotent `e : A` (`e_idem : e * e = e`) | 50 |
| `PointedAlgebraHom R A B` | Morphisme d'algèbres pointées (préserve l'idempotent) | 58 |
| `PointedAlgebraHom.ext` | Extensionnalité : deux morphismes égaux s'ils coïncident sur les éléments | 68 |
| `IsMoritaAlgebra R A e` | `(A, e)` est une **algèbre de Morita** : `IsFull e` et `IsFull (1 - e)` | 79 |
| `EquivalenceContext R A B P Q` | Contexte d'équivalence : un `MoritaContext` dont `f` et `g` sont surjectifs | 85 |

### Idempotents de Pierce dans `MoritaAlg`

| Résultat | Statement | Ligne |
|---|---|---|
| `idem d` | Idempotent de Pierce `⟨1, 0, 0, 0⟩` dans `MoritaAlg` | 107 |
| `oneSubIdem d` | Son complémentaire `⟨0, 0, 0, 1⟩` | 110 |
| `idem_aa/pp/qq/bb`, `oneSubIdem_aa/pp/qq/bb` (`@[simp]`) | Composantes de blocs des deux idempotents | 112–120 |
| `idem_idem`, `oneSubIdem_idem` | Idempotence des deux | 123–127 |
| `one_sub_idem` | `1 - idem d = oneSubIdem d` | 132 |
| `idem_mul_mul_idem`, `idem_mul_mul_oneSubIdem`, `oneSubIdem_mul_mul_idem`, `oneSubIdem_mul_mul_oneSubIdem` | Règles de multiplication croisée des blocs de Pierce | 139–154 |
| `pierce_decomposition`, `pierce_sum` | Décomposition et somme de Pierce dans `MoritaAlg` | 165–172 |

### Pleinité et algèbres de Morita

| Résultat | Statement | Ligne |
|---|---|---|
| `idem_isFull_of_g_surj` | Si `g` est surjective, `idem d` est plein (`IsFull`) | 191 |
| `oneSubIdem_isFull_of_f_surj` | Si `f` est surjective, `oneSubIdem d` est plein | 231 |
| `moritaAlg_isMoritaAlgebra` | **Résultat principal** : tout `EquivalenceContext` donne une algèbre de Morita pointée (`IsMoritaAlgebra`) | 280 |

---

## 11. Catégories `R-𝔢𝔮` et `R-𝔐𝔬𝔯`

**Fichier : `Moritaéquivalence/Category.lean`** (286 lignes)

§1.4.1 du document : les catégories `R-𝔞𝔩𝔤*` (algèbres pointées), `R-𝔭𝔢𝔮` (données de
pré-équivalence) et leurs sous-catégories pleines `R-𝔐𝔬𝔯` et `R-𝔢𝔮`.

### La catégorie `R-𝔞𝔩𝔤*` des algèbres pointées (§1.4.1, l. 342)

| Résultat | Statement | Ligne |
|---|---|---|
| `PointedAlgCat R` | Objets : couples `(A, e)` avec `A` R-algèbre et `e` idempotent ; morphismes : morphismes d'algèbres pointées | 54 |
| `PointedAlgCat.coeSort` | Coercition objet → type | 66 |
| `toPointedAlgebra` | L'algèbre pointée sous-jacente à un objet | 70 |
| `ofPointedAlgebra` | Une `PointedAlgebra` comme objet de `PointedAlgCat R` | 76 |
| `PointedAlgCat.instCategory` | **Instance `Category (PointedAlgCat R)`** | 241 |

### La catégorie `R-𝔭𝔢𝔮` des données de pré-équivalence (§1.4.1, l. 305–340)

| Résultat | Statement | Ligne |
|---|---|---|
| `PreEqCat R` | Objets : données `(A, B, P, Q, f, g)` via `MoritaContext` ; morphismes : quadruples `PreEqHom` | 87 |
| `PreEqHom R S T` | Morphisme `ω = (ω_A, ω_B, ω_P, ω_Q)` : anneaux, bimodules compatibles, avec `ω_A (f (p, q)) = f' (ω_P p, ω_Q q)` et `ω_B (g (q, p)) = g' (ω_Q q, ω_P p)` | 129 |
| `PreEqHom.map_apb` (`@[simp]`) | Relation bilinéaire dérivée pour `P` : `ω_P (a · p · b) = ω_A(a) · ω_P(p) · ω_B(b)` | 161 |
| `PreEqHom.map_bqa` (`@[simp]`) | Relation bilinéaire dérivée pour `Q` : `ω_Q (b · q · a) = ω_B(b) · ω_Q(q) · ω_A(a)` | 167 |
| `PreEqHom.ext` | Extensionnalité par les quatre composantes | 173 |
| `PreEqCat.instCategory` | **Instance `Category (PreEqCat R)`** | 183 |

### Sous-catégories pleines

| Résultat | Statement | Ligne |
|---|---|---|
| `moritaObjProp R` | Propriété d'objet : les algèbres pointées de Morita (`IsMoritaAlgebra`) | 266 |
| `MoritaAlgSubcat R` | **Sous-catégorie pleine `R-𝔐𝔬𝔯`** de `PointedAlgCat R` | 272 |
| `eqDataObjProp R` | Propriété d'objet : les données d'équivalence (`f`, `g` surjectifs) | 280 |
| `EqSubcat R` | **Sous-catégorie pleine `R-𝔢𝔮`** de `PreEqCat R` | 286 |

---

## 12. Équivalence catégorique (assemblage 1.4.4)

Deux fichiers-point d'assemblage de l'équivalence de catégories du théorème 1.4.4 :
`R-𝔢𝔮 ≃ R-𝔐𝔬𝔯`.

### Fichier : `Moritaéquivalence/Morita144.lean` (114 lignes) — Phase 1

| Résultat | Statement | Ligne |
|---|---|---|
| `pierceObj_isEqData` | **Phase 1 du théorème 1.4.4** : le foncteur `𝔓` envoie une algèbre de Morita sur une donnée d'équivalence. Si `T` est une algèbre pointée avec `IsFull T.e` et `IsFull (1 - T.e)` (`IsMoritaAlgebra`), alors `pierceObj T` satisfait `eqDataObjProp` : les produits croisés `f` et `g` de la donnée de Pierce sont surjectifs au sens « somme finie de produits ». Preuve : transport des surjectivités `Pierce.surj_u`/`surj_v` (`PierceSurj.lean`) vers les coins `eAf`/`fAe` de `pierceObj` | 50 |

### Fichier : `Moritaéquivalence/CatEquiv.lean` (312 lignes) — unité de l'adjonction

Le morphisme **unitaire** `unitHom : S ⟶ 𝔓(𝔐(S))` et ses composantes.

| Résultat | Statement | Ligne |
|---|---|---|
| `unitA` | Composante algèbre : `S.A →+* Pierce.corner eS heS` | 56 |
| `unitB` | Composante algèbre : `S.B →+* Pierce.corner fS hfS` | 68 |
| `unitP` | Composante bimodule : `S.P → ↥(eAf …)` | 80 |
| `unitQ` | Composante bimodule : `S.Q → ↥(fAe …)` | 86 |
| `unitA_val`, `unitB_val`, `unitP_val`, `unitQ_val` | Formes explicites des composantes dans `𝔐S` (`⟨a,0,0,0⟩`, `⟨0,0,0,b⟩`, `⟨0,p,0,0⟩`, `⟨0,0,q,0⟩`) | 93–96 |
| `unitHom` | **Morphisme unitaire** `S ⟶ pierceObj (MObj S)` dans `R-𝔢𝔮` | 103 |
| `cornerE_val`, `cornerF_val` | Formes des éléments des coins de Pierce dans `𝔐S` | 140–149 |
| `eAf_val`, `fAe_val` | Formes des éléments des sous-modules `eAf`/`fAe` dans `𝔐S` | 160–177 |
| `cornerE_pp/qq/bb`, `cornerF_aa/pp/qq`, `eAf_aa/qq/bb`, `fAe_aa/pp/bb` | Annulation des blocs croisés (calculs de multiplication dans `𝔐S`) | 192–225 |
| `unitInvA` | Inverse : `Pierce.corner eS heS →+* S.A` | 232 |
| `unitInvB` | Inverse : `Pierce.corner fS hfS →+* S.B` | 251 |
| `unitInvP`, `unitInvQ` | Inverses sur les bimodules | 269–272 |
| `unitInv` | **Morphisme inverse** `pierceObj (MObj S) ⟶ S` (complète l'unité pour l'équivalence) | 276 |

---

## 13. Foncteurs 𝔐 et 𝔓 (§1.4.2)

**Fichier : `Moritaéquivalence/Foncteurs.lean`** (1269 lignes)

§1.4.2 du document : les deux foncteurs adjoints `𝔐 : R-𝔭𝔢𝔮 → R-𝔞𝔩𝔤*` et
`𝔓 : R-𝔞𝔩𝔤* → R-𝔭𝔢𝔮`, et le counit de l'adjonction `𝔐 ⊣ 𝔓`.

### Le foncteur 𝔐 (`MoritaFunctor`)

| Résultat | Statement | Ligne |
|---|---|---|
| `wP_map_zero`, `wQ_map_zero` | Les composantes bimodules d'un morphisme envoient 0 sur 0 | 66–75 |
| `PointedAlgCatStd R` | Univers standard : `PointedAlgCat` dans l'univers `u+1` | 88 |
| `MObj` | Objet de `PointedAlgCatStd` associé à une catégorie `PreEqCat` (via `MoritaAlg`) | 95 |
| `MMap` | Image d'un morphisme `PreEqHom` par `MObj` | 102 |
| `MoritaFunctor` | **Foncteur 𝔐 : `PreEqCat R ⥤ PointedAlgCatStd R`** | 122 |

### Composantes de Pierce : `eAf`, `fAe`, `pierceData`

| Résultat | Statement | Ligne |
|---|---|---|
| `eAf e f he hf` | Sous-module `eAe`-tordu : `{x ∈ A // e * x * f = x}` (actions croisées `corner e`/`corner f`) | 153 |
| `fAe e f he hf` | Sous-module `fAe` : `{x ∈ A // f * x * e = x}` | 175 |
| `CoeOut ↥(eAf …) A`, `CoeOut ↥(fAe …) A` | Coercitions vers `A` | 196–199 |
| `instModuleCornerP`, `cornerPBop_smul`, `instSMulCornerPBop`, `instModuleCornerPBop` | Structure de module sur `eAf` : action de `corner e` à gauche, de `(corner f)ᵐᵒᵖ` à droite | 204–271 |
| `cornerAopQ_smul`, `instSMulCornerAopQ`, `instModuleCornerAopQ` | Action de `(corner e)ᵐᵒᵖ` sur `fAe` | 310–326 |
| `instModuleCornerBQ` | Action de `corner f` à gauche sur `fAe` | 359 |
| `instIsScalarTowerCornerP/Q`, `instSMulCommClassCornerP/Q` | Tours de scalaires et classes de commutation | 409–437 |
| `coe_smul_cornerP/PBop/AopQ/BQ`, `coe_add_eAf/fAe` | Compatibilité des coercitions avec les actions et les sommes | 454–474 |
| `pierceData` | **Donnée de Pierce** : `MoritaContext R (corner e he) (corner f hf) eAf fAe` construite à partir des coins de Pierce d'une algèbre pointée | 480 |
| `pierceData_coe_f`, `pierceData_coe_g` | Formes explicites de `f` et `g` de `pierceData` | 572–576 |
| `piercePreEqCat` | **Objet `𝔓(T)`** : la `PreEqCat` associée à `pierceData` | 586 |

### Le foncteur 𝔓 (`PierceFunctor`)

| Résultat | Statement | Ligne |
|---|---|---|
| `pierceObj` | Objet de `PreEqCat` associé à une algèbre pointée `T` (`piercePreEqCat (pierceData T)`) | 623 |
| `cornerMapRingHom` | Morphisme d'anneaux entre anneaux-coins induit par `φ : A →+* B` avec `φ e = f` | 638 |
| `eAfMap`, `fAeMap` | Images des sous-modules `eAf`/`fAe` par `φ` | 669–684 |
| `PierceMap` | Morphisme `pierceObj T ⟶ pierceObj T'` induit par `φ : T ⟶ T'` | 700 |
| `PierceFunctor` | **Foncteur 𝔓 : `PointedAlgCatStd R ⥤ PreEqCat R`** | 737 |
| `pierce_mul_orthogonal` | Lemme technique : produits orthogonaux de coins | 781 |
| `pierce_annihilate` | Lemme technique : annihilation par produits de coins | 794 |
| `pierceObjAlgebraA`, `pierceObjAlgebraB` | Instances `Algebra R` sur les coins de `pierceObj T` | 818–820 |
| `coeCorner` | Coercition `corner e he → M` (nommée pour les calculs) | 825 |

### Le counit de l'adjonction `𝔐 ⊣ 𝔓`

| Résultat | Statement | Ligne |
|---|---|---|
| `counitMap` | Morphisme `𝔐(𝔓(T)) ⟶ T` (counit, composante par composante) | 842 |
| `counitInv` | Inverse du counit : `T ⟶ 𝔐(𝔓(T))` | 955 |
| `counit` | **Counit de l'adjonction** : `𝔐(𝔓(T)) ≅ T` — isomorphisme de catégories pour tout `T` | 1169 |

---

## 14. Bimodules sur `R`

**Fichier : `Moritaéquivalence/ABRbimodule.lean`** (85 lignes)

$(A, B)$-bimodules sur un anneau commutatif $R$ : action à gauche de $A$, action à droite de
$B$ (modélisée par $B^{\mathrm{op}}$), compatibles avec $R$.

| Résultat | Statement | Ligne |
|---|---|---|
| `Bimodule R A B M` | **Classe des $(A,B)$-bimodules sur `R`** : `IsScalarTower R A M`, `IsScalarTower R Bᵐᵒᵖ M`, `SMulCommClass A Bᵐᵒᵖ M` (champs déclarés instances) | 36 |
| `Bimodule.toEnd` | Morphisme canonique `A ⊗[R] Bᵐᵒᵖ →ₐ[R] Module.End R M` associé à un bimodule (via `Algebra.TensorProduct.lift`) | 48 |
| `Bimodule.toTensorModule` | Structure de `(A ⊗[R] Bᵐᵒᵖ)`-module à gauche induite sur `M` (non-instance, semiréductibilité intentionnelle) | 81 |

---

## 15. Modules projectifs

**Fichier : `Moritaéquivalence/ProjectiveModule.lean`** (107 lignes)

Projectivité à gauche, à droite, et bimodules projectifs.

| Résultat | Statement | Ligne |
|---|---|---|
| `IsProjectiveLeft A M` | `M` est un **A-module à gauche projectif** := `Module.Projective A M` (définition Mathlib) | 38 |
| `isProjectiveLeft_iff` | `IsProjectiveLeft A M ↔ Module.Projective A M` (`Iff.rfl`) | 49 |
| `isProjectiveLeft_self` | Le `A`-module à gauche `A` lui-même est projectif à gauche (`Module.Projective.of_free`) | 52 |
| `IsProjectiveRight B M` | `M` est un **B-module à droite projectif** := `Module.Projective Bᵐᵒᵖ M` | 63 |
| `isProjectiveRight_iff` | `IsProjectiveRight B M ↔ Module.Projective Bᵐᵒᵖ M` (`Iff.rfl`) | 74 |
| `isProjectiveRight_iff_left` | Projectif à droite sur `B` ↔ projectif à gauche sur `Bᵐᵒᵖ` (`Iff.rfl`) | 78 |
| `IsProjectiveBimodule R A B M` | **Classe : bimodule projectif** — projectif par rapport à sa structure gauche (`IsProjectiveLeft A M`) **et** droite (`IsProjectiveRight B M`) | 92 |
| `isProjectiveBimodule_iff` | `IsProjectiveBimodule ↔ (IsProjectiveLeft A M ∧ IsProjectiveRight B M)` | 100 |

---

## 16. Produit tensoriel balancé

**Fichier : `Moritaéquivalence/BalancedTensorProduct.lean`** (335 lignes)

Produit tensoriel balancé `P ⊗_B Q` d'un `(A,B)`-bimodule `P` et d'un `(B,A)`-bimodule `Q`,
construit comme quotient `(P ⊗[R] Q) ⧸ rel` (Mathlib ne fournit pas de tenseur balancé sur
anneau non commutatif).

### Construction

| Résultat | Statement | Ligne |
|---|---|---|
| `BalancedTensorProduct.rel` | Le sous-module des relations d'équilibrage `b • p ⊗ q - p ⊗ b • q` | 54 |
| `BalancedTensorProduct R B P Q` | **Produit tensoriel balancé** `P ⊗_B Q := (P ⊗[R] Q) ⧸ rel` | 60 |
| `BalancedTensorProduct.tmul` | Tenseur `p ⊗ q` dans le produit balancé | 63 |
| `BalancedTensorProduct.smul_tmul` | Équilibrage : `(b • p) ⊗ q = p ⊗ (b • q)` | 67 |
| `BalancedTensorProduct.induction_on` | Principe d'induction sur les tenseurs | 75 |

### Propriété universelle

| Résultat | Statement | Ligne |
|---|---|---|
| `BalancedTensorProduct.rel_le_ker` | Toute application R-bilinéaire équilibrée annule `rel` | 90 |
| `BalancedTensorProduct.lift` | **Lift universel** : toute application bilinéaire équilibrée se factorise par `P ⊗_B Q` | 103 |
| `BalancedTensorProduct.lift_tmul` | `lift f (p ⊗ q) = f p q` | 111 |
| `BalancedTensorProduct.ext` | Principe d'extensionnalité par les tenseurs | 123 |

### Structures de bimodule sur `P ⊗_B Q`

| Résultat | Statement | Ligne |
|---|---|---|
| `leftMulRaw`/`leftMulRaw_mem_rel`/`leftMul` (privés) | Action à gauche de `A` au niveau du tenseur et compatibility avec `rel` | 135–154 |
| `SMul A (P ⊗_B Q)`, `Module A (P ⊗_B Q)`, `smul_tmul_left` | Action à gauche de `A` : `a • (p ⊗ q) = (a • p) ⊗ q` | 158–165 |
| `rightMulRaw`/`rightMulRaw_mem_rel`/`rightMul` (privés) | Action à droite de `A` (via `Aᵐᵒᵖ`) | 213–233 |
| `SMul Aᵐᵒᵖ (P ⊗_B Q)`, `Module Aᵐᵒᵖ (P ⊗_B Q)`, `smul_tmul_right` | Action à droite de `A` : `(p ⊗ q) • a = p ⊗ (q • a)` | 238–245 |
| `IsScalarTower R A`, `IsScalarTower R Aᵐᵒᵖ`, `SMulCommClass A Aᵐᵒᵖ` | Tours de scalaires et commutation | 294–321 |
| `Bimodule R A A (P ⊗_B Q)` | **Instance** : `P ⊗_B Q` est un `(A,A)`-bimodule sur `R` | 328 |

---

## 17. Produit tensoriel « rectangulaire »

**Fichier : `Moritaéquivalence/RectTensorProduct.lean`** (233 lignes)

Même produit balancé mais avec actions **rectangulaires** : pour `X` un `(L,M)`-bimodule et
`Y` un `(M,Rt)`-bimodule, `X ⊗_M Y` est muni d'une action à gauche de `L` et à droite de
`Rt` (et non `L`-`L`). Instances déclarées avec `priority := low` pour éviter les conflits
avec le cas symétrique de `BalancedTensorProduct.lean`.

| Résultat | Statement | Ligne |
|---|---|---|
| `rectLeftMulRaw`/`rectLeftMulRaw_mem_rel`/`rectLeftMul` (privés) | Action à gauche de `L` au niveau du tenseur et compatibility avec `rel` | 31–50 |
| `SMul L (X ⊗_M Y)`, `Module L (X ⊗_M Y)`, `rect_smul_tmul_left` | Action à gauche de `L` (`priority := low`) | 55–62 |
| `rectRightMulRaw`/`rectRightMulRaw_mem_rel`/`rectRightMul` (privés) | Action à droite de `Rt` (via `Rtᵐᵒᵖ`) | 114–132 |
| `SMul Rtᵐᵒᵖ (X ⊗_M Y)`, `Module Rtᵐᵒᵖ (X ⊗_M Y)`, `rect_smul_tmul_right` | Action à droite de `Rt` (`priority := low`) | 137–144 |
| `IsScalarTower R L`, `SMulCommClass L Rtᵐᵒᵖ` | Tours de scalaires et commutation | 197–208 |
| `Bimodule R L Rt (X ⊗_M Y)` | **Instance** : `X ⊗_M Y` est un `(L,Rt)`-bimodule sur `R` | 215 |

---

## 18. Catégorie des bimodules

**Fichier : `Moritaéquivalence/Bimodulescategory.lean`** (203 lignes)

Isomorphismes de bimodules, morphismes, et la catégorie `BimoduleCat R A B`.

| Résultat | Statement | Ligne |
|---|---|---|
| `BimoduleEquiv R A B M N` | **Isomorphisme de `(A,B)`-bimodules** : équivalence `R`-linéaire entrelaçant les actions à gauche de `A` et à droite de `B` | 42 |
| `CoeFun (BimoduleEquiv …)` | Coercition en fonction `M → N` | 52 |
| `BimoduleHom R A B M N` | **Morphisme de bimodules** : application `R`-linéaire compatible avec les deux actions | 66 |
| `BimoduleHom.ext` (`@[ext]`) | Extensionnalité par la sous-jacente linéaire | 87 |
| `BimoduleHom.map_smul_right_op` | Linéarité à droite écrite avec un élément de `B` | 94 |
| `BimoduleHom.id`, `BimoduleHom.comp` | Identité et composition | 99–105 |
| `id_toLinearMap`, `comp_toLinearMap` (`@[simp]`) | Compatibilité des opérations avec `toLinearMap` | 115–117 |
| `BimoduleCat R A B` | **Catégorie des `(A,B)`-bimodules sur `R`** : objets = types avec structure de bimodule | 124 |
| `BimoduleCat.instCoeSort` | Coercition objet → type | 137 |
| `BimoduleCat.of` | Objet associé à un bimodule `M` | 143 |
| `BimoduleCat.instCategory` | **Instance `Category (BimoduleCat R A B)`** | 154 |
| `BimoduleEquiv.toIso` | Un isomorphisme de bimodules comme isomorphisme dans `BimoduleCat` | 173 |

---

## 19. Associativité du produit tensoriel balancé

**Fichier : `Moritaéquivalence/TensorAssociativity.lean`** (740 lignes)

Isomorphisme d'associativité `(P ⊗_B Q) ⊗_A P ≃ P ⊗_B (Q ⊗_A P)` de `(A,B)`-bimodules,
via les produits balancés `RectTensorProduct`/`BalancedTensorProduct` et la structure
`BimoduleEquiv` de `Bimodulescategory.lean`. Notations locales : `XAP = (P ⊗_B Q) ⊗_A P`
(l. 59) et `PY = P ⊗_B (Q ⊗_A P)` (l. 62).

### Carte directe `assoc : XAP → PY`

| Résultat | Statement | Ligne |
|---|---|---|
| `Kmap` | Carte intermédiaire `P →ₗ[R] Q →ₗ[R] (P →ₗ[R] PY)` | 147 |
| `Kmap_balanced` | `Kmap` est équilibrée sur `B` | 169 |
| `Fmap` | Factorisation `X →ₗ[R] (P →ₗ[R] PY)` | 183 |
| `Fmap_tmul`, `Fmap_tmul_apply`, `Fmap_balanced` | Comportement de `Fmap` sur les tenseurs et équilibrage sur `A` | 189–198 |
| `assoc` | **Carte directe** `assoc : XAP →ₗ[R] PY` | 213 |
| `assoc_tmul` | `assoc ((p ⊗ q) ⊗ p') = p ⊗ (q ⊗ p')` | 218 |

### Carte inverse `assocInv : PY → XAP`

| Résultat | Statement | Ligne |
|---|---|---|
| `KmapInv` | Carte intermédiaire `Q →ₗ[R] P →ₗ[R] (P →ₗ[R] XAP)` | 224 |
| `KmapInv_balanced` | Équilibrage de `KmapInv` | 246 |
| `FmapInv` | Factorisation `Y →ₗ[R] (P →ₗ[R] XAP)` | 256 |
| `FmapInv_tmul` | Comportement sur les tenseurs | 261 |
| `Gmap`, `Gmap_tmul`, `Gmap_balanced` | Carte auxiliaire `P →ₗ[R] Y →ₗ[R] XAP`, son comportement tensoriel et son équilibrage | 265–285 |
| `assocInv` | **Carte inverse** `assocInv : PY →ₗ[R] XAP` | 297 |
| `assocInv_tmul` | `assocInv (p ⊗ (q ⊗ p')) = (p ⊗ q) ⊗ p'` | 302 |
| `assoc_assocInv` | `assoc (assocInv y) = y` | 306 |
| `assocInv_assoc` | `assocInv (assoc x) = x` | 321 |

### Isomorphismes de bimodules

| Résultat | Statement | Ligne |
|---|---|---|
| `assocEquiv` | **Isomorphisme `R`-linéaire** `assocEquiv : XAP ≃ₗ[R] PY` | 337 |
| `assocEquiv_apply` | `assocEquiv x = assoc x` (`rfl`) | 342 |
| `assoc_smul_left`, `assoc_smul_right` | Compatibilité de `assoc` avec les actions à gauche de `A` et à droite de `Bᵐᵒᵖ` | 346–362 |
| `assocInv_smul_left`, `assocInv_smul_right` | Idem pour `assocInv` | 378–384 |
| `assoc_bimoduleEquiv` | **Isomorphisme de `(A,B)`-bimodules** `assoc_bimoduleEquiv : BimoduleEquiv R A B XAP PY` | 391 |
| `assocSymmEquiv`, `assocSymm` | **Version symétrique** : `(Q ⊗_A P) ⊗_B Q ≃ Q ⊗_A (P ⊗_B Q)` en `(B,A)`-bimodules | 400–407 |

### Naturalité en `P` et `Q`

| Résultat | Statement | Ligne |
|---|---|---|
| `mapX`, `mapX_tmul`, `mapX_smul_left/right` | Image de `f : P →ₗ P'`, `g : Q →ₗ Q'` dans `XAP` et ses lois | 435–477 |
| `mapY`, `mapY_tmul`, `mapY_smul_left/right` | Idem dans `PY` | 493–535 |
| `mapXAP`, `mapPY` | Images dans les produits itérés `XAP`/`PY` | 551–612 |
| `mapXAP_tmul`, `mapPY_tmul` | Comportement tensoriel | 576–612 |
| `mapXAP_smul_left/right`, `mapPY_smul_left/right` | Lois de bimodule | 623–681 |
| `assoc_natural_pointwise` | Naturalité pointillée de `assoc` | 701 |
| `assoc_natural` | **Naturalité** : `assoc` est un isomorphisme de foncteurs en `P` et `Q` | 728 |

---

## 20. Unités du produit tensoriel balancé

**Fichier : `Moritaéquivalence/Trivialtensor.lean`** (680 lignes)

Unités gauche et droite du produit tensoriel balancé : `A ⊗_A P ≃ P` et `P ⊗_B B ≃ P`,
en isomorphismes de bimodules et de foncteurs sur `BimoduleCat`.

### Unité gauche `A ⊗_A P → P`

| Résultat | Statement | Ligne |
|---|---|---|
| `instBimoduleSelf` | **Instance** : `A` est un `(A,A)`-bimodule sur `R` | 53 |
| `balanced_tmul_add_left/right`, `balanced_tmul_smul_left/right` | Lois bilinéaires des tenseurs balancés (auxiliaires) | 69–87 |
| `leftMulMap`, `leftMulMap_balanced`, `aTmul_add_right` | Carte `A →ₗ[R] (P →ₗ[R] P)` et son équilibrage | 109–127 |
| `leftUnit` | **Unité gauche** `leftUnit : A ⊗_A P →ₗ[R] P` (`a ⊗ p ↦ a · p`) | 132 |
| `leftUnit_tmul` | `leftUnit (a ⊗ p) = a • p` | 135 |
| `eq_one_tmul_leftUnit` | Collapsing : `t = 1 ⊗ leftUnit t` | 140 |
| `leftUnit_injective`, `leftUnit_surjective` | Bijectivité | 155–161 |
| `leftUnitEquiv`, `leftUnitEquiv_apply` | **Équivalence `R`-linéaire** `A ⊗_A P ≃ₗ[R] P` | 167–171 |
| `leftUnit_smul_left`, `leftUnit_smul_right` | Compatibilités avec les actions de `A` et `Bᵐᵒᵖ` | 174–299 |
| `leftUnit_bimoduleEquiv` | **Isomorphisme de `(A,B)`-bimodules** `A ⊗_A P ≃ BimoduleEquiv P` | 310 |

### Unité droite `P ⊗_B B → P`

| Résultat | Statement | Ligne |
|---|---|---|
| `rightMulMap`, `rightMulMap_balanced`, `pTmul_add_left` | Carte `P →ₗ[R] (B →ₗ[R] P)` et équilibrage | 199–224 |
| `rightUnit` | **Unité droite** `rightUnit : P ⊗_B B →ₗ[R] P` (`p ⊗ b ↦ p · b`) | 229 |
| `rightUnit_tmul` | `rightUnit (p ⊗ b) = p • b` | 232 |
| `eq_pTmul_one_rightUnit` | Collapsing : `t = (rightUnit t) ⊗ 1` | 237 |
| `rightUnit_injective`, `rightUnit_surjective` | Bijectivité | 252–258 |
| `rightUnitEquiv`, `rightUnitEquiv_apply` | **Équivalence `R`-linéaire** `P ⊗_B B ≃ₗ[R] P` | 264–268 |
| `rightUnit_smul_right`, `rightUnit_smul_left` | Compatibilités avec les actions | 271–316 |
| `rightUnit_bimoduleEquiv` | **Isomorphisme de `(A,B)`-bimodules** `P ⊗_B B ≃ BimoduleEquiv P` | 327 |

### Naturalité et isomorphismes de foncteurs

| Résultat | Statement | Ligne |
|---|---|---|
| `leftTensorMap`, `leftTensorMap_tmul`, `leftTensorMap_smul_left/right` | Tensorisation à gauche par `f : P →ₗ P'` et ses lois | 348–488 |
| `rightTensorMap`, `rightTensorMap_tmul`, `rightTensorMap_smul_left/right` | Tensorisation à droite et ses lois | 405–528 |
| `leftUnit_natural`, `rightUnit_natural` | Naturalité des unités en `P` | 380–440 |
| `leftUnit_natural_bimodule`, `rightUnit_natural_bimodule` | Naturalité en version `BimoduleCat` | 545–555 |
| `leftTensorFunctor` | **Foncteur** `A ⊗_A -` sur `BimoduleCat R A B` | 577 |
| `leftUnitNatIso` | **Isomorphisme de foncteurs** `leftTensorFunctor ≅ 𝟭` | 615 |
| `rightTensorFunctor` | **Foncteur** `- ⊗_B B` sur `BimoduleCat R A B` | 627 |
| `rightUnitNatIso` | **Isomorphisme de foncteurs** `rightTensorFunctor ≅ 𝟭` | 668 |

---

## 21. Bimodules inversibles et fidèle projectivité

**Fichier : `Moritaéquivalence/InvertibleBimodule.lean`** (342 lignes)

Bimodules inversibles (équivalences de Morita) : projectivité, idéal trace et fidèle
projectivité.

### Structure `IsInvertibleBimodule`

| Résultat | Statement | Ligne |
|---|---|---|
| `BalancedTensorProduct.exists_sum_tmul_eq_balanced` | Tout élément de `P ⊗_B Q` est une somme finie de tenseurs | 48 |
| `IsInvertibleBimodule R A B P Q` | **Bimodule inversible** : isomorphismes `φ : P ⊗_B Q ≃ₗ[R] A` (à gauche A-linéaire) et `ψ : Q ⊗_A P ≃ₗ[R] B` (à droite B-linéaire), compatibles via `compat : φ(x ⊗ q) • y = (ψ(q ⊗ y)) • x` | 63 |
| `exists_sum_psi_tmul_eq_one` | **Dualité** : `1_B = ∑ⱼ ψ(qⱼ ⊗ pⱼ)` pour une famille finie | 80 |
| `exists_sum_phi_tmul_eq_one` | **Dualité** : `1_A = ∑ⱼ φ(pⱼ ⊗ qⱼ)` pour une famille finie | 91 |
| `tmul_add` | `tmul` additif dans sa première variable | 101 |

### Projectivité et type fini (base duale finie)

| Résultat | Statement | Ligne |
|---|---|---|
| `projective_left_finite` | Un bimodule inversible est **projectif et de type fini à gauche sur `A`** (`Module.Projective A P ∧ Module.Finite A P`) — base duale via `f_j(x) = φ(x ⊗ q_j)` | 107 |
| `projective_right_finite` | Idem **à droite sur `B`** (`Module.Projective Bᵐᵒᵖ P ∧ Module.Finite Bᵐᵒᵖ P`) — base duale via `g_j(x) = op(ψ(q_j ⊗ x))` | 160 |

### Idéal trace et générateurs

| Résultat | Statement | Ligne |
|---|---|---|
| `traceIdeal A P` | **Idéal trace** `Tr_A(P) = ∑_{f ∈ Hom_A(P,A)} Im(f)` = span de `{g x | g : P →ₗ[A] A, x ∈ P}` | 230 |
| `traceIdeal_eq_top_left` | Bimodule inversible ⇒ `Tr_A(P) = ⊤` (générateur à gauche) | 247 |
| `traceIdeal_eq_top_right` | Bimodule inversible ⇒ `Tr_{Bᵐᵒᵖ}(P) = ⊤` (générateur à droite) | 274 |

### Fidèle projectivité

| Résultat | Statement | Ligne |
|---|---|---|
| `IsFaithfullyProjectiveLeft` | **Fidèlement projectif à gauche** := projectif + type fini à gauche + générateur (`traceIdeal A P = ⊤`) | 318 |
| `IsFaithfullyProjectiveRight` | **Fidèlement projectif à droite** (via `Bᵐᵒᵖ`) | 323 |
| `invertible_bimodule_faithfully_projective_left` | **Un bimodule inversible est fidèlement projectif à gauche** | 327 |
| `invertible_bimodule_faithfully_projective_right` | **Un bimodule inversible est fidèlement projectif à droite** | 335 |

---

## 22. Algèbres séparables projectives

**Fichier : `Moritaéquivalence/ProjectiveSeparableAlgebra.lean`** (43 lignes)

Définitions (sans preuve) : algèbres séparables projectives via l'algèbre enveloppante.

| Résultat | Statement | Ligne |
|---|---|---|
| `EnvelopingAlgebra R A` | **Algèbre enveloppante** `Aᵉ = A ⊗[R] Aᵐᵒᵖ` (abbrev) | 23 |
| `envelopingModule` | Structure de `Aᵉ`-module à gauche sur `A` : `(x ⊗ yᵐᵒᵖ) · a = x a y` (via `AlgHom.mulLeftRight`) | 27 |
| `Algebra.IsSeparableRing R A` | **Classe : A séparable** := `A` est projectif sur son algèbre enveloppante `A ⊗[R] Aᵐᵒᵖ` | 32 |
| `Algebra.IsProjectiveSeparable R A` | **Classe : A séparable projective** := séparable + projectif comme R-module | 40 |

---

## 23. Produit tensoriel « unilatéral » et foncteur de tensorisation

**Fichier : `Moritaéquivalence/UnilateralTensorProduct.lean`** (371 lignes)

Tenseur balancé unilatéral (seul le côté gauche subsiste quand `M` n'est qu'un module à gauche),
sa propriété universelle, puis le **foncteur de tensorisation** `P ⊗_A -` — la brique de départ
d'Eilenberg–Watts.

### Action à gauche de `B` sur `P ⊗_A M`

| Résultat | Statement | Ligne |
|---|---|---|
| `unilateralLeftMulRaw b` | Multiplication à gauche par `b` **avant quotient** : `P ⊗[R] M →ₗ[R] P ⊗[R] M` | 47 |
| `unilateralLeftMulRaw_mem_rel` | Préserve la relation d'équilibrage `rel` (donc descend au quotient) | 55 |
| `unilateralLeftMul b` | Multiplication à gauche **sur** `P ⊗_A M` (`BalancedTensorProduct R A P M →ₗ[R] …`) | 68 |
| `unilateralSMul` | **Instance** (`priority := low`) : `SMul B (BalancedTensorProduct R A P M)` | 73 |
| `unilateral_smul_tmul_left` | `b • (p ⊗ m) = (b • p) ⊗ m` | 77 |
| `unilateralModule` | **Instance** : `P ⊗_A M` est un `B`-module à gauche | 81 |
| `unilateralIsScalarTower` | **Instance** : `IsScalarTower R B (P ⊗_A M)` (compatibilité avec `R`) | 135 |

Les instances `unilateralSMul` et `unilateralModule` sont déclarées `priority := low` afin de ne pas
entrer en conflit avec les instances symétriques de `BalancedTensorProduct.lean` et
`RectTensorProduct.lean` lorsque les anneaux se spécialisent.

### Propriété universelle

| Résultat | Statement | Ligne |
|---|---|---|
| `unilateralLift` | **Propriété universelle** : toute application `R`-bilinéaire `f : P →ₗ[R] M →ₗ[R] N` équilibrée (`f (op a • p) m = f p (a • m)`) factorise en `P ⊗_A M →ₗ[R] N` | 151 |
| `unilateralLift_tmul` | Valeur sur les tenseurs : `unilateralLift f hf (p ⊗ m) = f p m` | 158 |

### Foncteur de tensorisation `tensoringP R B A P`

| Résultat | Statement | Ligne |
|---|---|---|
| `tensoringPMapRN f` | Image de `f : M ⟶ N` sur les tenseurs, **avant** preuve de `B`-linéarité | 184 |
| `tensoringPMapRN_tmul` | `tensoringPMapRN f (p ⊗ m) = p ⊗ f m` | 226 |
| `tensoringPMapRN_smul_B` | `tensoringPMapRN f (b • z) = b • tensoringPMapRN f z` | 235 |
| `tensoringP` | **Foncteur** `tensoringP R B A P : ModuleCat.{u} A ⥤ ModuleCat.{u} B`, `M ↦ P ⊗_A M` | 247 |
| `tensoringP_obj` | Objet : `(tensoringP R B A P).obj M = P ⊗_A M` | 292 |
| `tensoringP_map_tmul` | `(tensoringP R B A P).map f (p ⊗ m) = p ⊗ f m` | 298 |
| `tensoringP_additive` | **Instance** : `tensoringP R B A P` est additif (`Functor.Additive`) | 307 |
| `tensoringP_linear` | **Instance** : `tensoringP R B A P` est `R`-linéaire (`Functor.Linear`) — c'est le `R`-foncteur du §1 du compte-rendu | 338 |

> Les deux instances `tensoringP_additive` et `tensoringP_linear` sont **indépendantes** dans
> Mathlib : aucune n'entraîne l'autre. C'est pourquoi `EilenbergWatts.lean` requiert les deux
> hypothèses `[Functor.Linear R F] [Functor.Additive F]`.

---

## 24. Proposition 2.1 — `F(A)` est un `(B,A)/R`-bimodule

**Fichier : `Moritaéquivalence/EilenbergWatts.lean`** (1380 lignes)

Pour tout `R`-foncteur covariant `F : A𝐌𝐨𝐝 → B𝐌𝐨𝐝`, `F(A)` est naturellement muni d'une structure
de `(B,A)/R`-bimodule (`eilenberg_watts_compte_rendu.tex`, l. 77–156). Le fichier est organisé en
huit sections : `RightMul`, `ActionADroite`, `ApplicationTensorisation`, `TransformationNaturelle`,
`HypothesesEW`, `AdjonctionTensorHom`, `Etape3a`, `Etape3b3c`.

### Multiplication à droite sur `{}_A A`

| Résultat | Statement | Ligne |
|---|---|---|
| `rightMul A a` | **Multiplication à droite** `ρ_a : A →ₗ[A] A`, `x ↦ x · a` (`A`-module à gauche) | 76 |
| `rightMul_one`, `rightMul_zero` | `ρ₁ = id` et `ρ₀ = 0` | 86, 89 |
| `rightMul_add` | `ρ_{a+b} = ρ_a + ρ_{b}` | 92 |
| `rightMul_comp` | `(ρ_a).comp (ρ_b) = ρ_{b*a}` | 97 |

### L'action à droite de `A` sur `F(A)`

| Résultat | Statement | Ligne |
|---|---|---|
| `rightAction y a` | **Action à droite** `rightAction y a := F.map (ModuleCat.ofHom (rightMul A a)) y` | 114 |
| `rightAction_add_y` | `rightAction (y+z) a = rightAction y a + rightAction z a` | 124 |
| `rightAction_smul_zero` | `rightAction 0 a = 0` | 130 |
| `rightAction_add_a` | `rightAction y (a+b) = rightAction y a + rightAction y b` | 135 |
| `rightAction_one` | `rightAction y 1 = y` | 146 |
| `rightAction_zero` | `rightAction y 0 = 0` | 154 |
| `ofHom_rightMul_comp` | `ρ_{a*b} = ρ_a ≫ ρ_b` dans `ModuleCat` | 164 |
| `rightAction_mul` | `rightAction (rightAction y a) b = rightAction y (a*b)` | 171 |
| `instModuleOppRight` | **Instance** : `F(A)` est un `Aᵐᵒᵖ`-module à gauche | 182 |
| `rightAction_op` | `(MulOpposite.op a) • y = rightAction y a` | 205 |
| `rightAction_smul` | `b • rightAction y a = rightAction (b • y) a` | 211 |
| `instSMulCommClassRight` | **Instance** : les deux actions commutent (`SMulCommClass B Aᵐᵒᵖ`) | 220 |
| `rightAction_algebraMap` | `rightAction y (algebraMap R A r) = r • y` (compatibilité avec `R`) | 226 |
| `instIsScalarTowerOppRight` | **Instance** : `IsScalarTower R Aᵐᵒᵖ F(A)` | 252 |
| `prop2_1_rightAction` | **Proposition 2.1** : `Bimodule R B A ↥(F.obj (ModuleCat.of A A))` | 269 |

### Application au foncteur de tensorisation

| Résultat | Statement | Ligne |
|---|---|---|
| `isRFoncteur_tensoringP` | `tensoringP R B A P` est un `R`-foncteur (`IsRFoncteur`), preuve en mode terme `tensoringP_linear` | 292 |
| `prop2_1_tensoringP` | `P ⊗_A A = (tensoringP R B A P)(A)` hérite de la structure de `(B,A)/R`-bimodule | 301 |

---

### Étapes 3.b et 3.c : `P ⊗_A -` satisfait (2) (`Etape3b3c`, l. 1336–1379)

| Résultat | Statement | Ligne |
|---|---|---|
| `tensoringP_preserves_coproducts` | `P ⊗_A -` commute aux sommes directes quelconques (`PreservesArbitraryCoproducts`) | 1354 |
| `tensoringP_rightExact` | `P ⊗_A -` est exact à droite (`IsRightExact`) | 1373 |

> Les deux découlent **en une ligne** de l'adjonction : un adjoint à gauche préserve toutes les
> colimites (`Adjunction.leftAdjoint_preservesColimits`). Pour la version finie,
> `PreservesColimitsOfSize.preservesFiniteColimits` adapte les univers (`.{0, 0}`).

**Reste à faire** (étape 3.c, `.tex` l. 253–264) : la présentation libre `A^(J) → A^(I) → M → 0` d'un
`A`-module quelconque, l'assemblage du diagramme à deux lignes exactes, puis l'appel à
`fiveLemma_moduleCat` pour conclure que `Φ_M` est un isomorphisme — et enfin le transport le long de
l'isomorphisme naturel `F ≅ P ⊗_A -` dans le sens (1) ⟹ (2).

---

## 25. Théorème d'Eilenberg–Watts (cas covariant)

**Fichier : `Moritaéquivalence/EilenbergWatts.lean`** (sections `TransformationNaturelle` à
`Etape3b3c`)

Source : `eilenberg_watts_compte_rendu.tex`, l. 158–268. Énoncé (l. 160–167) : pour un `R`-foncteur
covariant `F : A𝐌𝐨𝐝 → B𝐌𝐨𝐝`, les assertions **(1)** `F ≅ P ⊗_A -` pour un `(B,A)/R`-bimodule `P`
et **(2)** `F` exact à droite et commutant aux sommes directes quelconques sont équivalentes, avec
`P = F(A)` et l'isomorphisme naturel canonique `Φ : F(A) ⊗_A - ≃ F`.

### Étapes 1 et 2 : construction de `Φ` et naturalité (`TransformationNaturelle`, l. 317–533)

| Résultat | Statement | Ligne |
|---|---|---|
| `lambdaMLinear m` | `λ_m : A →ₗ[A] M`, `x ↦ x • m` (étape 1 du `.tex`, l. 181) | 327 |
| `lambdaM m` | `λ_m` vue comme morphisme de `ModuleCat` | 334 |
| `lambdaMLinear_add`, `lambdaMLinear_smul` | `λ_{m+m'} = λ_m + λ_{m'}` et `λ_{r•m} = r • λ_m` | 339, 349 |
| `ΦtildeRaw` | **Application `Φ̃_M`** `F(A) × M → F(M)`, `(y, m) ↦ F(λ_m)(y)` ; `R`-bilinéaire en `(y, m)` (l. 185) | 362 |
| `lambdaMLinear_comp_rightMul` | `λ_m ∘ ρ_a = λ_{am}` (l. 199) | 403 |
| `ΦtildeRaw_balanced` | **Équilibrage** : `Φ̃_M(y·a, m) = Φ̃_M(y, am)` (l. 203) | 418 |
| `Φtilde` | **`Φ_M : F(A) ⊗_A M →ₗ[R] F(M)`** factorisé par la propriété universelle (l. 208) | 436 |
| `Φtilde_tmul` | `Φ_M(y ⊗ m) = F(λ_m)(y)` | 444 |
| `Φtilde_map_smul`, `ΦBLinear` | `B`-linéarité à gauche de `Φ_M` (l. 212–214) | 464, 479 |
| `comp_lambdaMLinear` | `f ∘ λ_m = λ_{f(m)}` (l. 221) | 455 |
| `Φtilde_nat` | **Naturalité** : `Φ_N ∘ (id ⊗ f) = F(f) ∘ Φ_M` (l. 223) | 488 |
| `ΦNatTrans` | **Transformation naturelle** `Φ : tensoringP R B A ↥(F A) ⟶ F` (l. 232) | 525 |

> La construction de `ΦNatTrans` est **inconditionnelle** : elle ne requiert aucune hypothèse au-delà
> de `[Functor.Linear R F] [Functor.Additive F]`. Seule sa **bijectivité** (étape 3) exige
> l'hypothèse (2). Sans elle l'énoncé serait faux : pour `F = Hom_A(M, -)` avec une présentation
> infinie `A^(J) → A^(I) → M → 0`, `Φ_M` n'est pas bijective.

### Hypothèse (2) (`HypothesesEW`, l. 554–594)

| Résultat | Statement | Ligne |
|---|---|---|
| `PreservesArbitraryCoproducts F` | **1ʳᵉ moitié** : `∀ ι, PreservesColimitsOfShape (Discrete ι) F` — `F` commute aux sommes directes quelconques (`.tex` l. 164) | 567 |
| `IsRightExact F` | **2ᵉ moitié** : `abbrev … := PreservesFiniteColimits F` — `F` est exact à droite (`.tex` l. 164) | 591 |

> Le choix `PreservesFiniteColimits` suit la convention de Mathlib (en-têtes de
> `Limits/ExactFunctor.lean` et `Limits/Preserves/Finite.lean`) : pour un foncteur **additif**, les
> sommes finies sont déjà préservées (`Functor.Additive.map_sum`), donc « préserve les colimites
> finies » se réduit à « préserve les cokernels » = exactitude à droite. C'est aussi précisément ce
> dont l'étape 3.c a besoin, pour écrire `F(M) = coker(F(A^(J)) → F(A^(I)))`.

### Adjonction tenseur–Hom (`AdjonctionTensorHom`, l. 614–932)

| Résultat | Statement | Ligne |
|---|---|---|
| `instModuleA_linearMap` | Action à gauche de `A` sur `Hom_B(P, N)`, héritée de l'action à droite de `A` sur `P` : `(a • φ)(p) = φ(p • a)` | 622 |
| `homBFunctor` | **Foncteur droit** `N ↦ Hom_B(P, N)` : `ModuleCat B ⥤ ModuleCat A` | 659 |
| `tensorHomFwdLin`, `tensorHomInvFbal`, `tensorHomInvLift` | Les deux directions de l'équivalence tenseur–Hom (`.tex` l. 172) | 688, 718, 757 |
| `tensorHomEquiv` | **Équivalence** `(tensoringP R B A P).obj M ⟶ N ≃ (M ⟶ homBFunctor P N)` | 869 |
| `tensoringP_adj_homB` | **Adjonction** `tensoringP R B A P ⊣ homBFunctor R B A P` | 898 |

> `MulOpposite.op` est un anti-morphisme (`op a * op b = op (b * a)`), ce qui fait bien de
> `a • φ` une action à **gauche**. La `B`-linéarité exige en revanche `SMulCommClass B Aᵐᵒᵖ P`,
> fournie par `Bimodule R B A P`.

### Étapes 3.a et 3.b (`Etape3a`, l. 949–1312)

| Résultat | Statement | Ligne |
|---|---|---|
| `unitModule`, `unitOne`, `toA`, `fromA` | Le module `A` vu comme `R`-module avec `IsScalarTower R A A` | 958–967 |
| `instIsScalarTowerSelf` | **Contournement** : `IsScalarTower R A A` (non déclarée globalement par Mathlib) | 969 |
| `ΦtildeA_tmul`, `ΦtildeA_tmul_one` | `Φ_A(y ⊗ 1_A) = y` (`.tex` l. 240) | 989, 997 |
| `ψA` | Réciproque `y ↦ y ⊗ 1_A` : `F(A) →ₗ[B] F(A) ⊗_A A` | 1005 |
| `ΦtildeA_comp_ψA`, `ψA_comp_ΦtildeA` | `ψ_A` est bien l'inverse de `Φ_A` | 1021, 1027 |
| `ΦA_bijective` | **Étape 3.a** : `Φ_A` est bijectif (`.tex` l. 242) | 1048 |
| `ψAaux`, `Φtilde_ψAaux` | Réciproque transportée à tout `M` | 1061, 1071 |
| `ψAaux_unitModule_left_inv`, `ψAaux_unitModule_right_inv` | Inverses à gauche et à droite sur `unitModule` | 1107, 1158 |
| `ΦA_isIso` | **Étape 3.a en version catégorique** : `IsIso ((ΦNatTrans …).app (ModuleCat.of A A))` | 1235 |
| `freeDiagram I` | Diagramme constant `Discrete I ⥤ ModuleCat A` en `{}_A A` ; sa colimite est `A^(I)` (`.tex` l. 244) | 1215 |
| `freeNatTrans I` | `Φ` transportée le long du diagramme constant | 1222 |
| `Φ_isIso_free` | **Étape 3.b** : `IsIso ((ΦNatTrans …).app (colimit (freeDiagram I)))` pour tout `I`, sous `PreservesArbitraryCoproducts F` (`.tex` l. 244–251) | 1266 |

> La preuve de `Φ_isIso_free` suit le **carré naturel des coproduits** du `.tex` (l. 246–249) :
> `hsq` (commutativité via `ι_preservesColimitIso_inv`, `ι_colimMap` et la naturalité de `ΦNatTrans`),
> `hcol` (`isIso_colimMap`), puis `hmain` (conjugaison de `Φ_{A^(I)}` par les isomorphismes de
> `preservesColimitIso`) et `infer_instance`. Seule l'hypothèse **(2)** est mobilisée.

---

## 26. Lemme des cinq

**Fichier : `Moritaéquivalence/FiveLemma.lean`** (123 lignes)

L'outil annoncé à l'étape 3.c du compte-rendu. Le fichier n'importe que du Mathlib
(`Mathlib.Algebra.FiveLemma`, `Mathlib.Algebra.Category.ModuleCat.Abelian`,
`Mathlib.CategoryTheory.Abelian.DiagramLemmas.Four`) : **aucune circularité** avec `EilenbergWatts.lean`.

### Version unbundled (section `FiveLemmaModules`, l. 58–99)

| Résultat | Statement | Ligne |
|---|---|---|
| `fiveLemma` | Deux suites `f₁…f₄ : Mᵢ →ₗ[A] Mᵢ₊₁` et `g₁…g₄ : Nᵢ →ₗ[A] Nᵢ₊₁`, quatre carrés commutants `hc₁…hc₄`, six suites exactes `hf₁…hf₃`, `hg₁…hg₃` ; si `i₁` surjectif, `i₂` et `i₄` bijectifs et `i₅` injectif, alors `i₃` **bijectif** | 77 |

Preuve : on oublie la structure de `A`-module (via `LinearMap.toAddMonoidHom`) puis on applique
`AddMonoidHom.bijective_of_surjective_of_bijective_of_bijective_of_injective`
(`Mathlib/Algebra/FiveLemma.lean`).

### Version catégorique (section `FiveLemmaModuleCat`, l. 103–123)

| Résultat | Statement | Ligne |
|---|---|---|
| `fiveLemma_moduleCat` | Dans `ModuleCat A` : pour deux diagrammes `ComposableArrows (ModuleCat A) 4` exacts (`hR₁`, `hR₂`) reliés par `φ`, si `app' φ 0` est épimorphe, `app' φ 1` et `app' φ 3` des isomorphismes et `app' φ 4` monomorphe, alors `app' φ 2` est un isomorphisme | 116 |

Preuve : corollaire direct de `CategoryTheory.Abelian.isIso_of_epi_of_isIso_of_isIso_of_mono` via
l'instance `ModuleCat.abelian : Abelian (ModuleCat A)`.

---

## 27. Récapitulatif — état du projet

### Fichiers et volumétrie

| Fichier | Lignes | Rôle principal |
|---|---|---|
| `Moritaéquivalence/Basic.lean` | 106 | Notation `⊩[R]`, `PreEquivalenceData`, `IsEquivalenceData` |
| `Moritaéquivalence/RFoncteur.lean` | 124 | §1.1–1.2 : R-foncteurs, théorème-pont |
| `Moritaéquivalence/Centres.lean` | 65 | §2 : centres |
| `Moritaéquivalence/MoritaAlgebra.lean` | 340 | `MoritaContext`, `MoritaAlg` (anneau) |
| `Moritaéquivalence/Pierce.lean` | 179 | Décomposition de Pierce, `IsFull` |
| `Moritaéquivalence/PierceSurj.lean` | 242 | `surj_u`, `surj_v` |
| `Moritaéquivalence/Corner.lean` | 472 | Anneau-coin, prop. 2.1.1 |
| `Moritaéquivalence/CenterEquiv.lean` | 144 | `centerCornerEquiv : Z(M) ≃+* Z(eMe)` |
| `Moritaéquivalence/Converse.lean` | 154 | Direction réciproque 1.4.1 |
| `Moritaéquivalence/Pointed.lean` | 285 | `PointedAlgebra`, `IsMoritaAlgebra`, `EquivalenceContext` |
| `Moritaéquivalence/Category.lean` | 286 | §1.4.1 : `PreEqCat`, `PointedAlgCat`, `R-𝔐𝔬𝔯`, `R-𝔢𝔮` |
| `Moritaéquivalence/CatEquiv.lean` | 312 | §1.4.4 (unité) : `unitHom`, `unitInv` |
| `Moritaéquivalence/Foncteurs.lean` | 1269 | §1.4.2 : 𝔐, 𝔓, counit `𝔐 ⊣ 𝔓` |
| `Moritaéquivalence/Morita144.lean` | 114 | §1.4.4 (phase 1) : `pierceObj_isEqData` |
| `Moritaéquivalence/ABRbimodule.lean` | 85 | Classe `Bimodule`, `toEnd`, `toTensorModule` |
| `Moritaéquivalence/ProjectiveModule.lean` | 107 | Projectivité gauche/droite/bimodule |
| `Moritaéquivalence/BalancedTensorProduct.lean` | 336 | `P ⊗_B Q`, propriété universelle |
| `Moritaéquivalence/RectTensorProduct.lean` | 233 | Tenseur balancé rectangulaire |
| `Moritaéquivalence/Bimodulescategory.lean` | 203 | `BimoduleEquiv`, `BimoduleHom`, `BimoduleCat` |
| `Moritaéquivalence/TensorAssociativity.lean` | 740 | Associativité `(P⊗_B Q)⊗_A P ≃ P⊗_B (Q⊗_A P)` |
| `Moritaéquivalence/Trivialtensor.lean` | 680 | Unités `A ⊗_A P ≃ P`, `P ⊗_B B ≃ P`, `NatIso` |
| `Moritaéquivalence/InvertibleBimodule.lean` | 381 | Bimodules inversibles, fidèle projectivité |
| `Moritaéquivalence/ProjectiveSeparableAlgebra.lean` | 43 | Algèbres séparables projectives (définitions) |
| `Moritaéquivalence/UnilateralTensorProduct.lean` | 371 | Action à gauche de `B` sur `P ⊗_A M`, foncteur `tensoringP R B A P` |
| `Moritaéquivalence/EilenbergWatts.lean` | 1380 | Prop. 2.1, transformation naturelle `Φ`, étapes 1–3.b d'Eilenberg–Watts |
| `Moritaéquivalence/FiveLemma.lean` | 123 | Lemme des cinq (unbundled et `ModuleCat`) |
| **Total** | **8774** | 26 fichiers de `Moritaéquivalence/` |
| `Moritaéquivalence.lean` (racine) | 24 | Fichier d'import de la bibliothèque |
| `Spike.lean` | 82 | Briques validées pour Eilenberg–Watts (fichier de test) |
| **Total projet** | **8880** | 28 fichiers `.lean` au total |

### État de vérification

- **Aucun `sorry`** dans l'ensemble du projet (vérifié par `grep -rn 'sorry' --include='*.lean'`).
- Aucun usage de `admit` ni de `native_decide`.
- `#print axioms` sur `fiveLemma_moduleCat` et `tensoringP_linear` ne remonte que
  `propext`, `Classical.choice`, `Quot.sound` — les trois axiomes standards de Lean.
- Ordre d'import de la racine `Moritaéquivalence.lean` : `Basic` → `RFoncteur` → `Centres` →
  `MoritaAlgebra` → `Pierce` → `PierceSurj` → `Corner` → `CenterEquiv` → `Pointed` →
  `Category` → `CatEquiv` → `Converse` → `Foncteurs` → `ABRbimodule` → `BalancedTensorProduct`
  → `Bimodulescategory` → `TensorAssociativity` → `Trivialtensor` → `ProjectiveSeparableAlgebra`
  → `ProjectiveModule` → `InvertibleBimodule` → `UnilateralTensorProduct` → `EilenbergWatts`.
  `FiveLemma.lean` est indépendant (import de Mathlib seulement) et donc sans circularité possible.
- Vérification d'un fichier isolé : `lake env lean Moritaéquivalence/<fichier>.lean`.

### Chemin mathématique principal (document `Morita_gauche.tex`)

1. **§1.1–1.2** (`Basic.lean`, `RFoncteur.lean`) : R-foncteurs, équivalence de Morita comme
   relation d'équivalence, théorème-pont `morita_iff_exists_REquivalence`.
2. **§1.3** (`Basic.lean`, `MoritaAlgebra.lean`) : données de pré-équivalence et d'équivalence ;
   l'anneau matriciel `MoritaAlg` réalise ces données.
3. **§1.4.1** (`Converse.lean`, `Category.lean`) : réciproque (associativité matricielle ⇒
   règles d'associativité) ; catégories `R-𝔭𝔢𝔮`, `R-𝔞𝔩𝔤*` et sous-catégories pleines.
4. **§2 / §2.1** (`Pierce.lean`, `PierceSurj.lean`, `Corner.lean`, `CenterEquiv.lean`) :
   décomposition de Pierce, idempotents pleins, anneau-coin, isomorphisme des centres.
5. **§1.4.2–1.4.4** (`Pointed.lean`, `Foncteurs.lean`, `Morita144.lean`, `CatEquiv.lean`) :
   foncteurs 𝔐 et 𝔓, counit `𝔐 ⊣ 𝔓`, phase 1 de l'équivalence `R-𝔢𝔮 ≃ R-𝔐𝔬𝔯` et unité.
6. **Partie bimodules** (`ABRbimodule.lean`, `ProjectiveModule.lean`, `BalancedTensorProduct.lean`,
   `RectTensorProduct.lean`, `Bimodulescategory.lean`, `TensorAssociativity.lean`,
   `Trivialtensor.lean`, `InvertibleBimodule.lean`, `ProjectiveSeparableAlgebra.lean`) :
   bimodules, tenseurs balancés, associativité, unités, bimodules inversibles, fidèle
   projectivité, algèbres séparables projectives.
7. **Partie Eilenberg–Watts** (`UnilateralTensorProduct.lean`, `EilenbergWatts.lean`,
   `FiveLemma.lean`, cf. `Moritaéquivalence/eilenberg_watts_compte_rendu.tex`) : action à gauche de
   `B` sur `P ⊗_A M`, foncteur `tensoringP R B A P` et ses instances `Additive`/`Linear`,
   Proposition 2.1 (`F(A)` est un `(B,A)/R`-bimodule), transformation naturelle `Φ` (étapes 1–2),
   encodage de l'hypothèse (2) (`PreservesArbitraryCoproducts`, `IsRightExact`), adjonction
   `tensoringP R B A P ⊣ homBFunctor R B A P`, étapes 3.a (`Φ_A` est un isomorphisme) et 3.b
   (`Φ` est un isomorphisme sur les modules libres), lemme des cinq.

   **Reste** (étape 3.c) : présentation libre d'un module quelconque, assemblage du diagramme à deux
   lignes, transport le long de `F ≅ P ⊗_A -` — cf. foyer **H** de `COUVERTURE.md`.