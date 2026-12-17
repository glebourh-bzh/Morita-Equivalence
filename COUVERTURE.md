# Tableau de couverture de `Morita.tex`

Correspondance entre les résultats du document `Moritaéquivalence/Morita.tex` (910 lignes) et la
formalisation Lean 4 / Mathlib `v4.37.0-rc2` du dépôt.

**Légende.** ✅ formalisé · 🟡 partiellement formalisé · ❌ non formalisé (obstacle indiqué).

Les références « l. N » sont des numéros de ligne de `Morita.tex`. Les fichiers concernés sont
`Moritaéquivalence/Basic.lean`, `RFoncteur.lean`, `Centres.lean`, `MoritaAlgebra.lean`,
`Pierce.lean`, `PierceSurj.lean`, `Corner.lean`, `CenterEquiv.lean`, `Pointed.lean`,
`Converse.lean`.

---

## §1.1–§1.3 — Équivalences de catégories et données d'équivalence

| § | Lignes | Résultat du document | Statut | Formalisation | Obstacle |
|---|---|---|---|---|---|
| 1.1 | l. 5–12 | Définitions : `R`-foncteur, `R`-équivalence de catégories | ✅ | `IsRFoncteur R F` (`RFoncteur.lean`), `isRFoncteur_id`, `isRFoncteur_comp`, `isRFoncteur_iff_map_id`, `morita_iff_exists_REquivalence`, `isRFoncteur_of_morita`, `isRFoncteur_inverse_of_morita` | `R`-foncteur = `CategoryTheory.Functor.Linear R F` ; `R`-équivalence = `MoritaEquivalence R A B`. La `R`-structure de `ModuleCat A` est une instance **`scoped`** (`ModuleCat/Basic.lean`, `instLinear`) : sans `open scoped ModuleCat.Algebra`, la résolution d'instances échoue et `Functor.Linear R F` n'est pas énonçable. |
| 1.2 | l. 14–18 | Définition : `A` et `B` `R`-Morita-équivalentes, notation `A ⊩[R] B` | ✅ | notation `A ⊩[R] B`, `morita_refl`, `morita_symm`, `morita_trans`, `morita_of_algEquiv` | — (s'appuie sur `IsMoritaEquivalent` de `Mathlib.RingTheory.Morita.Basic`) |
| 1.3 | l. 21–41 | Définition : donnée de pré-équivalence `(A,B,P,Q,f,g)`, bimodules `A-B/R` et `B-A/R`, règles d'associativité `(p·q)·p' = p(q·p')` et `(q·p)·q' = q(p·q')` ; donnée d'équivalence si `f` et `g` sont des isomorphismes | ✅ | `PreEquivalenceData` (`f`, `g`, `f_add`, `f_add_right`, `g_add`, `g_add_right`, `f_smul_left`, `f_smul_right`, `f_balanced`, `g_smul_left`, `g_smul_right`, `g_balanced`, `assoc_left`, `assoc_right`) ; `IsEquivalenceData` (`f_surj`, `g_surj`) | Les tenseurs `P ⊗_B Q` et `Q ⊗_A P` sont remplacés par une écriture élément par élément `f p q` / `g q p` : Mathlib ne fournit pas de produit tensoriel balancé sur un anneau non commutatif. |
| 1.3.1 | l. 44–91 | Théorème (BA 3.1) : `- ⊗_A P` et `- ⊗_B Q` sont des `R`-équivalences ; réciproque | ❌ | — | Théorie des catégories de modules et des foncteurs tensoriels. |
| 1.3.2 | l. 93–123 | Théorème (BA 3.4) : si `f` est surjective alors `f` est un isomorphisme, `P`/`Q` sont générateurs et projectifs de type fini, isomorphismes `Hom` et `End` | ❌ | — | Théorie des modules projectifs de type fini et des foncteurs `Hom`/`End`. |
| 1.3.3 | l. 127–161 | Théorème (BA 3.5) : propriétés des données d'équivalence (bimodules inversibles, fidèlement projectifs, `Hom`, `End`) | ❌ | — | Idem 1.3.2. |
| 1.3.4 | l. 164–196 | Théorème (BA 4.4) : construction `A = End_B(P)`, `Q = Hom_B(P,B)`, `f_P`, `g_P` | ❌ | — | Idem 1.3.2. |
| 1.3.5 | l. 199–223 | Proposition : `f` surjective + `P` fidèlement projectif ⇒ donnée d'équivalence | ❌ | — | Idem 1.3.2. |
| 1.3.5 | l. 199–223 | Notion de « donnée d'équivalence » utilisée comme hypothèse des théorèmes 1.4.2 et 1.4.4 | 🟡 | `EquivalenceContext` (`Pointed.lean`) : `MoritaContext` + `f_surj` + `g_surj` | La surjectivité remplace l'isomorphisme ; l'équivalence des deux notions passe par le théorème 1.3.2, non formalisé. |

---

## §1.4 — Les algèbres de Morita

| § | Lignes | Résultat du document | Statut | Formalisation | Obstacle |
|---|---|---|---|---|---|
| 1.4 | l. 228–272 | Ensemble `((a p; q b))` avec `a ∈ A`, `p ∈ P`, `q ∈ Q`, `b ∈ B`, addition composante à composante et produit « matriciel » `((a a' + p·q', a p' + p b'), (q a' + b q', q·p' + b b'))` | ✅ | `MoritaAlg R A B P Q d` (champs `aa`, `pp`, `qq`, `bb`), `MoritaAlg.mul`, instances `instAdd`, `instZero`, `instNeg`, `instOne`, `instMul` | — |
| 1.4.1 | l. 274–301 | **Proposition 1.4.1** : la donnée est une donnée de pré-équivalence **si et seulement si** l'ensemble muni de ces lois est une `R`-algèbre | ✅ | Direction « ⇒ » : `MoritaAlg.instAddCommGroup`, `instAddGroupWithOne`, `instRing` (avec `MoritaAlg.mul_assoc'`), `instSMul`, `instAlgebra` — l'associativité du produit est exactement `d.assoc_left` et `d.assoc_right`. Direction « ⇐ » : `Mat4.toPreEquivalenceData` (`Converse.lean`) : à partir de l'associativité du produit matriciel `Mat4.mulMat` (support `Mat4` sans donnée) et des lois de bilinéarité/balancement (`Mat4.BilinearData`), extrait les règles `Mat4.assoc_left_of_mul_assoc` et `Mat4.assoc_right_of_mul_assoc`. | La `R`-centralité des bimodules (`MoritaContext.central_P`/`central_Q`) reste une hypothèse du cadre du document : elle ne se déduit pas de l'associativité du produit. |
| 1.4.1 | l. 305–340 | Morphismes de données de pré-équivalence `ω = (ω_A, ω_B, ω_P, ω_Q)` et catégorie `R-𝔭𝔢𝔮` | ❌ | — | Catégorie de morphismes non formalisée (quatre flèches et leurs relations de compatibilité). |
| 1.4.1 | l. 342 | `R`-algèbre pointée `(A, e)`, morphisme pointé, catégorie `R-𝔞𝔩𝔤*` | ✅ | `PointedAlgebra` (champs `e`, `e_idem`), `PointedAlgebraHom` (champs `hom`, `map_e`) | La catégorie `R-𝔞𝔩𝔤*` (objets + morphismes + composés) n'est pas enregistrée comme `CategoryTheory` ; seules les données sont formalisées. |
| 1.4.2 | l. 344–393 | **Théorème 1.4.2** : équivalence de catégories `R-𝔭𝔢𝔮 ≃ R-𝔞𝔩𝔤*` via les foncteurs `𝔐` (algèbre pointée) et `𝔓` (décomposition de Pierce) | 🟡 | **Objet `𝔐`** : `MoritaAlg.idem` (`e = (1 0; 0 0)`), `MoritaAlg.oneSubIdem`, `MoritaAlg.idem_idem`, `oneSubIdem_idem`, `one_sub_idem`. **Décomposition de Pierce `𝔓`** : `Pierce.eAe`, `eA1e`, `A1eA`, `A1eA1`, `Pierce.decomposition`, `Pierce.oneSubE_idem`, règles de fermeture `Pierce.mul_eAe`, `mul_cross`, `mul_eA1e_A1eA` (`u`), `mul_A1eA_eA1e` (`v`), `mul_A1eA1` ; version matricielle `MoritaAlg.idem_mul_mul_idem`, `idem_mul_mul_oneSubIdem`, `oneSubIdem_mul_mul_idem`, `oneSubIdem_mul_mul_oneSubIdem`, `pierce_decomposition`, `pierce_sum`. | Les **foncteurs** `𝔐` et `𝔓` (action sur les morphismes, quasi-inverse, triangle des isomorphismes) ne sont pas formalisés : cela exige la théorie des catégories. |
| 1.4.3 | l. 397–409 | **Définition 1.4.3** : algèbre de Morita = algèbre pointée `(A,e)` telle que `AeA = A(1-e)A = A` ; sous-catégories `R-𝔐𝔬𝔯` et `R-𝔢𝔮` | ✅ | `IsMoritaAlgebra R A e := Pierce.IsFull e ∧ Pierce.IsFull (1 - e)`, avec `Pierce.IsFull e : (1:M) ∈ AddSubmonoid.closure {x | ∃ a b, x = a * e * b}` ; constructeurs `Pierce.IsFull.of_two`, `IsFull.of_sum`, `IsFull.exists_list` | `Ideal.span {e}` est un idéal **à gauche** en Mathlib pour un anneau non commutatif ; `IsFull` utilise donc `AddSubmonoid.closure`, qui encode exactement l'idéal **bilatère** `AeA`. |
| 1.4.4 | l. 411–503 | **Théorème 1.4.4** : équivalence de catégories `R-𝔢𝔮 ≃ R-𝔐𝔬𝔯` | 🟡 | **Direction « donnée d'équivalence ⇒ algèbre de Morita »** : `moritaAlg_isMoritaAlgebra` (`Pointed.lean`), combinant `MoritaAlg.idem_isFull_of_g_surj` (`AeA = A` via la surjectivité de `g`) et `MoritaAlg.oneSubIdem_isFull_of_f_surj` (`A(1-e)A = A` via la surjectivité de `f`). | **Direction réciproque** : la surjectivité de `u` et `v` est formalisée (`Pierce.surj_u`, `Pierce.surj_v`, `Pierce.morita_isEquivalenceData` dans `PierceSurj.lean`), mais la conclusion « `u` et `v` sont des isomorphismes » (théorème 1.3.2) et la reconstruction de la donnée d'équivalence exigent la théorie des bimodules projectifs de type fini. |
| 1.4.4 | l. 471–502 | Lemme de la preuve : `eM` est un `M`-module à droite projectif de type fini et **fidèle** | ❌ | — | Nécessite la fidélité/fidèlement projectif et les isomorphismes de bimodules du théorème 1.3.3. |

---

## §1.5 — Morita-équivalence et algèbres de Morita

| § | Lignes | Résultat du document | Statut | Formalisation | Obstacle |
|---|---|---|---|---|---|
| 1.5.1 | l. 511–554 | **Théorème 1.5.1** : les foncteurs `- ⊗_M M_e` et `- ⊗_{eMe} eM(1-e)` sont des équivalences de catégories | ❌ | — | Catégories de modules et foncteurs tensoriels. |
| 1.5.2 | l. 556–583 | Théorème de description : `Mod-A ≃ Mod-B` **si et seulement si** il existe une algèbre de Morita `(M,e)` et des isomorphismes `A ≃ eMe`, `B ≃ (1-e)M(1-e)` | ❌ | — | Idem 1.5.1. |

---

## §2 — Relation entre les centres de deux algèbres Morita-équivalentes

| § | Lignes | Résultat du document | Statut | Formalisation | Obstacle |
|---|---|---|---|---|---|
| 2.1 | l. 588–621 | **Proposition 2.1.1** : le centre de `M` est isomorphe au centre de `eMe` | ✅ | **Anneau-coin `eMe`** (`Corner.lean`) : `Pierce.corner e he` (via `IsIdempotentElem.Corner`, unité `e`), instance `Ring`, coercitions `corner.coe_one/add/mul/neg/zero`, `corner.e_mul_e`, `cornerEquiv : corner e he ≃ {x // Pierce.eAe e x}` ; **injectivité** `centerMap_injective` ; **surjectivité via `g(x) = Σᵢ mᵢ·x·μᵢ`** (`Corner.lean`) : `centerMap_mem_center`, `centerMap_e_mul_e` (`e * g(z) * e = z`), `corner_centerMap`. **Isomorphisme `Z(M) ≃+* Z(eMe)` pour `e` plein** (`CenterEquiv.lean`) : `centerCornerEquiv` (`Pierce.IsFull e`), via `f : Z(M) → Z(eMe)`, `c ↦ e*c` (`mem_corner_of_center`, `mem_corner_of_center_central`) et `g : Z(eMe) → Z(M)`, `z ↦ Σᵢ mᵢ*z*μᵢ` (`corner_cen`, `corner_centerMap`), inverses `hleft`/`hright` et homomorphisme `hmul`/`hadd`, assemblés en `RingEquiv.mk`. | — (pont `IsFull` → somme `Finset` via `hfull.exists_finset_decomp`). |
| 2.2 | l. 644–675 | **Théorème 2.2.1** : isomorphisme **canonique** `Φ : Z(A) ≃ Z(B)` caractérisé par `a·p = p·Φ(a)` et `q·a = Φ(a)·q` | ❌ | — | Dépend de 2.1.1 et de la fidélité de `P` (théorème 1.3.3). |
| 2.3 | l. 680–695 | **Corollaire 2.3.1** : deux `R`-algèbres commutatives Morita-équivalentes sont `R`-isomorphes | 🟡 | Sens « isomorphe ⇒ Morita-équivalent » : `morita_of_algEquiv` (`Basic.lean`). Brique « `Z(A) = A` » : `algebra_center_eq_top_iff`, `algebra_center_eq_top`, `algebra_center_eq_top_of_mul_comm` (`Centres.lean`). | Sens réciproque : dépend du corollaire 2.2.1. |
| 2.4.1 | l. 701–719 | **Théorème 2.4.1** : `A` et `B` Morita-équivalentes **si et seulement si** `A` et `Φ*B` sont `Z(A)`-Morita-équivalentes | ❌ | — | Nécessite l'isomorphisme canonique `Φ` (2.2.1) et les bimodules tordus `P_Φ`, `Φ Q`. |
| 2.4.2 | l. 720–726 | **Théorème 2.4.2** (changement de base) : `S ⊗ A` et `S ⊗ B` sont `S`-Morita-équivalentes | ❌ | — | Nécessite `S ⊗ M` comme algèbre de Morita ; Mathlib a `Algebra.TensorProduct` mais pas l'équivalence de Morita sous changement de base. |

---

## §3 — Produits cartésien et tensoriel

| § | Lignes | Résultat du document | Statut | Formalisation | Obstacle |
|---|---|---|---|---|---|
| 3.1 | l. 730–743 | **Proposition 3.1.1** : `A Morita_S B` et `C Morita_T D` si et seulement si `A × C Morita_{S×T} B × D` | ❌ | — | Mathlib fournit l'instance `instRing` sur `R × S` (`Mathlib/Algebra/Ring/Prod.lean`), mais pas l'équivalence de Morita sur un produit de anneaux. |
| 3.2 | l. 745–754 | **Corollaire 3.2.1** : `A Morita_R C` et `B Morita_R D` ⇒ `A × B Morita_R C × D` | ❌ | — | Idem 3.1.1. |
| 3.3 | l. 757–763 | **Proposition 3.3.1** : `A ⊗ B Morita_R C ⊗ D` | ❌ | — | Nécessite le tenseur de deux données d'équivalence. |
| 3.4 | l. 766–863 | **Théorème de simplification** : `A × B Morita_R A × C` ⇒ `B Morita_R C` (centres projectifs de type fini) | ❌ | — | Récurrence sur le rang du centre et décomposition spectrale de `R` (`Spec`, idempotents). |
| 3.5 | l. 867–880 | Corollaire : simplification pour les algèbres séparables projectives | ❌ | — | Dépend de 3.4 et de la séparabilité (non formalisée). |
| 3.6 | l. 882–890 | Corollaire : simplification pour les algèbres étales finies | ❌ | — | Dépend de 2.3.1. |
| 3.7 | l. 892–901 | Proposition : Morita-équivalence et idempotent central | ❌ | — | Dépend de 2.2.1 et 2.4.1. |
| 3.8 | l. 903–910 | Proposition : transport de la séparable-projectivité | ❌ | — | Dépend de la théorie d'Azumaya (non formalisée). |

---

## Bilan

| Chapitre | Résultats | ✅ | 🟡 | ❌ |
|---|---|---|---|---|
| §1.1–§1.3 | 9 | 3 | 1 | 5 |
| §1.4 | 8 | 4 | 2 | 2 |
| §1.5 | 2 | 0 | 0 | 2 |
| §2 | 5 | 1 | 1 | 3 |
| §3 | 8 | 0 | 0 | 8 |
| **Total** | **32** | **8** | **4** | **20** |

**Axiômes.** Aucun `sorry`, `admit` ou `native_decide` dans le dépôt. Les théorèmes nouveaux de
`Pointed.lean` (`MoritaAlg.idem_isFull_of_g_surj`, `MoritaAlg.oneSubIdem_isFull_of_f_surj`,
`moritaAlg_isMoritaAlgebra`) n'utilisent que `propext` et `Quot.sound` ; ceux de `Corner.lean`
(`centerMap_mem_center`, `centerMap_e_mul_e`, `corner_centerMap`) n'utilisent que `propext`,
`Classical.choice` et `Quot.sound` ; `Pierce.centerCornerEquiv` (`CenterEquiv.lean`) n'utilise que
`propext`, `Classical.choice` et `Quot.sound`.

**Obstacle transversal.** Les 20 résultats non formalisés (et les 4 partiellement couverts) partagent la
même racine : ils énoncent des **équivalences de catégories de modules**. La formalisation de `Mod-A`
comme catégorie abélienne, des foncteurs tensoriels `- ⊗_A P` et de la `R`-linéarité des `Hom` dépasse
la portée de ce dépôt, qui se concentre sur le **cœur algébrique** : données d'équivalence
(`Basic.lean`), algèbre de Morita (`MoritaAlgebra.lean`), décomposition de Pierce (`Pierce.lean`,
`PierceSurj.lean`), `R`-foncteurs (`RFoncteur.lean`), centres (`Centres.lean`), l'anneau-coin
(`Corner.lean`), l'isomorphisme des centres (`CenterEquiv.lean`) et algèbres pointées pleines
(`Pointed.lean`).

---

## Points de blocage

Les 24 points non couverts (20 ❌ + 4 🟡) se regroupent en **7 foyers** d'obstacles distincts. Le foyer
**A** est largement dominant et cause directe ou indirecte de la moitié d'entre eux.

| # | Foyer | Obstacle technique | Points | Lignes concernées |
|---|---|---|---|---|
| **A** | Bimodules projectifs de type fini et foncteurs `- ⊗_A P` | Aucune formalisation des foncteurs tensoriels entre catégories de modules ; `MoritaEquivalence` de Mathlib est une boîte noire non décomposable (`Equivalence.mk'` est protégé) | **12** | §1.3.1–§1.3.5 (×6), §1.4.4 l. 471–502, §1.5.1, §1.5.2, §2.2, §2.3 (réciproque), §2.4.1 |
| **G** | Séparabilité, Azumaya, étales finies, décomposition spectrale du centre | Théorie d'Azumaya absente ; récurrence sur le rang du centre et `Spec` | **5** | §3.4–§3.8 |
| **B** | Catégories non enregistrées en tant que `CategoryTheory` | `R-𝔭𝔢𝔩`, `R-𝔞𝔩𝔤*`, `R-𝔢𝔮`, `R-𝔐𝔬𝔯` et les foncteurs 𝔐, 𝔓 existent hors de `CategoryTheory` | **3** | §1.4.1 l. 305–340, §1.4.2, §1.4.4 l. 411–503 |
| **E** | Morita sur un produit de anneaux `R × S` | L'instance `instRing` existe (`Mathlib/Algebra/Ring/Prod.lean`) mais pas l'équivalence de Morita produit | **2** | §3.1, §3.2 |
| **C** | ~~`eMe` n'est pas un sous-anneau de `M`~~ **(résolu)** | Obstacle **levé** : `IsIdempotentElem.Corner` fournit l'anneau-coin `Pierce.corner e he` (type `Ring`, unité `e`) sans passer par `Subring` ; `Corner.lean` établit l'injectivité **et la surjectivité** (via `g(x) = Σᵢ mᵢ·x·μᵢ`, avec `e * g(z) * e = z`) de `Z(M) → Z(eMe)`. | **0** | §2.1 (passé à ✅) |
| **D** | Tenseur de deux données d'équivalence | Nécessite le produit tensoriel de deux bimodules | **1** | §3.3 |
| **F** | Changement de base `S ⊗ M` | `Algebra.TensorProduct` existe, pas l'équivalence de Morita sous changement de base | **1** | §2.4.2 |

**Lecture.** Un seul foyer (**A**) explique 12 points sur 24 ; en y ajoutant les dépendances en chaîne
(§2.2 ⇒ §2.3 et §2.4.1, §2.4.1 ⇒ §3.7), il en conditionne ~17. Le foyer **C** (§2.1), seul
complètement autonome (obstacle *algébrique* local : choix de l'unité de `eMe`), est **entièrement
résolu** : `IsIdempotentElem.Corner` (`Corner.lean`) fait de `eMe` un anneau d'unité `e`, l'injectivité
et la surjectivité de `Z(M) → Z(eMe)` sont démontrées (`Corner.lean`), et `CenterEquiv.lean` assemble
le tout en l'isomorphisme `centerCornerEquiv : Z(M) ≃+* Z(eMe)` (pont `IsFull` → somme `Finset`
via `exists_finset_decomp`).

**Piste de travail.** `Mathlib/RingTheory/Morita/Matrix.lean` fournit `moritaEquivalenceMatrix`,
`ModuleCat.toMatrixModCat` et `MatrixModCat.toModuleCat`, qui correspondent exactement à `MoritaAlg`
et aux bimodules `P`, `Q`. Ce serait le pont naturel pour relier `MoritaAlg` à `MoritaEquivalence`
plutôt que de tout redéfinir.