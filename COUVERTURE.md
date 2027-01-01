# Tableau de couverture de `Morita_gauche.tex`

Correspondance entre les résultats du document `Moritaéquivalence/Morita_gauche.tex` (856 lignes) et la
formalisation Lean 4 / Mathlib `v4.37.0-rc2` du dépôt.

Le **théorème d'Eilenberg–Watts** (cas covariant), pris dans `Moritaéquivalence/eilenberg_watts_compte_rendu.tex`
(270 lignes), fait l'objet d'une section dédiée en fin de fichier.

**Légende.** ✅ formalisé · 🟡 partiellement formalisé · ❌ non formalisé (obstacle indiqué).

Les références « l. N » sont des numéros de ligne de `Moritaéquivalence/Morita_gauche.tex`. Les fichiers concernés sont
`Moritaéquivalence/Basic.lean`, `RFoncteur.lean`, `Centres.lean`, `MoritaAlgebra.lean`,
`Pierce.lean`, `PierceSurj.lean`, `Corner.lean`, `CenterEquiv.lean`, `Pointed.lean`,
`Category.lean`, `CatEquiv.lean`, `Converse.lean`, `Foncteurs.lean`, `Morita144.lean`, `ABRbimodule.lean`,
`BalancedTensorProduct.lean`, `RectTensorProduct.lean`, `Bimodulescategory.lean`,
`TensorAssociativity.lean`, `Trivialtensor.lean`, `ProjectiveSeparableAlgebra.lean`,
`ProjectiveModule.lean`, `InvertibleBimodule.lean`, `UnilateralTensorProduct.lean`,
`EilenbergWatts.lean` et `FiveLemma.lean`.

---

## §1.1–§1.3 — Équivalences de catégories et données d'équivalence

| § | Lignes | Résultat du document | Statut | Formalisation | Obstacle |
|---|---|---|---|---|---|
| 1.1 | l. 5–9 | Définitions : `R`-foncteur, `R`-équivalence de catégories | ✅ | `IsRFoncteur R F` (`RFoncteur.lean`), `isRFoncteur_id`, `isRFoncteur_comp`, `isRFoncteur_iff_map_id` (sous l'hypothèse `[F.Additive]`), `morita_iff_exists_REquivalence`, `isRFoncteur_of_morita`, `isRFoncteur_inverse_of_morita` | `IsRFoncteur R F` est défini par `F.Additive ∧ CategoryTheory.Functor.Linear R F` ; `R`-équivalence = `MoritaEquivalence R A B`. La `R`-structure de `ModuleCat A` est une instance **`scoped`** (`ModuleCat/Basic.lean`, `instLinear`) : sans `open scoped ModuleCat.Algebra`, la résolution d'instances échoue et `Functor.Linear R F` n'est pas énonçable. |
| 1.2 | l. 11–15 | Définition : `A` et `B` `R`-Morita-équivalentes, notation `A ⊩[R] B` | ✅ | notation `A ⊩[R] B`, `morita_refl`, `morita_symm`, `morita_trans`, `morita_of_algEquiv` | — (s'appuie sur `IsMoritaEquivalent` de `Mathlib.RingTheory.Morita.Basic`) |
| 1.3 | l. 17–37 | Définition : donnée de pré-équivalence `(A,B,P,Q,f,g)`, bimodules `A-B/R` et `B-A/R`, règles d'associativité `(p·q)·p' = p(q·p')` et `(q·p)·q' = q(p·q')` ; donnée d'équivalence si `f` et `g` sont des isomorphismes | ✅ | `PreEquivalenceData` (`f`, `g`, `f_add`, `f_add_right`, `g_add`, `g_add_right`, `f_smul_left`, `f_smul_right`, `f_balanced`, `g_smul_left`, `g_smul_right`, `g_balanced`, `assoc_left`, `assoc_right`) ; `IsEquivalenceData` (`f_surj`, `g_surj`) | Les tenseurs `P ⊗_B Q` et `Q ⊗_A P` sont remplacés par une écriture élément par élément `f p q` / `g q p`. Ce choix était imposé par l'absence d'un produit tensoriel balancé sur un anneau non commutatif dans Mathlib ; **`BalancedTensorProduct.lean` fournit désormais cette construction** (`P ⊗_B Q` comme quotient `(P ⊗[R] Q) ⧸ rel`, avec équilibrage `smul_tmul`, principe d'induction `induction_on`, **propriété universelle** `rel_le_ker`/`lift`/`lift_tmul`/`ext`, et structure `(A, A)`-bimodule `Bimodule R A A`), ce qui permettrait de réécrire `PreEquivalenceData` en langage tensoriel ; **`TensorAssociativity.lean` lève le dernier obstacle à cette réécriture**, en établissant l'associativité `(P ⊗_B Q) ⊗_A P ≃ P ⊗_B (Q ⊗_A P)` des produits itérés (avec naturalité en `P` et `Q`) ; **`Trivialtensor.lean` complète la chaîne** par les unités `A ⊗_A P ≃ P` et `P ⊗_B B ≃ P`, et **`Bimodulescategory.lean` fournit la catégorie `BimoduleCat R A B`** dans laquelle s'énoncent ces isomorphismes. |
| 1.3.1 | l. 39–86 | Théorème (BA 3.1) : `- ⊗_A P` et `- ⊗_B Q` sont des `R`-équivalences ; réciproque | ❌ | — | Théorie des catégories de modules et des foncteurs tensoriels. La chaîne tensorielle est désormais complète au niveau **élémentaire** (`BalancedTensorProduct.lean`, `RectTensorProduct.lean`, `TensorAssociativity.lean` : produit balancé, produit rectangulaire, associateur et naturalité) *et* au niveau **catégorique** (`Bimodulescategory.lean` : catégorie `BimoduleCat R A B` et morphismes `BimoduleHom` ; `Trivialtensor.lean` : foncteurs `leftTensorFunctor`/`rightTensorFunctor` et isomorphismes de foncteurs `leftUnitNatIso`/`rightUnitNatIso` vers l'identité). **Reste** la démonstration que ces foncteurs sont des *équivalences* de catégories (quasi-inverse, adjonction et triangles), qui est l'énoncé propre du théorème. |
| 1.3.2 | l. 88–117 | Théorème (BA 3.4) : si `f` est surjective alors `f` est un isomorphisme, `P`/`Q` sont générateurs et projectifs de type fini, isomorphismes `Hom` et `End` | ❌ | — | Théorie des modules projectifs de type fini et des foncteurs `Hom`/`End`. |
| 1.3.3 | l. 119–152 | Théorème (BA 3.5) : propriétés des données d'équivalence (bimodules inversibles, fidèlement projectifs, `Hom`, `End`) | 🟡 | **Bimodules inversibles fidèlement projectifs** (`InvertibleBimodule.lean`) : classe `IsInvertibleBimodule R A B P Q`, relations de dualité `exists_sum_phi_tmul_eq_one`/`exists_sum_psi_tmul_eq_one`, projectivité et type fini (`projective_left_finite`, `projective_right_finite`), idéal trace `traceIdeal` et générateur (`traceIdeal_eq_top_left`, `traceIdeal_eq_top_right`), **fidèle projectivité** (`IsFaithfullyProjectiveLeft`, `IsFaithfullyProjectiveRight`, `invertible_bimodule_faithfully_projective_left`, `invertible_bimodule_faithfully_projective_right`) | La formalisation porte la notion de bimodule inversible et son fidèle projectivité ; les isomorphismes `Hom`/`End` des données d'équivalence et le lien avec l'équivalence de catégories restent à faire. |
| 1.3.4 | l. 154–186 | Théorème (BA 4.4) : construction `A = End_B(P)`, `Q = Hom_B(P,B)`, `f_P`, `g_P` | ❌ | — | Idem 1.3.2. |
| 1.3.5 | l. 188–207 | Proposition : `f` surjective + `P` fidèlement projectif ⇒ donnée d'équivalence | ❌ | — | Idem 1.3.2. |
| 1.3.5 | l. 188–207 | Notion de « donnée d'équivalence » utilisée comme hypothèse des théorèmes 1.4.2 et 1.4.4 | 🟡 | `EquivalenceContext` (`Pointed.lean`) : `MoritaContext` + `f_surj` + `g_surj` (forme « somme finie » : `∀ a, ∃ l : List (P × Q), (l.map fun pq => f pq.1 pq.2).sum = a`) | La surjectivité remplace l'isomorphisme ; l'équivalence des deux notions passe par le théorème 1.3.2, non formalisé. |

---

## §1.4 — Les algèbres de Morita

| § | Lignes | Résultat du document | Statut | Formalisation | Obstacle |
|---|---|---|---|---|---|
| 1.4 | l. 209–251 | Ensemble `((a p; q b))` avec `a ∈ A`, `p ∈ P`, `q ∈ Q`, `b ∈ B`, addition composante à composante et produit « matriciel » `((a a' + p·q', a p' + p b'), (q a' + b q', q·p' + b b'))` | ✅ | `MoritaAlg R A B P Q d` (champs `aa`, `pp`, `qq`, `bb`), `MoritaAlg.mul`, instances `instAdd`, `instZero`, `instNeg`, `instOne`, `instMul` | — |
| 1.4.1 | l. 253–279 | **Proposition 1.4.1** : la donnée est une donnée de pré-équivalence **si et seulement si** l'ensemble muni de ces lois est une `R`-algèbre | ✅ | Direction « ⇒ » : `MoritaAlg.instAddCommGroup`, `instAddGroupWithOne`, `instRing` (avec `MoritaAlg.mul_assoc'`), `instSMul`, `instAlgebra` — l'associativité du produit est exactement `d.assoc_left` et `d.assoc_right`. Direction « ⇐ » : `Mat4.toPreEquivalenceData` (`Converse.lean`) : à partir de l'associativité du produit matriciel `Mat4.mulMat` (support `Mat4` sans donnée) et des lois de bilinéarité/balancement (`Mat4.BilinearData`), extrait les règles `Mat4.assoc_left_of_mul_assoc` et `Mat4.assoc_right_of_mul_assoc`. | La `R`-centralité des bimodules (`MoritaContext.central_P`/`central_Q`) reste une hypothèse du cadre du document : elle ne se déduit pas de l'associativité du produit. |
| 1.4.1 | l. 283–311 | Morphismes de données de pré-équivalence `ω = (ω_A, ω_B, ω_P, ω_Q)` et catégorie `R-𝔭𝔢𝔮` | ✅ | **Catégorie `R-𝔭𝔢𝔮`** (`Category.lean`) : `PreEqCat R` (objets = `MoritaContext`), `PreEqHom R S T` (quadruplets `wA`, `wB`, `wP`, `wQ` + relations de compatibilité `map_f`, `map_g`), instance `Category (PreEqCat R)` (`PreEqCat.instCategory`), lois `PreEqCat.id_hom`, `PreEqCat.comp_hom` (+ variantes `B`) ; relations bilinéaires dérivées `PreEqHom.map_apb`, `PreEqHom.map_bqa` ; extensionnalité `PreEqHom.ext` | La structure de catégorie est enregistrée **dans** `Category.lean` (nouveau fichier) ; les foncteurs 𝔐/𝔓 restent non formalisés (§1.4.2). |
| 1.4.1 | l. 313 | `R`-algèbre pointée `(A, e)`, morphisme pointé, catégorie `R-𝔞𝔩𝔤*` | ✅ | **Données** (`Pointed.lean`) : `PointedAlgebra` (champs `e`, `e_idem`), `PointedAlgebraHom` (champs `hom`, `map_e`), `PointedAlgebraHom.ext` ; **catégorie** (`Category.lean`) : `PointedAlgCat R` (objet = couple `(carrier, e)`), instance `Category (PointedAlgCat R)` (`PointedAlgCat.instCategory`), lois `PointedAlgCat.id_hom`, `PointedAlgCat.comp_hom`, ponts `toPointedAlgebra`/`ofPointedAlgebra` | — |
| 1.4.2 | l. 315–363 | **Théorème 1.4.2** : équivalence de catégories `R-𝔭𝔢𝔮 ≃ R-𝔞𝔩𝔤*` via les foncteurs `𝔐` (algèbre pointée) et `𝔓` (décomposition de Pierce) | 🟡 | **Objet `𝔐`** : `MoritaAlg.idem` (`e = (1 0; 0 0)`), `MoritaAlg.oneSubIdem`, `MoritaAlg.idem_idem`, `oneSubIdem_idem`, `one_sub_idem`. **Foncteur `𝔐`** (`Foncteurs.lean`) : `MoritaFunctor : PreEqCat R ⥤ PointedAlgCat R`, avec `MObj` (action sur les objets : `S ↦ (MoritaAlg d_S, e)`), `MMap` (action sur les morphismes : `(a p; q b) ↦ (ω_A a  ω_P p; ω_Q q  ω_B b)`) et les lois `map_id`/`map_comp` ; lemmes `wP_map_zero`/`wQ_map_zero`. **Décomposition de Pierce `𝔓`** : `Pierce.eAe`, `eA1e`, `A1eA`, `A1eA1`, `Pierce.decomposition`, `Pierce.oneSubE_idem`, règles de fermeture `Pierce.mul_eAe`, `mul_cross`, `mul_eA1e_A1eA` (`u`), `mul_A1eA_eA1e` (`v`), `mul_A1eA1` ; version matricielle `MoritaAlg.idem_mul_mul_idem`, `idem_mul_mul_oneSubIdem`, `oneSubIdem_mul_mul_idem`, `oneSubIdem_mul_mul_oneSubIdem`, `pierce_decomposition`, `pierce_sum`. **Objet `𝔓`** (`Foncteurs.lean`) : `piercePreEqCat : PreEqCat R` et `pierceData : MoritaContext R (corner e he) (corner f hf) ↥(eAf …) ↥(fAe …)`, généralisés à deux idempotents indépendants `e`, `f` ; composantes croisées `eAf`, `fAe` et instances de bimodules (`instModuleCornerP`, `instModuleCornerPBop`, `instModuleCornerAopQ`, `instModuleCornerBQ`, `instIsScalarTower*`, `instSMulCommClass*`). **Foncteur `𝔓`** (`Foncteurs.lean`) : `pierceObj T := piercePreEqCat T.e (1 - T.e)`, `cornerMapRingHom`, `eAfMap`, `fAeMap`, `PierceMap` et `PierceFunctor : PointedAlgCatStd R ⥤ PreEqCat R` avec `map_id`/`map_comp`. **Counit de l'adjonction `𝔐 ⊣ 𝔓`** (`Foncteurs.lean`) : `counitMap : 𝔐(𝔓(T)) → T` (`(a p; q b) ↦ a + p + q + b`), `counitInv : T → 𝔐(𝔓(T))` (`x ↦ (e·x·e, e·x·(1-e), (1-e)·x·e, (1-e)·x·(1-e))`) et l'isomorphisme `counit : 𝔐(𝔓(T)) ≅ T`, dont `hom_inv_id` repose sur les deux lemmes d'orthogonalité `pierce_mul_orthogonal` (le produit de deux pièces de Pierce orthogonales est nul) et `pierce_annihilate` (une pièce absorbée par un couple orthogonal est tuée). **Catégories cibles** (`Category.lean`) : `PreEqCat` et `PointedAlgCat` enregistrées en `CategoryTheory` (voir §1.4.1). | Les deux foncteurs `𝔐` (`MoritaFunctor`) et `𝔓` (`PierceFunctor`) sont **entièrement formalisés**, ainsi que le **counit** `ε_T : 𝔐(𝔓(T)) ≅ T` (décomposition de Pierce, sans `sorry`). **Manquent** l'unité `η_S : S ≅ 𝔓(𝔐(S))`, les triangles d'isomorphisme et l'équivalence `moritaEquivalence` : l'unité exige la reconstruction de la donnée d'équivalence, donc la théorie des bimodules projectifs de type fini du théorème 1.3.2. |
| 1.4.3 | l. 365–375 | **Définition 1.4.3** : algèbre de Morita = algèbre pointée `(A,e)` telle que `AeA = A(1-e)A = A` ; sous-catégories `R-𝔐𝔬𝔯` et `R-𝔢𝔮` | ✅ | `IsMoritaAlgebra R A e := Pierce.IsFull e ∧ Pierce.IsFull (1 - e)`, avec `Pierce.IsFull e : (1:M) ∈ AddSubmonoid.closure {x \| ∃ a b, x = a * e * b}` ; constructeurs `Pierce.IsFull.of_two`, `IsFull.of_sum`, `IsFull.of_list`, `IsFull.exists_list` | `Ideal.span {e}` est un idéal **à gauche** en Mathlib pour un anneau non commutatif ; `IsFull` utilise donc `AddSubmonoid.closure`, qui encode exactement l'idéal **bilatère** `AeA`. |
| 1.4.4 | l. 377–469 | **Théorème 1.4.4** : équivalence de catégories `R-𝔢𝔮 ≃ R-𝔐𝔬𝔯` | 🟡 | **Direction « donnée d'équivalence ⇒ algèbre de Morita »** : `moritaAlg_isMoritaAlgebra` (`Pointed.lean`), combinant `MoritaAlg.idem_isFull_of_g_surj` (`AeA = A` via la surjectivité de `g`) et `MoritaAlg.oneSubIdem_isFull_of_f_surj` (`A(1-e)A = A` via la surjectivité de `f`). **Direction « algèbre de Morita ⇒ donnée d'équivalence » (phase 1, `Morita144.lean`)** : `pierceObj_isEqData` — si `T` est une algèbre pointée avec `IsFull T.e` et `IsFull (1 - T.e)` (`IsMoritaAlgebra R T.carrier T.e`), alors `pierceObj T` satisfait `eqDataObjProp R` : c'est un objet de `EqSubcat R = R-𝔢𝔮`, les produits croisés `f` et `g` de la donnée de Pierce étant surjectifs au sens « somme finie de produits ». La preuve transporte les surjectivités `Pierce.surj_u`/`Pierce.surj_v` (`PierceSurj.lean`, formulées dans `M`) vers les coins `eAf`/`fAe` de `pierceObj T` via une conversion auxiliaire par induction sur les listes. **Unité `η_S` (`CatEquiv.lean`)** : le morphisme `unitHom : S ⟶ 𝔓(𝔐(S))` est construit ; ses composantes `unitA`/`unitB`/`unitP`/`unitQ` envoient `A`, `B`, `P`, `Q` dans les coins `corner(eS)`, `corner(1-eS)`, `eAf`, `fAe` de la décomposition de Pierce de `MoritaAlg(d_S)` (identités `idem_mul_mul_idem`/`oneSubIdem_mul_mul_oneSubIdem`). **Inverse de l'unité (`CatEquiv.lean`)** : le morphisme `unitInv : 𝔓(𝔐(S)) ⟶ S` est construit ; ses composantes `unitInvA`/`unitInvB` (homomorphismes d'anneaux lisant les coins `aa`/`bb` de `MoritaAlg(d_S)`) et `unitInvP`/`unitInvQ` (projections `pp`/`qq`) relisent les quatre composantes de Pierce. **Catégories cibles** (`Category.lean`) : `MoritaAlgSubcat` (`R-𝔐𝔬𝔯`) et `EqSubcat` (`R-𝔢𝔮`) enregistrées comme sous-catégories pleines de `CategoryTheory`. | **Manquent** pour l'équivalence complète `R-𝔢𝔮 ≃ R-𝔐𝔬𝔯` : l'assemblage des deux morphismes `unitHom : S ⟶ 𝔓(𝔐(S))` et `unitInv : 𝔓(𝔐(S)) ⟶ S` (tous deux construits, `CatEquiv.lean`) en un isomorphisme `η_S : S ≅ 𝔓(𝔐(S))`, la naturalité (paquet `NatIso`) et les triangles d'adjonction ; `Equivalence.mk` requiert `𝟭 ≅ 𝔐⋙𝔓` et `𝔓⋙𝔐 ≅ 𝟭`. La surjectivité de `u` et `v` est formalisée (`Pierce.surj_u`, `Pierce.surj_v`, `Pierce.morita_isEquivalenceData` dans `PierceSurj.lean`) et son transport vers `eqDataObjProp` est fait par `pierceObj_isEqData` (`Morita144.lean`) ; mais la conclusion « `u` et `v` sont des isomorphismes » (théorème 1.3.2) et la reconstruction complète de la donnée d'équivalence exigent la théorie des bimodules projectifs de type fini. |
| 1.4.4 | l. 437–465 | Lemme de la preuve : `Me` est un `M`-module à gauche projectif de type fini et **fidèle** | ❌ | — | Nécessite la fidélité/fidèlement projectif et les isomorphismes de bimodules du théorème 1.3.3. |

---

## §1.5 — Morita-équivalence et algèbres de Morita

| § | Lignes | Résultat du document | Statut | Formalisation | Obstacle |
|---|---|---|---|---|---|
| 1.5.1 | l. 475–518 | **Théorème 1.5.1** : les foncteurs `eM ⊗_M -` et `(1-e)Me ⊗_{eMe} -` sont des équivalences de catégories | ❌ | — | Catégories de modules et foncteurs tensoriels. |
| 1.5.2 | l. 520–547 | Théorème de description : `A-Mod ≃ B-Mod` **si et seulement si** il existe une algèbre de Morita `(M,e)` et des isomorphismes `A ≃ eMe`, `B ≃ (1-e)M(1-e)` | ❌ | — | Idem 1.5.1. |

---

## §2 — Relation entre les centres de deux algèbres Morita-équivalentes

| § | Lignes | Résultat du document | Statut | Formalisation | Obstacle |
|---|---|---|---|---|---|
| 2.1 | l. 551–601 | **Proposition 2.1.1** : le centre de `M` est isomorphe au centre de `eMe` | ✅ | **Anneau-coin `eMe`** (`Corner.lean`) : `Pierce.corner e he` (via `IsIdempotentElem.Corner`, unité `e`), instance `Ring`, coercitions `corner.coe_one/add/mul/neg/zero`, `corner.e_mul_e`, `cornerEquiv : corner e he ≃ {x // Pierce.eAe e x}` ; **structure d'algèbre** `cornerAlgMap`/`cornerAlgebra` (instance `Algebra R (corner e he)`) ; **actions des coins de Pierce** (`ModuleActions`) : `instSMulCornerA`, `instSMulCornerAOp`, `instSMulCornerOneSubEA`, `instSMulCornerOneSubEAOp` et instances `SMulCommClass` ; **injectivité** `centerMap_injective` ; **surjectivité via `g(x) = Σᵢ mᵢ·x·μᵢ`** (`Corner.lean`) : `centerMap_mem_center`, `centerMap_e_mul_e` (`e * g(z) * e = z`), `corner_centerMap`. **Isomorphisme `Z(M) ≃+* Z(eMe)` pour `e` plein** (`CenterEquiv.lean`) : `centerCornerEquiv` (`Pierce.IsFull e`), via `f : Z(M) → Z(eMe)`, `c ↦ e*c` (`mem_corner_of_center`, `mem_corner_of_center_central`) et `g : Z(eMe) → Z(M)`, `z ↦ Σᵢ mᵢ*z*μᵢ` (`corner_cen`, `corner_centerMap`), inverses `hleft`/`hright` et homomorphisme `hmul`/`hadd`, assemblés en `RingEquiv.mk`. | — (pont `IsFull` → somme `Finset` via `hfull.exists_finset_decomp`). |
| 2.2 | l. 603–634 | **Théorème 2.2.1** : isomorphisme **canonique** `Φ : Z(A) ≃ Z(B)` caractérisé par `a·p = p·Φ(a)` et `q·a = Φ(a)·q` | ❌ | — | Dépend de 2.1.1 et de la fidélité de `P` (théorème 1.3.3). |
| 2.3 | l. 636–651 | **Corollaire 2.3.1** : deux `R`-algèbres commutatives Morita-équivalentes sont `R`-isomorphes | 🟡 | Sens « isomorphe ⇒ Morita-équivalent » : `morita_of_algEquiv` (`Basic.lean`). Brique « `Z(A) = A` » : `algebra_center_eq_top_iff`, `algebra_center_eq_top`, `algebra_center_eq_top_of_mul_comm` (`Centres.lean`). | Sens réciproque : dépend du corollaire 2.2.1. |
| 2.4.1 | l. 655–672 | **Théorème 2.4.1** : `A` et `B` Morita-équivalentes **si et seulement si** `A` et `Φ*B` sont `Z(A)`-Morita-équivalentes | ❌ | — | Nécessite l'isomorphisme canonique `Φ` (2.2.1) et les bimodules tordus `P_Φ`, `Φ Q`. |
| 2.4.2 | l. 674–680 | **Théorème 2.4.2** (changement de base) : `S ⊗ A` et `S ⊗ B` sont `S`-Morita-équivalentes | ❌ | — | Nécessite `S ⊗ M` comme algèbre de Morita ; Mathlib a `Algebra.TensorProduct` mais pas l'équivalence de Morita sous changement de base. |

---

## §3 — Produits cartésien et tensoriel

| § | Lignes | Résultat du document | Statut | Formalisation | Obstacle |
|---|---|---|---|---|---|
| 3.1 | l. 684–696 | **Proposition 3.1.1** : `A Morita_S B` et `C Morita_T D` si et seulement si `A × C Morita_{S×T} B × D` | ❌ | — | Mathlib fournit l'instance `instRing` sur `R × S` (`Mathlib/Algebra/Ring/Prod.lean`), mais pas l'équivalence de Morita sur un produit de anneaux. |
| 3.2 | l. 698–706 | **Corollaire 3.2.1** : `A Morita_R C` et `B Morita_R D` ⇒ `A × B Morita_R C × D` | ❌ | — | Idem 3.1.1. |
| 3.3 | l. 708–714 | **Proposition 3.3.1** : `A ⊗ B Morita_R C ⊗ D` | ❌ | — | Nécessite le tenseur de deux données d'équivalence. |
| 3.4 | l. 716–813 | **Théorème de simplification** : `A × B Morita_R A × C` ⇒ `B Morita_R C` (centres projectifs de type fini) | ❌ | — | Récurrence sur le rang du centre et décomposition spectrale de `R` (`Spec`, idempotents). |
| 3.5 | l. 815–828 | Corollaire : simplification pour les algèbres séparables projectives | ❌ | — | Dépend de 3.4 et de la séparabilité (non formalisée). |
| 3.6 | l. 830–837 | Corollaire : simplification pour les algèbres étales finies | ❌ | — | Dépend de 2.3.1. |
| 3.7 | l. 839–847 | Proposition : Morita-équivalence et idempotent central | ❌ | — | Dépend de 2.2.1 et 2.4.1. |
| 3.8 | l. 849–856 | Proposition : transport de la séparable-projectivité | ❌ | — | Dépend de la théorie d'Azumaya (non formalisée). |

---
## Compte-rendu Eilenberg–Watts — `eilenberg_watts_compte_rendu.tex`

Correspondance avec le **théorème d'Eilenberg–Watts (cas covariant)**. Les références « l. N » sont des
numéros de ligne de `Moritaéquivalence/eilenberg_watts_compte_rendu.tex`. Les fichiers concernés sont
`UnilateralTensorProduct.lean`, `EilenbergWatts.lean` et `FiveLemma.lean`.

> **Énoncé (l. 160–167).** Soient `A` et `B` deux `R`-algèbres et `F : A𝐌𝐨𝐝 → B𝐌𝐨𝐝` un `R`-foncteur
> covariant. Les assertions suivantes sont équivalentes : **(1)** il existe un `(B,A)/R`-bimodule `P`
> tel que `F` soit naturellement isomorphe à `P ⊗_A -` ; **(2)** `F` est exact à droite et commute aux
> sommes directes quelconques. De plus on peut prendre `P = F(A)` muni de la structure de la
> Proposition 2.1, et l'isomorphisme naturel canonique est `Φ : F(A) ⊗_A - ≃ F`.

| § | Lignes | Résultat du document | Statut | Formalisation | Obstacle |
|---|---|---|---|---|---|
| 1 | l. 46–76 | Cadre : `R`-foncteur covariant, dont les composantes `Hom_A(M,N) → Hom_B(F M, F N)` sont additives **et** `R`-linéaires | ✅ | La condition est capturée par `IsRFoncteur R F := F.Additive ∧ Functor.Linear R F` (`RFoncteur.lean`), et apparaît dans les énoncés de `EilenbergWatts.lean` sous la forme explicite des deux hypothèses `[Functor.Linear R F]` (compatibilité scalaire) et `[Functor.Additive F]` (additivité), visibles dans `eilenbergWatts_iff`, `eilenbergWatts_canonical`, `ΦNatIso`, `ΦNatTrans_isIso`, `Φ_isIso`. `isRFoncteur_tensoringP` fournit les deux composantes pour `tensoringP` | — (Mathlib **ventile** la condition du document en deux classes indépendantes, `Functor.Linear` = moitié scalaire et `Functor.Additive` = moitié additive ; leur conjonction est explicitement requise dans les théorèmes. L'additivité est indispensable à l'étape 2 : `ρ_{a+a'} = ρ_a + ρ_{a'}` ⇒ `F(ρ_{a+a'}) = F(ρ_a) + F(ρ_{a'})`). |
| 2 | l. 77–156 | **Proposition 2.1** : pour tout `R`-foncteur covariant `F`, `F(A)` est naturellement muni d'une structure de `(B,A)/R`-bimodule | ✅ | `EilenbergWatts.lean` : `rightMul A a : A →ₗ[A] A` (multiplication à droite `ρ_a`, l. 92 du `.tex`) avec `rightMul_one`, `rightMul_zero`, `rightMul_add`, `rightMul_comp` ; action `rightAction y a := F.map (ModuleCat.ofHom (rightMul A a)) y` (l. 104) avec `rightAction_add_y`, `rightAction_add_a`, `rightAction_one`, `rightAction_zero`, `rightAction_mul`, `rightAction_smul`, `rightAction_algebraMap` ; instances `instModuleOppRight` (`Aᵐᵒᵖ`-module à gauche), `instSMulCommClassRight`, `instIsScalarTowerOppRight` ; conclusion `prop2_1_rightAction : Bimodule R B A ↥(F.obj (ModuleCat.of A A))`. Application au tenseur : `isRFoncteur_tensoringP`, `prop2_1_tensoringP` | — (les quatre paragraphes du `.tex` — l. 86, 89, 131, 138 — correspondent chacun à une instance Lean) |
| 3 | l. 160–167 | **Théorème d'Eilenberg–Watts** : équivalence (1) ⟺ (2), avec `P = F(A)` et `Φ : F(A) ⊗_A - ≃ F` | ✅ | `EilenbergWatts.lean` : `TensorRepresentation`, `preservesArbitraryCoproducts_of_natIso`, `isRightExact_of_natIso`, `eilenbergWatts_iff`, `eilenbergWatts_canonical`, avec les hypothèses explicites `[Functor.Linear R F]` et `[Functor.Additive F]` (les deux composantes du `R`-foncteur dans Mathlib) ; cas canonique `ΦNatTrans_isIso`, `ΦNatIso` | — |
| 3 | l. 164 | Énoncé de l'hypothèse **(2)** : `F` exact à droite et commutant aux sommes directes quelconques | ✅ | `EilenbergWatts.lean`, section `HypothesesEW` : `PreservesArbitraryCoproducts F := ∀ ι, PreservesColimitsOfShape (Discrete ι) F` (1ʳᵉ moitié) et `abbrev IsRightExact F := PreservesFiniteColimits F` (2ᵉ moitié) | Mathlib ne fournit de préservation que pour les colimites finies ou pour une forme fixée : d'où le prédicat *ad hoc* `PreservesArbitraryCoproducts`. Le choix `PreservesFiniteColimits` suit la convention de Mathlib (un foncteur **additif** préserve déjà les sommes finies par `map_sum`, donc « préserve les colimites finies » ⟺ « préserve les cokernels » = exactitude à droite). |
| 3 | l. 170–174 | Sens (1) ⟹ (2) : `P ⊗_A -` est exact à droite et commute aux sommes directes | ✅ | L'adjonction est démontrée (`tensoringP_adj_homB`), donc `tensoringP R B A P` est adjoint à gauche et préserve toutes les colimites ; `tensoringP_preserves_coproducts` et `tensoringP_rightExact` en déduisent les deux moitiés de (2) ; le transport le long de `e : F ≅ tensoringP R B A P` est `preservesArbitraryCoproducts_of_natIso` / `isRightExact_of_natIso` (via `preservesColimitsOfShape_of_natIso` et `preservesFiniteColimits_of_natIso`) | — |
| 3 | l. 172 | Adjonction tenseur–Hom `Hom_B(P ⊗_A M, N) ≅ Hom_A(M, Hom_B(P, N))` | ✅ | `EilenbergWatts.lean`, section `AdjonctionTensorHom` : `instModuleA_linearMap` (action à gauche de `A` sur `Hom_B(P,N)` héritée de l'action à droite de `A` sur `P`), `homBFunctor : ModuleCat B ⥤ ModuleCat A`, `tensorHomEquiv`, et l'adjonction `tensoringP_adj_homB : tensoringP R B A P ⊣ homBFunctor` | `MulOpposite.op` est un anti-morphisme (`op a * op b = op (b * a)`), ce qui donne bien une action à *gauche* ; la `B`-linéarité exige `SMulCommClass B Aᵐᵒᵖ P`, fournie par `Bimodule R B A P`. |
| 3 | l. 180–214 | **Étape 1** : construction de `Φ_M : F(A) ⊗_A M → F(M)`, `y ⊗ m ↦ F(λ_m)(y)` | ✅ | `EilenbergWatts.lean`, section `TransformationNaturelle` : `lambdaMLinear` / `lambdaM` (`λ_m : A →ₗ[A] M`, `x ↦ x • m`) avec `lambdaMLinear_add`, `lambdaMLinear_smul` ; application `ΦtildeRaw` (`R`-bilinéaire en `(y, m)`) ; équilibrage `ΦtildeRaw_balanced` (via `lambdaMLinear_comp_rightMul` : `λ_m ∘ ρ_a = λ_{am}`) ; factorisation `Φtilde` par la propriété universelle du tenseur balancé ; `Φtilde_tmul` (valeur sur les tenseurs) ; `Φtilde_map_smul` et `ΦBLinear` (`B`-linéarité à gauche) | — |
| 3 | l. 216–232 | **Étape 2** : naturalité de `Φ` (`f ∘ λ_m = λ_{f(m)}` ⇒ carré commutatif) | ✅ | `Φtilde_nat` (via `comp_lambdaMLinear`) puis la transformation naturelle `ΦNatTrans : tensoringP R B A ↥(F.obj (ModuleCat.of A A)) ⟶ F` | — |
| 3 | l. 238–242 | **Étape 3.a** : `Φ_A(y ⊗ 1_A) = y`, donc `Φ_A` est un isomorphisme | ✅ | `EilenbergWatts.lean`, section `Etape3a` : `unitModule`/`unitOne`/`toA`/`fromA` et `instIsScalarTowerSelf` (contournement : Mathlib ne déclare pas `IsScalarTower R A A` comme instance globale) ; `ΦtildeA_tmul`, `ΦtildeA_tmul_one` ; réciproque `ψA` avec `ΦtildeA_comp_ψA` et `ψA_comp_ΦtildeA` ; `ΦA_bijective` ; en formulation catégorique `ΦA_isIso : IsIso ((ΦNatTrans …).app (ModuleCat.of A A))` (réciproque explicite `ψAaux (unitModule A) unitOne`, `ModuleCat.hom_ext`, `LinearMap.ext`) | — |
| 3 | l. 244–251 | **Étape 3.b** : `Φ_{A^(I)}` est un isomorphisme pour tout module libre `A^(I) = ⨁_{i ∈ I} A` (carré naturel des coproduits) | ✅ | `EilenbergWatts.lean` : `freeDiagram` (diagramme constant `Discrete I → ModuleCat A` en `{}_A A`), `freeDiagram_obj`, `freeNatTrans`, `freeNatTrans_app`, et le théorème **`Φ_isIso_free (I) (hFcop : PreservesArbitraryCoproducts F) : IsIso ((ΦNatTrans …).app (colimit (freeDiagram I)))`** | Seul l'hypothèse **(2)** (`PreservesArbitraryCoproducts F`) est utilisée, pour la colonne droite du carré ; le côté tensoriel vient de l'adjonction (`tensoringP_adj_homB.leftAdjoint_preservesColimits`). La commutativité `hsq` repose sur `ι_preservesColimitIso_inv` + `ι_colimMap` + la naturalité de `ΦNatTrans`, puis `hmain` (conjugaison) et `infer_instance`. |
| 3 | l. 253–264 | **Étape 3.c** : cas général `M` via une présentation `A^(J) → A^(I) → M → 0` et le lemme des cinq | ✅ | `EilenbergWatts.lean`, section `Etape3c` : présentation libre arbitraire par `freeCocone`, `freeMap`, `freePresentationMap`, `kernelFreeMap`, `freePresentationRel`, `freePresentation_cokernel` ; puis `Φ_isIso` construit l'inverse de `Φ_M` par la propriété universelle du conoyau (préservation des cokernels par `F` et `tensoringP` via `CokernelCofork.mapIsColimit`) et l'annule par les épimorphismes `F(p)` / `T(p)` | — (la preuve Lean remplace le lemme des cinq du `.tex` par une preuve directe par conoyau ; `FiveLemma.lean` reste disponible mais n'est plus importé par `EilenbergWatts.lean`) |
| 3 | l. 166 | Isomorphisme naturel **canonique** `Φ : F(A) ⊗_A - ≃ F` | ✅ | `ΦNatTrans_isIso : IsIso (ΦNatTrans …)` et `ΦNatIso : tensoringP R B A ↥(F.obj (ModuleCat.of A A)) ≅ F` | — |

### Lemme des cinq (`FiveLemma.lean`)

| Résultat | Statement |
|---|---|
| `fiveLemma` | Version **unbundled** : deux suites de morphismes `A`-linéaires `M₁ →⋯→ M₅` et `N₁ →⋯→ N₅`, cinq carrés commutants, trois exactitudes ; si `i₁` est surjectif, `i₂` et `i₄` bijectifs et `i₅` injectif, alors `i₃` est bijectif |
| `fiveLemma_moduleCat` | Version **catégorique** dans `ModuleCat A` : pour deux diagrammes `ComposableArrows (ModuleCat A) 4` exacts `R₁`, `R₂` reliés par `φ`, si `app' φ 0` est épimorphe, `app' φ 1` et `app' φ 3` des isomorphismes et `app' φ 4` monomorphe, alors `app' φ 2` est un isomorphisme |

`FiveLemma.lean` n'importe que du Mathlib (`Mathlib.Algebra.FiveLemma`,
`Mathlib.Algebra.Category.ModuleCat.Abelian`, `Mathlib.CategoryTheory.Abelian.DiagramLemmas.Four`) :
il n'y a **aucune circularité** avec `EilenbergWatts.lean`, qui peut l'importer librement.

## Bilan

| Chapitre | Résultats | ✅ | 🟡 | ❌ |
|---|---|---|---|---|
| §1.1–§1.3 | 9 | 3 | 2 | 4 |
| §1.4 | 8 | 5 | 2 | 1 |
| §1.5 | 2 | 0 | 0 | 2 |
| §2 | 5 | 1 | 1 | 3 |
| §3 | 8 | 0 | 0 | 8 |
| *Sous-total `Morita_gauche.tex`* | *32* | *9* | *5* | *18* |
| E–W (`eilenberg_watts_compte_rendu.tex`) | 12 | 12 | 0 | 0 |
| **Total** | **44** | **21** | **5** | **18** |

**Axiômes.** Aucun `sorry`, `admit` ou `native_decide` dans le dépôt. Les théorèmes nouveaux de
`Pointed.lean` (`MoritaAlg.idem_isFull_of_g_surj`, `MoritaAlg.oneSubIdem_isFull_of_f_surj`,
`moritaAlg_isMoritaAlgebra`) n'utilisent que `propext` et `Quot.sound` ; ceux de `Corner.lean`
(`centerMap_mem_center`, `centerMap_e_mul_e`, `corner_centerMap`) n'utilisent que `propext`,
`Classical.choice` et `Quot.sound` ; `Pierce.centerCornerEquiv` (`CenterEquiv.lean`) n'utilise que
`propext`, `Classical.choice` et `Quot.sound` ; le counit `MoritaEq.counit` et ses deux composants
`MoritaEq.counitMap`/`MoritaEq.counitInv` (`Foncteurs.lean`) n'utilisent que `propext` et
`Quot.sound` ; `MoritaEq.pierceObj_isEqData` (`Morita144.lean`) n'utilise que `propext`,
`Classical.choice` et `Quot.sound` ; l'unité `MoritaEq.unitHom` et son inverse
`MoritaEq.unitInv` (`CatEquiv.lean`), avec leurs composantes `unitA`/`unitB`/`unitP`/`unitQ` et
`unitInvA`/`unitInvB`/`unitInvP`/`unitInvQ`, n'utilisent que `propext` et `Quot.sound` ; les
constructions et théorèmes de `BalancedTensorProduct.lean` (`lift`, `lift_tmul`, `ext`,
`induction_on`, `smul_tmul`, `smul_tmul_left`, `smul_tmul_right`, `rel_le_ker`) n'utilisent que `propext`, `Classical.choice` et
`Quot.sound` (`lift` étant non calculable, via `Submodule.liftQ`) ; les théorèmes de
`RectTensorProduct.lean` (`rect_smul_tmul_left`, `rect_smul_tmul_right` et l'instance
`Bimodule R L Rt`) et de `TensorAssociativity.lean` (`assoc`, `assocInv`, `assoc_assocInv`,
`assocInv_assoc`, `assocEquiv`, `assoc_bimoduleEquiv`, `assocSymmEquiv`, `assocSymm`,
`assoc_natural`, `assoc_natural_pointwise`) n'utilisent que `propext`, `Classical.choice` et
`Quot.sound` ; les déclarations de `Bimodulescategory.lean` (`BimoduleEquiv.toIso`,
`BimoduleCat.instCategory`, `BimoduleHom.comp`, `BimoduleHom.ext`) n'utilisent que `propext` et
`Quot.sound`, et celles de `Trivialtensor.lean` (`instBimoduleSelf`, `leftUnit`, `rightUnit`,
`eq_one_tmul_leftUnit`, `eq_pTmul_one_rightUnit`, `leftUnit_injective`, `leftUnitEquiv`,
`rightUnitEquiv`, `leftUnit_bimoduleEquiv`, `rightUnit_bimoduleEquiv`, `leftUnit_natural`,
`rightUnit_natural`, `leftTensorFunctor`, `leftUnitNatIso`, `rightTensorFunctor`,
`rightUnitNatIso`) n'utilisent que `propext`, `Classical.choice` et `Quot.sound` ; les théorèmes de
`InvertibleBimodule.lean` (`exists_sum_phi_tmul_eq_one`, `exists_sum_psi_tmul_eq_one`,
`projective_left_finite`, `projective_right_finite`, `traceIdeal_eq_top_left`,
`traceIdeal_eq_top_right`, `invertible_bimodule_faithfully_projective_left`,
`invertible_bimodule_faithfully_projective_right`) n'utilisent que `propext`, `Classical.choice` et
`Quot.sound` ; et enfin `fiveLemma` et `fiveLemma_moduleCat` (`FiveLemma.lean`), `tensoringP_linear`
et `tensoringP_additive` (`UnilateralTensorProduct.lean`) n'utilisent que `propext`,
`Classical.choice` et `Quot.sound`.

**Obstacle transversal.** Les 18 résultats non formalisés et les 5 partiellement couverts partagent la
même racine : ils énoncent des **équivalences de catégories de modules**. La formalisation de `A-Mod`
comme catégorie abélienne, des foncteurs tensoriels `P ⊗_A -` et de la `R`-linéarité des `Hom` dépasse
la portée de ce dépôt, qui se concentre sur le **cœur algébrique** : données d'équivalence
(`Basic.lean`), algèbre de Morita (`MoritaAlgebra.lean`), décomposition de Pierce (`Pierce.lean`,
`PierceSurj.lean`), `R`-foncteurs (`RFoncteur.lean`), centres (`Centres.lean`), l'anneau-coin
(`Corner.lean`), l'isomorphisme des centres (`CenterEquiv.lean`), algèbres pointées pleines
(`Pointed.lean`) et les catégories `R-𝔭𝔢𝔮`/`R-𝔞𝔩𝔤*` (`Category.lean`), ainsi que les deux
foncteurs `𝔐` (`MoritaFunctor`) et `𝔓` (`PierceFunctor`), l'objet `𝔓` de la décomposition de Pierce
et le counit `ε_T : 𝔐(𝔓(T)) ≅ T` (`Foncteurs.lean`), ainsi que la direction « algèbre de Morita ⇒
donnée d'équivalence » du théorème 1.4.4 au niveau des objets (`pierceObj_isEqData`, `Morita144.lean`).

**Évolution en cours.** Plusieurs briques et une **formalisation complète** ouvrent la voie au traitement de
cet obstacle :
`ABRbimodule.lean` (classe `Bimodule R A B M` et algèbre d'endomorphismes `A ⊗[R] Bᵐᵒᵖ → End R M`),
`BalancedTensorProduct.lean` (produit tensoriel balancé `P ⊗[B] Q` d'un `(A, B)`-bimodule `P` et d'un `(B, A)`-bimodule `Q` sur deux algèbres non commutatives `A` et `B`, muni de la propriété universelle `lift`/`lift_tmul`/`ext` et d'une structure `(A, A)`-bimodule),
`RectTensorProduct.lean` (action à gauche de `L` et à droite de `Rt` sur `X ⊗_M Y`, avec instance `Bimodule R L Rt`),
`TensorAssociativity.lean` (associateur `(P ⊗_B Q) ⊗_A P ≃ P ⊗_B (Q ⊗_A P)` comme isomorphisme de `(A, B)`-bimodules, avec symétrie des rôles et naturalité en `P` et `Q`),
`Bimodulescategory.lean` (catégorie `BimoduleCat R A B` des `(A, B)`-bimodules, morphismes `BimoduleHom` et structure `BimoduleEquiv`),
`Trivialtensor.lean` (unités `A ⊗_A P ≃ P` et `P ⊗_B B ≃ P` et les isomorphismes de foncteurs `leftUnitNatIso`/`rightUnitNatIso`),
`ProjectiveModule.lean` (modules projectifs `IsProjectiveLeft`/`IsProjectiveRight` et bimodule projectif `IsProjectiveBimodule`) et
`ProjectiveSeparableAlgebra.lean` (algèbre enveloppante `Aᵉ` et classes `Algebra.IsSeparableRing` / `Algebra.IsProjectiveSeparable`).

### Eilenberg–Watts et foncteurs tensoriels (`UnilateralTensorProduct.lean`, `EilenbergWatts.lean`, `FiveLemma.lean`)

Trois fichiers achèvent la chaîne du produit tensoriel balancé et ouvrent la voie au
**théorème d'Eilenberg–Watts** :

- **`UnilateralTensorProduct.lean`** : le tenseur **unilatéral**. Pour `P` un `(B, A)/R`-bimodule et
  `M` un simple `A`-module à gauche, `P ⊗_A M` (instancié via `BalancedTensorProduct R A P M`) porte
  une action à gauche de `B` héritée de `P`, compatible avec `R` (`IsScalarTower R B`) — c'est le seul
  côté qui subsiste lorsque le second facteur n'est pas un bimodule. Les instances `SMul`/`Module` sont
  déclarées `priority := low` pour ne pas entrer en conflit avec les instances symétriques de
  `BalancedTensorProduct.lean` et `RectTensorProduct.lean` lorsque les anneaux se spécialisent. Le
  fichier donne la **propriété universelle** (`unilateralLift`, `unilateralLift_tmul`) puis le
  **foncteur de tensorisation** `tensoringP R B A P : ModuleCat A ⥤ ModuleCat B`
  (`tensoringP_obj`, `tensoringP_map`, `tensoringP_map_tmul`), muni de `tensoringP_additive` et
  `tensoringP_linear` (le `R`-foncteur au sens du §1 du compte-rendu).
- **`EilenbergWatts.lean`** : le squelette du théorème. Sections `RightMul`/`ActionADroite` pour la
  **Proposition 2.1** (`prop2_1_rightAction`) et son application au tenseur ; section
  `TransformationNaturelle` pour les **étapes 1 et 2** (`Φtilde`, `ΦBLinear`, `ΦNatTrans`) ; section
  `HypothesesEW` pour les deux moitiés de l'**hypothèse (2)** ; section `AdjonctionTensorHom` pour
  l'**adjonction** `tensoringP_adj_homB : tensoringP R B A P ⊣ homBFunctor`, qui livre *d'un coup* la
  préservation des coproduits **et** celle des colimites finies ; sections `Etape3a`/`Etape3b3c` pour
  les **étapes 3.a et 3.b** (`ΦA_isIso`, `Φ_isIso_free`) et pour vérifier que `tensoringP R B A P`
  satisfait exactement l'hypothèse (2) (`tensoringP_preserves_coproducts`, `tensoringP_rightExact`).

  Deux points techniques méritent d'être signalés. D'abord, `ΦNatTrans` est construite **sans aucune
  hypothèse** : seule sa bijectivité exige l'hypothèse (2), ce qui laisse la section
  `TransformationNaturelle` inconditionnelle. Ensuite, l'étape 3.a exige un contournement : Mathlib ne
  déclare pas `IsScalarTower R A A` comme instance globale (elle serait divergente), d'où la structure
  locale `instIsScalarTowerSelf` du module `unitModule`.
- **`FiveLemma.lean`** : le **lemme des cinq** en deux versions, unbundled (`fiveLemma`) et
  catégorique (`fiveLemma_moduleCat`) — outil annoncé à l'**étape 3.c** du compte-rendu ; la preuve
  Lean de cette étape déduit directement que `Φ_M` est un isomorphisme de la propriété universelle
  du conoyau, sans avoir besoin de l'importer.

**Bimodule inversible.** `InvertibleBimodule.lean` formalise la notion de **bimodule inversible**
(classe `IsInvertibleBimodule R A B P Q` : isomorphismes `φ : P ⊗_B Q ≃ A` et `ψ : Q ⊗_A P ≃ B`
compatibles), puis en déduit :
- les relations de dualité `exists_sum_phi_tmul_eq_one` (`1_A = ∑ φ(p_i ⊗ q_i)`) et
  `exists_sum_psi_tmul_eq_one` (`1_B = ∑ ψ(q_j ⊗ p_j)`) ;
- la projectivité et le type fini d'un bimodule inversible via une base duale finie
  (`projective_left_finite`, `projective_right_finite`) ;
- l'idéal trace `traceIdeal A P` et le fait qu'un bimodule inversible est un **générateur**
  (`traceIdeal_eq_top_left`, `traceIdeal_eq_top_right`) ;
- le théorème principal : un bimodule inversible est **fidèlement projectif** à gauche et à droite
  (`IsFaithfullyProjectiveLeft`, `IsFaithfullyProjectiveRight`,
  `invertible_bimodule_faithfully_projective_left`, `invertible_bimodule_faithfully_projective_right`).

Ces résultats ne portent pas encore les énoncés des théorèmes 1.3.x (qui exigent en plus la
démonstration que les foncteurs tensoriels sont des *équivalences*) : ce sont des **briques**
(bimodules inversibles, fidèle projectivité) qui constituent le cœur algébrique des équivalences
de Morita.

**Brique tensorielle.** Quatre fichiers complètent la chaîne du produit tensoriel balancé :

- **`RectTensorProduct.lean`** : pour `X` un `L`-`M/R`-bimodule et `Y` un `M`-`Rt/R`-bimodule,
  `X ⊗_M Y` porte une action à gauche de `L` et une action à droite de `Rt` (codée par une action
  de `Rtᵐᵒᵖ` à gauche), avec `rect_smul_tmul_left` / `rect_smul_tmul_right` (toutes deux `rfl`),
  les instances `SMulCommClass L Rtᵐᵒᵖ`, `IsScalarTower R L`, `IsScalarTower R Rtᵐᵒᵖ` et surtout
  l'instance `Bimodule R L Rt (BalancedTensorProduct R M X Y)`. Les instances `SMul`/`Module` sont
  déclarées `priority := low` afin de ne pas entrer en conflit avec celles de
  `BalancedTensorProduct.lean` lorsque `L = Rt`. Ce cas **généralise** le cas symétrique
  `P ⊗_B Q`, où les deux actions proviennent du même anneau.
- **`TensorAssociativity.lean`** : l'associateur `(P ⊗_B Q) ⊗_A P ≃ P ⊗_B (Q ⊗_A P)` entre
  `(A, B)`-bimodules, via la structure `BimoduleEquiv R A B M N` (définie dans `Bimodulescategory.lean`) :
  `assoc` / `assocInv` (construits en cascade par `BalancedTensorProduct.lift` via `Kmap`, `Fmap`,
  `Gmap` et leurs inverses), `assoc_tmul` (valeur sur les tenseurs), `assoc_assocInv` et
  `assocInv_assoc`, l'équivalence `R`-linéaire `assocEquiv` et son upgrading bimodule
  `assoc_bimoduleEquiv` (à partir de `assoc_smul_left`/`right` et `assocInv_smul_left`/`right`),
  la **symétrie des rôles** `assocSymmEquiv` / `assocSymm`
  (`(Q ⊗_A P) ⊗_B Q ≃ Q ⊗_A (P ⊗_B Q)` comme `(B, A)`-bimodules), et la **naturalité**
  `assoc_natural` / `assoc_natural_pointwise` (via `mapX`, `mapY`, `mapXAP`, `mapPY` et
  `BalancedTensorProduct.lift`).
- **`Bimodulescategory.lean`** : l'infrastructure **catégorique** des bimodules. La structure
  `BimoduleEquiv R A B M N` (équivalence `R`-linéaire entrelaçant les actions à gauche de `A` et à
  droite de `B`, avec coercition en fonction), les morphismes `BimoduleHom R A B M N` (avec
  `BimoduleHom.ext`, `id`, `comp`, `map_smul_right_op`), la **catégorie** `BimoduleCat R A B` des
  `(A, B)`-bimodules sur `R` (instance `BimoduleCat.instCategory`, objet `BimoduleCat.of`,
  coercition `CoeSort`) et la conversion `BimoduleEquiv.toIso : BimoduleCat.of R A B M ≅
  BimoduleCat.of R A B N`. Ce fichier héberge désormais `BimoduleEquiv`, auparavant définie dans
  `TensorAssociativity.lean`.
- **`Trivialtensor.lean`** : les **unités du produit tensoriel balancé**. L'instance
  `instBimoduleSelf` fait de `A` (resp. `B`) un `(A, A)`-bimodule (resp. `(B, B)`), ce qui rend
  énonçables les tenseurs `A ⊗_A P` et `P ⊗_B B`. Les applications
  `leftUnit : A ⊗_A P → P` (`a ⊗ p ↦ a·p`) et `rightUnit : P ⊗_B B → P` (`p ⊗ b ↦ p·b`) sont
  démontrées **bijectives** : la surjectivité est immédiate (`p = 1 ⊗ p`), l'injectivité passe par
  le collapsing `t = 1 ⊗ leftUnit t` (`eq_one_tmul_leftUnit`, `eq_pTmul_one_rightUnit`) combiné à
  `BalancedTensorProduct.induction_on`. Elles upgraded en équivalences `R`-linéaires
  (`leftUnitEquiv`, `rightUnitEquiv`) puis en isomorphismes de `(A, B)`-bimodules
  (`leftUnit_bimoduleEquiv`, `rightUnit_bimoduleEquiv`). La **fonctorialité** est établie deux fois :
  d'abord sous forme d'équations de carrés commutants (`leftUnit_natural`, `rightUnit_natural`,
  avec les maps induites `leftTensorMap`, `rightTensorMap` et leur bilinéarité
  `leftTensorMap_smul_left/right`, `rightTensorMap_smul_left/right`), puis sous forme
  d'**isomorphismes de foncteurs** sur `BimoduleCat R A B` : `leftTensorFunctor ≅ 𝟭`
  (`leftUnitNatIso`) et `rightTensorFunctor ≅ 𝟭` (`rightUnitNatIso`).

Ces résultats n'introduisent aucun axiome supplémentaire. La naturalité `assoc_natural` est la
**fonctorialité du tenseur** en `P` et `Q`, et `leftUnitNatIso`/`rightUnitNatIso` sont de vrais
**isomorphismes de foncteurs** entre catégories de bimodules. Les théorèmes 1.3.1 et 1.3.2 ne
restent donc bloqués que par la démonstration de l'**équivalence** (quasi-inverse, adjonction et
triangles) : l'infrastructure catégorique manquante est désormais en place.

---

## Points de blocage

Les 23 points non couverts (18 ❌ + 5 🟡) se regroupent en **8 foyers** d'obstacles distincts. Le foyer
**A** est largement dominant et cause directe ou indirecte de la moitié d'entre eux.

| # | Foyer | Obstacle technique | Points | Lignes concernées |
|---|---|---|---|---|
| **H** | ~~Eilenberg–Watts : cas général `M` (étape 3.c) et assemblage de `Φ`~~ **(résolu)** | La présentation libre arbitraire, la preuve que `Φ_M` est un isomorphisme pour tout `M`, l'isomorphisme naturel `ΦNatIso` et l'équivalence complète `eilenbergWatts_iff` sont formalisés dans `EilenbergWatts.lean` | **0** | E–W l. 160–167, l. 170–174, l. 253–264, l. 166 |
| **A** | Bimodules projectifs de type fini et foncteurs `- ⊗_A P` | Les foncteurs tensoriels **entre catégories de bimodules** existent désormais (`Bimodulescategory.lean` : catégorie `BimoduleCat R A B` et morphismes `BimoduleHom` ; `Trivialtensor.lean` : `leftTensorFunctor`/`rightTensorFunctor` et isomorphismes de foncteurs `leftUnitNatIso`/`rightUnitNatIso`), et la chaîne tensorielle **élémentaire** est complète (`BalancedTensorProduct.lean`, `RectTensorProduct.lean`, `TensorAssociativity.lean`), mais rien ne prouve encore que ces foncteurs sont des *équivalences* ; `MoritaEquivalence` de Mathlib est une boîte noire non décomposable (`Equivalence.mk'` est protégé) | **12** | §1.3.1–§1.3.5 (×6), §1.4.4 l. 437–465, §1.5.1, §1.5.2, §2.2, §2.3 (réciproque), §2.4.1 |
| **G** | Séparabilité, Azumaya, étales finies, décomposition spectrale du centre | Théorie d'Azumaya absente ; récurrence sur le rang du centre et `Spec` | **5** | §3.4–§3.8 |
| **B** | Foncteurs et équivalences non enregistrés en tant que `CategoryTheory` | Les catégories `R-𝔭𝔢𝔮` (`PreEqCat`), `R-𝔞𝔩𝔤*` (`PointedAlgCat`) et les sous-catégories `R-𝔢𝔮`/`R-𝔐𝔬𝔯` sont enregistrées (`Category.lean`, foyer levé) ; les foncteurs `𝔐` (`MoritaFunctor`) et `𝔓` (`PierceFunctor`) sont **formalisés** (objets et morphismes, `Foncteurs.lean`), le counit `ε_T : 𝔐(𝔓(T)) ≅ T` est démontré et la phase 1 du théorème 1.4.4 est faite (`pierceObj_isEqData`, `Morita144.lean` : `𝔓` envoie les objets de `R-𝔐𝔬𝔯` sur les objets de `R-𝔢𝔮`) ; **restent** l'assemblage en isomorphisme `η_S : S ≅ 𝔓(𝔐(S))` (les deux morphismes `unitHom` et `unitInv` sont construits, `CatEquiv.lean`), la naturalité et les triangles d'adjonction | **2** | §1.4.2, §1.4.4 l. 377–469 |
| **E** | Morita sur un produit de anneaux `R × S` | L'instance `instRing` existe (`Mathlib/Algebra/Ring/Prod.lean`) mais pas l'équivalence de Morita produit | **2** | §3.1, §3.2 |
| **C** | ~~`eMe` n'est pas un sous-anneau de `M`~~ **(résolu)** | Obstacle **levé** : `IsIdempotentElem.Corner` fournit l'anneau-coin `Pierce.corner e he` (type `Ring`, unité `e`) sans passer par `Subring` ; `Corner.lean` établit l'injectivité **et la surjectivité** (via `g(x) = Σᵢ mᵢ·x·μᵢ`, avec `e * g(z) * e = z`) de `Z(M) → Z(eMe)`. | **0** | §2.1 (passé à ✅) |
| **D** | Tenseur de deux données d'équivalence | Nécessite le produit tensoriel de deux bimodules | **1** | §3.3 |
| **F** | Changement de base `S ⊗ M` | `Algebra.TensorProduct` existe, pas l'équivalence de Morita sous changement de base | **1** | §2.4.2 |

**Lecture.** Un seul foyer (**A**) explique 12 points sur 23 ; en y ajoutant les dépendances en chaîne
(§2.2 ⇒ §2.3 et §2.4.1, §2.4.1 ⇒ §3.7), il en conditionne ~17. Les foyers **C** (§2.1) et la
formalisation des catégories **B** (objets et morphismes de `R-𝔭𝔢𝔮` et `R-𝔞𝔩𝔤*`) sont **entièrement
résolus** : `IsIdempotentElem.Corner` (`Corner.lean`) fait de `eMe` un anneau d'unité `e`, l'injectivité
et la surjectivité de `Z(M) → Z(eMe)` sont démontrées (`Corner.lean`), `CenterEquiv.lean` assemble
le tout en l'isomorphisme `centerCornerEquiv : Z(M) ≃+* Z(eMe)` (pont `IsFull` → somme `Finset`
via `exists_finset_decomp`), et `Category.lean` enregistre `PreEqCat`, `PointedAlgCat` et leurs
sous-catégories pleines comme `CategoryTheory`. Les foncteurs `𝔐` (`MoritaFunctor`) et `𝔓` (`PierceFunctor`) de la décomposition de Pierce sont
formalisés (`Foncteurs.lean`), le counit `ε_T : 𝔐(𝔓(T)) ≅ T` est démontré, et la phase 1 du théorème
1.4.4 est faite : `pierceObj_isEqData` (`Morita144.lean`) montre que `𝔓` envoie un objet de
`R-𝔐𝔬𝔯` sur un objet de `R-𝔢𝔮` ; les deux morphismes de l'unité (`unitHom : S ⟶ 𝔓(𝔐(S))` et `unitInv : 𝔓(𝔐(S)) ⟶ S`, `CatEquiv.lean`) sont construits ; manquent leur assemblage en isomorphisme `η_S : S ≅ 𝔓(𝔐(S))`, la quasi-inverse et les triangles.

**Piste de travail.** `Mathlib/RingTheory/Morita/Matrix.lean` fournit `moritaEquivalenceMatrix`,
`ModuleCat.toMatrixModCat` et `MatrixModCat.toModuleCat`, qui correspondent exactement à `MoritaAlg`
et aux bimodules `P`, `Q`. Ce serait le pont naturel pour relier `MoritaAlg` à `MoritaEquivalence`
plutôt que de tout redéfinir.