# Morita-équivalence

Formalisation en Lean 4 / Mathlib (`v4.37.0-rc2`) du document `Moritaéquivalence/Morita_gauche.tex` :
contextes de Morita, décomposition de Pierce, algèbres de Morita, théorème 1.4.4 et structures
tensorielles (bimodules projectifs et inversibles, produits tensoriels balancés, catégorie des
`(A,B)`-bimodules et isomorphismes unitaires du tenseur).

Elle couvre aussi le **théorème d'Eilenberg–Watts** (cas covariant) tel qu'énoncé dans
`Moritaéquivalence/eilenberg_watts_compte_rendu.tex` : structure de `(B,A)/R`-bimodule sur `F(A)`
(Prop. 2.1), transformation naturelle `Φ : F(A) ⊗_A - ⇒ F` et sa naturalité, hypothèses (2),
adjonction tenseur–Hom `P ⊗_A - ⊣ Hom_B(P, -)`, et les étapes 3.a/3.b — `Φ` est un isomorphisme
sur `A` et sur tout module libre `A^(I)`.

## Structure

| Fichier | Contenu |
|---|---|
| `Moritaéquivalence/Basic.lean` | `IsMoritaEquivalent` (notation `A ⊩[R] B`), `PreEquivalenceData`, `IsEquivalenceData` |
| `Moritaéquivalence/RFoncteur.lean` | §1.1 : `IsRFoncteur R F` (`R`-foncteur = `Functor.Linear`), stabilité (identité, composée), `morita_iff_exists_REquivalence` |
| `Moritaéquivalence/Centres.lean` | §2 : centre d'une `R`-algèbre, `algebra_center_eq_top_iff`, `algebra_center_eq_top` |
| `Moritaéquivalence/MoritaAlgebra.lean` | `MoritaContext`, `MoritaAlg` (éléments `((a p; q b))`), instances `Ring`/`Algebra` |
| `Moritaéquivalence/Pierce.lean` | Décomposition de Pierce `eAe`, `eA1e`, `A1eA`, `A1eA1`, règles de fermeture, `Pierce.IsFull` |
| `Moritaéquivalence/PierceSurj.lean` | Surjectivité de `u` et `v` (`Pierce.surj_u`, `Pierce.surj_v`) |
| `Moritaéquivalence/Corner.lean` | Anneau-coin `eMe` (`Pierce.corner`), `centerMap`, ponts `Z(M) → Z(eMe)` |
| `Moritaéquivalence/CenterEquiv.lean` | Isomorphisme `centerCornerEquiv : Z(M) ≃+* Z(eMe)` pour `e` plein (prop. 2.1.1) |
| `Moritaéquivalence/Converse.lean` | Direction réciproque de 1.4.1 : règles d'associativité extraites de l'associativité matricielle (`Mat4`, `mulMat`) |
| `Moritaéquivalence/Pointed.lean` | `PointedAlgebra`, `IsMoritaAlgebra`, `EquivalenceContext`, `moritaAlg_isMoritaAlgebra` |
| `Moritaéquivalence/Category.lean` | §1.4.1 : catégories `R-𝔭𝔢𝔮` (`PreEqCat`, `PreEqHom`) et `R-𝔞𝔩𝔤*` (`PointedAlgCat`), instances `Category`, sous-catégories pleines `R-𝔐𝔬𝔯` (`MoritaAlgSubcat`) et `R-𝔢𝔮` (`EqSubcat`) |
| `Moritaéquivalence/Foncteurs.lean` | §1.4.2 : foncteur 𝔐 (`MoritaFunctor`), composantes de Pierce (`eAf`, `fAe`, `pierceData`, `piercePreEqCat`), foncteur 𝔓 (`PierceFunctor`, univers standards `PointedAlgCatStd`) et counit de l'adjonction `𝔐 ⊣ 𝔓` (`counitMap`, `counitInv`, `counit : 𝔐(𝔓(T)) ≅ T`) |
| `Moritaéquivalence/Morita144.lean` | §1.4.4 (phase 1) : `pierceObj_isEqData` — une algèbre pointée de Morita (`IsMoritaAlgebra`) est envoyée par le foncteur `𝔓` sur un objet de `R-𝔢𝔮` (`eqDataObjProp`) ; fichier-point d'assemblage de l'équivalence `R-𝔢𝔮 ≃ R-𝔐𝔬𝔯` |
| `Moritaéquivalence/CatEquiv.lean` | §1.4.4 (unité) : le morphisme unitaire `unitHom : S ⟶ 𝔓(𝔐(S))` et ses composantes de coins de Pierce `unitA`/`unitB`/`unitP`/`unitQ` ; point d'assemblage de l'équivalence `R-𝔢𝔮 ≃ R-𝔐𝔬𝔯` |
| `Moritaéquivalence/ABRbimodule.lean` | Bimodules `A-B/R` : classe `Bimodule R A B M` (action à gauche de `A`, à droite de `B` via `Bᵐᵒᵖ`), `Bimodule.toEnd` (`A ⊗[R] Bᵐᵒᵖ →ₐ[R] End R M`) et `Bimodule.toTensorModule` |
| `Moritaéquivalence/ProjectiveModule.lean` | Modules projectifs : `IsProjectiveLeft A M` (`= Module.Projective A M`), `IsProjectiveRight B M` (`= Module.Projective Bᵐᵒᵖ M`), classe `IsProjectiveBimodule R A B M` et lemmas de base |
| `Moritaéquivalence/InvertibleBimodule.lean` | Bimodules inversibles : classe `IsInvertibleBimodule R A B P Q` (isomorphismes `φ : P ⊗_B Q ≃ A`, `ψ : Q ⊗_A P ≃ B`), relations de dualité, projectivité/type fini (`projective_left_finite`, `projective_right_finite`), idéal trace `traceIdeal`, générateur (`traceIdeal_eq_top_left/right`) et **fidèle projectivité** (`invertible_bimodule_faithfully_projective_left/right`) |
| `Moritaéquivalence/BalancedTensorProduct.lean` | Produit tensoriel balancé `P ⊗_B Q` d'un `A-B` et d'un `B-A` bimodule : `(P ⊗[R] Q) ⧸ rel`, tenseur `BalancedTensorProduct.tmul`, équilibrage `smul_tmul`, principe d'induction `induction_on`, **propriété universelle** (`rel_le_ker`, `lift`, `lift_tmul`, `ext`), actions à gauche de `A` et à droite de `Aᵐᵒᵖ`, et `Bimodule R A A (P ⊗_B Q)` |
| `Moritaéquivalence/RectTensorProduct.lean` | Produit tensoriel balancé « rectangulaire » : pour `X` un `L-M` et `Y` un `M-Rt` bimodule, `X ⊗_M Y` est muni d'une action à gauche de `L` et à droite de `Rt`, soit `Bimodule R L Rt (X ⊗_M Y)` ; instances déclarées avec `priority := low` pour ne pas entrer en conflit avec le cas symétrique |
| `Moritaéquivalence/Bimodulescategory.lean` | Catégorie des `(A,B)`-bimodules sur `R` : structure `BimoduleEquiv` (isomorphisme de bimodules, coercition en fonction), morphismes `BimoduleHom` (`ext`, `id`, `comp`, `map_smul_right_op`), catégorie `BimoduleCat R A B` (instance `Category`, objet `BimoduleCat.of`, coercition `CoeSort`) et conversion `BimoduleEquiv.toIso : BimoduleCat.of R A B M ≅ BimoduleCat.of R A B N` |
| `Moritaéquivalence/TensorAssociativity.lean` | Associativité du produit tensoriel balancé : isomorphisme de `(A,B)`-bimodules `(P ⊗_B Q) ⊗_A P ≃ P ⊗_B (Q ⊗_A P)` (`assocEquiv`, `assoc_bimoduleEquiv`, via la structure `BimoduleEquiv` de `Bimodulescategory.lean`), naturalité en `P` et `Q` (`assoc_natural`, `assoc_natural_pointwise`) et version symétrique `(Q ⊗_A P) ⊗_B Q ≃ Q ⊗_A (P ⊗_B Q)` en `(B,A)`-bimodules (`assocSymmEquiv`, `assocSymm`) |
| `Moritaéquivalence/Trivialtensor.lean` | **Unités du produit tensoriel balancé** : `instBimoduleSelf` (`A` est un `(A,A)`-bimodule), `leftUnit : A ⊗_A P → P` (`a ⊗ p ↦ a·p`) et `rightUnit : P ⊗_B B → P` (`p ⊗ b ↦ p·b`), injectivité par collapsing `t = 1 ⊗ leftUnit t` (`eq_one_tmul_leftUnit`, `eq_pTmul_one_rightUnit`), équivalences `R`-linéaires `leftUnitEquiv`/`rightUnitEquiv`, upgrading en isomorphismes de `(A,B)`-bimodules (`leftUnit_bimoduleEquiv`, `rightUnit_bimoduleEquiv`), naturalité en `P` (`leftUnit_natural`, `rightUnit_natural` et versions `BimoduleCat`), et **isomorphismes de foncteurs** `leftTensorFunctor ≅ 𝟭` / `rightTensorFunctor ≅ 𝟭` (`leftUnitNatIso`, `rightUnitNatIso`) sur `BimoduleCat R A B` |
| `Moritaéquivalence/ProjectiveSeparableAlgebra.lean` | Algèbres séparables projectives (définitions) : algèbre enveloppante `Aᵉ = A ⊗[R] Aᵐᵒᵖ`, module enveloppant `envelopingModule`, classes `Algebra.IsSeparableRing` et `Algebra.IsProjectiveSeparable` |
| `Moritaéquivalence/UnilateralTensorProduct.lean` | Produit tensoriel balancé « unilatéral » : pour `P` un `(B,A)/R`-bimodule et `M` un simple `A`-module à gauche, `P ⊗_A M = (P ⊗[R] M) ⧸ rel` porte une action à gauche de `B` compatible avec `R` ; propriété universelle `unilateralLift`/`unilateralLift_tmul` ; **foncteur de tensorisation** `tensoringP R B A P : ModuleCat A ⥤ ModuleCat B` (`tensoringP_obj`, `tensoringP_map_tmul`) avec `tensoringP_additive` et `tensoringP_linear` |
| `Moritaéquivalence/EilenbergWatts.lean` | Théorème d'Eilenberg–Watts : **Prop. 2.1** (`F(A)` est un `(B,A)/R`-bimodule, `prop2_1_rightAction`), transformation naturelle `Φ : F(A) ⊗_A - ⇒ F` (`ΦNatTrans`, étapes 1–2), hypothèses (2) (`PreservesArbitraryCoproducts`, `IsRightExact`), adjonction `tensoringP_adj_homB : tensoringP R B A P ⊣ homBFunctor`, **étapes 3.a/3.b** (`ΦA_isIso`, `Φ_isIso_free` : `Φ_{A^(I)}` est un isomorphisme sur tout module libre) et **étapes 3.b/3.c** (`tensoringP_preserves_coproducts`, `tensoringP_rightExact`) |
| `Moritaéquivalence/FiveLemma.lean` | Lemme des cinq : version unbundled `fiveLemma` (morphismes `A`-linéaires entre `A`-modules) et version catégorique `fiveLemma_moduleCat` dans `ModuleCat A` (diagrammes `ComposableArrows`) |

L'état de la formalisation résultat par résultat est consigné dans **[COUVERTURE.md](COUVERTURE.md)**.

Une version LaTeX autonome des résultats formalisés (énoncés, preuves et références Lean) se
trouve dans **[Morita-lean.tex](Morita-lean.tex)** (`pdflatex Morita-lean.tex`).

## Construction

```sh
lake build Moritaéquivalence      # construction du projet
lake env lean Moritaéquivalence/Pointed.lean   # vérification d'un fichier isolé
```

## GitHub configuration

To set up your new GitHub repository, follow these steps:

* Under your repository name, click **Settings**.
* In the **Actions** section of the sidebar, click "General".
* Check the box **Allow GitHub Actions to create and approve pull requests**.
* Click the **Pages** section of the settings sidebar.
* In the **Source** dropdown menu, select "GitHub Actions".

After following the steps above, you can remove this section from the README file.
