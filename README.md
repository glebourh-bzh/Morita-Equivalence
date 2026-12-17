# Morita-équivalence

Formalisation en Lean 4 / Mathlib (`v4.37.0-rc2`) du document `Moritaéquivalence/Morita.tex` :
contextes de Morita, décomposition de Pierce, algèbres de Morita et théorème 1.4.4.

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
