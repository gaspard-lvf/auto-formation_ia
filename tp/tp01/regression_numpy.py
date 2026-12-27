"""TP 1, partie A — Régression polynomiale : moindres carrés, sur-apprentissage, ridge (NumPy).

Usage :
    python3 regression_numpy.py              # affiche les résultats
    python3 regression_numpy.py --figures    # écrit aussi les données des figures du chapitre 1

Données synthétiques : y = sin(pi x) + bruit gaussien, x uniforme sur [-1, 1].
"""

import sys
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[2]
SIGMA = 0.3          # écart-type du bruit
N_APPR = 15          # taille de l'échantillon d'apprentissage
N_TEST = 2000        # taille de l'échantillon de test


def f_vraie(x):
    return np.sin(np.pi * x)


def tirer(n, rng):
    x = rng.uniform(-1, 1, n)
    return x, f_vraie(x) + SIGMA * rng.normal(size=n)


# ----------------------------------------------------------------- Moindres carrés
def matrice_plan(x, degre):
    """Matrice X de taille n x (degre+1), de colonnes 1, x, x^2, ..., x^degre."""
    return np.vander(x, degre + 1, increasing=True)


# <estimateurs>
def moindres_carres(X, y):
    """Solution de norme minimale des équations normales X^T X w = X^T y.
    np.linalg.lstsq passe par la SVD de X : on ne forme jamais X^T X."""
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    return w


def ridge(X, y, lam):
    """Minimiseur de (1/n)||Xw - y||^2 + lam ||w||^2 :
    w = (X^T X + n lam I)^{-1} X^T y   (proposition sur la régression ridge)."""
    n, d = X.shape
    return np.linalg.solve(X.T @ X + n * lam * np.eye(d), X.T @ y)
# </estimateurs>


def erreur_quadratique(X, y, w):
    return np.mean((X @ w - y) ** 2)


# ----------------------------------------------------------------- Expériences
def main():
    figures = "--figures" in sys.argv
    rng = np.random.default_rng(1)
    x_a, y_a = tirer(N_APPR, rng)
    x_t, y_t = tirer(N_TEST, rng)
    print(f"Bruit : sigma^2 = {SIGMA**2:.3f} (risque minimal possible)\n")

    # 1. Erreurs d'apprentissage et de test en fonction du degré
    print("degré   erreur appr.   erreur test")
    lignes = []
    for degre in range(N_APPR):
        w = moindres_carres(matrice_plan(x_a, degre), y_a)
        e_a = erreur_quadratique(matrice_plan(x_a, degre), y_a, w)
        e_t = erreur_quadratique(matrice_plan(x_t, degre), y_t, w)
        lignes.append((degre, e_a, e_t))
        print(f"{degre:5d}   {e_a:12.4f}   {e_t:11.4f}")

    # 2. Ridge en degré 14 : choix de lambda sur un échantillon de validation
    x_v, y_v = tirer(N_APPR, rng)
    print("\nRidge, degré 14 :  lambda   erreur valid.   erreur test")
    X14 = matrice_plan(x_a, 14)
    meilleur = None
    for lam in 10.0 ** np.arange(-8, 1):
        w = ridge(X14, y_a, lam)
        e_v = erreur_quadratique(matrice_plan(x_v, 14), y_v, w)
        e_t = erreur_quadratique(matrice_plan(x_t, 14), y_t, w)
        print(f"{'':19s}{lam:7.0e}   {e_v:13.4f}   {e_t:11.4f}")
        if meilleur is None or e_v < meilleur[1]:
            meilleur = (lam, e_v, e_t)
    print(f"Lambda retenu par validation : {meilleur[0]:.0e} "
          f"(erreur de test {meilleur[2]:.4f})")

    if figures:
        dossier = RACINE / "poly" / "figures"
        dossier.mkdir(exist_ok=True)
        np.savetxt(dossier / "ch01-points.dat", np.c_[x_a, y_a],
                   header="x y", comments="", fmt="%.5f")
        grille = np.linspace(-1, 1, 300)
        colonnes = [grille, f_vraie(grille)]
        for degre in (1, 3, 14):
            w = moindres_carres(matrice_plan(x_a, degre), y_a)
            colonnes.append(matrice_plan(grille, degre) @ w)
        colonnes.append(matrice_plan(grille, 14) @ ridge(X14, y_a, meilleur[0]))
        np.savetxt(dossier / "ch01-ajustements.dat", np.c_[tuple(colonnes)],
                   header="x vraie d1 d3 d14 ridge", comments="", fmt="%.5f")
        np.savetxt(dossier / "ch01-erreurs.dat", np.array(lignes),
                   header="degre appr test", comments="", fmt="%.6g")
        print(f"\nDonnées des figures écrites dans {dossier}")


if __name__ == "__main__":
    main()
