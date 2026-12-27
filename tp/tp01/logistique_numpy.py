"""TP 1, partie B — Régression logistique par descente de gradient (NumPy).

Usage :
    python3 logistique_numpy.py

Données : deux nuages gaussiens dans le plan (classes 0 et 1).
On vérifie d'abord la formule du gradient par différences finies, puis on
minimise la log-perte empirique par descente de gradient.
"""

import numpy as np


def sigmoide(t):
    return 1 / (1 + np.exp(-t))


def donnees(n, rng):
    """n points par classe ; une colonne de 1 est ajoutée pour le biais."""
    x0 = rng.normal(loc=(-1, -0.5), scale=1.0, size=(n, 2))
    x1 = rng.normal(loc=(1, 0.5), scale=1.0, size=(n, 2))
    X = np.vstack([x0, x1])
    X = np.c_[np.ones(2 * n), X]
    y = np.r_[np.zeros(n), np.ones(n)]
    return X, y


# <perte>
def log_perte(w, X, y):
    """(1/n) somme de log(1 + e^{w.x_i}) - y_i w.x_i : forme stable de la log-perte.
    np.logaddexp(0, t) calcule log(1 + e^t) sans dépassement de capacité."""
    t = X @ w
    return np.mean(np.logaddexp(0, t) - y * t)


def gradient(w, X, y):
    """Gradient (1/n) somme (sigma(w.x_i) - y_i) x_i, soit X^T (sigma(Xw) - y) / n."""
    return X.T @ (sigmoide(X @ w) - y) / len(y)
# </perte>


def verifier_gradient(w, X, y, h=1e-6):
    """Différences finies centrées : (L(w + h e_j) - L(w - h e_j)) / 2h."""
    approx = np.array([(log_perte(w + h * e, X, y) - log_perte(w - h * e, X, y)) / (2 * h)
                       for e in np.eye(len(w))])
    return np.max(np.abs(approx - gradient(w, X, y)))


# <descente>
def descente(X, y, pas=1.0, iterations=2000):
    w = np.zeros(X.shape[1])
    historique = []
    for k in range(iterations):
        w = w - pas * gradient(w, X, y)
        if k % 400 == 0 or k == iterations - 1:
            historique.append((k, log_perte(w, X, y)))
    return w, historique
# </descente>


def main():
    rng = np.random.default_rng(0)
    X, y = donnees(200, rng)
    X_test, y_test = donnees(2000, rng)

    w_hasard = rng.normal(size=3)
    print(f"Écart gradient exact / différences finies : {verifier_gradient(w_hasard, X, y):.2e}")

    w, historique = descente(X, y)
    for k, perte in historique:
        print(f"itération {k:5d} : log-perte {perte:.4f}")
    print(f"w = {np.round(w, 3)}  (biais, w1, w2)")
    for nom, (A, b) in {"apprentissage": (X, y), "test": (X_test, y_test)}.items():
        exactitude = np.mean((A @ w > 0) == b)
        print(f"Exactitude {nom:<13} : {100 * exactitude:.1f} %")


if __name__ == "__main__":
    main()
