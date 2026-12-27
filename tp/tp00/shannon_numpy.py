"""TP 0 — Le jeu de Shannon : un modèle de langage par n-grammes de caractères (NumPy).

Usage :
    python3 shannon_numpy.py                  # corpus par défaut : le texte du chapitre 0
    python3 shannon_numpy.py mon_texte.txt    # n'importe quel fichier texte UTF-8

Le script :
  1. lit un corpus et le normalise (minuscules, alphabet réduit) ;
  2. pour n = 1, ..., 8, estime p(c_t | c_{t-n+1} ... c_{t-1}) par comptage ;
  3. génère un texte en échantillonnant caractère par caractère ;
  4. affiche l'entropie croisée (bits / caractère) sur une portion de test.

Un tableau dense de k^n cases serait impossible à stocker dès n = 6
(43^6 entiers ≈ 47 Go) : on ne garde que les n-grammes effectivement observés.
"""

import re
import sys
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[2]
ALPHABET = "abcdefghijklmnopqrstuvwxyzàâçéèêëîïôùûœ ,.'"
LISSAGE = 0.1    # paramètre alpha du lissage additif (question 4 du TP)


# ----------------------------------------------------------------- 1. Corpus
def lire_corpus(chemin=None):
    """Renvoie le corpus sous forme de chaîne normalisée."""
    if chemin is not None:
        texte = Path(chemin).read_text(encoding="utf-8")
    else:
        # Par défaut : la source LaTeX du chapitre 0, débarrassée des commandes.
        # (Un seul chapitre, pour que les résultats ne changent pas quand le
        # polycopié s'allonge.)
        texte = (RACINE / "corpus" / "les_miserables.txt").read_text(encoding="utf-8")
        texte = re.sub(r"%.*", " ", texte)                 # commentaires
        texte = re.sub(r"\$[^$]*\$", " ", texte)           # mathématiques en ligne
        texte = re.sub(r"\\[a-zA-Z@]+\*?", " ", texte)     # commandes
        texte = re.sub(r"[{}\[\]\\~&]", " ", texte)
    texte = texte.lower().replace("’", "'")
    texte = "".join(c if c in ALPHABET else " " for c in texte)
    return re.sub(r" +", " ", texte).strip()


# ----------------------------------------------------------------- 2. Comptage
# <comptage>
def coder(fenetres, k):
    """Code chaque ligne (a_1, ..., a_m) de fenetres par l'entier
    a_1 k^(m-1) + ... + a_m (écriture en base k)."""
    m = fenetres.shape[1]
    return fenetres @ (k ** np.arange(m - 1, -1, -1))


def compter(indices, n, k):
    """Modèle n-gramme : comptes des n-grammes et de leurs contextes.
    Seuls les n-grammes observés sont stockés, triés, avec leurs effectifs."""
    fenetres = np.lib.stride_tricks.sliding_window_view(indices, n)
    codes = coder(fenetres, k)
    ngrammes, n_ngr = np.unique(codes, return_counts=True)
    contextes, n_ctx = np.unique(codes // k, return_counts=True)
    return dict(n=n, k=k, ngrammes=ngrammes, n_ngr=n_ngr,
                contextes=contextes, n_ctx=n_ctx)
# </comptage>


# <proba>
def effectif(cles, effectifs, requetes):
    """Effectif de chaque requête dans la table triée (cles, effectifs),
    0 si absente : recherche dichotomique vectorisée."""
    i = np.searchsorted(cles, requetes).clip(max=len(cles) - 1)
    return np.where(cles[i] == requetes, effectifs[i], 0)


def proba(modele, ctx, v, lissage=None):
    """q(v | ctx) avec lissage additif (Laplace) : aucun caractère n'a une
    probabilité nulle, sinon l'entropie croisée pourrait être infinie."""
    lissage = LISSAGE if lissage is None else lissage
    k = modele["k"]
    n_cv = effectif(modele["ngrammes"], modele["n_ngr"], ctx * k + v)
    n_c = effectif(modele["contextes"], modele["n_ctx"], ctx)
    return (n_cv + lissage) / (n_c + k * lissage)
# </proba>


# ----------------------------------------------------------------- 3. Génération
def generer(modele, longueur, rng, debut):
    """Échantillonne caractère par caractère : x_t ~ q(. | x_{t-n+1:t-1})."""
    n, k = modele["n"], modele["k"]
    seq = list(debut[len(debut) - (n - 1):]) if n > 1 else []
    tous = np.arange(k)
    for _ in range(longueur):
        ctx = coder(np.array([seq[len(seq) - (n - 1):]]), k)[0] if n > 1 else 0
        p = proba(modele, np.full(k, ctx), tous)
        seq.append(rng.choice(k, p=p))
    return seq


# ----------------------------------------------------------------- 4. Évaluation
# <entropie>
def entropie_croisee(modele, indices):
    """-(1/T) * somme des log2 q(x_t | contexte), en bits par caractère."""
    n, k = modele["n"], modele["k"]
    fenetres = np.lib.stride_tricks.sliding_window_view(indices, n)
    ctx = coder(fenetres[:, :-1], k)
    return -np.mean(np.log2(proba(modele, ctx, fenetres[:, -1])))
# </entropie>


def main():
    corpus = lire_corpus(sys.argv[1] if len(sys.argv) > 1 else None)
    k = len(ALPHABET)
    vers_indice = {c: i for i, c in enumerate(ALPHABET)}
    indices = np.array([vers_indice[c] for c in corpus])
    coupure = int(0.9 * len(indices))
    appr, test = indices[:coupure], indices[coupure:]
    rng = np.random.default_rng(0)

    print(f"Corpus : {len(indices)} caractères, alphabet de {k} symboles.")
    print(f"Référence (loi uniforme) : log2({k}) = {np.log2(k):.2f} bits/caractère.\n")

    for n in range(1, 9):
        modele = compter(appr, n, k)
        h_appr = entropie_croisee(modele, appr)
        h_test = entropie_croisee(modele, test)
        texte = "".join(ALPHABET[i] for i in generer(modele, 120, rng, debut=appr[:n]))
        print(f"--- n = {n} : {len(modele['ngrammes'])} {n}-grammes distincts ; "
              f"apprentissage {h_appr:.2f}, test {h_test:.2f} bits/caractère")
        print(texte, "\n")


if __name__ == "__main__":
    main()
