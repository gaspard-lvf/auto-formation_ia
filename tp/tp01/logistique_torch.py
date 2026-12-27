"""TP 1, partie C — Régression logistique avec PyTorch, et le bigramme du TP 0 appris par gradient.

Usage :
    python3 logistique_torch.py

1. On refait la partie B avec PyTorch : le gradient est calculé par
   différentiation automatique (loss.backward()), et on le compare à la
   formule explicite (sigma(w.x) - y) x.
2. Le modèle bigramme du TP 0 est une régression logistique multinomiale :
   entrée = caractère courant (codé « one-hot »), sortie = loi du suivant.
   On l'entraîne par gradient et on compare au modèle obtenu par comptage.
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tp00"))
from shannon_numpy import ALPHABET, lire_corpus  # noqa: E402

from logistique_numpy import donnees  # noqa: E402


def partie_1():
    print("=== 1. Régression logistique binaire ===")
    rng = np.random.default_rng(0)
    X_np, y_np = donnees(200, rng)
    X = torch.tensor(X_np, dtype=torch.float64)
    y = torch.tensor(y_np, dtype=torch.float64)

    # <autograd>
    # Vérification : gradient automatique = formule du cours
    w = torch.randn(3, dtype=torch.float64, requires_grad=True)
    perte = F.binary_cross_entropy_with_logits(X @ w, y)   # log-perte moyenne
    perte.backward()
    formule = X.T @ (torch.sigmoid(X @ w) - y) / len(y)
    print(f"Écart autograd / formule : {(w.grad - formule).abs().max().item():.2e}")
    # </autograd>

    # Entraînement par descente de gradient
    w = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    optimiseur = torch.optim.SGD([w], lr=1.0)
    for _ in range(2000):
        optimiseur.zero_grad()
        perte = F.binary_cross_entropy_with_logits(X @ w, y)
        perte.backward()
        optimiseur.step()
    print(f"log-perte finale {perte.item():.4f}, w = {np.round(w.detach().numpy(), 3)}\n")


def partie_2():
    print("=== 2. Le bigramme comme régression logistique multinomiale ===")
    k = len(ALPHABET)
    vers_indice = {c: i for i, c in enumerate(ALPHABET)}
    x = torch.tensor([vers_indice[c] for c in lire_corpus()])
    coupure = int(0.9 * len(x))
    a_appr, b_appr = x[:coupure - 1], x[1:coupure]      # (caractère, suivant)
    a_test, b_test = x[coupure:-1], x[coupure + 1:]

    # Modèle : la ligne a de W contient les k logits de la loi du caractère
    # qui suit a. W[a_appr] empile ces lignes : c'est le produit de la matrice
    # des entrées « one-hot » par W.
    # <bigramme>
    W = torch.zeros(k, k, requires_grad=True)
    optimiseur = torch.optim.Adam([W], lr=0.1)    # Adam : voir chapitre 2
    for etape in range(1501):
        optimiseur.zero_grad()
        perte = F.cross_entropy(W[a_appr], b_appr)  # -(1/n) somme log softmax(W[a])[b]
        perte.backward()
        optimiseur.step()
        if etape % 500 == 0:
            print(f"étape {etape:4d} : entropie croisée d'apprentissage "
                  f"{perte.item() / np.log(2):.3f} bits/caractère")
    # </bigramme>

    # Référence : comptage sans lissage = estimateur du maximum de vraisemblance
    comptes = torch.bincount(a_appr * k + b_appr, minlength=k * k).reshape(k, k).double()
    freq = comptes / comptes.sum(dim=1, keepdim=True).clamp(min=1)
    observes = freq[a_appr, b_appr]
    print(f"Comptage (maximum de vraisemblance) : "
          f"{-torch.log2(observes).mean().item():.3f} bits/caractère")
    with torch.no_grad():
        h_test = F.cross_entropy(W[a_test], b_test).item() / np.log(2)
    print(f"Entropie croisée de test du modèle appris : {h_test:.3f} bits/caractère")


if __name__ == "__main__":
    torch.manual_seed(0)
    partie_1()
    partie_2()
