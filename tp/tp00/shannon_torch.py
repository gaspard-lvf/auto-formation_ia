"""TP 0 — Le même modèle bigramme de caractères, en PyTorch.

Objectif : une première prise en main des tenseurs PyTorch. Le modèle et les
résultats sont exactement ceux de shannon_numpy.py pour n = 2.

Usage :
    python3 shannon_torch.py [mon_texte.txt]
"""

import sys

import torch

from shannon_numpy import ALPHABET, lire_corpus


def main():
    corpus = lire_corpus(sys.argv[1] if len(sys.argv) > 1 else None)
    k = len(ALPHABET)
    vers_indice = {c: i for i, c in enumerate(ALPHABET)}
    x = torch.tensor([vers_indice[c] for c in corpus])
    coupure = int(0.9 * len(x))
    appr, test = x[:coupure], x[coupure:]

    # Comptes des bigrammes : on code la paire (a, b) par l'entier a*k + b,
    # puis torch.bincount compte les occurrences de chaque entier.
    paires = appr[:-1] * k + appr[1:]
    comptes = torch.bincount(paires, minlength=k * k).reshape(k, k).double()

    # Probabilités conditionnelles p(b | a), avec lissage additif.
    probas = (comptes + 0.1) / (comptes + 0.1).sum(dim=1, keepdim=True)

    # Entropie croisée sur la partie test, en bits par caractère.
    h = -torch.log2(probas[test[:-1], test[1:]]).mean()
    print(f"Bigramme (PyTorch) : {h.item():.2f} bits/caractère")

    # Génération : torch.multinomial tire un indice selon une loi donnée.
    g = torch.Generator().manual_seed(0)
    seq = [appr[0].item()]
    for _ in range(160):
        seq.append(torch.multinomial(probas[seq[-1]], 1, generator=g).item())
    print("".join(ALPHABET[i] for i in seq))


if __name__ == "__main__":
    main()
