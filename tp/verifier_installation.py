"""Vérifie que l'environnement Python des TP est complet."""

import importlib
import sys

print(f"Python {sys.version.split()[0]}")
ok = sys.version_info >= (3, 10)
for module in ["numpy", "matplotlib", "torch"]:
    try:
        m = importlib.import_module(module)
        print(f"  {module:<11} {m.__version__}")
    except ImportError:
        print(f"  {module:<11} MANQUANT")
        ok = False

if ok:
    import torch
    a = torch.randn(512, 512)
    print(f"  Produit matriciel 512×512 sur CPU : OK (norme {(a @ a).norm():.1f})")
    print("  Calcul sur GPU :", "disponible" if torch.cuda.is_available() else "non (inutile pour ces TP)")
print("Environnement complet." if ok else "Environnement incomplet : voir la section « Installation » du TP 0.")
