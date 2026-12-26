# Plan du polycopié et des fiches (proposition à valider)

## Principes d'ensemble
- **Fil conducteur :** chaque chapitre fournit un outil dont le suivant a besoin. Le chapitre 6 aboutit à un mini-GPT que vous aurez entièrement écrit vous-même.
- **Structure de chaque chapitre :**
  1. Motivation et intuition.
  2. Encadrés **« Rappel »** : uniquement les notions mathématiques utilisées dans le chapitre, avec renvoi vers la fiche correspondante.
  3. Exposé formel : définitions, propositions, théorèmes, preuves.
  4. Exercices, avec corrigés regroupés en fin de chapitre (on peut aussi les compiler à part).
  5. TP : NumPy d'abord, puis PyTorch.
  6. Pour aller plus loin : références commentées.
- **Volume visé :** 20 à 35 pages par chapitre, environ 250 pages au total.
- **Marqueurs (★) :** ils signalent les résultats qui servent ensuite pour l'enseignement (déclinaisons lycée, post-bac et collègues).

---

## Partie I : apprendre à partir de données

### Chapitre 0. Introduction et panorama
- Ce qu'est (et n'est pas) un modèle de langage : prédire le token suivant.
- Repères historiques : perceptron (1958), rétropropagation (1986), apprentissage profond (2012), Transformer (2017), GPT-3 (2020), assistants conversationnels (2022), modèles de raisonnement et agents (2024–2026).
- Notations du polycopié et carte des dépendances entre chapitres.

### Chapitre 1. Le cadre de l'apprentissage statistique
- Données, modèle, perte, risque, risque empirique, minimisation du risque empirique (ERM).
- **Régression linéaire.** Moindres carrés, équations normales, interprétation comme projection orthogonale. Théorème : existence de la solution, et unicité si et seulement si $X$ est de rang plein. Pseudo-inverse.
- **Lien avec les probabilités** ★. Maximum de vraisemblance gaussien = moindres carrés. Maximum de vraisemblance de Bernoulli = entropie croisée.
- **Régression logistique.** Sigmoïde, softmax, convexité de la log-perte (preuve par la hessienne).
- Généralisation : sur-apprentissage, compromis biais-variance (décomposition démontrée), régularisation $\ell^2$ (ridge) et son interprétation bayésienne, validation croisée.
- Borne de généralisation pour une classe finie (inégalité de Hoeffding et borne de l'union, démontrées).
- *Exercices :* calcul de la hessienne de la log-perte, ridge en forme close, décomposition biais-variance.
- *TP 1 :* régression linéaire et logistique en NumPy (forme close puis gradient), puis la même chose en PyTorch.

### Chapitre 2. Optimisation : la descente de gradient
- Rappels : convexité, fonction $L$-lisse, forte convexité, conditions d'optimalité.
- **Théorèmes de convergence**, avec preuves :
  - convexe et $L$-lisse : vitesse $O(1/k)$ ;
  - fortement convexe : vitesse linéaire ;
  - non convexe : convergence vers un point stationnaire, $\min_k \|\nabla f\|^2 = O(1/k)$.
- **Gradient stochastique (SGD).** Estimateur sans biais, convergence en espérance, conditions de Robbins–Monro.
- Moment (momentum, Nesterov), RMSProp, **Adam / AdamW** : lecture des mises à jour et rôle de la correction de biais.
- Pratique : taille du pas, warmup, décroissance cosinus, mini-lots.
- *TP 2 :* comparer GD, SGD, momentum et Adam sur une fonction de Rosenbrock et sur la régression logistique, avec visualisation des trajectoires.

### Chapitre 3. Réseaux de neurones et rétropropagation
- Perceptron, perceptron multicouche, fonctions d'activation (ReLU, GELU).
- **Théorème d'approximation universelle** (Cybenko–Hornik). Preuve par Hahn–Banach et le théorème de représentation de Riesz ★.
- **Différentiation automatique.** Graphe de calcul, mode direct et mode inverse, coût comparé. La rétropropagation est la règle de la chaîne en mode inverse (preuve) ★.
- Initialisation (Xavier, He) : argument de conservation de la variance.
- Connexions résiduelles, normalisation (LayerNorm), dropout.
- Gradients qui explosent ou s'évanouissent : argument spectral.
- *TP 3 :* écrire un mini moteur d'autodiff en NumPy (une classe `Valeur`), entraîner un perceptron multicouche dessus, puis le refaire en PyTorch et comparer.

## Partie II : modéliser le langage

### Chapitre 4. Le langage comme objet probabiliste
- Un modèle de langage est une loi de probabilité sur les suites de tokens. Factorisation autorégressive ★.
- Modèles $n$-grammes, lissage.
- **Entropie, entropie croisée, divergence de Kullback–Leibler, perplexité.** Inégalité de Gibbs démontrée. Minimiser l'entropie croisée revient à minimiser la KL ★.
- **Tokenisation.** Caractères, mots, sous-mots ; algorithme BPE, compression, effets sur le français et sur les mathématiques.
- **Plongements (embeddings).** Vecteurs, similarité cosinus, word2vec, géométrie des analogies.
- *TP 4 :* implémenter BPE, puis un modèle bigramme sur un corpus français du domaine public (Hugo, Molière…), et mesurer la perplexité.

### Chapitre 5. Le mécanisme d'attention
- Les limites des réseaux récurrents (rappel bref).
- **Attention par produit scalaire.** Requêtes, clés, valeurs ; l'attention comme moyenne pondérée « douce ».
- Proposition : pourquoi diviser par $\sqrt{d}$ (calcul de variance).
- Proposition : sans information de position, l'auto-attention est équivariante par permutation.
- Masque causal, attention multi-tête.
- **Encodages de position.** Sinusoïdal ; RoPE, présenté comme des rotations de $\mathbb{R}^2$ ★.
- *TP 5 :* une tête d'attention en NumPy, puis visualisation des poids d'attention.

### Chapitre 6. Le Transformer
- Le bloc complet : attention, résiduel, normalisation, réseau à propagation avant ; architecture décodeur seul (GPT).
- **Comptes :** nombre de paramètres et de FLOPs en fonction de $(d, L, V, T)$ ; complexité quadratique en la longueur $T$.
- Inférence : cache des clés et valeurs (KV cache).
- *TP 6 :* un mini-GPT. Passe avant en NumPy, puis entraînement en PyTorch sur CPU avec le corpus du TP 4, et génération de texte.

## Partie III : des modèles de langage aux assistants

### Chapitre 7. Entraîner un LLM
- Pré-entraînement : données, filtrage, objectif, ordres de grandeur.
- **Lois d'échelle.** Kaplan, puis Chinchilla. Répartition optimale du calcul entre taille du modèle et nombre de tokens, comme un problème d'optimisation sous contrainte résolu par les multiplicateurs de Lagrange ★.
- Précision mixte et parallélisme (aperçu).
- **Affinage supervisé.** **LoRA**, ou mises à jour de rang faible, justifiée par le théorème d'Eckart–Young (démontré).
- **Alignement :**
  - modèle de récompense de Bradley–Terry ;
  - gradient de politique (REINFORCE, dérivation complète) ;
  - RLHF avec pénalité KL et PPO ;
  - **DPO** : solution exacte du problème régularisé par KL (calcul variationnel démontré) ★ ;
  - IA constitutionnelle ;
  - apprentissage par renforcement avec récompenses vérifiables (modèles de raisonnement).
- *TP 7 :* affinage LoRA du mini-GPT, puis un DPO jouet.

### Chapitre 8. Inférence, raisonnement et agents
- **Décodage.** Glouton, température (proposition : limites $T \to 0$ et $T \to \infty$), top-$k$, top-$p$, recherche en faisceau.
- Fenêtre de contexte, apprentissage en contexte, chaîne de pensée, modèles de raisonnement.
- **Outils et agents.** Appel de fonctions, boucle agentique, protocole MCP.
- **RAG.** Plongements, recherche de plus proches voisins, similarité cosinus.
- Quantification et distillation.
- *TP 8 :* stratégies de décodage sur le mini-GPT, puis un mini-RAG sur vos propres cours LaTeX.

### Chapitre 9. Limites et questions ouvertes
- Hallucinations : origines, calibration.
- Biais, évaluation (benchmarks, contamination des données).
- **Interprétabilité.** Superposition, caractéristiques (features), autoencodeurs parcimonieux, circuits.
- Sécurité, coût énergétique, questions sociétales.
- Chapitre plus discursif, avec moins de théorèmes et davantage de références.

### Annexes
- A. Index des notations.
- B. Correspondance entre théorèmes du polycopié et thèmes de leçons d'agrégation (utile pour enseigner).
- C. Installation de l'environnement Python.

---

## Fiches de synthèse (2 à 6 pages chacune)

**Rappels mathématiques**
- R1. Algèbre linéaire : produit matriciel, normes, valeurs propres, SVD, Eckart–Young.
- R2. Calcul différentiel : différentielle, gradient, jacobienne, règle de la chaîne matricielle.
- R3. Probabilités et information : espérance, variance, maximum de vraisemblance, entropie, KL.
- R4. Optimisation : convexité, conditions d'optimalité, multiplicateurs de Lagrange.

**Utiliser l'IA efficacement**
- U1. Prompting : contexte, exemples, itération, vérification, limiter les hallucinations.
- U2. Claude pour produire des cours LaTeX : charte en `.sty`, `CLAUDE.md`, skills, relecture mathématique, compilation.
- U3. Claude Code et agents : outils, MCP, sous-agents, tâches planifiées.
- U4. L'IA en classe : usages des élèves, triche et évaluation, cadre institutionnel, éthique.

**En option** : une fiche-mémo d'une page par partie du polycopié, du type « le Transformer en une page ».

---

## Organisation des fichiers
```
style/coursia.sty          style commun (environnements, couleurs, code)
poly/main.tex              document maître (\include des chapitres)
poly/chapitres/ch00.tex …  un fichier par chapitre
fiches/R1-algebre.tex …    une fiche = un document autonome
tp/tp01/ …                 scripts NumPy et PyTorch de chaque TP
veille/AAAA-MM.tex         une veille par mois
```

## Bibliographie principale
- S. Prince, *Understanding Deep Learning*, MIT Press, 2023 (gratuit en ligne).
- C. Bishop & H. Bishop, *Deep Learning: Foundations and Concepts*, Springer, 2024.
- I. Goodfellow, Y. Bengio, A. Courville, *Deep Learning*, MIT Press, 2016.
- S. Shalev-Shwartz & S. Ben-David, *Understanding Machine Learning*, Cambridge, 2014.
- C.-A. Azencott, *Introduction au Machine Learning*, Dunod (en français).
- D. Jurafsky & J. Martin, *Speech and Language Processing* (3ᵉ édition, en ligne).
- Articles fondateurs, cités dans chaque chapitre : Vaswani et al. 2017 (Transformer), Kaplan et al. 2020, Hoffmann et al. 2022 (lois d'échelle), Ouyang et al. 2022 (RLHF), Rafailov et al. 2023 (DPO), Hu et al. 2021 (LoRA), Bai et al. 2022 (IA constitutionnelle), etc.
