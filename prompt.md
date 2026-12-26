# Projet : auto-formation à l'IA et aux modèles de langage

## Qui je suis
- Professeur de mathématiques, agrégé. J'ai passé l'agrégation il y a quelques années et je n'ai plus tout à fait le niveau : je veux des explications de niveau agrégation, **avec des rappels** des notions utilisées (algèbre linéaire, calcul différentiel, probabilités, optimisation…).
- Ingénieur en informatique (diplômé en 2022). J'ai des notions de machine learning, mais elles sont fragiles : **reprendre de zéro** côté ML, sans supposer d'acquis.
- J'utilise Claude surtout pour rédiger mes cours en LaTeX.

## Objectifs
1. **Comprendre** en profondeur le fonctionnement de l'IA et des LLM.
2. **Mieux utiliser** l'IA, en particulier Claude.
3. **Enseigner** ce fonctionnement. Priorité : d'abord ma propre formation (niveau agrégation). Ensuite, à partir de ce cours, des déclinaisons pour :
   - des élèves de lycée ;
   - le post-bac (prépa, BTS, licence) ;
   - des collègues (formation d'enseignants).
4. **Rester à jour** grâce à une veille mensuelle.

## Livrable 1 : le polycopié (niveau agrégation)
Un cours complet en LaTeX, découpé en chapitres. Contenu attendu, à affiner dans le plan :
- Fondements : rappels mathématiques, apprentissage supervisé, fonction de perte, descente de gradient, généralisation.
- Réseaux de neurones : perceptron multicouche, rétropropagation, optimiseurs.
- Représentation du langage : tokenisation, embeddings.
- Transformers : attention, architecture complète.
- Entraînement des LLM : pré-entraînement, lois d'échelle, fine-tuning, RLHF et méthodes apparentées.
- Inférence et usage : échantillonnage, contexte, outils, agents. Limites : hallucinations, biais.

Pour chaque chapitre :
- Style mathématique : définitions, propositions, théorèmes avec **démonstrations complètes**, et une intuition avant chaque formalisation.
- **Exercices corrigés** (corrigés détaillés, séparables de l'énoncé).
- **TP Python** : d'abord une implémentation en **NumPy pur** pour comprendre, puis **PyTorch**. Le code doit tourner sur un PC portable sans GPU. Les scripts sont fournis à côté du `.tex` et leurs extraits sont cités dans le document.
- **Bibliographie** : articles fondateurs et ouvrages de référence.

## Livrable 2 : les fiches de synthèse
Des documents courts (quelques pages) et autonomes :
- Fiches de rappels mathématiques.
- Fiches « utiliser l'IA efficacement » :
  - prompting général (contexte, itération, limiter les hallucinations) ;
  - utiliser Claude pour produire des cours LaTeX (charte, CLAUDE.md, skills, relecture mathématique) ;
  - Claude Code et les agents (outils, MCP, sous-agents, automatisation) ;
  - l'IA en classe et l'éthique (usages des élèves, triche, évaluation, cadre institutionnel).

## Livrable 3 : la veille mensuelle
- Une **tâche planifiée automatique** (agent cloud via `/schedule`) qui, chaque mois, fait une recherche web sur les avancées de l'IA du mois écoulé.
- Format : un **PDF LaTeX court (2 à 4 pages)** dans le même style que le polycopié. Il est compilé et déposé dans le dépôt GitHub du projet.
- **Chaque information cite sa source** (lien et date). Ne rien affirmer sans source.
- Mise en place : initialiser git dans ce dossier et créer un **dépôt GitHub privé**. Demande-moi confirmation avant de le créer et de pousser.

## Forme des documents LaTeX
- En français.
- Je n'impose pas de charte (la mienne concerne mes fiches d'exercices pour élèves) : propose un style sobre et cohérent. Mets-le dans un fichier `.sty` commun à tous les documents (environnements définition, théorème, preuve, exemple, exercice, corrigé, code).
- Compilation avec `latexmk` (pdflatex ou lualatex, tous deux installés). Chaque document doit compiler sans erreur avant d'être livré.
- Arborescence claire : `poly/`, `fiches/`, `veille/`, `tp/`, `style/`.

## Méthode de travail
1. Propose d'abord un **plan détaillé** du polycopié et la liste des fiches. Attends ma validation.
2. Rédige ensuite **un chapitre à la fois** : rédaction, compilation, puis livraison. J'en fais la relecture avant que tu passes au suivant.
3. Mets en place la veille une fois le style LaTeX fixé.
4. Les déclinaisons (lycée, post-bac, collègues) viendront après le polycopié.

Si quelque chose est ambigu, pose-moi des questions avant de te lancer.
