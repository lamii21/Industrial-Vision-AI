# Évaluation finale sur le jeu de test : protocole (gelé avant l'ouverture du test)

Ce protocole applique le §12 de [phase3_protocol.md](phase3_protocol.md). Il est commité **avant** la
première lecture des images de test.

## 1. Ce qui est gelé avant l'ouverture

- Architectures, configurations, checkpoints de toutes les expériences des phases 2 et 3.
- Le modèle par défaut, choisi par la règle figée du §10 (`reports/comparison/phase3/comparison.json`).
- **Le checkpoint déployé : graine 42** du modèle par défaut. C'est le checkpoint mesuré en E4. Ce choix est
  fixé a priori. Il n'est pas fait sur la validation, car les trois graines y sont équivalentes.
- Le code d'évaluation (`scripts/evaluate_test.py`) et ce document.

## 2. Déroulé

1. `python scripts/evaluate_test.py --confirm-final-evaluation`. Avant de lire une seule image de test, le
   script vérifie que :
   - la sélection est faite et commitée ;
   - aucun fichier suivi n'est modifié ;
   - le dossier `reports/test_evaluation/final/` n'existe pas. Il est créé atomiquement et sert de
     verrou : une seconde exécution est refusée.
2. Le script enregistre le commit Git et le SHA-256 de chaque checkpoint (`freeze.json`).
3. **Tous** les runs principaux des 15 expériences sont évalués : 45 modèles, graines 42, 123 et 2026.
   L'évaluation passe par la fonction `evaluate` de l'entraînement, avec le même réglage AMP que la
   validation.

## 3. Ce qui est rapporté

- Pour chaque run :
  - accuracy, F1 macro, erreurs, intervalle de Clopper-Pearson du taux d'erreur ;
  - NLL, Brier, ECE (descriptive) ;
  - rappel par classe, matrice de confusion ;
  - rappel des valeurs de validation.
- Pour chaque expérience : moyenne et écart-type sur les 3 graines.
- McNemar exact entre les modèles d'E1, graine par graine (descriptif).
- **Tous les résultats sont publiés, favorables ou non.**

## 4. Règles

- **Aucune décision n'est revue après l'évaluation :**
  - ni le choix du modèle par défaut ;
  - ni les hyperparamètres ;
  - ni le checkpoint déployé.
- Le test n'est utilisé qu'**une fois**. Toute analyse ultérieure (par exemple Grad-CAM) se fait sur la
  validation.
- **Limite de résolution** (n = 270), comme au §11 :
  - 0 erreur donne un taux d'erreur dans [0 ; 1,36 %] à 95 % ;
  - un écart de 1 ou 2 images entre modèles n'est pas interprétable.
- Les chiffres de test sont l'estimation de la performance en généralisation **sur ce dataset**. Ce n'est pas
  une garantie en production : il faudrait d'autres conditions d'acquisition, d'autres aciers, d'autres
  caméras.
