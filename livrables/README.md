# Livrables - Industrial Vision AI

Équipe : **ELJABRI Lamiae et TEMMAR Inass**

| Livrable attendu | Où le trouver |
|---|---|
| **Code source (dépôt Git)** | Ce dépôt. Entraînement : `ai-engine/scripts/train.py` et les configurations `ai-engine/configs/*.yaml`. Analyse exploratoire : `ai-engine/notebooks/01_eda.ipynb`. |
| **Inférence temps réel (`app.py`)** | [`../app.py`](../app.py) : une image, un dossier, ou la surveillance d'un dossier alimenté par la ligne ; `python app.py serve` lance l'API web. |
| **Instructions d'exécution (README)** | [`../README.md`](../README.md), avec le détail dans `docs/` (une documentation par phase). |
| **Dataset et prétraitement** | `ai-engine/scripts/download_data.py` (téléchargement et vérification MD5), `prepare_splits.py` (index, doublons, split), `verify_splits.py` (8 contrôles anti-fuite) ; split versionné dans `ai-engine/datasets/splits/` (`neu_cls_train.csv`, `neu_cls_val.csv`, `neu_cls_test.csv`). |
| **requirements.txt** | [`../requirements.txt`](../requirements.txt), qui regroupe `ai-engine/requirements.txt` et `backend/requirements.txt`. |
| **Rapport écrit (20 à 30 pages)** | [`rapport/`](rapport/) : `.pdf` à envoyer, `.docx` modifiable (29 pages). |
| **Présentation orale (15 min)** | [`presentation/`](presentation/) : `.pptx` avec notes de l'orateur sur chaque diapositive, et `.pdf` (14 diapositives). |
| **Fiche expérimentale** | [`fiche_experimentale/`](fiche_experimentale/) : tableaux de métriques, courbes de perte d'entraînement et de validation, matrices de confusion (`.pdf` et `.docx`). |
| **Captures de l'application** | [`figures/screens/`](figures/screens/) |

## Régénérer les documents

Tous les chiffres sont lus dans les résultats versionnés (`ai-engine/reports/`). Pour tout régénérer,
par exemple après l'évaluation finale sur le test, qui est alors intégrée automatiquement :

```powershell
powershell -ExecutionPolicy Bypass -File livrables\src\build_all.ps1
```

Prérequis : l'environnement virtuel du projet, Node.js (`npm install` dans `livrables/src`, une seule
fois) et Microsoft Word et PowerPoint pour l'export PDF.

## Point en attente : l'évaluation finale sur le test

L'évaluation sur le jeu de test, à usage unique, n'a pas encore été lancée ; le rapport l'indique en section 5.11.
Deux commandes, depuis la racine du projet :

```powershell
cd ai-engine; python scripts/evaluate_test.py --confirm-final-evaluation; cd ..
powershell -ExecutionPolicy Bypass -File livrables\src\build_all.ps1
```

La seconde commande intègre automatiquement les résultats du test :
- dans le rapport : résumé, section 5.11 et conclusion ;
- dans la fiche expérimentale ;
- dans la présentation : une diapositive « Évaluation finale » ;
- et elle rédige `docs/phase_final.md`.

Ne créez jamais le dossier `ai-engine/reports/test_evaluation/final/` à la main : il sert de verrou, et
le script refuse de s'exécuter s'il existe déjà.
