# Industrial Vision AI – Smart Quality Inspection

Plateforme de classification automatique des défauts de surface sur des tôles d'acier
(dataset **NEU-CLS**), avec CNN personnalisé, ResNet50 et MobileNetV2, interprétabilité
Grad-CAM et application web (FastAPI + React).

> **Statut : projet terminé** (phases 1 à 9 et évaluation finale unique sur le jeu de test).
>
> - **Modèle par défaut : MobileNetV2 préentraîné ImageNet et réentraîné en entier** (`mobilenetv2_ft`),
>   choisi par une règle de sélection figée avant les résultats ; 26 ms par image sur CPU.
> - **Test (270 images, utilisé une seule fois) : 0 erreur pour le modèle déployé** (accuracy 1,0000 ;
>   taux d'erreur dans [0 ; 1,36 %] à 95 %). Le CNN personnalisé (baseline) obtient 0,9951 ± 0,0043.
> - Détails : [docs/phase_final.md](docs/phase_final.md) et [docs/phase_final_protocol.md](docs/phase_final_protocol.md).
>
> Documentation :
> - [phase 1](docs/phase1.md) : données ;
> - [phase 2](docs/phase2.md) : baseline ;
> - [phase 3](docs/phase3.md) et son [protocole](docs/phase3_protocol.md) : comparaison des modèles ;
> - [phase 6](docs/phase6.md) : Grad-CAM ;
> - [application](docs/application.md) : inférence, API FastAPI, interface React ;
> - [évaluation finale](docs/phase_final.md) : résultats sur le jeu de test.

## Principe de conformité

Le modèle produit une **prédiction** (classe + score de confiance). Ce n'est **pas** une
décision de conformité : le statut final d'une pièce est attribué ou validé par un
opérateur qualité. L'application distingue toujours :
`prédiction du modèle` ≠ `statut de conformité validé`.

## Structure

```
projet/
├── ai-engine/                 # moteur Deep Learning (paquet Python « ivai »)
│   ├── ivai/
│   │   ├── config.py          # chemins + chargement de configs/data.yaml
│   │   ├── data/              # téléchargement, index, doublons, split, vérifications
│   │   ├── models/            # custom_cnn, resnet50, mobilenetv2 (+ registre)
│   │   ├── training/          # boucle d'entraînement (AMP, early stopping, déterminisme)
│   │   ├── evaluation/        # métriques, calibration, statistiques appariées, benchmark
│   │   ├── explainability/    # Grad-CAM
│   │   └── inference/         # prédicteur partagé avec le backend
│   ├── configs/               # data.yaml + une configuration par modèle
│   ├── scripts/               # données, entraînement, comparaison, benchmark, Grad-CAM, évaluation finale
│   ├── notebooks/01_eda.ipynb # exploration des données
│   ├── datasets/
│   │   ├── raw/               # (non versionné) archive + images extraites
│   │   ├── processed/         # (non versionné) train/val/test/<classe>/
│   │   └── splits/            # (versionné) CSV du split + index + métadonnées
│   ├── reports/               # résultats versionnés (runs, comparaisons, figures)
│   ├── tests/                 # pytest
│   ├── requirements.txt
│   └── pyproject.toml
├── backend/                   # API FastAPI (SQLite par défaut, PostgreSQL possible)
├── frontend/                  # interface React + TypeScript (Vite)
├── artifacts/models/          # poids entraînés (non versionnés)
└── docs/
```

## Démarrage rapide (Windows, PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r ai-engine/requirements.txt
pip install -e ai-engine

cd ai-engine
python scripts/check_env.py        # versions + test réel sur GPU
python scripts/download_data.py    # télécharge NEU-CLS + vérifie le MD5
python scripts/prepare_splits.py   # index, doublons, split stratifié 70/15/15
python scripts/verify_splits.py    # contrôles anti-fuite (doit afficher 8/8)
python -m pytest                   # tests unitaires
jupyter lab notebooks/01_eda.ipynb
```

Le détail et l'explication de chaque commande sont dans [docs/phase1.md](docs/phase1.md).

## Lancer l'application

Il faut que les checkpoints soient présents dans `artifacts/models/` (ils ne sont pas versionnés : les
recréer avec `scripts/train.py`, voir [docs/phase3.md](docs/phase3.md)). Toutes les dépendances Python :
`pip install -r requirements.txt` (après PyTorch, voir plus haut).

**Inférence temps réel en ligne de commande (`app.py`, depuis la racine) :**

```powershell
python app.py image chemin\image.jpg                   # une image : classe, probabilités, latence
python app.py image chemin\image.jpg --gradcam sortie  # + carte Grad-CAM en PNG
python app.py folder chemin\dossier --csv preds.csv    # toutes les images d'un dossier
python app.py watch chemin\dossier_ligne               # traite chaque nouvelle image déposée (Ctrl+C)
python app.py camera                                   # caméra en direct : classe, Grad-CAM, cadres, FPS (q pour quitter)
```

Options : `--device cuda`, `--threads 4` (par défaut), `--model-run <dossier de run>`. Environ 40 ms par
image sur CPU, décodage compris.

**Application web :**

```powershell
python app.py serve                             # API : http://localhost:8000/docs
cd frontend; npm install; npm run dev           # interface : http://localhost:5173
```

L'interface permet d'importer une image ou d'utiliser la caméra. Elle affiche la localisation approximative des défauts
et génère des rapports de contrôle qualité (page imprimable ou CSV) depuis l'historique.

Détails, routes et limites : [docs/application.md](docs/application.md).

## Livrables

Rapport écrit, présentation orale, fiche expérimentale et captures : [livrables/](livrables/README.md).

## Dataset

NEU surface defect database, Northeastern University (Song K., Yan Y. et al.).
Miroir utilisé : [Figshare – NEU-CLS](https://figshare.com/articles/dataset/NEU-CLS/28903550) (CC BY 4.0).
À citer : Song & Yan, *Applied Surface Science*, 2013 ; Bao et al., *IEEE TIM*, 2021.
