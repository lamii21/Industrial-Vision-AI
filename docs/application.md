# Phases 7 à 9 : inférence partagée, backend FastAPI et frontend React

## 1. Architecture

```
navigateur ──► frontend React (Vite, port 5173) ──/api──► backend FastAPI (port 8000)
                                                            │
                                                            ├── ivai.inference.Predictor ─► checkpoint du modèle par défaut
                                                            ├── ivai.explainability.GradCAM
                                                            └── SQLAlchemy ─► SQLite (défaut) ou PostgreSQL
```

**Principe de conformité (README).**
- Le modèle produit une **prédiction** (classe, probabilités, carte Grad-CAM).
- Le **statut de conformité** reste `pending_review` jusqu'à la décision d'un opérateur, qui le passe à
  `compliant` ou `non_compliant` et confirme ou corrige la classe du défaut.
- La prédiction n'est jamais modifiée.
- Une décision n'est jamais écrasée : une seconde revue renvoie 409.

## 2. Inférence partagée (`ai-engine/ivai/inference/predictor.py`)

- **Modèle** : reconstruit à partir d'un dossier de run (`run.json` + checkpoint). Aucun poids ImageNet
  n'est nécessaire et rien n'est téléchargé.
- **Modèle par défaut** : choisi par la règle figée de la phase 3, `mobilenetv2_ft`, checkpoint de la
  graine 42. Le backend le lit dans `reports/comparison/phase3/comparison.json`. La variable
  `IVAI_MODEL_RUN` permet d'en imposer un autre.
- **Prétraitement** : identique à l'évaluation de l'entraînement. Un test vérifie que le prédicteur
  reproduit les prédictions de validation de la phase 2.
- **Limites des fichiers** : 10 Mo et 4 096 px au maximum. Un fichier illisible est refusé (422).
- **Taille de l'image** : toute image est convertie en niveaux de gris. Une image qui ne fait pas
  200 × 200 est redimensionnée, avec un **avertissement** dans la réponse : le modèle n'a été validé que
  sur des images NEU-CLS de 200 × 200.

## 3. Backend (`backend/`)

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/api/health` | état du service |
| GET | `/api/model` | modèle chargé, classes, avertissement |
| POST | `/api/inspections` | envoi d'une image (multipart `file`), prédiction, enregistrement |
| GET | `/api/inspections?status=&predicted_class=&limit=&offset=` | historique filtrable |
| GET | `/api/inspections/{id}` | détail |
| GET | `/api/inspections/{id}/image` | image d'origine |
| GET | `/api/inspections/{id}/gradcam?class_name=&boxes=` | carte Grad-CAM (PNG) pour une classe, avec ou sans cadres |
| GET | `/api/inspections/{id}/localization?class_name=` | cadres de localisation approximative (pixels de l'image 200 × 200) |
| PUT | `/api/inspections/{id}/review` | décision de l'opérateur (statut, classe confirmée, nom, commentaire) |
| GET | `/api/stats` | effectifs par statut et par classe, taux d'accord opérateur / modèle |
| GET | `/api/reports/quality.html?status=&date_from=&date_to=` | rapport de contrôle qualité imprimable (enregistrable en PDF depuis le navigateur) |
| GET | `/api/reports/quality.csv?status=&date_from=&date_to=` | même rapport en CSV (ouvrable dans Excel) |

- **Documentation interactive** : http://localhost:8000/docs.
- **Variables d'environnement** : voir `backend/app/config.py`.
  - `IVAI_DATABASE_URL` : SQLite par défaut, dans `backend/data/`, non versionné. Pour PostgreSQL :
    `postgresql+psycopg://…`, après avoir installé le pilote `psycopg`.
  - `IVAI_STORAGE_DIR`, `IVAI_MODEL_RUN`, `IVAI_DEVICE` (par défaut `cpu`), `IVAI_CORS_ORIGINS`.
- **Concurrence** : les hooks de Grad-CAM ne supportent pas des appels simultanés sur un modèle partagé.
  L'inférence est donc protégée par un verrou. C'est suffisant pour un poste d'inspection, mais pas pour
  une charge élevée.

## 4. Frontend (`frontend/`)

React 18 + TypeScript + Vite, sans bibliothèque d'interface.

**Écran « Nouvelle inspection ».**
- Envoi d'une image.
- Prédiction avec les probabilités de toutes les classes.
- Carte Grad-CAM superposée ; l'opérateur peut changer la classe expliquée ou la masquer.
- Avertissements éventuels.
- Formulaire de revue : défaut constaté, nom de l'opérateur, commentaire, boutons Conforme / Non conforme.

**Caméra.** Le bouton « Utiliser la caméra » (ou le lien direct `#camera`) affiche la webcam avec un carré de visée. « Capturer et analyser » envoie le carré, redimensionné à 200 × 200, comme une image importée.

**Localisation.** Les cadres déduits du Grad-CAM sont superposés à l'image (case à cocher), avec la mention « approximative ».

**Écran « Historique ».**
- Statistiques et filtre par statut.
- Boutons « Rapport de contrôle qualité » (page imprimable) et « Exporter en CSV », qui suivent le filtre.
- Tableau des inspections ; un clic ouvre le détail et la revue si elle est en attente.

**Autres points.**
- Le bandeau rappelle que la prédiction n'est pas une décision de conformité.
- Interface en français, avec thème clair et sombre (suit le système).

## 5. Lancement (Windows, PowerShell, depuis la racine du projet)

```powershell
# backend (une fois : pip install -r backend/requirements.txt)
.\.venv\Scripts\Activate.ps1
uvicorn backend.app.main:app --port 8000      # ou : python app.py serve

# frontend (autre terminal ; une fois : cd frontend; npm install)
cd frontend
npm run dev          # http://localhost:5173
```

## 5 bis. Inférence temps réel en ligne de commande (`app.py`)

| Commande | Rôle |
|---|---|
| `python app.py image <fichier> [--gradcam DIR]` | une image : classe, probabilités, latence, carte Grad-CAM avec cadres |
| `python app.py folder <dossier> [--csv preds.csv]` | toutes les images d'un dossier |
| `python app.py watch <dossier>` | traite chaque nouvelle image déposée par le système d'acquisition |
| `python app.py camera [--source 0]` | caméra en direct : carré de visée, classe, confiance, Grad-CAM et cadres, FPS et latence. Touches : `q` quitter, `g` Grad-CAM, `s` capture |
| `python app.py camera --source video.mp4 --no-window` | même chose sur un fichier vidéo, sans affichage (tests) |

Sur le CPU (4 threads), le modèle met environ 10 ms par image sans Grad-CAM. Avec Grad-CAM, la caméra de
développement tourne à environ 18 images par seconde.

## 6. Tests

| Partie | Commande | Résultat |
|---|---|---|
| Moteur IA | `cd ai-engine; python -m pytest` | 150 réussis |
| Backend et `app.py` | `python -m pytest backend/tests` | 11 réussis (base SQLite et stockage temporaires ; localisation, rapports, mode caméra sur une vidéo générée) |
| Frontend | `cd frontend; npm test` | 8 réussis (séparation prédiction / statut, revue, avertissements, cadres de localisation, caméra indisponible) |
| Build frontend | `npm run build` | réussi, environ 153 Ko de JS (49 Ko compressé) |

**Vérification de bout en bout du backend** (serveur réel, modèle `mobilenetv2_ft`, images de
**validation**) :
- l'envoi de `scratches_44.jpg` donne « scratches » à 0,974, statut `pending_review` ;
- la carte Grad-CAM est servie en PNG ;
- la revue opérateur est enregistrée avec un nom accentué ;
- une seconde revue est refusée ;
- un fichier qui n'est pas une image est refusé (422) ;
- les statistiques sont cohérentes.

`npm audit` signale **0 vulnérabilité** : vite 6.4.6 et vitest 4.1.12, versions corrigées.

## 7. Limites et suites possibles

- **Docker et PostgreSQL** ne sont pas installés sur la machine de développement. Le backend fonctionne en
  SQLite, et le passage à PostgreSQL ne demande qu'une URL. Aucun Dockerfile n'est fourni : il n'aurait
  pas pu être testé ici.
- **Authentification** : le nom de l'opérateur est saisi librement. En production, il faudrait une
  authentification (SSO de l'usine) et des rôles.
- **Localisation approximative** : les cadres viennent du Grad-CAM d'un modèle entraîné à classer. Sur la validation, le maximum de la carte tombe dans une boîte NEU-DET pour 63 à 77 % des images (41 % au hasard), mais l'étendue des cadres reste grossière. Une localisation précise demanderait un modèle de détection entraîné sur les boîtes.
- **Caméra** : les images d'une webcam diffèrent des conditions de NEU-CLS ; les prédictions y sont indicatives.
- **Domaine de validité** : le modèle n'est validé que sur NEU-CLS (200 × 200, niveaux de gris, 6 classes).
  Il ne sait pas répondre « pas de défaut » ou « défaut inconnu ».
- **Sensibilité au flou** : E5 a montré une forte sensibilité au flou. L'acquisition doit donc être
  maîtrisée.
