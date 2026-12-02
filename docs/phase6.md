# Phase 6 : interprétabilité Grad-CAM

Grad-CAM est appliqué aux trois modèles d'E1 (checkpoints de la graine 42) sur les **images de validation**
uniquement. Le test n'est jamais utilisé pour l'analyse.

## 1. Méthode

Grad-CAM (Selvaraju et al., 2017), implémenté dans `ivai/explainability/gradcam.py` :

  α_k = moyenne spatiale de ∂y_c / ∂A_k,   CAM = ReLU(Σ_k α_k A_k), interpolée en bilinéaire à 200 × 200

- `y_c` est le **logit** de la classe expliquée, avant softmax, comme dans l'article.
- Couche cible : la dernière carte spatiale avant le pooling global.

| Modèle | Couche | Carte à 200 px | Taille d'une cellule |
|---|---|---|---|
| CNN personnalisé | `features[-1]` | 256 × 12 × 12 | environ 17 px |
| ResNet50 | `layer4` | 2048 × 7 × 7 | environ 29 px |
| MobileNetV2 | `features` | 1280 × 7 × 7 | environ 29 px |

**Lecture.**
- Les cartes de MobileNetV2 et ResNet50 sont plus floues que celles du CNN personnalisé. C'est une question
  de résolution de la couche (7 × 7 contre 12 × 12), pas de « qualité d'attention ».
- Une carte Grad-CAM montre les zones qui **augmentent le score d'une classe**. Ce n'est ni une
  segmentation, ni une preuve que le raisonnement du modèle est correct.

## 2. Vérifications (tests automatiques)

`tests/test_explainability_inference.py` contient 9 tests. Ils vérifient :
- **Exactitude** : avec une tête GAP + couche linéaire, Grad-CAM se réduit exactement à CAM (Zhou et al.,
  2016), car α_k = w_ck / (h·w). Le test compare les deux calculs (écart ≤ 1e-5).
- **Test de cohérence de randomisation du modèle** (Adebayo et al., 2018) : les cartes du modèle entraîné
  sont décorrélées de celles du même réseau à poids aléatoires (corrélation médiane < 0,5). La méthode ne
  se contente donc pas de refléter l'image.
- **Formes et sorties** : formes des cartes pour les 3 architectures, valeurs dans [0, 1].
- **Nettoyage** : hooks retirés, gradients remis à zéro, mode du modèle restauré.
- **Gel** : fonctionnement avec un backbone gelé (sonde linéaire).

## 3. Évaluation quantitative avec les boîtes NEU-DET

- La phase 1 a indexé les boîtes de défauts de NEU-DET pour les 1 800 images (`neu_cls_boxes.csv`).
- Pour chaque image de validation, on calcule la **part de l'énergie de la carte (classe vraie) située
  dans les boîtes** : c'est le pointing game par énergie de Wang et al. (Score-CAM, 2020).
- On la compare à la **surface couverte par les boîtes**, qui est le score d'une carte uniforme.
- Script : `scripts/explain_models.py`. Résultats dans `reports/explainability/phase6/`.

| Modèle | Énergie dans les boîtes | Surface des boîtes | Images au-dessus de la surface |
|---|---|---|---|
| CNN personnalisé | 0,510 | 0,410 | 88,5 % |
| ResNet50 (ft) | 0,506 | 0,410 | **95,6 %** |
| MobileNetV2 (ft, modèle par défaut) | 0,484 | 0,410 | 92,2 % |

| Classe | CNN | ResNet50 | MobileNetV2 | Surface des boîtes |
|---|---|---|---|---|
| crazing | 0,510 | 0,510 | 0,522 | 0,466 |
| inclusion | 0,242 | 0,399 | 0,309 | 0,246 |
| patches | 0,584 | 0,568 | 0,525 | 0,408 |
| pitted_surface | 0,862 | 0,859 | 0,858 | 0,810 |
| rolled-in_scale | 0,378 | 0,399 | 0,409 | 0,349 |
| scratches | 0,481 | 0,302 | 0,282 | 0,180 |

**Interprétation.**
- Pour les trois modèles, les cartes se concentrent **plus que le hasard** sur les défauts annotés, pour
  presque toutes les images.
- L'écart reste modéré pour trois raisons :
  - les défauts texturés (crazing, pitted_surface, rolled-in_scale) couvrent une grande partie de l'image,
    et les boîtes sont elles-mêmes larges ;
  - la carte 7 × 7 déborde des boîtes fines (rayures, inclusions) ;
  - les boîtes NEU-DET ne sont pas exhaustives.
- Le CNN personnalisé localise mieux les **rayures** (0,48 contre 0,28 à 0,30), grâce à sa carte plus fine.
  ResNet50 localise mieux les **inclusions**.
- Ces chiffres sont **descriptifs**. Ils n'entrent dans aucune décision.

## 3 bis. Localisation par cadres (approximative)

- **Méthode** (`ivai/explainability/localization.py`) : la carte Grad-CAM est seuillée à 0,5 fois son maximum
  (seuil fixé a priori, comme dans la procédure CAM de Zhou et al.), puis chaque région connexe donne un cadre.
- **Évaluation sur la validation** (`scripts/evaluate_localization.py`, résultats dans
  `reports/explainability/localization/`), avec les boîtes NEU-DET :

| Modèle | Pointing game | Recouvrement (union) | CorLoc (IoU ≥ 0,5) |
|---|---|---|---|
| CNN personnalisé | 68,1 % | 0,449 | 30,4 % |
| ResNet50 (ft) | 76,7 % | 0,450 | 21,1 % |
| MobileNetV2 (ft) | 63,0 % | 0,442 | 16,7 % |
| Référence : hasard / image entière | 41,0 % | 0,410 | 13,7 % |

- **Lecture.** Les modèles **pointent** bien le défaut, mais l'**étendue** des cadres reste grossière :
  - la carte ne fait que 7 × 7 pour les modèles préentraînés ;
  - NEU-DET découpe souvent un même défaut en plusieurs petites boîtes ;
  - le modèle a été entraîné à classer, pas à détecter.
- La localisation est donc présentée comme **approximative** dans l'application. Une localisation précise
  demanderait un modèle de détection entraîné sur les boîtes NEU-DET.

## 4. Analyse qualitative

**Figures.**
- `reports/explainability/phase6/gradcam_examples.png` : 2 exemples par classe, pour les 3 modèles.
- `reports/explainability/phase6/gradcam_errors.png` : les erreurs de validation.

**Observations.**
- **Taches (patches) et rayures** : les cartes suivent nettement les défauts annotés.
- **Défauts de texture** (crazing, pitted_surface) : les cartes sont diffuses. C'est cohérent avec des défauts
  répartis sur toute la surface.
- **Seule erreur des modèles de la graine 42 : `scratches_44`.** Le CNN personnalisé la classe en
  inclusion.
  - Sa carte pour « scratches » est bien centrée sur la rayure verticale, peu contrastée.
  - Le modèle voit donc la bonne zone, mais l'interprète comme une inclusion, dont la forme allongée est
    proche.
  - MobileNetV2 et ResNet50 classent correctement cette image, avec des cartes centrées sur la même zone.
- Cela confirme l'analyse de la phase 2 : cette image est ambiguë par nature (rayure faible, peu
  contrastée).

## 5. Utilisation dans l'application

- Le prédicteur partagé (`ivai/inference/predictor.py`) expose `gradcam` et `gradcam_png`.
- L'API renvoie la carte de n'importe quelle classe (`GET /api/inspections/{id}/gradcam?class_name=…`).
- Le frontend l'affiche en superposition. L'opérateur peut changer la classe expliquée, par exemple pour
  comparer « rayure » et « inclusion ».
