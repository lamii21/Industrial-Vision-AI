# Évaluation finale sur le jeu de test

Évaluation **unique**, réalisée selon [phase_final_protocol.md](phase_final_protocol.md) : commit `583e89b`, démarrée le 2026-11-28T21:56:46+00:00, 270 images de test. Les empreintes SHA-256 des 45 checkpoints évalués sont enregistrées dans `ai-engine/reports/test_evaluation/final/freeze.json`. Aucune décision n'a été revue après cette évaluation.

## 1. Modèle déployé

**MobileNetV2 (ft)**, checkpoint de la graine 42 (choix gelé avant l'ouverture du test) :

- accuracy **1,0000** (0 erreur(s) sur 270), F1 macro 1,0000 ;
- taux d'erreur, intervalle de Clopper-Pearson à 95 % : [0,0000 ; 0,0136] ;
- NLL 0,0017, Brier 0,0009 ;
- en validation : accuracy 1,0000, 0 erreur(s).

Rappel par classe : crazing 1,000, inclusion 1,000, patches 1,000, pitted_surface 1,000, rolled-in_scale 1,000, scratches 1,000.

Matrice de confusion : `ai-engine/reports/test_evaluation/final/confusion_deployed.png`.

## 2. Tous les modèles gelés (moyenne ± écart-type sur 3 graines)

| Configuration | Accuracy test | Erreurs par graine | NLL test | Rappel min. | Accuracy validation |
|---|---|---|---|---|---|
| CNN personnalisé | 0,9951 ± 0,0043 | 2 / 0 / 2 | 0,0247 | 0,985 | 0,9951 |
| ResNet50 (ft) | 1,0000 ± 0,0000 | 0 / 0 / 0 | 0,0001 | 1,000 | 1,0000 |
| MobileNetV2 (ft) | 1,0000 ± 0,0000 | 0 / 0 / 0 | 0,0009 | 1,000 | 1,0000 |
| MobileNetV2 (depuis zéro) | 0,9926 ± 0,0037 | 1 / 3 / 2 | 0,0212 | 0,978 | 0,9988 |
| ResNet50 (sonde) | 1,0000 ± 0,0000 | 0 / 0 / 0 | 0,0041 | 1,000 | 1,0000 |
| MobileNetV2 (sonde) | 0,9975 ± 0,0021 | 1 / 0 / 1 | 0,0084 | 0,985 | 0,9975 |
| CNN personnalisé, 10 % du train | 0,9704 ± 0,0225 | 4 / 15 / 5 | 0,1268 | 0,926 | 0,9802 |
| ResNet50 (ft), 10 % du train | 0,9901 ± 0,0043 | 2 / 4 / 2 | 0,0317 | 0,970 | 0,9951 |
| MobileNetV2 (ft), 10 % du train | 0,9926 ± 0,0098 | 1 / 0 / 5 | 0,0206 | 0,970 | 0,9988 |
| CNN personnalisé, 25 % du train | 0,9975 ± 0,0043 | 0 / 2 / 0 | 0,0186 | 0,993 | 0,9951 |
| ResNet50 (ft), 25 % du train | 0,9926 ± 0,0098 | 5 / 0 / 1 | 0,0150 | 0,978 | 1,0000 |
| MobileNetV2 (ft), 25 % du train | 1,0000 ± 0,0000 | 0 / 0 / 0 | 0,0044 | 1,000 | 0,9988 |
| CNN personnalisé, 50 % du train | 0,9975 ± 0,0043 | 0 / 0 / 2 | 0,0158 | 0,993 | 0,9963 |
| ResNet50 (ft), 50 % du train | 1,0000 ± 0,0000 | 0 / 0 / 0 | 0,0010 | 1,000 | 1,0000 |
| MobileNetV2 (ft), 50 % du train | 0,9988 ± 0,0021 | 0 / 1 / 0 | 0,0037 | 0,993 | 1,0000 |

## 3. Comparaisons E1 sur le test (McNemar exact, descriptif)

| Paire et graine | A juste / B faux | A faux / B juste | p |
|---|---|---|---|
| custom_cnn vs resnet50_ft (seed 42) | 0 | 2 | 0.5 |
| custom_cnn vs resnet50_ft (seed 123) | 0 | 0 | 1 |
| custom_cnn vs resnet50_ft (seed 2026) | 0 | 2 | 0.5 |
| custom_cnn vs mobilenetv2_ft (seed 42) | 0 | 2 | 0.5 |
| custom_cnn vs mobilenetv2_ft (seed 123) | 0 | 0 | 1 |
| custom_cnn vs mobilenetv2_ft (seed 2026) | 0 | 2 | 0.5 |
| resnet50_ft vs mobilenetv2_ft (seed 42) | 0 | 0 | 1 |
| resnet50_ft vs mobilenetv2_ft (seed 123) | 0 | 0 | 1 |
| resnet50_ft vs mobilenetv2_ft (seed 2026) | 0 | 0 | 1 |

## 4. Lecture

- **Les conclusions de la validation se confirment** : les modèles préentraînés réentraînés en entier ne font aucune erreur sur les 3 graines ; le CNN obtient 0,9951. Écart moyen validation - test sur les 6 configurations à 100 % : 0,10 point.
- **L'écart de NLL persiste** : 0,0247 pour le CNN contre 0,0001 (ResNet50 ft) et 0,0009 (MobileNetV2 ft).
- **À signaler** : sur le test, la NLL de ResNet50 est plus faible que celle de MobileNetV2, jugés proches en validation. Le choix de MobileNetV2 (départagé par la latence) n'est pas revu, conformément au protocole.
- **Petites fractions** : variabilité plus forte (jusqu'à 15 erreurs pour une graine de CNN personnalisé, 10 % du train).
- Avec 270 images, une erreur vaut 0,37 point d'accuracy : un écart de 1 ou 2 images entre modèles n'est pas interprétable (protocole §11).
- Les valeurs de validation étaient biaisées à la hausse (choix du checkpoint, du nombre d'époques et du modèle) ; l'écart entre validation et test ci-dessus mesure ce biais sur ce dataset.
- Ces chiffres estiment la performance **sur NEU-CLS**. Ils ne garantissent pas la performance sur une autre ligne de production (autres aciers, caméras, éclairages).
- Tous les résultats sont rapportés, favorables ou non.
