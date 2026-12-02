# Localisation by Grad-CAM boxes (validation, descriptive)

Map threshold 0.5 of the maximum. Pointing game: maximum of the map inside an annotated box (chance = mean share of the image covered by the boxes). Union IoU: union of the Grad-CAM boxes vs union of the annotated boxes. CorLoc: strongest box with IoU >= 0.5 against one annotated box.

| Model | Pointing game | (chance) | Union IoU | (whole image) | CorLoc | (whole image) | CorLoc @0.3 | CorLoc @0.7 |
|---|---|---|---|---|---|---|---|---|
| custom_cnn | 68.1% | 41.0% | 0.449 | 0.410 | 30.4% | 13.7% | 22.6% | 15.2% |
| resnet50_ft | 76.7% | 41.0% | 0.450 | 0.410 | 21.1% | 13.7% | 17.0% | 22.2% |
| mobilenetv2_ft | 63.0% | 41.0% | 0.442 | 0.410 | 16.7% | 13.7% | 14.8% | 19.6% |

| Class | custom_cnn | resnet50_ft | mobilenetv2_ft | baseline |
|---|---|---|---|---|
| crazing | 6.7% | 2.2% | 2.2% | 0.0% |
| inclusion | 0.0% | 4.4% | 0.0% | 0.0% |
| patches | 48.9% | 28.9% | 11.1% | 2.2% |
| pitted_surface | 73.3% | 82.2% | 82.2% | 77.8% |
| rolled-in_scale | 2.2% | 4.4% | 2.2% | 2.2% |
| scratches | 51.1% | 4.4% | 2.2% | 0.0% |
