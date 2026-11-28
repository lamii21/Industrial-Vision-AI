# Phase 6 - Grad-CAM on the validation set (descriptive)

Energy-based pointing game: share of the Grad-CAM mass (true class) inside the NEU-DET boxes; a uniform map would score the box area.

| Model | Images | Energy in boxes | Box area | Images above area | Val errors |
|---|---|---|---|---|---|
| custom_cnn | 270 | 0.510 | 0.410 | 88.5% | 1 |
| resnet50_ft | 270 | 0.506 | 0.410 | 95.6% | 0 |
| mobilenetv2_ft | 270 | 0.484 | 0.410 | 92.2% | 0 |

| Class | custom_cnn | resnet50_ft | mobilenetv2_ft | Box area |
|---|---|---|---|---|
| crazing | 0.510 | 0.510 | 0.522 | 0.466 |
| inclusion | 0.242 | 0.399 | 0.309 | 0.246 |
| patches | 0.584 | 0.568 | 0.525 | 0.408 |
| pitted_surface | 0.862 | 0.859 | 0.858 | 0.810 |
| rolled-in_scale | 0.378 | 0.399 | 0.409 | 0.349 |
| scratches | 0.481 | 0.302 | 0.282 | 0.180 |
