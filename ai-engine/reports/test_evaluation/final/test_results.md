# Final evaluation on the test split (single use)

Git commit 583e89b, 270 test images, started 2026-11-28T21:56:46+00:00.
Default model (frozen rule, Phase 3 §10): **mobilenetv2_ft**; deployed checkpoint: seed 42.

| Experiment | Test accuracy (mean ± sd) | Errors per seed | Test NLL | Min. class recall | Val accuracy | Val errors |
|---|---|---|---|---|---|---|
| custom_cnn | 0.9951 ± 0.0043 | 2 / 0 / 2 | 0.0247 | 0.985 | 0.9951 | 1 / 1 / 2 |
| resnet50_ft | 1.0000 ± 0.0000 | 0 / 0 / 0 | 0.0001 | 1.000 | 1.0000 | 0 / 0 / 0 |
| mobilenetv2_ft | 1.0000 ± 0.0000 | 0 / 0 / 0 | 0.0009 | 1.000 | 1.0000 | 0 / 0 / 0 |
| mobilenetv2_scratch | 0.9926 ± 0.0037 | 1 / 3 / 2 | 0.0212 | 0.978 | 0.9988 | 0 / 1 / 0 |
| resnet50_probe | 1.0000 ± 0.0000 | 0 / 0 / 0 | 0.0041 | 1.000 | 1.0000 | 0 / 0 / 0 |
| mobilenetv2_probe | 0.9975 ± 0.0021 | 1 / 0 / 1 | 0.0084 | 0.985 | 0.9975 | 1 / 1 / 0 |
| custom_cnn_f010 | 0.9704 ± 0.0225 | 4 / 15 / 5 | 0.1268 | 0.926 | 0.9802 | 4 / 9 / 3 |
| resnet50_ft_f010 | 0.9901 ± 0.0043 | 2 / 4 / 2 | 0.0317 | 0.970 | 0.9951 | 1 / 3 / 0 |
| mobilenetv2_ft_f010 | 0.9926 ± 0.0098 | 1 / 0 / 5 | 0.0206 | 0.970 | 0.9988 | 1 / 0 / 0 |
| custom_cnn_f025 | 0.9975 ± 0.0043 | 0 / 2 / 0 | 0.0186 | 0.993 | 0.9951 | 2 / 1 / 1 |
| resnet50_ft_f025 | 0.9926 ± 0.0098 | 5 / 0 / 1 | 0.0150 | 0.978 | 1.0000 | 0 / 0 / 0 |
| mobilenetv2_ft_f025 | 1.0000 ± 0.0000 | 0 / 0 / 0 | 0.0044 | 1.000 | 0.9988 | 1 / 0 / 0 |
| custom_cnn_f050 | 0.9975 ± 0.0043 | 0 / 0 / 2 | 0.0158 | 0.993 | 0.9963 | 1 / 1 / 1 |
| resnet50_ft_f050 | 1.0000 ± 0.0000 | 0 / 0 / 0 | 0.0010 | 1.000 | 1.0000 | 0 / 0 / 0 |
| mobilenetv2_ft_f050 | 0.9988 ± 0.0021 | 0 / 1 / 0 | 0.0037 | 0.993 | 1.0000 | 0 / 0 / 0 |

Deployed model: 0 errors / 270 -> accuracy 1.0000, error rate 95 % CI (Clopper-Pearson) [0.0000, 0.0136].

McNemar (E1, per seed): custom_cnn vs resnet50_ft (seed 42): b=0, c=2, p=0.5; custom_cnn vs resnet50_ft (seed 123): b=0, c=0, p=1; custom_cnn vs resnet50_ft (seed 2026): b=0, c=2, p=0.5; custom_cnn vs mobilenetv2_ft (seed 42): b=0, c=2, p=0.5; custom_cnn vs mobilenetv2_ft (seed 123): b=0, c=0, p=1; custom_cnn vs mobilenetv2_ft (seed 2026): b=0, c=2, p=0.5; resnet50_ft vs mobilenetv2_ft (seed 42): b=0, c=0, p=1; resnet50_ft vs mobilenetv2_ft (seed 123): b=0, c=0, p=1; resnet50_ft vs mobilenetv2_ft (seed 2026): b=0, c=0, p=1
