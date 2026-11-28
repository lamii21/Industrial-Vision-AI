# Phase 3 : comparaison des modèles (validation)

> Les résultats de validation ne sont pas une estimation indépendante de la généralisation (protocole §12). ECE descriptive uniquement.

| Expérience | Accuracy | F1 macro | Erreurs /270 | NLL | Brier | ECE (descr.) | Paramètres |
|---|---|---|---|---|---|---|---|
| custom_cnn | 0.9951 ± 0.0021 | 0.9951 ± 0.0021 | 1.3 ± 0.6 | 0.0251 ± 0.0026 | 0.0096 ± 0.0019 | 0.0108 ± 0.0012 | 389,862 |
| resnet50_ft | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0 ± 0.0 | 0.0003 ± 0.0002 | 0.0000 ± 0.0000 | 0.0003 ± 0.0002 | 23,520,326 |
| mobilenetv2_ft | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0 ± 0.0 | 0.0002 ± 0.0002 | 0.0000 ± 0.0000 | 0.0002 ± 0.0002 | 2,231,558 |
| mobilenetv2_scratch | 0.9988 ± 0.0021 | 0.9988 ± 0.0021 | 0.3 ± 0.6 | 0.0116 ± 0.0068 | 0.0052 ± 0.0042 | 0.0086 ± 0.0033 | 2,231,558 |
| resnet50_probe | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0 ± 0.0 | 0.0031 ± 0.0002 | 0.0005 ± 0.0001 | 0.0030 ± 0.0001 | 23,520,326 |
| mobilenetv2_probe | 0.9975 ± 0.0021 | 0.9975 ± 0.0021 | 0.7 ± 0.6 | 0.0070 ± 0.0005 | 0.0027 ± 0.0005 | 0.0057 ± 0.0003 | 2,231,558 |
| custom_cnn_f010 | 0.9802 ± 0.0119 | 0.9804 ± 0.0118 | 5.3 ± 3.2 | 0.0827 ± 0.0756 | 0.0315 ± 0.0234 | 0.0137 ± 0.0037 | 389,862 |
| custom_cnn_f025 | 0.9951 ± 0.0021 | 0.9951 ± 0.0021 | 1.3 ± 0.6 | 0.0264 ± 0.0062 | 0.0107 ± 0.0020 | 0.0099 ± 0.0040 | 389,862 |
| custom_cnn_f050 | 0.9963 ± 0.0000 | 0.9963 ± 0.0000 | 1.0 ± 0.0 | 0.0219 ± 0.0020 | 0.0085 ± 0.0004 | 0.0091 ± 0.0025 | 389,862 |
| resnet50_ft_f010 | 0.9951 ± 0.0057 | 0.9951 ± 0.0057 | 1.3 ± 1.5 | 0.0146 ± 0.0161 | 0.0082 ± 0.0093 | 0.0062 ± 0.0060 | 23,520,326 |
| resnet50_ft_f025 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0 ± 0.0 | 0.0015 ± 0.0018 | 0.0002 ± 0.0003 | 0.0014 ± 0.0017 | 23,520,326 |
| resnet50_ft_f050 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0 ± 0.0 | 0.0006 ± 0.0005 | 0.0001 ± 0.0001 | 0.0006 ± 0.0004 | 23,520,326 |
| mobilenetv2_ft_f010 | 0.9988 ± 0.0021 | 0.9988 ± 0.0021 | 0.3 ± 0.6 | 0.0059 ± 0.0039 | 0.0027 ± 0.0022 | 0.0048 ± 0.0031 | 2,231,558 |
| mobilenetv2_ft_f025 | 0.9988 ± 0.0021 | 0.9988 ± 0.0021 | 0.3 ± 0.6 | 0.0055 ± 0.0093 | 0.0022 ± 0.0038 | 0.0032 ± 0.0053 | 2,231,558 |
| mobilenetv2_ft_f050 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0 ± 0.0 | 0.0012 ± 0.0013 | 0.0002 ± 0.0002 | 0.0011 ± 0.0012 | 2,231,558 |

## E1 : comparaisons appariées

| Paire | d_s (NLL) | IC 95 % | Verdict NLL | McNemar p par graine |
|---|---|---|---|---|
| custom_cnn vs resnet50_ft | +0.0241, +0.0228, +0.0275 | [+0.0102, +0.0504] | B_better | 42: 1.000, 123: 1.000, 2026: 0.500 |
| custom_cnn vs mobilenetv2_ft | +0.0243, +0.0224, +0.0278 | [+0.0102, +0.0505] | B_better | 42: 1.000, 123: 1.000, 2026: 0.500 |
| resnet50_ft vs mobilenetv2_ft | +0.0002, -0.0004, +0.0003 | [-0.0001, +0.0002] | close | 42: 1.000, 123: 1.000, 2026: 1.000 |

## E2 : ablations

| Paire | d_s (NLL) | IC 95 % | Verdict NLL | McNemar p par graine |
|---|---|---|---|---|
| mobilenetv2_ft vs mobilenetv2_scratch | -0.0062, -0.0189, -0.0090 | [-0.0182, -0.0058] | A_better | 42: 1.000, 123: 1.000, 2026: 1.000 |
| resnet50_ft vs resnet50_probe | -0.0029, -0.0031, -0.0026 | [-0.0054, -0.0013] | A_better | 42: 1.000, 123: 1.000, 2026: 1.000 |
| mobilenetv2_ft vs mobilenetv2_probe | -0.0074, -0.0063, -0.0065 | [-0.0141, -0.0022] | A_better | 42: 1.000, 123: 1.000, 2026: 1.000 |

## Sélection (règle figée, §10)

```
{
  "status": "done",
  "chosen": "mobilenetv2_ft",
  "best_mean_errors": 0.0,
  "eligibility": {
    "custom_cnn": {
      "errors_ok": true,
      "recall_ok": true,
      "eligible": true
    },
    "resnet50_ft": {
      "errors_ok": true,
      "recall_ok": true,
      "eligible": true
    },
    "mobilenetv2_ft": {
      "errors_ok": true,
      "recall_ok": true,
      "eligible": true
    }
  },
  "eligible": [
    "custom_cnn",
    "resnet50_ft",
    "mobilenetv2_ft"
  ],
  "pairwise_nll": {
    "custom_cnn vs resnet50_ft": {
      "d_s": [
        0.02413098349768923,
        0.02281478070209659,
        0.0275146691212661
      ],
      "d_mean": 0.024820144440350633,
      "ci95": [
        0.010209323490640148,
        0.050409045569013086
      ],
      "verdict": "B_better",
      "n_boot": 10000,
      "bootstrap_seed": 0
    },
    "custom_cnn vs mobilenetv2_ft": {
      "d_s": [
        0.024333787945286685,
        0.022404287444136188,
        0.027824468984972463
      ],
      "d_mean": 0.02485418145813178,
      "ci95": [
        0.010198072184952943,
        0.05053983386574779
      ],
      "verdict": "B_better",
      "n_boot": 10000,
      "bootstrap_seed": 0
    },
    "resnet50_ft vs mobilenetv2_ft": {
      "d_s": [
        0.00020280444759745116,
        -0.0004104932579604029,
        0.0003097998637063662
      ],
      "d_mean": 3.403701778113816e-05,
      "ci95": [
        -8.020266595323744e-05,
        0.00015986316405807143
      ],
      "verdict": "close",
      "n_boot": 10000,
      "bootstrap_seed": 0
    }
  },
  "dominated": [
    "custom_cnn"
  ],
  "non_dominated": [
    "resnet50_ft",
    "mobilenetv2_ft"
  ],
  "latency_order": [
    "mobilenetv2_ft",
    "resnet50_ft"
  ],
  "latency_tie_broken_by_size": false,
  "rule": "docs/phase3_protocol.md \u00a710 (frozen)"
}
```

## E3 : courbes d'apprentissage (F1 macro moyen)

| Modèle | Fractions réelles | F1 | AUC F1 |
|---|---|---|---|
| custom_cnn | 0.1000, 0.2476, 0.5000, 1.0000 | 0.9804, 0.9951, 0.9963, 0.9951 | 0.8949 |
| resnet50_ft | 0.1000, 0.2476, 0.5000, 1.0000 | 0.9951, 1.0000, 1.0000, 1.0000 | 0.8996 |
| mobilenetv2_ft | 0.1000, 0.2476, 0.5000, 1.0000 | 0.9988, 0.9988, 1.0000, 1.0000 | 0.8997 |
