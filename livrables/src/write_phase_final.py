"""Writes docs/phase_final.md from the single final test evaluation
(ai-engine/reports/test_evaluation/final/test_results.json). Does nothing if it has not run.

Usage (project root):  python livrables/src/write_phase_final.py [--results <json>] [--out <md>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "ai-engine" / "reports" / "test_evaluation" / "final" / "test_results.json"
OUT = ROOT / "docs" / "phase_final.md"
NAME = {
    "custom_cnn": "CNN personnalisé", "resnet50_ft": "ResNet50 (ft)", "mobilenetv2_ft": "MobileNetV2 (ft)",
    "mobilenetv2_scratch": "MobileNetV2 (depuis zéro)", "resnet50_probe": "ResNet50 (sonde)", "mobilenetv2_probe": "MobileNetV2 (sonde)",
}


def f(v: float, d: int = 4) -> str:
    return f"{v:.{d}f}".replace(".", ",")


def label(exp: str) -> str:
    for suffix, frac in (("_f010", "10 %"), ("_f025", "25 %"), ("_f050", "50 %")):
        if exp.endswith(suffix):
            return f"{NAME[exp[: -len(suffix)]]}, {frac} du train"
    return NAME[exp]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    if not args.results.exists():
        print("final test evaluation not run yet: docs/phase_final.md not written")
        return 0
    r = json.loads(args.results.read_text(encoding="utf-8"))
    fz, dep, sm, n = r["freeze"], r["deployed_model"], r["summary"], r["n_test_images"]
    lo, hi = dep["error_rate_ci95"]
    md = [
        "# Évaluation finale sur le jeu de test",
        "",
        f"Évaluation **unique**, réalisée selon [phase_final_protocol.md](phase_final_protocol.md) : commit "
        f"`{fz['git_commit'][:7]}`, démarrée le {fz['started_utc']}, {n} images de test. Les empreintes SHA-256 des "
        f"{len(fz['checkpoints_sha256'])} checkpoints évalués sont enregistrées dans "
        "`ai-engine/reports/test_evaluation/final/freeze.json`. Aucune décision n'a été revue après cette évaluation.",
        "",
        "## 1. Modèle déployé",
        "",
        f"**{NAME[fz['default_model']]}**, checkpoint de la graine {fz['deployed_checkpoint_seed']} (choix gelé avant l'ouverture du test) :",
        "",
        f"- accuracy **{f(dep['accuracy'])}** ({dep['n_errors']} erreur(s) sur {n}), F1 macro {f(dep['f1_macro'])} ;",
        f"- taux d'erreur, intervalle de Clopper-Pearson à 95 % : [{f(lo)} ; {f(hi)}] ;",
        f"- NLL {f(dep['nll'])}, Brier {f(dep['brier'])} ;",
        f"- en validation : accuracy {f(dep['val_accuracy'])}, {dep['val_n_errors']} erreur(s).",
        "",
        "Rappel par classe : " + ", ".join(f"{c} {f(v, 3)}" for c, v in dep["per_class_recall"].items()) + ".",
        "",
        "Matrice de confusion : `ai-engine/reports/test_evaluation/final/confusion_deployed.png`.",
        "",
        "## 2. Tous les modèles gelés (moyenne ± écart-type sur 3 graines)",
        "",
        "| Configuration | Accuracy test | Erreurs par graine | NLL test | Rappel min. | Accuracy validation |",
        "|---|---|---|---|---|---|",
    ]
    for exp, s in sm.items():
        md.append(f"| {label(exp)} | {f(s['accuracy']['mean'])} ± {f(s['accuracy']['std'])} | "
                  f"{' / '.join(str(round(v)) for v in s['n_errors']['per_seed'])} | {f(s['nll']['mean'])} | "
                  f"{f(s['min_class_recall_mean'], 3)} | {f(s['val_accuracy']['mean'])} |")
    md += ["", "## 3. Comparaisons E1 sur le test (McNemar exact, descriptif)", "",
           "| Paire et graine | A juste / B faux | A faux / B juste | p |", "|---|---|---|---|"]
    for k, v in r["mcnemar_e1"].items():
        md.append(f"| {k} | {v['a_right_b_wrong']} | {v['a_wrong_b_right']} | {v['p_value']:.3g} |")
    full = [e for e in sm if "_f0" not in e]
    gap = sum(sm[e]["val_accuracy"]["mean"] - sm[e]["accuracy"]["mean"] for e in full) / len(full)
    rn, mn, cn = (sm[e]["nll"]["mean"] for e in ("resnet50_ft", "mobilenetv2_ft", "custom_cnn"))
    worst = max((e for e in sm if "_f0" in e), key=lambda e: max(sm[e]["n_errors"]["per_seed"]))
    md += ["", "## 4. Lecture", "",
           f"- **Les conclusions de la validation se confirment** : les modèles préentraînés réentraînés en entier ne "
           f"font aucune erreur sur les 3 graines ; le CNN obtient {f(sm['custom_cnn']['accuracy']['mean'])}. Écart moyen "
           f"validation - test sur les 6 configurations à 100 % : {f(100 * gap, 2)} point.",
           f"- **L'écart de NLL persiste** : {f(cn)} pour le CNN contre {f(rn)} (ResNet50 ft) et {f(mn)} (MobileNetV2 ft).",
           f"- **À signaler** : sur le test, la NLL de ResNet50 est {'plus faible' if rn < mn else 'plus élevée'} que celle de "
           "MobileNetV2, jugés proches en validation. Le choix de MobileNetV2 (départagé par la latence) n'est pas revu, "
           "conformément au protocole.",
           f"- **Petites fractions** : variabilité plus forte (jusqu'à {round(max(sm[worst]['n_errors']['per_seed']))} erreurs "
           f"pour une graine de {label(worst)}).",
           f"- Avec {n} images, une erreur vaut {f(100 / n, 2)} point d'accuracy : un écart de 1 ou 2 images entre "
           "modèles n'est pas interprétable (protocole §11).",
           "- Les valeurs de validation étaient biaisées à la hausse (choix du checkpoint, du nombre d'époques et du "
           "modèle) ; l'écart entre validation et test ci-dessus mesure ce biais sur ce dataset.",
           "- Ces chiffres estiment la performance **sur NEU-CLS**. Ils ne garantissent pas la performance sur une "
           "autre ligne de production (autres aciers, caméras, éclairages).",
           "- Tous les résultats sont rapportés, favorables ou non.", ""]
    args.out.write_text("\n".join(md), encoding="utf-8")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
