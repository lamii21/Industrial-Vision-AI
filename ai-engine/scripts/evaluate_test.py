"""FINAL evaluation on the test split - single use (docs/phase_final_protocol.md).

Preconditions, checked BEFORE the test images are read:
1. the default model has been selected by the frozen rule (comparison.json, status "done")
   and that file is committed;
2. no tracked file is modified (every config, code file and decision is committed);
3. the output folder does not exist: it is created atomically and acts as a lock, so a
   second evaluation is refused.

Every main-seed run of every Phase 2-3 experiment is evaluated and every result is
reported. The SHA-256 of each checkpoint and the Git commit are recorded first.
Evaluation uses the training ``evaluate`` function (same AMP setting as validation), so
validation and test metrics are computed in the same conditions.

Usage (from ai-engine/):  python scripts/evaluate_test.py --confirm-final-evaluation
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from ivai.config import ENGINE_DIR, REPORTS_DIR, load_data_config
from ivai.data.dataset import NEUDataset, build_transforms, resolve_normalization
from ivai.evaluation.calibration import calibration_report
from ivai.evaluation.comparison import main_seed_runs, model_from_run
from ivai.evaluation.metrics import classification_metrics
from ivai.evaluation.plots import plot_confusion_matrix
from ivai.evaluation.stats import clopper_pearson, mcnemar_exact
from ivai.training.trainer import evaluate

OUT = REPORTS_DIR / "test_evaluation" / "final"
SELECTION = REPORTS_DIR / "comparison" / "phase3" / "comparison.json"
EXPERIMENTS = ["custom_cnn", "resnet50_ft", "mobilenetv2_ft", "mobilenetv2_scratch", "resnet50_probe",
               "mobilenetv2_probe"] + [f"{m}_{f}" for f in ("f010", "f025", "f050")
                                       for m in ("custom_cnn", "resnet50_ft", "mobilenetv2_ft")]
E1 = ["custom_cnn", "resnet50_ft", "mobilenetv2_ft"]
DEPLOYED_SEED = 42


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ENGINE_DIR, capture_output=True, text=True, check=True).stdout.strip()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-final-evaluation", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if not args.confirm_final_evaluation:
        raise SystemExit("Single-use final evaluation: pass --confirm-final-evaluation.")

    # ---- preconditions (no test image read yet) -------------------------------------
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))["selection"]
    if sel.get("status") != "done":
        raise SystemExit("The default model has not been selected (comparison.json).")
    if git("ls-files", str(SELECTION.relative_to(ENGINE_DIR))) == "" or git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("Commit every decision first: comparison.json must be tracked and no tracked file modified.")
    OUT.mkdir(parents=True, exist_ok=False)          # lock: a second run fails here
    classes = list(load_data_config().classes)
    runs = {}
    for exp in EXPERIMENTS:
        for d in main_seed_runs(REPORTS_DIR / "experiments" / exp):
            run = json.loads((d / "run.json").read_text(encoding="utf-8"))
            ckpt = ENGINE_DIR.parent / run["checkpoint"]
            runs[(exp, run["seed"])] = (run, hashlib.sha256(ckpt.read_bytes()).hexdigest())
    freeze = {"git_commit": git("rev-parse", "HEAD"), "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "default_model": sel["chosen"], "deployed_checkpoint_seed": DEPLOYED_SEED,
              "checkpoints_sha256": {f"{e}/seed_{s}": h for (e, s), (_, h) in runs.items()}}
    (OUT / "freeze.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")

    # ---- the only access to the test split ------------------------------------------
    raw = NEUDataset("test", transform=None, allow_test=True)
    files, y = raw.filenames, raw.targets.numpy()
    criterion = nn.CrossEntropyLoss()
    device = torch.device(args.device)
    results, correct = {}, {}
    for (exp, seed), (run, _) in runs.items():
        model, inp = model_from_run(run, device)
        mean, std = resolve_normalization(inp["normalization"])
        raw.transform = build_transforms(train=False, mean=mean, std=std, channels=inp["channels"])
        loader = DataLoader(raw, batch_size=64, shuffle=False)
        amp = bool(run["hyperparameters"].get("amp", True))
        res = evaluate(model, loader, criterion, device, amp)
        m = classification_metrics(res.y_true, res.y_pred, classes)
        cal = calibration_report(res.probs, res.y_true)
        k = m["n_errors"]
        results[f"{exp}/seed_{seed}"] = {
            "experiment": exp, "seed": seed, "accuracy": m["accuracy"], "f1_macro": m["f1_macro"], "n_errors": k,
            "error_rate_ci95": list(clopper_pearson(k, len(y))), "nll": cal["nll"], "brier": cal["brier"],
            "ece": cal["ece"]["value"], "per_class_recall": {c: v["recall"] for c, v in m["per_class"].items()},
            "confusion_matrix": m["confusion_matrix"],
            "val_accuracy": run["best_validation_metrics"]["accuracy"], "val_n_errors": run["best_validation_metrics"]["n_errors"],
            "val_nll": run["best_validation_metrics"]["loss"]}
        correct[(exp, seed)] = res.y_true == res.y_pred
        df = pd.DataFrame({"filename": files, "true": [classes[i] for i in res.y_true],
                           "pred": [classes[i] for i in res.y_pred], "confidence": res.probs.max(1),
                           **{f"p_{c}": res.probs[:, j] for j, c in enumerate(classes)}})
        (OUT / exp).mkdir(exist_ok=True)
        df.to_csv(OUT / exp / f"seed_{seed}_test_predictions.csv", index=False, float_format="%.6f")
        print(f"{exp:22s} seed {seed:4d}: test acc {m['accuracy']:.4f} ({k} errors) | val acc "
              f"{run['best_validation_metrics']['accuracy']:.4f} | NLL {cal['nll']:.4f}")

    # ---- summaries --------------------------------------------------------------------
    summary = {}
    for exp in EXPERIMENTS:
        rs = [results[f"{exp}/seed_{s}"] for s in (42, 123, 2026) if f"{exp}/seed_{s}" in results]
        summary[exp] = {k: {"mean": float(np.mean([r[k] for r in rs])), "std": float(np.std([r[k] for r in rs], ddof=1)),
                            "per_seed": [r[k] for r in rs]}
                        for k in ("accuracy", "f1_macro", "n_errors", "nll", "brier", "val_accuracy", "val_nll")}
        summary[exp]["min_class_recall_mean"] = float(min(np.mean([r["per_class_recall"][c] for r in rs]) for c in classes))
    mcnemar = {f"{a} vs {b} (seed {s})": mcnemar_exact(correct[(a, s)], correct[(b, s)])
               for i, a in enumerate(E1) for b in E1[i + 1:] for s in (42, 123, 2026)}
    deployed = results[f"{sel['chosen']}/seed_{DEPLOYED_SEED}"]
    report = {"freeze": freeze, "n_test_images": int(len(y)), "deployed_model": deployed, "summary": summary,
              "mcnemar_e1": mcnemar, "runs": results,
              "note": "Single use. Every frozen model is reported; no decision is revised after this evaluation."}
    (OUT / "test_results.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    plot_confusion_matrix(np.array(deployed["confusion_matrix"]), classes,
                          f"Test - {sel['chosen']} seed {DEPLOYED_SEED} (deployed model)", OUT / "confusion_deployed.png")

    md = ["# Final evaluation on the test split (single use)", "",
          f"Git commit {freeze['git_commit'][:7]}, {len(y)} test images, started {freeze['started_utc']}.",
          f"Default model (frozen rule, Phase 3 §10): **{sel['chosen']}**; deployed checkpoint: seed {DEPLOYED_SEED}.", "",
          "| Experiment | Test accuracy (mean ± sd) | Errors per seed | Test NLL | Min. class recall | Val accuracy | Val errors |",
          "|---|---|---|---|---|---|---|"]
    for exp, s in summary.items():
        md.append(f"| {exp} | {s['accuracy']['mean']:.4f} ± {s['accuracy']['std']:.4f} | "
                  f"{' / '.join(str(int(v)) for v in s['n_errors']['per_seed'])} | {s['nll']['mean']:.4f} | "
                  f"{s['min_class_recall_mean']:.3f} | {s['val_accuracy']['mean']:.4f} | "
                  f"{' / '.join(str(results[f'{exp}/seed_{x}']['val_n_errors']) for x in (42, 123, 2026))} |")
    lo, hi = deployed["error_rate_ci95"]
    md += ["", f"Deployed model: {deployed['n_errors']} errors / {len(y)} -> accuracy {deployed['accuracy']:.4f}, "
           f"error rate 95 % CI (Clopper-Pearson) [{lo:.4f}, {hi:.4f}].", "",
           "McNemar (E1, per seed): " + "; ".join(f"{k}: b={v['a_right_b_wrong']}, c={v['a_wrong_b_right']}, p={v['p_value']:.3g}" for k, v in mcnemar.items())]
    (OUT / "test_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
