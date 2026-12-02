"""Collect every number used by the report, the experimental sheet and the slides into one
JSON file (``build/data.json``), read only from the versioned result files.

Run from the project root:  python livrables/src/export_data.py
The test-set results are included only if the single final evaluation has been run
(``ai-engine/reports/test_evaluation/final/test_results.json``).
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "ai-engine" / "reports"
OUT = Path(__file__).resolve().parent / "build"


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    comp = load(REP / "comparison" / "phase3" / "comparison.json")
    bench = load(REP / "benchmarks" / "phase3" / "benchmark.json")
    rob = load(REP / "robustness" / "phase3" / "robustness.json")
    cam = load(REP / "explainability" / "phase6" / "gradcam.json")
    loc = load(REP / "explainability" / "localization" / "localization.json")

    summaries = {}
    for exp, s in comp["summaries"].items():
        m = s["metrics"]
        summaries[exp] = {
            "acc": m["accuracy"]["mean"], "acc_sd": m["accuracy"]["std"], "acc_seeds": m["accuracy"]["per_seed"],
            "f1": m["f1_macro"]["mean"], "f1_sd": m["f1_macro"]["std"],
            "err_seeds": [int(v) for v in m["n_errors"]["per_seed"]], "err": m["n_errors"]["mean"],
            "nll": m["nll"]["mean"], "nll_sd": m["nll"]["std"], "brier": m["brier"]["mean"], "ece": m["ece"]["mean"],
            "best_epoch_seeds": [int(v) for v in m["best_epoch"]["per_seed"]],
            "min_recall": min(s["mean_recall_per_class"].values()), "recall": s["mean_recall_per_class"],
            "params": s["parameters"]["total"], "trainable": s["parameters"]["trainable"],
        }
    latency = {}
    for exp, b in bench["models"].items():
        lat = b["latency"]
        latency[exp] = {"gmac": b["gmac_200px"], "mb": b["state_dict_fp32_mb"], "params": b["parameters"]["total"],
                        **{k: v["median_of_medians_ms"] for k, v in lat.items()}}
    robust = {exp: {cond: v["accuracy"]["mean"] for cond, v in d.items()} for exp, d in rob["summary"].items()}
    pair = lambda d: {k: {"d_s": v["paired_nll"]["d_s"], "ci": v["paired_nll"]["ci95"], "verdict": v["paired_nll"]["verdict"],
                          "mcnemar_p": {s: x["p_value"] for s, x in v["mcnemar_per_seed"].items()}} for k, v in d.items()}
    data = {
        "summaries": summaries, "latency": latency, "robustness": robust, "gradcam": cam, "localization": loc,
        "pairwise_e1": pair(comp["pairwise_e1"]), "pairwise_e2": pair(comp["pairwise_e2"]),
        "selection": comp["selection"], "e3": comp["e3_learning_curves"],
        "bench_env": bench["environment"],
    }
    test = REP / "test_evaluation" / "final" / "test_results.json"
    data["test"] = load(test) if test.exists() else None
    (OUT / "data.json").write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")
    print(f"-> {OUT / 'data.json'} (test results: {'yes' if data['test'] else 'not yet'})")


if __name__ == "__main__":
    main()
