"""Quality-control reports: CSV export and a printable, self-contained HTML report.

The report separates what the model predicted from what the operator decided, and states
the limits of the system. Print the HTML page to PDF from the browser if a PDF is needed.
"""

from __future__ import annotations

import csv
import html
import io
from collections import Counter
from datetime import datetime, timezone

from .db import Inspection

CLASS_FR = {"crazing": "Craquelures", "inclusion": "Inclusion", "patches": "Taches", "pitted_surface": "Surface piquée",
            "rolled-in_scale": "Calamine incrustée", "scratches": "Rayures"}
STATUS_FR = {"pending_review": "En attente de revue", "compliant": "Conforme", "non_compliant": "Non conforme"}
COLUMNS = ["id", "created_at", "original_filename", "sha256", "model_experiment", "model_run", "predicted_class",
           "confidence", "status", "reviewed_class", "corrected", "reviewer", "reviewed_at", "review_comment", "warnings"]


def pct(p: float) -> str:
    """French percentage; extreme values bounded instead of rounding to a misleading 100 %."""
    if p >= 0.99995:
        return "&gt; 99,99 %"
    return f"{100 * p:.{2 if p >= 0.999 else 1}f} %".replace(".", ",")


def _row(i: Inspection) -> dict:
    return {"id": i.id, "created_at": i.created_at.isoformat(timespec="seconds") if i.created_at else "",
            "original_filename": i.original_filename, "sha256": i.sha256, "model_experiment": i.model_experiment,
            "model_run": i.model_run, "predicted_class": i.predicted_class, "confidence": f"{i.confidence:.6f}",
            "status": i.status, "reviewed_class": i.reviewed_class or "",
            "corrected": "" if i.reviewed_class is None else str(i.reviewed_class != i.predicted_class).lower(),
            "reviewer": i.reviewer or "", "reviewed_at": i.reviewed_at.isoformat(timespec="seconds") if i.reviewed_at else "",
            "review_comment": i.review_comment or "", "warnings": " | ".join(i.warnings or [])}


def to_csv(items: list[Inspection]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    w.writeheader()
    for i in items:
        w.writerow(_row(i))
    return "﻿" + buf.getvalue()  # BOM: accents displayed correctly when opened in Excel


def summary(items: list[Inspection]) -> dict:
    reviewed = [i for i in items if i.status != "pending_review"]
    agree = sum(i.reviewed_class == i.predicted_class for i in reviewed)
    return {"total": len(items), "by_status": Counter(i.status for i in items),
            "by_predicted": Counter(i.predicted_class for i in items),
            "by_confirmed": Counter(i.reviewed_class for i in reviewed),
            "reviewed": len(reviewed), "agreement": agree / len(reviewed) if reviewed else None,
            "corrections": [i for i in reviewed if i.reviewed_class != i.predicted_class]}


def to_html(items: list[Inspection], filters: dict, model_info: dict) -> str:
    s = summary(items)
    e = html.escape
    now = datetime.now(timezone.utc).astimezone().strftime("%d/%m/%Y %H:%M")
    fmt = lambda d: d.astimezone().strftime("%d/%m/%Y %H:%M") if d else ""
    flt = ", ".join(f"{k} : {e(str(v))}" for k, v in filters.items() if v) or "aucun (toutes les inspections)"
    rows = "\n".join(
        f"<tr><td>{i.id}</td><td>{fmt(i.created_at)}</td><td>{e(i.original_filename)}</td>"
        f"<td>{e(CLASS_FR.get(i.predicted_class, i.predicted_class))}</td><td class='num'>{pct(i.confidence)}</td>"
        f"<td><span class='st st-{i.status}'>{STATUS_FR[i.status]}</span></td>"
        f"<td>{e(CLASS_FR.get(i.reviewed_class, i.reviewed_class or ''))}{' <b>(corrigé)</b>' if i.reviewed_class and i.reviewed_class != i.predicted_class else ''}</td>"
        f"<td>{e(i.reviewer or '')}</td><td>{e(i.review_comment or '')}</td></tr>" for i in items)
    cls_rows = "\n".join(
        f"<tr><td>{e(CLASS_FR.get(c, c))}</td><td class='num'>{s['by_predicted'].get(c, 0)}</td>"
        f"<td class='num'>{s['by_confirmed'].get(c, 0)}</td></tr>" for c in CLASS_FR)
    agree = "–" if s["agreement"] is None else f"{100 * s['agreement']:.0f} % ({s['reviewed']} revues)"
    return f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rapport de contrôle qualité</title>
<style>
 :root {{ --ink:#17202b; --muted:#5a6676; --line:#d8dde4; --ok:#17784a; --ko:#b42318; --pending:#a15c00; }}
 body {{ font: 13px/1.45 "Segoe UI", system-ui, sans-serif; color: var(--ink); margin: 24px; background: #fff; }}
 h1 {{ font-size: 20px; margin: 0 0 4px; }} h2 {{ font-size: 15px; margin: 22px 0 8px; }}
 .muted {{ color: var(--muted); }} .tiles {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; }}
 .tile {{ border: 1px solid var(--line); border-radius: 8px; padding: 8px 14px; min-width: 120px; }}
 .tile b {{ display: block; font-size: 20px; }}
 table {{ border-collapse: collapse; width: 100%; }} th, td {{ border-bottom: 1px solid var(--line); padding: 5px 6px; text-align: left; vertical-align: top; }}
 th {{ background: #f2f5f9; font-size: 12px; }} .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
 .st {{ font-weight: 600; }} .st-compliant {{ color: var(--ok); }} .st-non_compliant {{ color: var(--ko); }} .st-pending_review {{ color: var(--pending); }}
 .note {{ border-left: 4px solid #1f5fd1; background: #eef3fc; padding: 8px 12px; margin-top: 14px; }}
 .print {{ float: right; padding: 6px 12px; border: 1px solid var(--line); border-radius: 6px; background: #fff; cursor: pointer; }}
 @media print {{ .print {{ display: none; }} body {{ margin: 10mm; }} tr {{ break-inside: avoid; }} }}
</style></head><body>
<button class="print" onclick="window.print()">Imprimer / PDF</button>
<h1>Rapport de contrôle qualité</h1>
<div class="muted">Industrial Vision AI · généré le {now} · filtres : {flt}</div>
<div class="muted">Modèle : {e(str(model_info.get('experiment', '')))} ({e(str(model_info.get('architecture', '')))}, {e(str(model_info.get('run', '')))})</div>
<div class="tiles">
 <div class="tile">Inspections<b>{s['total']}</b></div>
 <div class="tile">En attente de revue<b>{s['by_status'].get('pending_review', 0)}</b></div>
 <div class="tile">Conformes<b>{s['by_status'].get('compliant', 0)}</b></div>
 <div class="tile">Non conformes<b>{s['by_status'].get('non_compliant', 0)}</b></div>
 <div class="tile">Accord opérateur / modèle<b>{agree}</b></div>
</div>
<h2>Défauts par classe</h2>
<table style="max-width:520px"><tr><th>Classe</th><th class="num">Prédits par le modèle</th><th class="num">Confirmés par l'opérateur</th></tr>
{cls_rows}</table>
<h2>Corrections de l'opérateur ({len(s['corrections'])})</h2>
<p>{'Aucune.' if not s['corrections'] else ', '.join(f"#{i.id} {e(CLASS_FR.get(i.predicted_class, i.predicted_class))} → {e(CLASS_FR.get(i.reviewed_class, i.reviewed_class))}" for i in s['corrections'])}</p>
<h2>Détail des inspections</h2>
<table><tr><th>#</th><th>Date</th><th>Fichier</th><th>Prédiction</th><th class="num">Confiance</th><th>Statut</th><th>Défaut confirmé</th><th>Opérateur</th><th>Commentaire</th></tr>
{rows or '<tr><td colspan="9" class="muted">Aucune inspection pour ces filtres.</td></tr>'}</table>
<div class="note">La prédiction du modèle n'est pas une décision de conformité : seul le statut attribué par l'opérateur fait foi.
Le modèle a été validé sur le jeu de données NEU-CLS (images 200 × 200 en niveaux de gris, 6 classes de défauts) ; il ne
reconnaît pas l'absence de défaut ni les défauts hors de ces classes.</div>
</body></html>"""
