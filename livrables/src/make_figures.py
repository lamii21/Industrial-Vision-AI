"""Diagrams for the report and the slides (project pipeline, software architecture).
Run from the project root:  python livrables/src/make_figures.py"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "figures"
INK, MUTED, ACCENT, SOFT, LINE = "#17202b", "#5a6676", "#1f5fd1", "#e8effc", "#c9d1db"


def box(ax, x, y, w, h, title, sub="", fill="white", edge=LINE, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=1.4, edgecolor=edge, facecolor=fill))
    ax.text(x + w / 2, y + h / 2 + (0.13 if sub else 0), title, ha="center", va="center", fontsize=10.5,
            color=INK, weight="bold" if bold else "normal")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.2, sub, ha="center", va="center", fontsize=8.3, color=MUTED, linespacing=1.3)


def arrow(ax, x0, y0, x1, y1, color=MUTED):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, linewidth=1.3, color=color))


def pipeline():
    fig, ax = plt.subplots(figsize=(14, 3.4))
    ax.set_xlim(0, 14.2)
    ax.set_ylim(0, 3.3)
    ax.axis("off")
    steps = [("Données", "1 800 images\nsplit 70/15/15"),
             ("Baseline", "CNN personnalisé\n390 k paramètres"),
             ("Protocole gelé", "E1 à E5, métriques\nrègle de sélection"),
             ("Expériences", "42 runs, 3 graines\ncoût, robustesse"),
             ("Sélection", "règle figée\nMobileNetV2 (ft)"),
             ("Test unique", "270 images\nverrouillées"),
             ("Application", "Grad-CAM, API\ninterface, app.py")]
    w, gap = 1.78, 0.25
    for i, (t, s) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        hl = t in ("Protocole gelé", "Test unique")
        box(ax, x, 1.2, w, 1.25, t, s, fill=SOFT if hl else "white", edge=ACCENT if hl else LINE)
        if i:
            arrow(ax, x - gap + 0.02, 1.82, x - 0.02, 1.82)
    ax.annotate("", xy=(0.1, 0.75), xytext=(0.1 + 5 * (w + gap) - gap, 0.75),
                arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.1))
    ax.text((0.1 + 5 * (w + gap) - gap) / 2 + 0.05, 0.45, "décisions prises sur la validation uniquement (270 images)",
            ha="center", fontsize=9, color=MUTED)
    ax.text(0.1 + 5 * (w + gap) + w / 2, 0.45, "mesure finale", ha="center", fontsize=9, color=ACCENT)
    fig.savefig(OUT / "diagram_pipeline.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    box(ax, 0.2, 3.0, 2.3, 1.1, "Opérateur qualité", "navigateur web")
    box(ax, 3.3, 3.0, 2.6, 1.1, "Interface React", "TypeScript, Vite\nport 5173", fill=SOFT, edge=ACCENT)
    box(ax, 6.8, 3.0, 2.6, 1.1, "API FastAPI", "Python, port 8000", fill=SOFT, edge=ACCENT)
    box(ax, 6.0, 0.9, 2.2, 1.25, "Prédicteur partagé", "ivai.inference\n+ Grad-CAM")
    box(ax, 8.6, 0.9, 2.2, 1.25, "Base de données", "SQLite (défaut)\nou PostgreSQL")
    box(ax, 3.3, 0.9, 2.2, 1.25, "app.py (CLI)", "image, dossier,\nsurveillance de ligne")
    box(ax, 0.2, 0.9, 2.3, 1.25, "Checkpoint", "mobilenetv2_ft\ngraine 42")
    arrow(ax, 2.5, 3.55, 3.3, 3.55)
    ax.text(2.9, 3.72, "image,\ndécision", ha="center", fontsize=7.5, color=MUTED)
    arrow(ax, 5.9, 3.55, 6.8, 3.55)
    ax.text(6.35, 3.72, "/api", ha="center", fontsize=7.5, color=MUTED)
    arrow(ax, 7.6, 3.0, 7.2, 2.15)
    arrow(ax, 8.6, 3.0, 9.4, 2.15)
    arrow(ax, 5.5, 1.52, 6.0, 1.52)
    arrow(ax, 2.5, 1.52, 3.3, 1.52)
    ax.text(1.35, 0.55, "chargé par l'API et par app.py", ha="center", fontsize=7.8, color=MUTED)
    ax.text(5.5, 0.15, "La prédiction est enregistrée telle quelle ; seul l'opérateur fixe le statut de conformité.",
            ha="center", fontsize=9, color=ACCENT)
    fig.savefig(OUT / "diagram_architecture.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    pipeline()
    architecture()
    print("diagrams ->", OUT)
