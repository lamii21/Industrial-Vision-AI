import { useEffect, useState } from "react";
import { api, label, type Inspection, type LocalizationBox, type ReviewInput } from "./api";
import { IconAlert, IconInfo } from "./icons";
import { StatusBadge } from "./StatusBadge";

interface Props {
  inspection: Inspection;
  classes: string[];
  onUpdated: (i: Inspection) => void;
}

// French formatting; extreme values are bounded instead of rounding to a misleading 100 % or 0 %.
const fmt = (v: number, d: number) => v.toLocaleString("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d });
export const pct = (p: number) => {
  if (p >= 0.99995) return "> 99,99 %";
  if (p < 0.00005) return "< 0,01 %";
  return `${fmt(100 * p, p >= 0.999 || p < 0.01 ? 2 : 1)} %`;
};

export function InspectionDetail({ inspection: i, classes, onUpdated }: Props) {
  return (
    <article className="detail" aria-label={`Inspection ${i.id}`}>
      <Viewer inspection={i} classes={classes} />
      <div className="side">
        <PredictionCard inspection={i} />
        <ReviewCard inspection={i} classes={classes} onUpdated={onUpdated} />
      </div>
    </article>
  );
}

function Viewer({ inspection: i, classes }: { inspection: Inspection; classes: string[] }) {
  const [camClass, setCamClass] = useState(i.predicted_class);
  const [opacity, setOpacity] = useState(70);
  const [showBoxes, setShowBoxes] = useState(true);
  const [boxes, setBoxes] = useState<LocalizationBox[]>([]);

  useEffect(() => {
    let alive = true;
    api
      .localization(i.id, camClass)
      .then((l) => alive && setBoxes(l.boxes))
      .catch(() => alive && setBoxes([]));
    return () => {
      alive = false;
    };
  }, [i.id, camClass]);

  return (
    <section className="card viewer">
      <header className="card-head">
        <h3>Image et Grad-CAM</h3>
        <span className="muted small mono meta" title={i.original_filename}>
          #{i.id} · {i.original_filename} · {i.width}×{i.height}
        </span>
      </header>
      <div className="stage">
        <img className="layer" src={api.imageUrl(i.id)} alt={`Image ${i.original_filename}`} />
        <img
          className="layer"
          src={api.gradcamUrl(i.id, camClass)}
          alt={`Grad-CAM ${label(camClass)}`}
          style={{ opacity: opacity / 100 }}
        />
        {showBoxes && boxes.length > 0 && (
          <svg className="layer boxes" viewBox="0 0 200 200" aria-label={`${boxes.length} zone(s) localisée(s)`}>
            {boxes.map((b, k) => (
              <rect key={k} x={b.x0} y={b.y0} width={b.x1 - b.x0} height={b.y1 - b.y0} />
            ))}
          </svg>
        )}
      </div>
      <div className="viewer-controls">
        <label className="field">
          <span>Classe expliquée</span>
          <select value={camClass} onChange={(e) => setCamClass(e.target.value)} aria-label="Classe expliquée">
            {classes.map((c) => (
              <option key={c} value={c}>
                {label(c)}
                {c === i.predicted_class ? " (prédite)" : ""}
              </option>
            ))}
          </select>
        </label>
        <label className="field grow">
          <span>
            Superposition <span className="mono">{opacity} %</span>
          </span>
          <input
            type="range"
            min={0}
            max={100}
            step={5}
            value={opacity}
            onChange={(e) => setOpacity(Number(e.target.value))}
            aria-label="Opacité du Grad-CAM"
          />
        </label>
      </div>
      <label className="check">
        <input type="checkbox" checked={showBoxes} onChange={(e) => setShowBoxes(e.target.checked)} /> Cadres de
        localisation (approximative, déduite du Grad-CAM)
      </label>
      <div className="colormap" aria-hidden="true">
        <span>faible</span>
        <span className="ramp" />
        <span>forte</span>
      </div>
      <p className="hint">
        <IconInfo /> Zones qui augmentent le score de la classe choisie. Ce n'est pas une segmentation du défaut.
      </p>
    </section>
  );
}

function PredictionCard({ inspection: i }: { inspection: Inspection }) {
  const probs = Object.entries(i.probabilities).sort((a, b) => b[1] - a[1]);
  return (
    <section className="card">
      <header className="card-head">
        <h3>Prédiction du modèle</h3>
        <span className="chip mono">{i.model_experiment}</span>
      </header>
      <div className="headline">
        <div>
          <div className="eyebrow">Défaut prédit</div>
          <div className="headline-value">{label(i.predicted_class)}</div>
        </div>
        <div className="confidence">
          <div className="eyebrow">Confiance</div>
          <div className="headline-value mono">{pct(i.confidence)}</div>
        </div>
      </div>
      <ul className="bars" aria-label="Probabilités par classe">
        {probs.map(([c, p]) => (
          <li key={c} className={c === i.predicted_class ? "top" : ""} title={`${label(c)} : ${pct(p)}`}>
            <span className="bar-label">{label(c)}</span>
            <span className="bar">
              <span className="fill" style={{ width: `${Math.max(0.6, 100 * p)}%` }} />
            </span>
            <span className="bar-value mono">{pct(p)}</span>
          </li>
        ))}
      </ul>
      {i.warnings.map((w) => (
        <p key={w} className="warning" role="alert">
          <IconAlert /> {w}
        </p>
      ))}
    </section>
  );
}

function ReviewCard({ inspection: i, classes, onUpdated }: Props) {
  const reviewed = i.status !== "pending_review";
  return (
    <section className="card">
      <header className="card-head">
        <h3>Statut de conformité</h3>
        <StatusBadge status={i.status} />
      </header>
      <ol className="steps" aria-label="Étapes">
        <li className="done">Prédiction</li>
        <li className={reviewed ? "done" : "current"}>Revue opérateur</li>
        <li className={reviewed ? "done" : ""}>Décision</li>
      </ol>
      {reviewed ? (
        <dl className="review">
          <dt>Défaut confirmé</dt>
          <dd>
            {label(i.reviewed_class ?? "")}
            {i.reviewed_class !== i.predicted_class && <span className="tag">corrigé</span>}
          </dd>
          <dt>Opérateur</dt>
          <dd>{i.reviewer}</dd>
          <dt>Date</dt>
          <dd>{i.reviewed_at && new Date(i.reviewed_at).toLocaleString("fr-FR")}</dd>
          {i.review_comment && (
            <>
              <dt>Commentaire</dt>
              <dd>{i.review_comment}</dd>
            </>
          )}
        </dl>
      ) : (
        <ReviewForm inspection={i} classes={classes} onUpdated={onUpdated} />
      )}
    </section>
  );
}

function ReviewForm({ inspection, classes, onUpdated }: Props) {
  const [reviewedClass, setReviewedClass] = useState(inspection.predicted_class);
  const [reviewer, setReviewer] = useState("");
  const [comment, setComment] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(status: ReviewInput["status"]) {
    if (!reviewer.trim()) {
      setError("Indiquez le nom de l'opérateur.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      onUpdated(
        await api.review(inspection.id, {
          status,
          reviewed_class: reviewedClass,
          reviewer: reviewer.trim(),
          comment: comment.trim() || undefined,
        }),
      );
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="review-form" onSubmit={(e) => e.preventDefault()}>
      <div className="form-row">
        <label className="field">
          <span>Défaut constaté</span>
          <select value={reviewedClass} onChange={(e) => setReviewedClass(e.target.value)}>
            {classes.map((c) => (
              <option key={c} value={c}>
                {label(c)}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>Opérateur</span>
          <input value={reviewer} onChange={(e) => setReviewer(e.target.value)} maxLength={80} placeholder="Nom" />
        </label>
      </div>
      <label className="field">
        <span>Commentaire (facultatif)</span>
        <textarea value={comment} onChange={(e) => setComment(e.target.value)} rows={2} maxLength={2000} />
      </label>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <div className="actions">
        <button type="button" className="btn ok" disabled={busy} onClick={() => submit("compliant")}>
          Conforme
        </button>
        <button type="button" className="btn ko" disabled={busy} onClick={() => submit("non_compliant")}>
          Non conforme
        </button>
      </div>
      <p className="muted small">La décision est définitive et tracée : elle ne peut pas être écrasée.</p>
    </form>
  );
}
