import { useState } from "react";
import { api, label, STATUS_LABELS, type Inspection, type ReviewInput } from "./api";

interface Props {
  inspection: Inspection;
  classes: string[];
  onUpdated: (i: Inspection) => void;
}

export function InspectionDetail({ inspection: i, classes, onUpdated }: Props) {
  const [camClass, setCamClass] = useState(i.predicted_class);
  const [showCam, setShowCam] = useState(true);
  const probs = Object.entries(i.probabilities).sort((a, b) => b[1] - a[1]);

  return (
    <article className="detail" aria-label={`Inspection ${i.id}`}>
      <div className="images">
        <figure>
          <img src={api.imageUrl(i.id)} alt={`Image ${i.original_filename}`} width={200} height={200} />
          <figcaption>
            {i.original_filename} · {i.width}×{i.height}
          </figcaption>
        </figure>
        <figure>
          {showCam ? (
            <img src={api.gradcamUrl(i.id, camClass)} alt={`Grad-CAM ${label(camClass)}`} width={200} height={200} />
          ) : (
            <div className="placeholder">Grad-CAM masqué</div>
          )}
          <figcaption>
            <label>
              <input type="checkbox" checked={showCam} onChange={(e) => setShowCam(e.target.checked)} /> Grad-CAM pour
            </label>{" "}
            <select value={camClass} onChange={(e) => setCamClass(e.target.value)} aria-label="Classe expliquée">
              {classes.map((c) => (
                <option key={c} value={c}>
                  {label(c)}
                </option>
              ))}
            </select>
          </figcaption>
        </figure>
      </div>

      <section className="two-cols">
        <div className="panel">
          <h3>Prédiction du modèle</h3>
          <p className="big">
            {label(i.predicted_class)} <span className="muted">({(100 * i.confidence).toFixed(1)} %)</span>
          </p>
          <ul className="bars">
            {probs.map(([c, p]) => (
              <li key={c}>
                <span className="bar-label">{label(c)}</span>
                <span className="bar">
                  <span className="fill" style={{ width: `${Math.max(0.5, 100 * p)}%` }} />
                </span>
                <span className="bar-value">{(100 * p).toFixed(1)} %</span>
              </li>
            ))}
          </ul>
          <p className="muted small">
            Modèle {i.model_experiment} ({i.model_run}). Le Grad-CAM montre les zones qui augmentent le score de la
            classe choisie ; ce n'est pas une segmentation du défaut.
          </p>
          {i.warnings.map((w) => (
            <p key={w} className="warning" role="alert">
              ⚠ {w}
            </p>
          ))}
        </div>

        <div className="panel">
          <h3>Statut de conformité</h3>
          <p className={`status status-${i.status}`}>{STATUS_LABELS[i.status]}</p>
          {i.status === "pending_review" ? (
            <ReviewForm inspection={i} classes={classes} onUpdated={onUpdated} />
          ) : (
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
          )}
        </div>
      </section>
    </article>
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
      <label>
        Défaut constaté
        <select value={reviewedClass} onChange={(e) => setReviewedClass(e.target.value)}>
          {classes.map((c) => (
            <option key={c} value={c}>
              {label(c)}
            </option>
          ))}
        </select>
      </label>
      <label>
        Opérateur
        <input value={reviewer} onChange={(e) => setReviewer(e.target.value)} maxLength={80} />
      </label>
      <label>
        Commentaire (facultatif)
        <textarea value={comment} onChange={(e) => setComment(e.target.value)} rows={2} maxLength={2000} />
      </label>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <div className="actions">
        <button type="button" className="ok" disabled={busy} onClick={() => submit("compliant")}>
          Conforme
        </button>
        <button type="button" className="ko" disabled={busy} onClick={() => submit("non_compliant")}>
          Non conforme
        </button>
      </div>
      <p className="muted small">La décision est définitive et tracée (elle ne peut pas être écrasée).</p>
    </form>
  );
}
