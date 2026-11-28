import { useCallback, useEffect, useState } from "react";
import { api, label, STATUS_LABELS, type Inspection, type ModelInfo, type Stats, type Status } from "./api";
import { InspectionDetail } from "./InspectionDetail";

type View = "inspect" | "history";

export default function App() {
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [view, setView] = useState<View>("inspect");

  useEffect(() => {
    api.model().then(setModel).catch((e: Error) => setError(`Backend indisponible : ${e.message}`));
  }, []);

  return (
    <div className="app">
      <header>
        <h1>Industrial Vision AI</h1>
        <p className="muted">Inspection des défauts de surface de tôles d'acier (NEU-CLS)</p>
        <nav>
          <button className={view === "inspect" ? "active" : ""} onClick={() => setView("inspect")}>
            Nouvelle inspection
          </button>
          <button className={view === "history" ? "active" : ""} onClick={() => setView("history")}>
            Historique
          </button>
        </nav>
      </header>
      {model && (
        <p className="disclaimer" role="note">
          Le modèle ({model.experiment}, {model.architecture}) fournit une <strong>prédiction</strong>. Ce n'est pas
          une décision de conformité : le statut de la pièce est attribué par un opérateur qualité.
        </p>
      )}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <main>{model && (view === "inspect" ? <Inspect classes={model.classes} /> : <History classes={model.classes} />)}</main>
    </div>
  );
}

function Inspect({ classes }: { classes: string[] }) {
  const [current, setCurrent] = useState<Inspection | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function onFile(file: File | undefined) {
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      setCurrent(await api.upload(file));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section>
      <label className="upload">
        <input type="file" accept="image/*" onChange={(e) => onFile(e.target.files?.[0])} disabled={busy} />
        <span>{busy ? "Analyse en cours…" : "Choisir une image (200×200 px, niveaux de gris)"}</span>
      </label>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {current && <InspectionDetail key={current.id} inspection={current} classes={classes} onUpdated={setCurrent} />}
    </section>
  );
}

function History({ classes }: { classes: string[] }) {
  const [status, setStatus] = useState<Status | "">("");
  const [items, setItems] = useState<Inspection[]>([]);
  const [total, setTotal] = useState(0);
  const [stats, setStats] = useState<Stats | null>(null);
  const [selected, setSelected] = useState<Inspection | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    Promise.all([api.list({ status }), api.stats()])
      .then(([l, s]) => {
        setItems(l.items);
        setTotal(l.total);
        setStats(s);
      })
      .catch((e: Error) => setError(e.message));
  }, [status]);

  useEffect(load, [load]);

  return (
    <section>
      {stats && (
        <div className="stats">
          <span>{stats.total} inspections</span>
          <span>{stats.by_status.pending_review} en attente</span>
          <span>{stats.by_status.compliant} conformes</span>
          <span>{stats.by_status.non_compliant} non conformes</span>
          <span>
            Accord opérateur / modèle :{" "}
            {stats.agreement_rate === null ? "–" : `${(100 * stats.agreement_rate).toFixed(0)} % (${stats.reviewed} revues)`}
          </span>
        </div>
      )}
      <label>
        Statut{" "}
        <select value={status} onChange={(e) => setStatus(e.target.value as Status | "")}>
          <option value="">Tous</option>
          {(Object.keys(STATUS_LABELS) as Status[]).map((s) => (
            <option key={s} value={s}>
              {STATUS_LABELS[s]}
            </option>
          ))}
        </select>
      </label>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Date</th>
              <th>Fichier</th>
              <th>Prédiction</th>
              <th>Confiance</th>
              <th>Statut</th>
            </tr>
          </thead>
          <tbody>
            {items.map((i) => (
              <tr key={i.id} onClick={() => setSelected(i)} className={selected?.id === i.id ? "selected" : ""}>
                <td>{i.id}</td>
                <td>{new Date(i.created_at).toLocaleString("fr-FR")}</td>
                <td>{i.original_filename}</td>
                <td>{label(i.predicted_class)}</td>
                <td>{(100 * i.confidence).toFixed(1)} %</td>
                <td>
                  <span className={`status status-${i.status}`}>{STATUS_LABELS[i.status]}</span>
                </td>
              </tr>
            ))}
            {items.length === 0 && (
              <tr>
                <td colSpan={6} className="muted">
                  Aucune inspection.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <p className="muted small">{total} résultat(s)</p>
      {selected && (
        <InspectionDetail
          key={selected.id}
          inspection={selected}
          classes={classes}
          onUpdated={(i) => {
            setSelected(i);
            load();
          }}
        />
      )}
    </section>
  );
}
