import { useCallback, useEffect, useState, type DragEvent } from "react";
import { api, label, STATUS_LABELS, type Inspection, type ModelInfo, type Stats, type Status } from "./api";
import { IconClose, IconInfo, IconLogo, IconUpload } from "./icons";
import { CameraCapture } from "./CameraCapture";
import { InspectionDetail, pct } from "./InspectionDetail";
import { StatusBadge } from "./StatusBadge";

type View = "inspect" | "history";

// Hash routing: #historique, #inspection/<id>, #camera (back button and direct links work).
function parseHash(): { view: View; id: number | null; camera: boolean } {
  const h = window.location.hash.replace(/^#\/?/, "");
  if (h.startsWith("historique")) return { view: "history", id: null, camera: false };
  const m = h.match(/^inspection\/(\d+)/);
  return { view: "inspect", id: m ? Number(m[1]) : null, camera: h.startsWith("camera") };
}

export default function App() {
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [route, setRoute] = useState(parseHash);
  const view = route.view;
  const setView = (v: View) => {
    window.location.hash = v === "history" ? "historique" : "";
  };

  useEffect(() => {
    api.model().then(setModel).catch((e: Error) => setError(`Backend indisponible : ${e.message}`));
    const onHash = () => setRoute(parseHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  return (
    <>
      <header className="appbar">
        <div className="appbar-inner">
          <div className="brand">
            <IconLogo />
            <div>
              <div className="brand-name">Industrial Vision AI</div>
              <div className="brand-sub">Inspection des défauts de surface · NEU-CLS</div>
            </div>
          </div>
          <nav className="tabs" aria-label="Navigation">
            <button className={view === "inspect" ? "active" : ""} onClick={() => setView("inspect")}>
              Nouvelle inspection
            </button>
            <button className={view === "history" ? "active" : ""} onClick={() => setView("history")}>
              Historique
            </button>
          </nav>
          {model && (
            <div className="model-chip" title={`${model.parameters.toLocaleString("fr-FR")} paramètres`}>
              <span className="dot" aria-hidden="true" />
              <span className="mono">
                {model.experiment} · {model.run}
              </span>
            </div>
          )}
        </div>
      </header>

      <div className="page">
        {model && (
          <p className="disclaimer" role="note">
            <IconInfo />
            <span>
              Le modèle fournit une <strong>prédiction</strong>. Ce n'est pas une décision de conformité : le statut
              de la pièce est attribué par un opérateur qualité.
            </span>
          </p>
        )}
        {error && (
          <p className="error banner" role="alert">
            {error}
          </p>
        )}
        <main>
          {model &&
            (view === "inspect" ? (
              <Inspect key={route.id ?? (route.camera ? "camera" : "new")} classes={model.classes} initialId={route.id} initialCamera={route.camera} />
            ) : (
              <History classes={model.classes} />
            ))}
        </main>
      </div>
    </>
  );
}

function Inspect({ classes, initialId, initialCamera = false }: { classes: string[]; initialId: number | null; initialCamera?: boolean }) {
  const [session, setSession] = useState<Inspection[]>([]);
  const [currentId, setCurrentId] = useState<number | null>(initialId);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [drag, setDrag] = useState(false);
  const [camera, setCamera] = useState(initialCamera);
  const current = session.find((s) => s.id === currentId) ?? null;

  useEffect(() => {
    if (initialId === null) return;
    api
      .get(initialId)
      .then((i) => setSession([i]))
      .catch((e: Error) => setError(e.message));
  }, [initialId]);

  async function onFile(file: File | undefined) {
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      const insp = await api.upload(file);
      setSession((s) => [insp, ...s]);
      setCurrentId(insp.id);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  function onDrop(e: DragEvent) {
    e.preventDefault();
    setDrag(false);
    onFile(e.dataTransfer.files?.[0]);
  }

  const update = (i: Inspection) => setSession((s) => s.map((x) => (x.id === i.id ? i : x)));

  return (
    <section className="inspect">
      <label
        className={`dropzone${drag ? " drag" : ""}${current ? " compact" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={onDrop}
      >
        <input
          type="file"
          accept="image/*"
          className="visually-hidden"
          onChange={(e) => {
            onFile(e.target.files?.[0]);
            e.target.value = "";
          }}
          disabled={busy}
        />
        <IconUpload />
        <span className="dz-title">{busy ? "Analyse en cours…" : "Déposer une image ou cliquer pour choisir"}</span>
        <span className="muted small">Image de tôle 200×200 px en niveaux de gris (JPG, PNG, BMP)</span>
      </label>
      <div className="source-switch">
        <button type="button" className={`btn ghost${camera ? " active" : ""}`} onClick={() => setCamera((c) => !c)}>
          {camera ? "Fermer la caméra" : "Utiliser la caméra"}
        </button>
      </div>
      {camera && <CameraCapture onCapture={onFile} busy={busy} />}
      {error && (
        <p className="error banner" role="alert">
          {error}
        </p>
      )}

      {current && <InspectionDetail key={current.id} inspection={current} classes={classes} onUpdated={update} />}

      {session.length > 1 && (
        <section className="session">
          <h3 className="section-title">Inspections de cette session</h3>
          <ul className="thumbs">
            {session.map((s) => (
              <li key={s.id}>
                <button
                  className={`thumb${s.id === currentId ? " selected" : ""}`}
                  onClick={() => setCurrentId(s.id)}
                  aria-label={`Inspection ${s.id}`}
                >
                  <img src={api.imageUrl(s.id)} alt="" />
                  <span className="thumb-label">{label(s.predicted_class)}</span>
                  <span className={`thumb-dot status-${s.status}`} aria-hidden="true" />
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}
    </section>
  );
}

const PAGE = 20;

function History({ classes }: { classes: string[] }) {
  const [status, setStatus] = useState<Status | "">("");
  const [page, setPage] = useState(0);
  const [items, setItems] = useState<Inspection[]>([]);
  const [total, setTotal] = useState(0);
  const [stats, setStats] = useState<Stats | null>(null);
  const [selected, setSelected] = useState<Inspection | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    Promise.all([api.list({ status, limit: PAGE, offset: page * PAGE }), api.stats()])
      .then(([l, s]) => {
        setItems(l.items);
        setTotal(l.total);
        setStats(s);
      })
      .catch((e: Error) => setError(e.message));
  }, [status, page]);

  useEffect(load, [load]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setSelected(null);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const maxClass = stats ? Math.max(1, ...Object.values(stats.by_predicted_class)) : 1;
  const pages = Math.max(1, Math.ceil(total / PAGE));

  return (
    <section className="history">
      {stats && (
        <>
          <div className="tiles">
            <Tile label="Inspections" value={stats.total} />
            <Tile label="En attente de revue" value={stats.by_status.pending_review} status="pending_review" />
            <Tile label="Conformes" value={stats.by_status.compliant} status="compliant" />
            <Tile label="Non conformes" value={stats.by_status.non_compliant} status="non_compliant" />
            <Tile
              label="Accord opérateur / modèle"
              value={stats.agreement_rate === null ? "–" : `${Math.round(100 * stats.agreement_rate)} %`}
              sub={stats.reviewed ? `sur ${stats.reviewed} revue${stats.reviewed > 1 ? "s" : ""}` : "aucune revue"}
            />
          </div>
          {stats.total > 0 && (
            <section className="card">
              <header className="card-head">
                <h3>Défauts prédits</h3>
                <span className="muted small">nombre d'inspections par classe prédite</span>
              </header>
              <ul className="bars dist">
                {classes.map((c) => {
                  const n = stats.by_predicted_class[c] ?? 0;
                  return (
                    <li key={c} title={`${label(c)} : ${n}`}>
                      <span className="bar-label">{label(c)}</span>
                      <span className="bar">
                        <span className="fill" style={{ width: `${n ? Math.max(1, (100 * n) / maxClass) : 0}%` }} />
                      </span>
                      <span className="bar-value mono">{n}</span>
                    </li>
                  );
                })}
              </ul>
            </section>
          )}
        </>
      )}

      <section className="card">
        <header className="card-head">
          <h3>Inspections</h3>
          <label className="field inline">
            <span>Statut</span>
            <select
              value={status}
              onChange={(e) => {
                setStatus(e.target.value as Status | "");
                setPage(0);
              }}
            >
              <option value="">Tous</option>
              {(Object.keys(STATUS_LABELS) as Status[]).map((s) => (
                <option key={s} value={s}>
                  {STATUS_LABELS[s]}
                </option>
              ))}
            </select>
          </label>
          <div className="report-actions">
            <a className="btn ghost" href={api.reportUrl("html", status)} target="_blank" rel="noreferrer">
              Rapport de contrôle qualité
            </a>
            <a className="btn ghost" href={api.reportUrl("csv", status)} download>
              Exporter en CSV
            </a>
          </div>
        </header>
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th aria-label="Image" />
                <th>#</th>
                <th>Date</th>
                <th>Fichier</th>
                <th>Prédiction</th>
                <th className="num">Confiance</th>
                <th>Statut</th>
              </tr>
            </thead>
            <tbody>
              {items.map((i) => (
                <tr
                  key={i.id}
                  onClick={() => setSelected(i)}
                  onKeyDown={(e) => e.key === "Enter" && setSelected(i)}
                  tabIndex={0}
                  className={selected?.id === i.id ? "selected" : ""}
                >
                  <td>
                    <img className="mini" src={api.imageUrl(i.id)} alt="" loading="lazy" />
                  </td>
                  <td className="mono muted">{i.id}</td>
                  <td>{new Date(i.created_at).toLocaleString("fr-FR", { dateStyle: "short", timeStyle: "short" })}</td>
                  <td className="mono ellipsis">{i.original_filename}</td>
                  <td>
                    {label(i.predicted_class)}
                    {i.reviewed_class && i.reviewed_class !== i.predicted_class && (
                      <span className="tag">corrigé : {label(i.reviewed_class)}</span>
                    )}
                  </td>
                  <td className="num mono">{pct(i.confidence)}</td>
                  <td>
                    <StatusBadge status={i.status} />
                  </td>
                </tr>
              ))}
              {items.length === 0 && (
                <tr>
                  <td colSpan={7} className="empty">
                    Aucune inspection{status ? " pour ce statut" : ""}.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
        <footer className="pager">
          <span className="muted small">
            {total} résultat{total > 1 ? "s" : ""}
          </span>
          <div className="pager-buttons">
            <button className="btn ghost" disabled={page === 0} onClick={() => setPage((p) => p - 1)}>
              Précédent
            </button>
            <span className="small mono">
              {page + 1} / {pages}
            </span>
            <button className="btn ghost" disabled={page + 1 >= pages} onClick={() => setPage((p) => p + 1)}>
              Suivant
            </button>
          </div>
        </footer>
      </section>

      {selected && (
        <div className="drawer-backdrop" onClick={() => setSelected(null)}>
          <aside
            className="drawer"
            role="dialog"
            aria-modal="true"
            aria-label={`Inspection ${selected.id}`}
            onClick={(e) => e.stopPropagation()}
          >
            <header className="drawer-head">
              <h2>Inspection #{selected.id}</h2>
              <button className="icon-btn" onClick={() => setSelected(null)} aria-label="Fermer">
                <IconClose />
              </button>
            </header>
            <InspectionDetail
              key={selected.id}
              inspection={selected}
              classes={classes}
              onUpdated={(i) => {
                setSelected(i);
                load();
              }}
            />
          </aside>
        </div>
      )}
    </section>
  );
}

function Tile({ label: name, value, sub, status }: { label: string; value: number | string; sub?: string; status?: Status }) {
  return (
    <div className={`tile${status ? ` tile-${status}` : ""}`}>
      <div className="tile-label">{name}</div>
      <div className="tile-value mono">{value}</div>
      {sub && <div className="tile-sub">{sub}</div>}
    </div>
  );
}
