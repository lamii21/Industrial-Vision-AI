import { useEffect, useRef, useState } from "react";

const SIDE = 200; // model input size
const ROI = 0.6; // central aiming square, fraction of the smaller side (same as `app.py camera`)

interface Props {
  onCapture: (file: File) => void;
  busy: boolean;
}

// Webcam capture: the central square (aiming zone) is cropped, resized to 200x200 and sent to the
// backend like an uploaded image. Works on http://localhost (browsers require a secure context).
export function CameraCapture({ onCapture, busy }: Props) {
  const video = useRef<HTMLVideoElement>(null);
  const [error, setError] = useState<string | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    let stream: MediaStream | null = null;
    let cancelled = false;
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("Caméra indisponible dans ce navigateur (contexte non sécurisé ou API absente).");
      return;
    }
    navigator.mediaDevices
      .getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false })
      .then((s) => {
        if (cancelled) {
          s.getTracks().forEach((t) => t.stop());
          return;
        }
        stream = s;
        if (video.current) {
          video.current.srcObject = s;
          video.current.play().catch(() => undefined);
        }
      })
      .catch((e: Error) => setError(`Accès à la caméra refusé ou impossible : ${e.message}`));
    return () => {
      cancelled = true;
      stream?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  function capture() {
    const v = video.current;
    if (!v || !v.videoWidth) return;
    const side = Math.floor(Math.min(v.videoWidth, v.videoHeight) * ROI);
    const sx = Math.floor((v.videoWidth - side) / 2);
    const sy = Math.floor((v.videoHeight - side) / 2);
    const canvas = document.createElement("canvas");
    canvas.width = SIDE;
    canvas.height = SIDE;
    canvas.getContext("2d")!.drawImage(v, sx, sy, side, side, 0, 0, SIDE, SIDE);
    canvas.toBlob((blob) => {
      if (!blob) return;
      const stamp = new Date().toISOString().replace(/[-:]/g, "").replace("T", "_").slice(0, 15);
      onCapture(new File([blob], `camera_${stamp}.png`, { type: "image/png" }));
    }, "image/png");
  }

  return (
    <section className="card camera">
      <header className="card-head">
        <h3>Caméra</h3>
        <span className="muted small">Placez la surface dans le carré, puis capturez.</span>
      </header>
      {error ? (
        <p className="error" role="alert">
          {error}
        </p>
      ) : (
        <>
          <div className="camera-stage">
            <video ref={video} muted playsInline onLoadedMetadata={() => setReady(true)} aria-label="Flux de la caméra" />
            <div className="aim" aria-hidden="true" />
          </div>
          <div className="camera-actions">
            <button type="button" className="btn primary" onClick={capture} disabled={!ready || busy}>
              {busy ? "Analyse en cours…" : "Capturer et analyser"}
            </button>
            <span className="muted small">
              Les images de caméra diffèrent des conditions de validation (NEU-CLS) : la prédiction reste indicative.
            </span>
          </div>
        </>
      )}
    </section>
  );
}
