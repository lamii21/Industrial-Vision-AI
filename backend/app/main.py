"""Industrial Vision AI - REST API (FastAPI).

Run (from the project root):  uvicorn backend.app.main:app --port 8000
Interactive documentation:    http://localhost:8000/docs
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ivai.inference.predictor import MAX_IMAGE_BYTES, InvalidImageError, Predictor, decode_gray

from .config import Settings
from . import reports
from .db import STATUSES, Inspection, make_session_factory, utcnow
from .schemas import InspectionList, InspectionOut, ReviewIn, Stats

DISCLAIMER = ("The model returns a prediction (defect class and probabilities). It is not a conformity "
              "decision: the status of a part is set by a quality operator.")


def create_app(settings: Settings | None = None, predictor: Predictor | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.sessions = make_session_factory(settings.database_url)
        settings.storage_dir.mkdir(parents=True, exist_ok=True)
        app.state.predictor = predictor or Predictor.from_run(settings.resolved_model_run(), settings.device)
        app.state.lock = threading.Lock()  # Grad-CAM hooks are not thread-safe on a shared model
        yield

    app = FastAPI(title="Industrial Vision AI", version="1.0.0", lifespan=lifespan,
                  description="Steel surface defect classification (NEU-CLS). " + DISCLAIMER)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"])

    def db(request: Request):
        with request.app.state.sessions() as session:
            yield session

    def get_inspection(session: Session, inspection_id: int) -> Inspection:
        insp = session.get(Inspection, inspection_id)
        if insp is None:
            raise HTTPException(404, "inspection not found")
        return insp

    def image_path(request: Request, insp: Inspection) -> Path:
        return request.app.state.settings.storage_dir / insp.stored_name

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/model")
    def model_info(request: Request):
        p: Predictor = request.app.state.predictor
        return {**p.info, "classes": p.classes, "input_size": 200, "disclaimer": DISCLAIMER}

    @app.post("/api/inspections", response_model=InspectionOut, status_code=201)
    async def create_inspection(request: Request, file: UploadFile = File(...), session: Session = Depends(db)):
        data = await file.read(MAX_IMAGE_BYTES + 1)
        p: Predictor = request.app.state.predictor
        try:
            with request.app.state.lock:
                pred, _ = p.predict(data)
        except InvalidImageError as e:
            raise HTTPException(422, f"invalid image: {e}") from e
        suffix = Path(file.filename or "").suffix.lower()
        stored = f"{uuid.uuid4().hex}{suffix if suffix in {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'} else '.img'}"
        (request.app.state.settings.storage_dir / stored).write_bytes(data)
        insp = Inspection(
            original_filename=(file.filename or "upload")[:255], sha256=hashlib.sha256(data).hexdigest(),
            stored_name=stored, width=pred.original_size[0], height=pred.original_size[1], resized=pred.resized,
            model_experiment=str(p.info.get("experiment", "unknown")), model_run=str(p.info.get("run", "unknown")),
            model_architecture=p.arch, predicted_class=pred.predicted_class, confidence=pred.confidence,
            probabilities=pred.probabilities, warnings=pred.warnings)
        session.add(insp)
        session.commit()
        return insp

    @app.get("/api/inspections", response_model=InspectionList)
    def list_inspections(status: str | None = Query(None), predicted_class: str | None = Query(None),
                         limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
                         session: Session = Depends(db)):
        q = select(Inspection)
        if status:
            if status not in STATUSES:
                raise HTTPException(422, f"status must be one of {STATUSES}")
            q = q.where(Inspection.status == status)
        if predicted_class:
            q = q.where(Inspection.predicted_class == predicted_class)
        total = session.scalar(select(func.count()).select_from(q.subquery()))
        items = session.scalars(q.order_by(Inspection.id.desc()).limit(limit).offset(offset)).all()
        return {"total": total, "items": items}

    @app.get("/api/inspections/{inspection_id}", response_model=InspectionOut)
    def read_inspection(inspection_id: int, session: Session = Depends(db)):
        return get_inspection(session, inspection_id)

    @app.get("/api/inspections/{inspection_id}/image")
    def read_image(request: Request, inspection_id: int, session: Session = Depends(db)):
        path = image_path(request, get_inspection(session, inspection_id))
        if not path.exists():
            raise HTTPException(404, "image file missing")
        return FileResponse(path)

    def class_and_gray(request: Request, insp: Inspection, class_name: str | None):
        p: Predictor = request.app.state.predictor
        cls = class_name or insp.predicted_class
        if cls not in p.classes:
            raise HTTPException(422, f"class must be one of {p.classes}")
        gray, _, _ = decode_gray(image_path(request, insp).read_bytes())
        return p, cls, gray

    @app.get("/api/inspections/{inspection_id}/gradcam", responses={200: {"content": {"image/png": {}}}})
    def read_gradcam(request: Request, inspection_id: int, class_name: str | None = Query(None),
                     boxes: bool = Query(False, description="draw the approximate localisation boxes"),
                     session: Session = Depends(db)):
        p, cls, gray = class_and_gray(request, get_inspection(session, inspection_id), class_name)
        with request.app.state.lock:
            png = p.gradcam_png(gray, p.classes.index(cls), boxes=boxes)
        return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/inspections/{inspection_id}/localization")
    def read_localization(request: Request, inspection_id: int, class_name: str | None = Query(None),
                          session: Session = Depends(db)):
        """Approximate localisation: boxes of the regions that drive the class score (from Grad-CAM),
        in pixels of the 200x200 model input."""
        insp = get_inspection(session, inspection_id)
        p, cls, gray = class_and_gray(request, insp, class_name)
        with request.app.state.lock:
            boxes = p.localize(gray, p.classes.index(cls))
        return {"class_name": cls, "image_size": gray.shape[0], "boxes": [b.to_dict() for b in boxes],
                "method": "Grad-CAM, map thresholded at 0.5 of its maximum (weakly supervised, approximate)"}

    @app.put("/api/inspections/{inspection_id}/review", response_model=InspectionOut)
    def review(request: Request, inspection_id: int, body: ReviewIn, session: Session = Depends(db)):
        insp = get_inspection(session, inspection_id)
        if insp.status != "pending_review":
            raise HTTPException(409, "this inspection has already been reviewed (decisions are not overwritten)")
        if body.reviewed_class not in request.app.state.predictor.classes:
            raise HTTPException(422, f"reviewed_class must be one of {request.app.state.predictor.classes}")
        insp.status, insp.reviewed_class = body.status, body.reviewed_class
        insp.reviewer, insp.review_comment, insp.reviewed_at = body.reviewer.strip(), body.comment, utcnow()
        session.commit()
        return insp

    def filtered(session: Session, status: str | None, date_from: str | None, date_to: str | None) -> list[Inspection]:
        q = select(Inspection)
        if status:
            if status not in STATUSES:
                raise HTTPException(422, f"status must be one of {STATUSES}")
            q = q.where(Inspection.status == status)
        try:
            if date_from:
                q = q.where(Inspection.created_at >= datetime.fromisoformat(date_from))
            if date_to:
                q = q.where(Inspection.created_at < datetime.fromisoformat(date_to) + timedelta(days=1))
        except ValueError as e:
            raise HTTPException(422, "dates must use the YYYY-MM-DD format") from e
        return list(session.scalars(q.order_by(Inspection.id)).all())

    @app.get("/api/reports/quality.csv")
    def report_csv(status: str | None = Query(None), date_from: str | None = Query(None), date_to: str | None = Query(None),
                   session: Session = Depends(db)):
        items = filtered(session, status, date_from, date_to)
        return Response(reports.to_csv(items), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": 'attachment; filename="rapport_controle_qualite.csv"'})

    @app.get("/api/reports/quality.html", response_class=HTMLResponse)
    def report_html(request: Request, status: str | None = Query(None), date_from: str | None = Query(None),
                    date_to: str | None = Query(None), session: Session = Depends(db)):
        items = filtered(session, status, date_from, date_to)
        return HTMLResponse(reports.to_html(items, {"statut": status, "du": date_from, "au": date_to},
                                            request.app.state.predictor.info))

    @app.get("/api/stats", response_model=Stats)
    def stats(session: Session = Depends(db)):
        by_status = dict(session.execute(select(Inspection.status, func.count()).group_by(Inspection.status)).all())
        by_class = dict(session.execute(select(Inspection.predicted_class, func.count())
                                        .group_by(Inspection.predicted_class)).all())
        reviewed = session.scalar(select(func.count()).where(Inspection.status != "pending_review")) or 0
        agree = session.scalar(select(func.count()).where(Inspection.status != "pending_review",
                                                          Inspection.reviewed_class == Inspection.predicted_class)) or 0
        return {"total": sum(by_status.values()), "by_status": {s: by_status.get(s, 0) for s in STATUSES},
                "by_predicted_class": by_class, "reviewed": reviewed,
                "agreement_rate": agree / reviewed if reviewed else None}

    return app


app = create_app()  # the model and the database are only loaded at startup (lifespan)
