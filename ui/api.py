"""FastAPI backend for the Classroom Vision Analytics & Attendance System.

Serves REST endpoints for:
  - student enrollment (single image or folder)
  - student management (list / delete)
  - clip upload processing (file mode with progress via GET /jobs/{id})
  - live session start / stop
  - analytics retrieval
"""

import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from starlette.responses import Response, StreamingResponse, FileResponse

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
from config import ensure_dirs, DB_PATH, UPLOAD_DIR, EXPORT_DIR, STUDENT_PHOTO_DIR
from core.coordinator import PipelineCoordinator
from core.db_writer import LogWriter
from attendance.enrollment import Enroller
from analytics.export import export_clip_summary, student_attendance_report
from db.init_db import init_db
from db.models import AttendanceLog, BehaviorLog, ClipAnalyticsSummary, Student
from sqlalchemy.orm import sessionmaker
from sqlalchemy import create_engine

import app_context

ensure_dirs()
app_context.ensure_db()

app = FastAPI(title="Classroom Vision Analytics", version="1.0.0")

# ------------------------------------------------------------------------- #
# In-memory job registry for background processing + progress reporting.
# ------------------------------------------------------------------------- #
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


class JobState:
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


def _new_job():
    job_id = uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "status": JobState.PENDING,
            "progress": {"processed": 0, "total": 0},
            "result": None,
            "error": None,
            "type": None,
        }
    return job_id


def _update_progress(job_id, processed, total):
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id]["progress"] = {"processed": processed, "total": total}


def _finish_job(job_id, result=None, error=None, status=JobState.COMPLETED):
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id]["status"] = status
            JOBS[job_id]["result"] = result
            JOBS[job_id]["error"] = error


# ------------------------------------------------------------------------- #
# Models / schema
# ------------------------------------------------------------------------- #
class EnrollRequest(BaseModel):
    student_id: str
    student_name: str
    class_section: Optional[str] = None


class LiveRequest(BaseModel):
    camera_index: int = 0
    session_name: Optional[str] = None


class LiveControl(BaseModel):
    session_id: str


# ------------------------------------------------------------------------- #
# Singleton heavy components (build once per process)
# ------------------------------------------------------------------------- #
def get_coordinator():
    face_app = app_context.get_face_app()
    matcher = app_context.get_matcher()
    behavior_engine = _build_behavior_engine()
    writer = LogWriter(str(DB_PATH))
    return PipelineCoordinator(face_app, matcher, behavior_engine, writer,
                               active_learning_tracker=_get_active_learning_tracker())


_behavior_engine = None


def _build_behavior_engine():
    global _behavior_engine
    if _behavior_engine is None:
        from behavior.engine import BehaviorEngine
        _behavior_engine = BehaviorEngine(
            pose_model_path=str(config.YOLO_POSE_MODEL),
            phone_model_path=str(config.YOLO_PHONE_MODEL),
            sample_interval_sec=config.BEHAVIOR_SAMPLE_INTERVAL_SEC,
            confidence_gate=config.BEHAVIOR_CONFIDENCE_GATE,
            debounce_sec=config.BEHAVIOR_DEBOUNCE_SEC,
        )
    return _behavior_engine


def _get_enroller():
    return Enroller(db_path=str(DB_PATH), face_app=app_context.get_face_app())


# ------------------------------------------------------------------------- #
# Student management
# ------------------------------------------------------------------------- #
@app.get("/health")
def health():
    return {"status": "ok", "db": str(DB_PATH)}


@app.get("/students")
def list_students():
    engine = create_engine(f"sqlite:///{DB_PATH}")
    Session = sessionmaker(bind=engine)
    with Session() as session:
        rows = session.query(Student).all()
        return [
            {
                "id": s.id,
                "name": s.name,
                "class_section": s.class_section,
                "enrolled_at": s.enrolled_at.isoformat() if s.enrolled_at else None,
            }
            for s in rows
        ]


@app.post("/enroll/image")
async def enroll_image(student_id: str = Form(...), student_name: str = Form(...),
                       class_section: str = Form(None), file: UploadFile = File(...)):
    try:
        tmp = UPLOAD_DIR / f"enroll_{uuid.uuid4().hex}.{file.filename.split('.')[-1]}"
        with open(tmp, "wb") as f:
            shutil.copyfileobj(file.file, f)

        enroller = _get_enroller()
        # Store metadata on student row.
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker
        engine = create_engine(f"sqlite:///{DB_PATH}")
        Session = sessionmaker(bind=engine)
        with Session() as session:
            existing = session.get(Student, student_id)
            if existing is None:
                session.add(Student(id=student_id, name=student_name, class_section=class_section))
            else:
                existing.name = student_name
                existing.class_section = class_section
            session.commit()

        count = enroller.enroll_from_image(student_id, str(tmp))
        tmp.unlink(missing_ok=True)
        app_context.refresh_matcher()
        return {"student_id": student_id, "faces_enrolled": count}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/enroll/folder")
async def enroll_folder(body: dict):
    student_id = body.get("student_id")
    folder_path = body.get("folder_path")
    student_name = body.get("student_name", student_id)
    class_section = body.get("class_section")

    if not student_id or not folder_path:
        raise HTTPException(status_code=400, detail="student_id and folder_path required")
    if not Path(folder_path).is_dir():
        raise HTTPException(status_code=400, detail=f"folder not found: {folder_path}")

    try:
        engine = create_engine(f"sqlite:///{DB_PATH}")
        Session = sessionmaker(bind=engine)
        with Session() as session:
            existing = session.get(Student, student_id)
            if existing is None:
                session.add(Student(id=student_id, name=student_name, class_section=class_section))
            else:
                existing.name = student_name or existing.name
                existing.class_section = class_section or existing.class_section
            session.commit()

        enroller = _get_enroller()
        count = enroller.enroll_from_folder(student_id, folder_path)
        app_context.refresh_matcher()
        return {"student_id": student_id, "faces_enrolled": count}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/students/{student_id}")
def delete_student(student_id: str):
    engine = create_engine(f"sqlite:///{DB_PATH}")
    Session = sessionmaker(bind=engine)
    with Session() as session:
        s = session.get(Student, student_id)
        if s is None:
            raise HTTPException(status_code=404, detail="student not found")
        session.delete(s)
        session.commit()
    app_context.refresh_matcher()
    return {"deleted": student_id}


# ------------------------------------------------------------------------- #
# Student photos (Feature 3)
# ------------------------------------------------------------------------- #
@app.post("/students/{student_id}/photos")
async def upload_student_photo(student_id: str, file: UploadFile = File(...)):
    """Persist a photo for a student and enroll a face from it."""
    enroller = _get_enroller()
    tmp = UPLOAD_DIR / f"photo_{uuid.uuid4().hex}.{file.filename.split('.')[-1]}"
    with open(tmp, "wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        count = enroller.enroll_from_image(student_id, str(tmp))
    except ValueError as e:
        tmp.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        tmp.unlink(missing_ok=True)
    app_context.refresh_matcher()
    photos = enroller.list_photos(student_id)
    return {"student_id": student_id, "faces_enrolled": count,
            "photo_url": photos[-1]["relpath"] if photos else None}


@app.get("/students/{student_id}/photos")
def list_student_photos(student_id: str):
    return _get_enroller().list_photos(student_id)


@app.get("/students/{student_id}/photos/{filename}")
def get_student_photo(student_id: str, filename: str):
    enroller = _get_enroller()
    # Resolve across both the new persistent layout and the legacy layout using
    # the source_image value that produced this filename.
    resolved = enroller._resolve_photo_path(student_id, filename)
    if resolved is None:
        file_path = STUDENT_PHOTO_DIR / student_id / filename
        if not file_path.is_file():
            raise HTTPException(status_code=404, detail="photo not found")
        resolved = file_path
    return FileResponse(resolved)


@app.delete("/students/{student_id}/photos/{filename}")
def delete_student_photo(student_id: str, filename: str):
    enroller = _get_enroller()
    removed = enroller.delete_photo(student_id, filename)
    if not removed:
        raise HTTPException(status_code=404, detail="photo not found")
    app_context.refresh_matcher()
    remaining = enroller.list_photos(student_id)
    return {"deleted": filename, "remaining_photos": len(remaining)}


# ------------------------------------------------------------------------- #
# Clip processing (file mode)
# ------------------------------------------------------------------------- #
@app.post("/process/upload")
async def process_upload(file: UploadFile = File(...)):
    """Save the upload, kick off background processing, return job id."""
    job_id = _new_job()
    JOBS[job_id]["type"] = "file"
    with JOBS_LOCK:
        JOBS[job_id]["status"] = JobState.RUNNING

    safe_name = Path(file.filename).name
    dest = UPLOAD_DIR / f"{uuid.uuid4().hex}_{safe_name}"
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    def runner():
        try:
            coord = get_coordinator()
            clip_id, summary = coord.process_clip(
                str(dest),
                progress_cb=lambda p, t: _update_progress(job_id, p, t),
                sample_stride=config.FILE_SAMPLE_STRIDE,
            )
            _finish_job(job_id, result={"clip_id": clip_id, **summary})
        except Exception as e:
            _finish_job(job_id, error=str(e), status=JobState.FAILED)
        finally:
            dest.unlink(missing_ok=True)

    threading.Thread(target=runner, daemon=True).start()
    return {"job_id": job_id}


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return job


@app.get("/jobs")
def list_jobs():
    with JOBS_LOCK:
        return list(JOBS.values())


# ------------------------------------------------------------------------- #
# Live mode
# ------------------------------------------------------------------------- #
_LIVE_STATE: dict[str, dict] = {}
_LIVE_LOCK = threading.Lock()


def _get_active_learning_tracker():
    """Singleton active-learning tracker, wired into the matcher/coordinator."""
    try:
        from attendance.active_learning import ActiveLearningTracker
        return ActiveLearningTracker(db_path=str(DB_PATH),
                                     face_app=app_context.get_face_app())
    except Exception:
        return None


@app.post("/live/start")
def live_start(body: LiveRequest):
    session_id = f"live_{uuid.uuid4().hex[:6]}"
    stop_event = threading.Event()

    names = _load_student_id_to_name()

    state = {
        "id": session_id,
        "camera_index": body.camera_index,
        "status": "running",
        "stop_event": stop_event,
        "thread": None,
        "error": None,
        "frame": None,
        "detections": [],
    }
    with _LIVE_LOCK:
        _LIVE_STATE[session_id] = state

    def frame_cb(annotated_bgr, detections):
        ok, buf = cv2.imencode(".jpg", annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            with _LIVE_LOCK:
                state["frame"] = buf.tobytes()
                # Merge current detections into a persistent per-session map so
                # students who leave the frame keep their last attention %.
                merged = {d.get("name"): d for d in state.get("detections", [])}
                fresh = [
                    {
                        "student_id": d.get("sid"),
                        "name": d.get("name"),
                        "attention_pct": d.get("attention_pct"),
                    }
                    for d in detections if d.get("name")
                ]
                for f in fresh:
                    merged[f["name"]] = f
                state["detections"] = list(merged.values())

    def runner():
        try:
            coord = PipelineCoordinator(
                app_context.get_face_app(),
                app_context.get_matcher(),
                _build_behavior_engine(),
                LogWriter(str(DB_PATH)),
                active_learning_tracker=_get_active_learning_tracker(),
            )
            coord.run_live(
                body.camera_index, stop_event, session_id=session_id,
                name_resolver=lambda sid: names.get(sid),
                frame_cb=frame_cb,
            )
        except Exception as e:
            with _LIVE_LOCK:
                if session_id in _LIVE_STATE:
                    _LIVE_STATE[session_id]["error"] = str(e)
                    _LIVE_STATE[session_id]["status"] = "failed"
        finally:
            with _LIVE_LOCK:
                if session_id in _LIVE_STATE:
                    _LIVE_STATE[session_id]["status"] = "stopped"

    state["thread"] = threading.Thread(target=runner, daemon=True)
    state["thread"].start()
    return {"session_id": session_id, "status": "running"}


def _load_student_id_to_name() -> dict:
    """Return a {student_id: name} map for labeling live detections."""
    try:
        engine = create_engine(f"sqlite:///{DB_PATH}")
        Session = sessionmaker(bind=engine)
        with Session() as session:
            rows = session.query(Student).all()
            return {str(s.id): s.name for s in rows}
    except Exception:
        return {}


@app.post("/live/stop")
def live_stop(body: LiveControl):
    with _LIVE_LOCK:
        state = _LIVE_STATE.get(body.session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="live session not found")
        state["stop_event"].set()
        return {"session_id": body.session_id, "status": "stopping"}


@app.get("/live/sessions")
def list_live_sessions():
    with _LIVE_LOCK:
        return [
            {
                "id": s["id"],
                "camera_index": s["camera_index"],
                "status": s["status"],
                "error": s.get("error"),
            }
            for s in _LIVE_STATE.values()
        ]


@app.get("/live/frame/{session_id}")
def live_frame(session_id: str):
    """Return the latest annotated frame as JPEG (404 if none yet / removed)."""
    with _LIVE_LOCK:
        if session_id not in _LIVE_STATE or _LIVE_STATE[session_id].get("frame") is None:
            raise HTTPException(status_code=404, detail="no frame available")
        jpeg = _LIVE_STATE[session_id]["frame"]
    return Response(content=jpeg, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.get("/live/stream/{session_id}")
def live_stream(session_id: str):
    """MJPEG stream of the latest annotated frame for a live session.

    Endlessly yields multipart JPEG frames so a browser <img> tag shows a
    near-real-time video feed (with boxes + identities) without JS.
    """
    def generate():
        last: bytes = None
        while True:
            with _LIVE_LOCK:
                session = _LIVE_STATE.get(session_id)
                if session is None:
                    break
                jpeg = session.get("frame")
            if jpeg is None or jpeg == last:
                time.sleep(0.05)
                continue
            last = jpeg
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n"
                   b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
                   + jpeg + b"\r\n")

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/live/attention/{session_id}")
def live_attention(session_id: str):
    """Per-student attention % for a live session.

    While the session is running, reads the in-memory detection snapshot.
    If the session has ended, falls back to computing the same percentage from
    the behavior_logs for ``clip_id = session_id`` so the number survives a
    browser refresh / session end.
    """
    with _LIVE_LOCK:
        state = _LIVE_STATE.get(session_id)
        if state is not None and state.get("status") in ("running", "stopping"):
            detections = [
                {
                    "student_id": d.get("student_id"),
                    "name": d.get("name"),
                    "attention_pct": d.get("attention_pct"),
                }
                for d in state.get("detections", [])
            ]
            return detections

    # Fallback: compute from behavior_logs for this clip_id/session.
    engine = create_engine(f"sqlite:///{DB_PATH}")
    Session = sessionmaker(bind=engine)
    with Session() as session:
        from sqlalchemy import func, Integer
        from db.models import BehaviorLog, Student

        results = session.query(
            BehaviorLog.student_id,
            func.count(BehaviorLog.id),
            func.sum(func.cast(BehaviorLog.label == "attentive", Integer)),
        ).filter(
            BehaviorLog.clip_id == session_id,
            BehaviorLog.student_id.isnot(None),
        ).group_by(BehaviorLog.student_id).all()

        rows = []
        for sid, total, att_count in results:
            student = session.get(Student, sid)
            name = student.name if student else sid
            pct = round(100.0 * (att_count or 0) / total, 1) if total else None
            rows.append({"student_id": sid, "name": name, "attention_pct": pct})
        return rows


# ------------------------------------------------------------------------- #
# Attendance sheet (Feature 2)
# ------------------------------------------------------------------------- #
@app.post("/attendance/daily/compute")
def attendance_daily_compute(date: Optional[str] = None):
    from attendance.rollup import compute_daily_attendance
    target = None
    if date:
        target = _parse_date(date)
    return {"rows_written": compute_daily_attendance(str(DB_PATH), target)}


@app.get("/attendance/daily")
def attendance_daily(date: Optional[str] = None):
    from db.models import DailyAttendance
    target = _parse_date(date) if date else None
    engine = create_engine(f"sqlite:///{DB_PATH}")
    Session = sessionmaker(bind=engine)
    with Session() as session:
        q = session.query(DailyAttendance, Student).join(
            Student, Student.id == DailyAttendance.student_id
        )
        if target is not None:
            q = q.filter(DailyAttendance.date == target)
        rows = q.all()
        return [
            {
                "student_id": d.student_id,
                "name": s.name,
                "date": d.date.isoformat(),
                "present": d.present,
                "attention_pct": d.attention_pct,
                "source_session_ids": d.source_session_ids,
            }
            for d, s in rows
        ]


@app.get("/attendance/daily/range")
def attendance_daily_range(start: str, end: str):
    from db.models import DailyAttendance
    from sqlalchemy import Date
    s = _parse_date(start)
    e = _parse_date(end)
    engine = create_engine(f"sqlite:///{DB_PATH}")
    Session = sessionmaker(bind=engine)
    with Session() as session:
        rows = session.query(DailyAttendance, Student).join(
            Student, Student.id == DailyAttendance.student_id
        ).filter(DailyAttendance.date >= s, DailyAttendance.date <= e).all()
        return [
            {
                "student_id": d.student_id,
                "name": s_.name,
                "date": d.date.isoformat(),
                "present": d.present,
                "attention_pct": d.attention_pct,
            }
            for d, s_ in rows
        ]


@app.post("/attendance/overall/compute")
def attendance_overall_compute():
    from attendance.rollup import compute_overall_attendance
    return {"students_updated": compute_overall_attendance(str(DB_PATH))}


@app.get("/attendance/overall")
def attendance_overall():
    from db.models import OverallAttendanceSummary
    engine = create_engine(f"sqlite:///{DB_PATH}")
    Session = sessionmaker(bind=engine)
    with Session() as session:
        rows = session.query(OverallAttendanceSummary, Student).join(
            Student, Student.id == OverallAttendanceSummary.student_id
        ).all()
        return [
            {
                "student_id": o.student_id,
                "name": s.name,
                "total_days_tracked": o.total_days_tracked,
                "days_present": o.days_present,
                "attendance_pct": o.attendance_pct,
                "avg_attention_pct": o.avg_attention_pct,
                "last_computed_at": o.last_computed_at.isoformat() if o.last_computed_at else None,
            }
            for o, s in rows
        ]


def _parse_date(value: str) -> "datetime.date":
    import datetime
    return datetime.date.fromisoformat(value)


# ------------------------------------------------------------------------- #
# Active learning review (Feature 4)
# ------------------------------------------------------------------------- #
@app.get("/active-learning/pending")
def active_learning_pending():
    from db.models import PendingEmbeddingSuggestion
    engine = create_engine(f"sqlite:///{DB_PATH}")
    Session = sessionmaker(bind=engine)
    with Session() as session:
        rows = session.query(PendingEmbeddingSuggestion, Student).join(
            Student, Student.id == PendingEmbeddingSuggestion.student_id
        ).filter(PendingEmbeddingSuggestion.status == "pending").all()
        return [
            {
                "id": p.id,
                "student_id": p.student_id,
                "name": s.name,
                "similarity_score": p.similarity_score,
                "streak_len": p.streak_len,
                "margin_gap": p.margin_gap,
                "det_score": p.det_score,
                "created_at": p.created_at.isoformat() if p.created_at else None,
            }
            for p, s in rows
        ]


@app.get("/active-learning/pending/{suggestion_id}/image")
def active_learning_image(suggestion_id: int):
    from db.models import PendingEmbeddingSuggestion
    engine = create_engine(f"sqlite:///{DB_PATH}")
    Session = sessionmaker(bind=engine)
    with Session() as session:
        row = session.get(PendingEmbeddingSuggestion, suggestion_id)
        if row is None:
            raise HTTPException(status_code=404, detail="suggestion not found")
        img_path = config.ACTIVE_LEARNING_CROP_DIR / row.frame_image_path
    if not img_path.is_file():
        raise HTTPException(status_code=404, detail="crop image not found")
    return FileResponse(img_path)


@app.post("/active-learning/{suggestion_id}/approve")
def active_learning_approve(suggestion_id: int):
    from attendance.active_learning import approve_suggestion
    ok = approve_suggestion(str(DB_PATH), suggestion_id)
    if not ok:
        raise HTTPException(status_code=404, detail="suggestion not found or not pending")
    app_context.refresh_matcher()
    return {"approved": suggestion_id}


@app.post("/active-learning/{suggestion_id}/reject")
def active_learning_reject(suggestion_id: int):
    from attendance.active_learning import reject_suggestion
    ok = reject_suggestion(str(DB_PATH), suggestion_id)
    if not ok:
        raise HTTPException(status_code=404, detail="suggestion not found or not pending")
    return {"rejected": suggestion_id}


# ------------------------------------------------------------------------- #
# Analytics
# ------------------------------------------------------------------------- #
@app.get("/analytics/clip/{clip_id}")
def analytics_clip(clip_id: str):
    report = student_attendance_report(str(DB_PATH), clip_id)
    if not report["summary"] and not report["attendance"]:
        raise HTTPException(status_code=404, detail="clip not found")
    return report


@app.get("/analytics/clip/{clip_id}/export")
def analytics_export(clip_id: str):
    out_png = EXPORT_DIR / f"{clip_id}_attention.png"
    out_csv = EXPORT_DIR / f"{clip_id}_attendance.csv"
    try:
        export_clip_summary(str(DB_PATH), clip_id, str(out_png), str(out_csv))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"png": str(out_png), "csv": str(out_csv), "exists": out_png.exists()}


@app.get("/analytics/all")
def analytics_all():
    engine = create_engine(f"sqlite:///{DB_PATH}")
    Session = sessionmaker(bind=engine)
    with Session() as session:
        summaries = session.query(ClipAnalyticsSummary).order_by(
            ClipAnalyticsSummary.processed_at.desc()
        ).all()
        return [
            {
                "clip_id": s.clip_id,
                "source_filename": s.source_filename,
                "processed_at": s.processed_at.isoformat() if s.processed_at else None,
                "total_frames_sampled": s.total_frames_sampled,
                "unique_students_detected": s.unique_students_detected,
                "attendance_confirmed_count": s.attendance_confirmed_count,
                "class_attention_index": s.class_attention_index,
            }
            for s in summaries
        ]
