"""Active-learning embedding capture from low-score-but-certain matches.

When a face's single-frame cosine similarity is too low to be a confident
*individual* match, but the system is nonetheless "certain" because of
consistent temporal evidence, capture that frame as a new gallery-embedding
candidate so future matches for that student are more robust (harder angles,
worse lighting, glasses, etc.).
"""

import datetime
import shutil
import threading
import uuid
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

import config


class ActiveLearningTracker:
    """Tracks per-student match evidence and flags capture candidates.

    Certainty is established from three independent signals, all required:

      1. Sustained streak: the same student_id is the best match for at least
         ``ACTIVE_LEARNING_MIN_STREAK`` consecutive sampled frames.
      2. Unambiguous margin: the gap between the best match's similarity and
         the second-best candidate stays >= ``ACTIVE_LEARNING_MIN_GAP``.
      3. Detector confidence: ``det_score`` stays >= ``ACTIVE_LEARNING_MIN_DET_SCORE``
         (crisp, well-lit, in-focus face — it is the recognition embedding
         that scores low, not the detection).

    Combined with a low absolute score (below threshold + margin), this targets
    "we're sure it's this student but existing enrollment photos don't cover
    this look."
    """

    def __init__(self, db_path: str, face_app=None, enabled: bool = None,
                 mode: str = None, threshold: float = None):
        self.db_path = str(db_path)
        self.face_app = face_app
        self.enabled = config.ACTIVE_LEARNING_ENABLED if enabled is None else enabled
        self.mode = config.ACTIVE_LEARNING_MODE if mode is None else mode
        self.min_streak = config.ACTIVE_LEARNING_MIN_STREAK
        self.min_gap = config.ACTIVE_LEARNING_MIN_GAP
        self.min_det_score = config.ACTIVE_LEARNING_MIN_DET_SCORE
        self.low_score_margin = config.ACTIVE_LEARNING_LOW_SCORE_MARGIN
        self.max_per_student_per_day = config.ACTIVE_LEARNING_MAX_PER_STUDENT_PER_DAY
        # Threshold below which a score counts as "low". Defaults to the global
        # cosine threshold (so only sub-threshold matches are captured).
        self.threshold = config.COSINE_THRESHOLD if threshold is None else threshold

        # per-sid rolling window of (sim, gap, det_score)
        self._window: dict[str, deque] = defaultdict(lambda: deque())
        self._flagged: set[str] = set()   # sids already flagged this streak-run
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    def observe(self, sid: str, sim: float, runner_up_sim: float,
                det_score: float, frame: np.ndarray, bbox) -> None:
        """Feed one matched frame's evidence for ``sid`` into the tracker.

        Only call with a matched ``sid`` (matcher returned it above threshold).
        ``runner_up_sim`` is the second-best similarity across the gallery.
        ``bbox`` is (x1, y1, x2, y2). May write a PendingEmbeddingSuggestion row.
        """
        if not self.enabled or not sid:
            return

        gap = sim - runner_up_sim
        window = self._window[sid]
        window.append((sim, gap, det_score))

        # Trim old entries: only the most recent min_streak matter for the
        # streak; keep slightly more for the "already flagged" view.
        maxlen = self.min_streak * 2 + 4
        while len(window) > maxlen:
            window.popleft()

        streak = len(window)
        if streak < self.min_streak:
            return

        recent = list(window)[-self.min_streak:]
        sims = [e[0] for e in recent]
        gaps = [e[1] for e in recent]
        dets = [e[2] for e in recent]

        # Streak of the same best sid is implied (we only append for a matched
        # sid). Check margin + det + low-score gates.
        if min(gaps) < self.min_gap:
            return
        if min(dets) < self.min_det_score:
            return
        if sim >= (self.threshold + self.low_score_margin):
            # Not "low" — this is an ordinary good match, nothing to learn.
            return
        if self._over_daily_cap(sid):
            return

        # All gates pass -> capture this frame.
        self._flag(sid, recent, sim, gap, det_score, frame, bbox)

    # ------------------------------------------------------------------ #
    def _over_daily_cap(self, sid: str) -> bool:
        try:
            from sqlalchemy.orm import sessionmaker
            from sqlalchemy import func
            from db.init_db import get_engine
            from db.models import PendingEmbeddingSuggestion

            session = sessionmaker(bind=get_engine(self.db_path), expire_on_commit=False)()
            try:
                day_start = datetime.datetime.combine(datetime.date.today(), datetime.time.min)
                count_today = session.query(func.count(PendingEmbeddingSuggestion.id)).filter(
                    PendingEmbeddingSuggestion.student_id == sid,
                    PendingEmbeddingSuggestion.created_at >= day_start,
                ).scalar() or 0
                return count_today >= self.max_per_student_per_day
            finally:
                session.close()
        except Exception:
            return True  # conservative: skip if DB is unavailable

    def _flag(self, sid, recent, sim, gap, det_score, frame, bbox) -> None:
        with self._lock:
            if sid in self._flagged:
                return
            self._flagged.add(sid)

        try:
            crop, crop_relpath, embedding = self._capture(frame, bbox)
        except Exception:
            with self._lock:
                self._flagged.discard(sid)
            return

        if embedding is None:
            with self._lock:
                self._flagged.discard(sid)
            return

        if self.mode == "auto":
            self._auto_approve(sid, embedding, crop_relpath, sim,
                               len(recent), gap, det_score)
        else:
            self._queue_pending(sid, embedding, crop_relpath, sim,
                                len(recent), gap, det_score)

        # Clear this student's window so another candidate requires a fresh
        # streak (natural spacing) rather than spamming every frame. The daily
        # cap bounds the total per session.
        with self._lock:
            self._window[sid].clear()
            self._flagged.discard(sid)

    def _capture(self, frame, bbox):
        """Crop the face region, save it, and re-run the recognizer on it.

        Returns (crop_bgr, crop_relpath, normed_embedding). Returns
        (None, None, None) if the recognizer cannot produce a clean embedding
        or the crop is invalid.
        """
        import cv2

        x1, y1, x2, y2 = (int(v) for v in bbox)
        h, w = frame.shape[:2]
        pad = 12
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad)
        y2 = min(h, y2 + pad)
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            return None, None, None

        crop = frame[y1:y2, x1:x2]
        if self.face_app is None:
            return None, None, None

        try:
            sub_faces = self.face_app.get(crop)
        except Exception:
            return None, None, None
        if not sub_faces:
            return None, None, None
        sub_faces.sort(
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
            reverse=True,
        )
        embedding = getattr(sub_faces[0], "normed_embedding", None)
        if embedding is None:
            return None, None, None

        # Persist the crop for teacher review.
        crop_dir = config.ACTIVE_LEARNING_CROP_DIR
        crop_dir.mkdir(parents=True, exist_ok=True)
        relpath = f"crop_{uuid.uuid4().hex}.jpg"
        ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            return None, None, None
        try:
            (crop_dir / relpath).write_bytes(buf.tobytes())
        except OSError:
            return None, None, None
        return crop, relpath, embedding.astype(np.float32)

    def _queue_pending(self, sid, embedding, crop_relpath, sim,
                       streak_len, gap, det_score) -> None:
        from sqlalchemy.orm import sessionmaker
        from db.init_db import get_engine
        from db.models import PendingEmbeddingSuggestion

        session = sessionmaker(bind=get_engine(self.db_path), expire_on_commit=False)()
        try:
            session.add(PendingEmbeddingSuggestion(
                student_id=sid,
                embedding=embedding.tobytes(),
                dim=int(embedding.shape[0]),
                frame_image_path=crop_relpath,
                similarity_score=float(sim),
                streak_len=int(streak_len),
                margin_gap=float(gap),
                det_score=float(det_score),
                status="pending",
            ))
            session.commit()
        finally:
            session.close()

    def _auto_approve(self, sid, embedding, crop_relpath, sim,
                      streak_len, gap, det_score) -> None:
        """Auto mode: write a FaceEmbedding directly (no review queue)."""
        from sqlalchemy.orm import sessionmaker
        from db.init_db import get_engine
        from db.models import FaceEmbedding

        dest_dir = config.STUDENT_PHOTO_DIR / sid
        dest_dir.mkdir(parents=True, exist_ok=True)
        new_relpath = f"{sid}/{uuid.uuid4().hex}.jpg"
        src = Path(config.ACTIVE_LEARNING_CROP_DIR) / crop_relpath
        if src.is_file():
            shutil.copyfile(src, config.STUDENT_PHOTO_DIR / new_relpath)

        session = sessionmaker(bind=get_engine(self.db_path), expire_on_commit=False)()
        try:
            session.add(FaceEmbedding(
                student_id=sid,
                embedding=embedding.tobytes(),
                dim=int(embedding.shape[0]),
                source_image=new_relpath,
            ))
            session.commit()
        finally:
            session.close()

    def reset(self) -> None:
        self._window.clear()
        self._flagged.clear()


def approve_suggestion(db_path: str, suggestion_id: int, face_app=None) -> bool:
    """Approve a pending suggestion by id.

    Copies the saved crop into the student's permanent photo directory,
    writes a new FaceEmbedding row, and marks the suggestion approved.
    Returns True on success, False if the suggestion is missing or not pending.
    """
    from sqlalchemy.orm import sessionmaker
    from db.init_db import get_engine
    from db.models import PendingEmbeddingSuggestion, FaceEmbedding

    session = sessionmaker(bind=get_engine(db_path), expire_on_commit=False)()
    try:
        row = session.get(PendingEmbeddingSuggestion, suggestion_id)
        if row is None or row.status != "pending":
            return False
        sid = row.student_id

        # Move the crop into the student's permanent photo directory.
        src = Path(config.ACTIVE_LEARNING_CROP_DIR) / row.frame_image_path
        dest_dir = config.STUDENT_PHOTO_DIR / sid
        dest_dir.mkdir(parents=True, exist_ok=True)
        new_relpath = f"{sid}/{uuid.uuid4().hex}.jpg"
        if src.is_file():
            shutil.copyfile(src, config.STUDENT_PHOTO_DIR / new_relpath)

        embedding = np.frombuffer(row.embedding, dtype=np.float32, count=row.dim)
        session.add(FaceEmbedding(
            student_id=sid,
            embedding=embedding.tobytes(),
            dim=int(embedding.shape[0]),
            source_image=new_relpath,
        ))
        row.status = "approved"
        row.reviewed_at = datetime.datetime.utcnow()
        session.commit()
        return True
    finally:
        session.close()


def reject_suggestion(db_path: str, suggestion_id: int) -> bool:
    """Reject a pending suggestion by id (deletes the saved crop file).

    Returns True on success, False if the suggestion is missing/not pending.
    """
    from sqlalchemy.orm import sessionmaker
    from db.init_db import get_engine
    from db.models import PendingEmbeddingSuggestion

    session = sessionmaker(bind=get_engine(db_path), expire_on_commit=False)()
    try:
        row = session.get(PendingEmbeddingSuggestion, suggestion_id)
        if row is None or row.status != "pending":
            return False
        row.status = "rejected"
        row.reviewed_at = datetime.datetime.utcnow()
        session.commit()
        # Best-effort delete of saved crop.
        try:
            (Path(config.ACTIVE_LEARNING_CROP_DIR) / row.frame_image_path).unlink(missing_ok=True)
        except OSError:
            pass
        return True
    finally:
        session.close()
