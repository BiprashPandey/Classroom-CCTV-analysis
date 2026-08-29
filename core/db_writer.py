"""Writes attendance / behavior events and clip summaries to SQLite."""

import threading

from db.init_db import get_engine
from db.models import (
    AttendanceLog,
    BehaviorLog,
    ClipAnalyticsSummary,
)
from sqlalchemy.orm import sessionmaker


class LogWriter:
    """Thread-safe writer that batches DB writes through a sessionmaker.

    A single writer instance is shared across the coordinator. A lock
    serializes writes so the live producer thread and the coordinator's own
    frame loop do not corrupt SQLite connections.
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._session_factory = sessionmaker(bind=get_engine(db_path), expire_on_commit=False)
        self._lock = threading.Lock()

    def log_attendance(self, clip_id: str, student_id: str, ts: float, sim: float) -> None:
        with self._lock, self._session_factory() as session:
            session.add(AttendanceLog(
                clip_id=clip_id,
                student_id=student_id,
                timestamp_sec=ts,
                similarity_score=sim,
            ))
            session.commit()

    def log_behavior(
        self,
        clip_id: str,
        student_id: str | None,
        ts: float,
        label: str,
        duration_sec: float | None = None,
    ) -> None:
        with self._lock, self._session_factory() as session:
            session.add(BehaviorLog(
                clip_id=clip_id,
                student_id=student_id,
                timestamp_sec=ts,
                label=label,
                duration_sec=duration_sec,
            ))
            session.commit()

    def finalize_clip_summary(
        self,
        clip_id: str,
        source_filename: str | None,
        total_frames_sampled: int,
        unique_students_detected: int,
        attendance_confirmed_count: int,
        class_attention_index: float | None,
        notes: str | None = None,
    ) -> None:
        with self._lock, self._session_factory() as session:
            summary = session.get(ClipAnalyticsSummary, clip_id)
            if summary is None:
                summary = ClipAnalyticsSummary(clip_id=clip_id)
                session.add(summary)
            summary.source_filename = source_filename
            summary.total_frames_sampled = total_frames_sampled
            summary.unique_students_detected = unique_students_detected
            summary.attendance_confirmed_count = attendance_confirmed_count
            summary.class_attention_index = class_attention_index
            summary.notes = notes
            session.commit()
