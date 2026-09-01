"""Daily & overall attendance rollups.

Computes one "DailyAttendance" row per student per day (upsert) from the raw
attendance logs, and a materialized "OverallAttendanceSummary" rollup per
student across all days-to-date.
"""

import datetime


def _day_bounds(target_date: datetime.date):
    """Return (midnight_start, midnight_end) for a calendar day (UTC)."""
    start = datetime.datetime.combine(target_date, datetime.time.min)
    end = start + datetime.timedelta(days=1)
    return start, end


def compute_daily_attendance(db_path: str, target_date: datetime.date | None = None) -> int:
    """Upsert one DailyAttendance row per student for ``target_date`` (default today).

    For the target date, gather every attendance_log whose timestamp falls on
    that day (across all sessions/clips), then:
      - present = True if any attendance_log exists for that student/date

    Multiple sessions on the same day for the same student are collapsed via
    upsert. Returns the number of rows written.
    """
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy import create_engine

    from db.models import DailyAttendance, AttendanceLog, Student

    target_date = target_date or datetime.date.today()
    start, end = _day_bounds(target_date)

    engine = create_engine(f"sqlite:///{db_path}")
    Session = sessionmaker(bind=engine, expire_on_commit=False)

    with Session() as session:
        # Student id -> set of session_ids that confirmed attendance that day.
        attendance_present = {}
        logs = session.query(AttendanceLog).filter(
            AttendanceLog.confirmed_at >= start,
            AttendanceLog.confirmed_at < end,
        ).all()
        for log in logs:
            attendance_present.setdefault(log.student_id, set()).add(log.clip_id)

        written = 0
        for sid in attendance_present:
            source_ids = sorted(attendance_present.get(sid, set()))
            source_str = ",".join(source_ids) or None

            row = session.query(DailyAttendance).filter_by(
                student_id=sid, date=target_date
            ).first()
            if row is None:
                session.add(DailyAttendance(
                    student_id=sid,
                    date=target_date,
                    present=True,
                    source_session_ids=source_str,
                ))
            else:
                row.present = True
                if source_str:
                    row.source_session_ids = source_str
            written += 1

        session.commit()
        return written


def compute_overall_attendance(db_path: str) -> int:
    """Recompute the OverallAttendanceSummary rollup across all days-to-date.

    For each student found in DailyAttendance:
      total_days_tracked = count of DISTINCT dates across ALL students' rows
                           (i.e. every day the class was in session)
      days_present        = count of that student's dates where present=True
      attendance_pct       = days_present / total_days_tracked * 100

    Returns the number of students updated.
    """
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy import create_engine

    from db.models import DailyAttendance, OverallAttendanceSummary, Student

    engine = create_engine(f"sqlite:///{db_path}")
    Session = sessionmaker(bind=engine, expire_on_commit=False)

    with Session() as session:
        # Distinct session-days across all students (the denominator).
        session_dates = {
            d[0] for d in session.query(DailyAttendance.date).distinct().all()
        }
        n_session_days = len(session_dates)
        if n_session_days == 0:
            return 0

        students = session.query(Student).all()
        updated = 0
        for st in students:
            rows = session.query(DailyAttendance).filter_by(student_id=st.id).all()
            if not rows:
                continue
            present_dates = {r.date for r in rows if r.present}
            days_present = len(present_dates)
            attendance_pct = round(100.0 * days_present / n_session_days, 1)

            summary = session.get(OverallAttendanceSummary, st.id)
            if summary is None:
                summary = OverallAttendanceSummary(student_id=st.id)
                session.add(summary)
            summary.total_days_tracked = n_session_days
            summary.days_present = days_present
            summary.attendance_pct = attendance_pct
            summary.last_computed_at = datetime.datetime.utcnow()
            updated += 1

        session.commit()
        return updated


def start_date() -> datetime.date:
    return datetime.date.today()
