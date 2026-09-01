"""Post-clip analytics export: attendance CSV."""

import sqlite3

import pandas as pd


def export_clip_summary(db_path: str, clip_id: str, out_png: str, out_csv: str):
    """Query logs for a clip and produce an attendance CSV.

    Returns (out_png, out_csv). The PNG path is accepted for API compatibility
    but is no longer generated since behavior/attention analysis was removed.
    """
    conn = sqlite3.connect(db_path)

    attendance_df = pd.read_sql_query(
        "SELECT student_id, timestamp_sec, similarity_score FROM attendance_logs "
        "WHERE clip_id = ?",
        conn, params=(clip_id,),
    )
    conn.close()

    if not attendance_df.empty:
        attendance_df.drop_duplicates(subset=["student_id"]).to_csv(out_csv, index=False)
    else:
        pd.DataFrame(columns=["student_id", "timestamp_sec", "similarity_score"]).to_csv(
            out_csv, index=False
        )

    return out_png, out_csv


def student_attendance_report(db_path: str, clip_id: str) -> dict:
    """Return a small summary dict for API/UI display for a clip."""
    conn = sqlite3.connect(db_path)

    attendance = pd.read_sql_query(
        "SELECT al.student_id, s.name, MAX(al.similarity_score) AS best_sim "
        "FROM attendance_logs al LEFT JOIN students s ON s.id = al.student_id "
        "WHERE al.clip_id = ? GROUP BY al.student_id",
        conn, params=(clip_id,),
    )
    summary = pd.read_sql_query(
        "SELECT * FROM clip_analytics_summary WHERE clip_id = ?",
        conn, params=(clip_id,),
    )
    conn.close()

    return {
        "clip_id": clip_id,
        "attendance": attendance.to_dict(orient="records"),
        "summary": summary.to_dict(orient="records"),
    }
