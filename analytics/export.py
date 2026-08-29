"""Post-clip analytics export: attention chart PNG + attendance CSV."""

import sqlite3

import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless backend for PNG generation
import matplotlib.pyplot as plt


def export_clip_summary(db_path: str, clip_id: str, out_png: str, out_csv: str):
    """Query logs for a clip and produce an attention chart + attendance CSV.

    Returns (out_png, out_csv).
    """
    conn = sqlite3.connect(db_path)

    behavior_df = pd.read_sql_query(
        "SELECT student_id, timestamp_sec, label FROM behavior_logs "
        "WHERE clip_id = ? ORDER BY timestamp_sec",
        conn, params=(clip_id,),
    )
    attendance_df = pd.read_sql_query(
        "SELECT student_id, timestamp_sec, similarity_score FROM attendance_logs "
        "WHERE clip_id = ?",
        conn, params=(clip_id,),
    )
    conn.close()

    # Class Attention Index: % of sampled behavior events labeled "attentive"
    # per 1-second time bucket.
    if not behavior_df.empty:
        behavior_df["bucket"] = (behavior_df["timestamp_sec"] // 1).astype(int)
        bucketed = behavior_df.groupby("bucket")["label"].apply(
            lambda s: (s == "attentive").mean() * 100
        )

        plt.figure(figsize=(8, 4))
        plt.plot(bucketed.index, bucketed.values, marker="o")
        plt.title(f"Class Attention Index Over Time - Clip {clip_id}")
        plt.xlabel("Time (s)")
        plt.ylabel("Attention Index (%)")
        plt.ylim(0, 100)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_png, dpi=150)
        plt.close()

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
