"""Streamlit frontend for the Classroom Vision Analytics & Attendance System.

Provides:
  - Enrollment (single image upload, or server folder path)
  - Clip upload + processing with progress bar
  - Live camera session control
  - Analytics dashboard (attendance + behavior for processed clips)
"""

import time
import uuid
from pathlib import Path

import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(page_title="Classroom Vision Analytics", layout="wide")
st.title("Classroom Vision Analytics & Attendance System")


def api(path, method="GET", **kwargs):
    url = f"{API_BASE}{path}"
    try:
        resp = requests.request(method, url, **kwargs)
        if not resp.ok:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            st.error(f"API error ({resp.status_code}): {detail}")
            return None
        return resp.json() if resp.content else None
    except requests.exceptions.ConnectionError:
        st.error("API error: cannot reach the server on "
                 f"{API_BASE}. Is run_api.py running?")
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


# -------------------------------------------------------------------------- #
# Sidebar navigation
# -------------------------------------------------------------------------- #
page = st.sidebar.radio(
    "Navigation",
    ["Enrollment", "Student Photos", "Clip Analysis", "Live Mode", "Attendance Sheet", "Analytics", "Active Learning Review"],
)

# -------------------------------------------------------------------------- #
# Enrollment
# -------------------------------------------------------------------------- #
if page == "Enrollment":
    st.header("Student Enrollment")

    with st.form("enroll_image"):
        student_id = st.text_input("Student ID")
        student_name = st.text_input("Student Name")
        class_section = st.text_input("Class / Section")
        image_file = st.file_uploader("Upload a face photo", type=["jpg", "jpeg", "png"])
        submit = st.form_submit_button("Enroll from image")

        if submit:
            if not student_id or not student_name or image_file is None:
                st.warning("Fill student ID, name, and upload a photo.")
            else:
                files = {"file": (image_file.name, image_file.getvalue())}
                data = {"student_id": student_id, "student_name": student_name,
                        "class_section": class_section}
                result = api("/enroll/image", method="POST", files=files, data=data)
                if result:
                    st.success(f"Enrolled {student_name} with {result['faces_enrolled']} face(s).")

    st.divider()
    st.subheader("Enroll from server folder")
    with st.form("enroll_folder"):
        f_id = st.text_input("Student ID (folder)")
        f_name = st.text_input("Student Name (folder)")
        f_section = st.text_input("Class / Section (folder)")
        folder_path = st.text_input("Absolute folder path on server")
        f_submit = st.form_submit_button("Enroll from folder")

        if f_submit:
            result = api("/enroll/folder", method="POST", json={
                "student_id": f_id,
                "student_name": f_name,
                "class_section": f_section,
                "folder_path": folder_path,
            })
            if result:
                st.success(f"Enrolled with {result['faces_enrolled']} face(s).")

    st.divider()
    st.subheader("Enrolled Students")
    students = api("/students")
    if students:
        for s in students:
            col1, col2 = st.columns([5, 1])
            col1.write(f"**{s['id']}** - {s['name']} ({s.get('class_section') or 'no section'})")
            if col2.button("Delete", key=f"del_{s['id']}"):
                api(f"/students/{s['id']}", method="DELETE")
                st.rerun()

# -------------------------------------------------------------------------- #
# Student Photos
# -------------------------------------------------------------------------- #
elif page == "Student Photos":
    st.header("Student Photos")

    students = api("/students") or []
    if not students:
        st.info("No students enrolled yet. Enroll a student first.")
    else:
        id_to_name = {s["id"]: s["name"] for s in students}
        sel_id = st.selectbox("Select student", list(id_to_name.keys()),
                              format_func=lambda sid: f"{sid} - {id_to_name[sid]}")

        col_add, _ = st.columns([3, 1])
        with col_add:
            uploads = st.file_uploader("Add new photos",
                                       type=["jpg", "jpeg", "png"],
                                       accept_multiple_files=True)
            if uploads and st.button("Upload selected"):
                for up in uploads:
                    files = {"file": (up.name, up.getvalue())}
                    api(f"/students/{sel_id}/photos", method="POST", files=files)
                st.success("Uploaded.")
                st.rerun()

        st.divider()
        photos = api(f"/students/{sel_id}/photos") or []
        if not photos:
            st.warning("This student has 0 enrolled photos and will not be matched.")
        else:
            st.write(f"**{len(photos)}** photo(s) on file")
            cols = st.columns(4)
            for i, p in enumerate(photos):
                with cols[i % 4]:
                    st.image(f"{API_BASE}/students/{sel_id}/photos/{p['filename']}",
                             width=150,
                             caption=p["filename"])
                    if st.button("Delete", key=f"delphoto_{sel_id}_{p['filename']}"):
                        api(f"/students/{sel_id}/photos/{p['filename']}", method="DELETE")
                        st.rerun()
            if len(photos) <= 1:
                st.caption("Deleting the last photo means this student will not be matched.")

# -------------------------------------------------------------------------- #
# Clip Analysis
# -------------------------------------------------------------------------- #
elif page == "Clip Analysis":
    st.header("Clip Analysis (File Mode)")

    uploaded = st.file_uploader("Upload a classroom clip", type=["mp4", "avi", "mov", "mkv"])
    if uploaded:
        if st.button("Process clip"):
            files = {"file": (uploaded.name, uploaded.getvalue())}
            resp = requests.post(f"{API_BASE}/process/upload", files=files)
            if resp.ok:
                job_id = resp.json()["job_id"]
                progress_bar = st.progress(0.0)
                status = st.empty()

                while True:
                    job = api(f"/jobs/{job_id}")
                    if job is None:
                        break
                    processed = job["progress"]["processed"]
                    total = job["progress"]["total"]
                    if total:
                        progress_bar.progress(min(processed / total, 1.0))
                        status.write(f"Processed {processed}/{total} frames")
                    else:
                        status.write(f"Processed {processed} frames")
                    if job["status"] == "completed":
                        st.success(f"Done! Clip {job['result']['clip_id']}")
                        st.json(job["result"])
                        break
                    if job["status"] == "failed":
                        st.error(f"Processing failed: {job['error']}")
                        break
                    time.sleep(0.5)

# -------------------------------------------------------------------------- #
# Live Mode
# -------------------------------------------------------------------------- #
elif page == "Live Mode":
    st.header("Live Camera Mode")

    if "live_session" not in st.session_state:
        st.session_state.live_session = None

    with st.form("live_form"):
        cam_index = st.number_input("Camera index", min_value=0, value=0, step=1)
        start = st.form_submit_button("Start Live Session")

    if start and not st.session_state.live_session:
        result = api("/live/start", method="POST", json={"camera_index": int(cam_index)})
        if result:
            st.session_state.live_session = result["session_id"]
            st.success(f"Live session started: {result['session_id']}")

    if st.session_state.live_session:
        sid = st.session_state.live_session
        st.info(f"Running session: {sid}")

        state = api("/live/sessions")
        current = next((s for s in (state or []) if s.get("id") == sid), None)

        if current and current.get("status") == "failed":
            st.error(f"Live session failed: {current.get('error', 'unknown error')}")
            st.session_state.live_session = None
            st.rerun()
        elif current and current.get("status") == "stopped":
            st.warning("Live session has stopped.")
            st.session_state.live_session = None
            st.rerun()
        else:
            st.markdown(
                f'<img src="{API_BASE}/live/stream/{sid}" '
                f'style="width:100%; border:2px solid #333; border-radius:8px;" '
                f'alt="Live feed" />',
                unsafe_allow_html=True,
            )
            st.caption("Live feed (green = known student, orange = unknown)")

            attention_placeholder = st.empty()
            attention_data = api(f"/live/attention/{sid}")
            if attention_data:
                attention_placeholder.table(attention_data)

            if st.button("Stop Live Session"):
                api("/live/stop", method="POST", json={"session_id": sid})
                st.session_state.live_session = None
                st.rerun()

# -------------------------------------------------------------------------- #
# Attendance Sheet
# -------------------------------------------------------------------------- #
elif page == "Attendance Sheet":
    st.header("Attendance Sheet")

    with st.form("attendance_sheet"):
        st.subheader("Daily Attendance")
        date_range = st.date_input("Date range", value=())
        compute_daily = st.form_submit_button("Compute Daily Attendance")
        compute_overall = st.form_submit_button("Compute Overall Attendance")

    if compute_daily:
        api("/attendance/daily/compute", method="POST")
        st.success("Daily attendance computed.")

    if compute_overall:
        api("/attendance/overall/compute", method="POST")
        st.success("Overall attendance computed.")

    st.divider()
    st.subheader("Daily Sheet Grid")
    today = date_range
    if len(today) == 2:
        start, end = today[0].isoformat(), today[1].isoformat()
        daily = api(f"/attendance/daily/range?start={start}&end={end}") or []
    else:
        daily = api("/attendance/daily") or []

    if daily:
        import pandas as pd
        df = pd.DataFrame(daily)
        if not df.empty and "date" in df.columns:
            pivot = df.pivot_table(
                index="name", columns="date", values="present",
                aggfunc="first", fill_value=False,
            )
            display = pivot.copy()
            for col in display.columns:
                display[col] = display[col].map(lambda v: "✅" if v else "❌")
            st.dataframe(display)
        st.caption("Attention % per student (where available)")
        att_df = df[["name", "attention_pct"]].dropna()
        if not att_df.empty:
            st.dataframe(att_df.groupby("name", as_index=False).mean().round(1))
    else:
        st.info("No attendance records in selected range.")

    st.divider()
    st.subheader("Overall Attendance Summary")
    overall = api("/attendance/overall")
    if overall:
        st.dataframe(overall)
        csv = pd.DataFrame(overall).to_csv(index=False)
        st.download_button("Download CSV", data=csv,
                           file_name="overall_attendance.csv", mime="text/csv")
    else:
        st.info("No overall summary yet. Click 'Compute Overall Attendance'.")

# -------------------------------------------------------------------------- #
# Analytics
# -------------------------------------------------------------------------- #
elif page == "Analytics":
    st.header("Analytics Dashboard")

    all_analytics = api("/analytics/all")
    if all_analytics is None:
        st.info("No processed clips yet.")
    elif not all_analytics:
        st.info("No processed clips yet.")
    else:
        clip_ids = [a["clip_id"] for a in all_analytics]
        sel = st.selectbox("Select clip", clip_ids)

        report = api(f"/analytics/clip/{sel}")
        if report:
            summary = report["summary"]
            if summary:
                s = summary[0]
                st.subheader("Summary")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Frames Sampled", s.get("total_frames_sampled"))
                c2.metric("Unique Students", s.get("unique_students_detected"))
                c3.metric("Attendance Confirmed", s.get("attendance_confirmed_count"))
                c4.metric("Attention Index", f"{s.get('class_attention_index')}%")

            attendance = report["attendance"]
            if attendance:
                st.subheader("Confirmed Attendance")
                st.table(attendance)

        if st.button("Export charts + CSV"):
            result = api(f"/analytics/clip/{sel}/export")
            if result:
                st.success(f"Exported: PNG={result['png']}, CSV={result['csv']}")

# -------------------------------------------------------------------------- #
# Active Learning Review
# -------------------------------------------------------------------------- #
elif page == "Active Learning Review":
    st.header("Active Learning Review")

    with st.expander("Active Learning Settings", expanded=False):
        mode = st.radio(
            "Capture mode",
            ["review", "auto"],
            index=0,
            help="review = teacher approves each candidate; auto = accept automatically",
        )
        if st.button("Save settings"):
            import config as cfg
            state = cfg.load_session_state()
            state["ACTIVE_LEARNING_MODE"] = mode
            cfg.save_session_state(state)
            st.success(f"Active learning mode set to '{mode}'.")

    st.divider()
    pending = api("/active-learning/pending") or []
    if not pending:
        st.info("No pending active-learning suggestions.")
    else:
        st.write(f"**{len(pending)}** suggestion(s) awaiting review.")
        for p in pending:
            col_img, col_info, col_btn = st.columns([2, 3, 2])
            with col_img:
                st.image(f"{API_BASE}/active-learning/pending/{p['id']}/image",
                         width=180,
                         caption=f"{p['name']}")
            with col_info:
                st.write(f"**Student:** {p['name']} ({p['student_id']})")
                st.write(f"Similarity: {p['similarity_score']}")
                st.write(f"Streak: {p['streak_len']} consecutive frames")
                st.write(f"Margin gap: {p['margin_gap']}")
                st.write(f"Detector confidence: {p['det_score']}")
                st.caption(f"Flagged: {p.get('created_at')}")
            with col_btn:
                if st.button("Approve", key=f"al_approve_{p['id']}"):
                    api(f"/active-learning/{p['id']}/approve", method="POST")
                    st.rerun()
                if st.button("Reject", key=f"al_reject_{p['id']}"):
                    api(f"/active-learning/{p['id']}/reject", method="POST")
                    st.rerun()
            st.divider()
