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
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"API error: {e}")
        return None


# -------------------------------------------------------------------------- #
# Sidebar navigation
# -------------------------------------------------------------------------- #
page = st.sidebar.radio("Navigation", ["Enrollment", "Clip Analysis", "Live Mode", "Analytics"])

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
        st.info(f"Running session: {st.session_state.live_session}")
        if st.button("Stop Live Session"):
            api("/live/stop", method="POST", json={"session_id": st.session_state.live_session})
            st.session_state.live_session = None
            st.success("Live session stopping.")

    st.divider()
    st.subheader("Live Sessions")
    sessions = api("/live/sessions")
    if sessions:
        st.write(sessions)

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
