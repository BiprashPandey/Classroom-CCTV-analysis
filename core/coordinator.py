"""Central pipeline coordinator with a memory-safety guard."""

import gc
import os
import threading
import uuid

from ingestion.file_source import FileClipSource
from ingestion.live_source import LiveCameraSource
from core.attendance.matcher import AttendanceMatcher

import app_context


class PipelineCoordinator:
    """Drives either file or live mode through the same inference pipeline.

    Responsibilities:
      - feed frames from a FrameSource to face detection
      - run matching per detected face
      - log events via the LogWriter
      - report progress and purge GPU memory between clips / on stop
    """

    def __init__(self, face_app, matcher: AttendanceMatcher,
                 log_writer, db_path: str = None):
        self.face_app = face_app
        self.matcher = matcher
        self.log_writer = log_writer

    # ------------------------------------------------------------------ file
    def process_clip(self, file_path: str, clip_id: str = None,
                     sample_stride: int = 3, progress_cb=None,
                     stop_event: threading.Event = None):
        """Process an uploaded clip end-to-end. Returns (clip_id, summary dict)."""
        clip_id = clip_id or f"clip_{uuid.uuid4().hex[:8]}"
        source = FileClipSource(file_path, sample_stride=sample_stride)
        total = source.total_hint() or 0
        processed = 0

        confirmed_sids: set[str] = set()
        detected_sids: set[str] = set()

        try:
            for idx, ts, frame in source.frames():
                if stop_event is not None and stop_event.is_set():
                    break
                try:
                    # Hold the global face-app lock for the whole per-frame step.
                    # InsightFace's ORT session is not thread-safe AND the
                    # matcher is a shared singleton with mutable streak/confirmed
                    # state. Two active sessions (or a session + an enrollment)
                    # would otherwise race and crash/soft-lock, or pollute each
                    # other's confirmation state.
                    with app_context.FACE_APP_LOCK:
                        faces = self.face_app.get(frame)
                        for face in faces:
                            emb = getattr(face, "normed_embedding", None)
                            if emb is None:
                                continue
                            sid, sim, runner_up_sim = self.matcher.match_frame_with_runnerup(emb)
                            if sid:
                                detected_sids.add(sid)
                                if sid not in confirmed_sids:
                                    confirmed_sids.add(sid)
                                    self.log_writer.log_attendance(clip_id, sid, ts, sim)
                except Exception:
                    continue

                processed += 1
                if progress_cb:
                    progress_cb(processed, total)
        finally:
            source.close()

        self.log_writer.finalize_clip_summary(
            clip_id=clip_id,
            source_filename=os.path.basename(file_path),
            total_frames_sampled=processed,
            unique_students_detected=len(detected_sids),
            attendance_confirmed_count=len(confirmed_sids),
        )

        self._purge_gpu_memory()
        self._run_daily_attendance_best_effort()
        return clip_id, {
            "clip_id": clip_id,
            "frames_processed": processed,
            "unique_students": len(detected_sids),
            "attendance_confirmed": len(confirmed_sids),
        }

    # ------------------------------------------------------------------ live
    def run_live(self, camera_index: int, stop_event: threading.Event,
                 progress_cb=None, session_id: str = None,
                 name_resolver=None, frame_cb=None):
        """Run live camera mode until stop_event is set.

        If ``frame_cb`` is provided it is called with ``(frame, detections)``
        on every processed frame, where ``detections`` is a list of dicts:
        ``{"bbox": (x1, y1, x2, y2), "name": str|None, "similarity": float}``.
        This lets a frontend render bounding boxes and identities live.
        ``name_resolver(sid)`` should return a display name (or None).
        """
        import cv2

        session_id = session_id or f"live_{uuid.uuid4().hex[:6]}"
        source = LiveCameraSource(camera_index=camera_index)
        processed = 0
        confirmed_sids: set[str] = set()

        try:
            for idx, ts, frame in source.frames():
                if stop_event.is_set():
                    break
                try:
                    # Same reasoning as process_clip: hold the face-app lock for
                    # the whole frame (detection + matching + logging) so a
                    # second session / enrollment can't race the shared ORT
                    # session or the shared matcher's confirmation state.
                    with app_context.FACE_APP_LOCK:
                        faces = self.face_app.get(frame)

                        detections = []
                        for face in faces:
                            emb = getattr(face, "normed_embedding", None)
                            if emb is None:
                                continue
                            # Default matplotlib [x1,y1,x2,y2].
                            x1, y1, x2, y2 = (int(v) for v in face.bbox[:4])
                            sid, sim, runner_up_sim = self.matcher.match_frame_with_runnerup(emb)

                            detections.append({
                                "bbox": (x1, y1, x2, y2),
                                "sid": sid,
                                "name": name_resolver(sid) if (sid and name_resolver) else None,
                                "similarity": float(sim),
                            })
                            if sid:
                                if sid not in confirmed_sids:
                                    confirmed_sids.add(sid)
                                    self.log_writer.log_attendance(session_id, sid, ts, sim)
                except Exception:
                    continue

                if frame_cb is not None and detections is not None:
                    annotated = self._annotate_live_frame(frame, detections)
                    try:
                        frame_cb(annotated, detections)
                    except Exception:
                        pass

                processed += 1
                if progress_cb:
                    progress_cb(processed, None)
        finally:
            source.stop()
            self._purge_gpu_memory()

        self.log_writer.finalize_clip_summary(
            clip_id=session_id,
            source_filename=f"live camera {camera_index}",
            total_frames_sampled=processed,
            unique_students_detected=len(confirmed_sids),
            attendance_confirmed_count=len(confirmed_sids),
        )

        self._run_daily_attendance_best_effort()
        return session_id

    def _run_daily_attendance_best_effort(self):
        """Best-effort, non-blocking daily attendance rollup after a session.

        Keeps the attendance sheet current without requiring a manual trigger.
        Failures are swallowed so they never break the pipeline exit path.
        """
        try:
            from core.attendance.rollup import compute_daily_attendance
            db_path = getattr(self.log_writer, "db_path", None) if self.log_writer else None
            if db_path:
                compute_daily_attendance(db_path)
        except Exception:
            pass

    def _annotate_live_frame(self, frame, detections):
        """Draw green boxes + names onto a copy of the frame for the UI."""
        import cv2

        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            name = det.get("name")
            color = (0, 255, 0) if name else (0, 165, 255)  # green=known, orange=unknown
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = name or "unknown"
            cv2.putText(annotated, label, (x1, max(y1 - 6, 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        return annotated

    # ------------------------------------------------------- memory guard
    def _purge_gpu_memory(self):
        """Between clips / on stop: reclaim VRAM to avoid gradual creep.

        Runs under FACE_APP_LOCK so cleanup never races an active inference
        on the (non-thread-safe) shared ORT session from another session.
        """
        # Give any in-flight inference on another session a chance to finish
        # before we start touching the CUDA context.
        with app_context.FACE_APP_LOCK:
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                pass
