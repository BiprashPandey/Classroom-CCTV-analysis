"""Central pipeline coordinator with a memory-safety guard."""

import gc
import os
import threading
import uuid
import time

import numpy as np

from ingestion.file_source import FileClipSource
from ingestion.live_source import LiveCameraSource
from attendance.matcher import AttendanceMatcher


class PipelineCoordinator:
    """Drives either file or live mode through the same inference pipeline.

    Responsibilities:
      - feed frames from a FrameSource to face detection
      - run matching + behavior classification per detected face
      - log events via the LogWriter
      - report progress and purge GPU memory between clips / on stop
    """

    def __init__(self, face_app, matcher: AttendanceMatcher,
                 behavior_engine, log_writer, db_path: str = None):
        self.face_app = face_app
        self.matcher = matcher
        self.behavior_engine = behavior_engine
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
        behavior_counts: dict[str, int] = {}

        try:
            for idx, ts, frame in source.frames():
                if stop_event is not None and stop_event.is_set():
                    break
                try:
                    faces = self.face_app.get(frame)
                except Exception:
                    continue

                for face in faces:
                    emb = getattr(face, "normed_embedding", None)
                    if emb is None:
                        continue
                    sid, sim = self.matcher.match_frame(emb)
                    if sid:
                        detected_sids.add(sid)
                        if sid not in confirmed_sids:
                            confirmed_sids.add(sid)
                            self.log_writer.log_attendance(clip_id, sid, ts, sim)

                    if sid:
                        # Only do behavior analysis on known-matched faces to
                        # avoid mis-classifying unknown faces/tracks.
                        label = self.behavior_engine.classify_frame(
                            frame, ts,
                            upstream_confidence=float(getattr(face, "det_score", 0.0) or 0.0),
                            track_id=sid,
                        )
                        if label:
                            behavior_counts[label] = behavior_counts.get(label, 0) + 1
                            self.log_writer.log_behavior(clip_id, sid, ts, label)

                processed += 1
                if progress_cb:
                    progress_cb(processed, total)
        finally:
            source.close()

        sum_att = sum(behavior_counts.get(k, 0) for k in ("attentive",))
        sum_all = sum(behavior_counts.values())
        attention_index = round(100.0 * sum_att / sum_all, 2) if sum_all else None

        self.log_writer.finalize_clip_summary(
            clip_id=clip_id,
            source_filename=os.path.basename(file_path),
            total_frames_sampled=processed,
            unique_students_detected=len(detected_sids),
            attendance_confirmed_count=len(confirmed_sids),
            class_attention_index=attention_index,
        )

        self._purge_gpu_memory()
        return clip_id, {
            "clip_id": clip_id,
            "frames_processed": processed,
            "unique_students": len(detected_sids),
            "attendance_confirmed": len(confirmed_sids),
            "class_attention_index": attention_index,
            "behavior_counts": behavior_counts,
        }

    # ------------------------------------------------------------------ live
    def run_live(self, camera_index: int, stop_event: threading.Event,
                 progress_cb=None, session_id: str = None):
        """Run live camera mode until stop_event is set."""
        session_id = session_id or f"live_{uuid.uuid4().hex[:6]}"
        source = LiveCameraSource(camera_index=camera_index)
        processed = 0
        confirmed_sids: set[str] = set()
        behavior_counts: dict[str, int] = {}

        try:
            for idx, ts, frame in source.frames():
                if stop_event.is_set():
                    break
                try:
                    faces = self.face_app.get(frame)
                except Exception:
                    continue

                for face in faces:
                    emb = getattr(face, "normed_embedding", None)
                    if emb is None:
                        continue
                    sid, sim = self.matcher.match_frame(emb)
                    if sid:
                        if sid not in confirmed_sids:
                            confirmed_sids.add(sid)
                            self.log_writer.log_attendance(session_id, sid, ts, sim)
                        label = self.behavior_engine.classify_frame(
                            frame, ts,
                            upstream_confidence=float(getattr(face, "det_score", 0.0) or 0.0),
                            track_id=sid,
                        )
                        if label:
                            behavior_counts[label] = behavior_counts.get(label, 0) + 1
                            self.log_writer.log_behavior(session_id, sid, ts, label)

                processed += 1
                if progress_cb:
                    progress_cb(processed, None)
        finally:
            source.stop()
            self._purge_gpu_memory()

        sum_att = sum(behavior_counts.get(k, 0) for k in ("attentive",))
        sum_all = sum(behavior_counts.values())
        attention_index = round(100.0 * sum_att / sum_all, 2) if sum_all else None

        self.log_writer.finalize_clip_summary(
            clip_id=session_id,
            source_filename=f"live camera {camera_index}",
            total_frames_sampled=processed,
            unique_students_detected=len(confirmed_sids),
            attendance_confirmed_count=len(confirmed_sids),
            class_attention_index=attention_index,
        )
        return session_id

    # ------------------------------------------------------- memory guard
    def _purge_gpu_memory(self):
        """Between clips / on stop: reclaim VRAM to avoid gradual creep."""
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

        try:
            import onnxruntime as ort
            for s in getattr(self, "_ort_sessions", []):
                try:
                    s._release_gil()  # no-op smoothing; not a real API
                except Exception:
                    pass
        except Exception:
            pass
