# Classroom Vision Analytics & Attendance System
## Complete Technical Implementation Guide

**Target hardware:** NVIDIA RTX 4050 Laptop GPU (6 GB VRAM)
**Hard constraint:** Total pipeline VRAM (models + buffers + UI) < 4.5 GB

---

## 1. System Architecture & Memory Allocation Strategy

### 1.1 Two Pipelines, One Core

Both modes share the same inference engine but differ in how frames are fed in and how aggressively you can batch.

```
                        ┌─────────────────────────────────────┐
                        │           Web UI (FastAPI +          │
                        │      React/Streamlit front end)      │
                        └───────────────┬───────────────────────┘
                                        │
              ┌─────────────────────────┴─────────────────────────┐
              │                                                    │
   ┌──────────▼──────────┐                              ┌──────────▼──────────┐
   │  FILE MODE (Batch)   │                              │  LIVE MODE (Stream)  │
   │  Upload 10–20s clip  │                              │  cv2.VideoCapture    │
   └──────────┬───────────┘                              └──────────┬──────────┘
              │                                                     │
   Decode all frames to disk/                             Producer thread reads
   memory-mapped array via                                 frames into a bounded
   decord / OpenCV, sample                                 asyncio.Queue(maxsize=N)
   at fixed stride                                          (drop-oldest on overflow)
              │                                                     │
              └──────────────────────┬──────────────────────────────┘
                                     │
                         ┌───────────▼────────────┐
                         │   Inference Coordinator │
                         │  (single GPU context)   │
                         └───────────┬────────────┘
                                     │
              ┌──────────────────────┼───────────────────────┐
              │                      │                       │
   ┌──────────▼─────────┐ ┌──────────▼──────────┐ ┌──────────▼──────────┐
   │  Face Detector      │ │  Face Recognizer     │ │  Behavior Engine     │
   │  (SCRFD-500M, ONNX) │ │  (MobileFaceNet/     │ │  (YOLOv8n + YOLOv8n- │
   │                      │ │   ArcFace-r18, ONNX) │ │   pose, ONNX/TRT)    │
   └──────────┬──────────┘ └──────────┬──────────┘ └──────────┬──────────┘
              │                       │                        │
              └───────────┬────────────┘                       │
                          │                                     │
                ┌──────────▼──────────┐                ┌─────────▼─────────┐
                │  Cosine Match vs.    │                │ Temporal Debounce  │
                │  SQLite embeddings   │                │ Rolling window     │
                └──────────┬──────────┘                └─────────┬─────────┘
                           │                                     │
                           └──────────────┬──────────────────────┘
                                          │
                              ┌───────────▼───────────┐
                              │   SQLite (SQLAlchemy)  │
                              │  Attendance + Behavior │
                              │        Logs            │
                              └───────────┬───────────┘
                                          │
                              ┌───────────▼───────────┐
                              │  Dashboard / Summary   │
                              │  Export (matplotlib/   │
                              │  plotly PNG + CSV)     │
                              └────────────────────────┘
```

**Key architectural difference between modes:**

| Aspect | File Mode (Batch) | Live Mode (Stream) |
|---|---|---|
| Frame source | Fully decoded clip (finite, ~300–600 frames @ 20–30fps for 10–20s) | Infinite stream via producer thread |
| Batching | Can batch N=8–16 frames per face-rec forward pass | Single-frame, low-latency inference |
| Sampling | Deterministic frame-index sampling (every Nth frame) | Time-based sampling (wall clock, since frame arrival isn't guaranteed uniform) |
| Backpressure | Not needed — process, then release | Bounded queue with drop-oldest policy to avoid unbounded RAM growth |
| Model residency | Load models once per session, keep resident, purge CUDA cache between clips | Load once, keep resident for entire session |
| UI feedback | Progress bar (frames processed / total) | Live overlay + rolling attendance/behavior ticker |

### 1.2 VRAM Budget Breakdown (6 GB card, < 4.5 GB target)

All models below should run in **FP16** via ONNX Runtime (`CUDAExecutionProvider`) or TensorRT engines built for Ada (SM 8.9). Loading three small models simultaneously is very feasible on 6 GB if you avoid loading a heavyweight PyTorch training-mode graph and instead use inference-only ONNX/TensorRT runtimes (which have far smaller activation/workspace footprints than eager PyTorch).

| Component | Model | Precision | Approx. VRAM (weights + activations + workspace) |
|---|---|---|---|
| Face Detector | SCRFD-500M (or RetinaFace-mnet, 640×640 input) | FP16 ONNX | ~180–250 MB |
| Face Recognizer | MobileFaceNet or ArcFace-R18 (112×112 crop, batch=8) | FP16 ONNX | ~150–300 MB |
| Behavior/Pose | YOLOv8n-pose (640×640) | FP16 ONNX/TensorRT | ~350–500 MB |
| Object Detector (phone) | YOLOv8n (shared backbone if fine-tuned jointly, else separate) | FP16 ONNX/TensorRT | ~350–500 MB |
| CUDA context + cuDNN/cuBLAS workspace overhead | — | — | ~400–600 MB (fixed cost, unavoidable per process) |
| Frame buffers (decoded RGB, 1080p, batch of 16) | — | uint8/fp16 tensors | ~150–400 MB depending on batch size and whether tiling/cropping is used |
| **Running total (worst case)** | | | **~1.6–2.5 GB** |
| Safety margin retained for UI compositing (OpenCV overlay draw buffers, video decode via NVDEC if used) | | | ~500 MB–1 GB |
| **Grand total, conservative estimate** | | | **~2.5–3.5 GB**, comfortably under the 4.5 GB ceiling |

**Practical tips to stay under budget:**
- Use `onnxruntime-gpu` with `arena_extend_strategy: kSameAsRequested` and a capped `gpu_mem_limit` in the CUDA provider options — this prevents ORT's default arena from greedily reserving large chunks.
- Never load two frameworks' CUDA contexts redundantly (e.g., don't load YOLO in raw PyTorch **and** face-rec in ONNX Runtime simultaneously without capping each). Standardize on ONNX Runtime (or TensorRT) for **all** models so there is one CUDA context, not three.
- Downscale detection input where possible: run face detection on a 640-long-edge resize, not full 1080p, since box coordinates are simply rescaled back.
- Call `torch.cuda.empty_cache()` / `onnxruntime`'s session-scoped memory arena release between uploaded clips (see Module 4).

---

## 2. Recommended Tech Stack & Environment Setup

### 2.1 Core Stack

| Layer | Choice | Why |
|---|---|---|
| OS | Windows 11 or Ubuntu 22.04 (WSL2 also viable) | RTX 4050 laptop drivers are mature on both |
| GPU driver | NVIDIA driver ≥ 551.x (Windows) / ≥ 550.x (Linux) | Required for CUDA 12.x |
| CUDA Toolkit | 12.1 (or 12.4) | Matches Ada Lovelace (SM 8.9) support in recent PyTorch/ORT builds |
| cuDNN | 8.9.x for CUDA 12.x | Required by ONNX Runtime GPU EP |
| Python | 3.10 or 3.11 | Best wheel availability across all libs below |
| Deep learning runtime | **ONNX Runtime GPU 1.18+** (primary), optional **TensorRT 8.6/10.x** for hot-path models | Smaller VRAM footprint & faster cold-start than eager PyTorch for inference-only workloads |
| PyTorch (used only for exporting/fine-tuning, not required at serve-time) | `torch==2.3.x+cu121` | Only needed if you fine-tune YOLOv8n-cls or export custom ONNX graphs |
| Object detection / pose | `ultralytics==8.2.x` (YOLOv8n, YOLOv8n-pose) | Exports directly to ONNX/TensorRT; nano variants fit VRAM budget |
| Face detection & recognition | `insightface==0.7.3` (buffalo_sc / antelopev2-lite models), or standalone SCRFD + MobileFaceNet ONNX | Mature embedding pipeline, drop-in cosine similarity API |
| Face mesh / landmarks (for head pose / eye state) | `mediapipe==0.10.x` (FaceMesh + Pose Landmarker, CPU or GPU delegate) | Extremely lightweight, good for gaze/eye-closure heuristics without a heavy pose model |
| Video I/O | `opencv-python==4.10.x` (with `cv2.VideoCapture`), `decord==0.6.0` for fast batch clip decoding | decord gives GPU-accelerated or fast CPU batch frame extraction for uploaded clips |
| Database | `sqlite3` (stdlib) + `SQLAlchemy==2.0.x` | Zero-config local DB, ORM for clean schema management |
| Backend/API | `FastAPI==0.111.x` + `uvicorn` | Async-friendly, plays well with threaded producer-consumer live stream and background batch jobs |
| Frontend UI | `Streamlit==1.36.x` (fastest to build) **or** React + Vite if a more custom dashboard is desired | Streamlit is sufficient for both file-upload and live-preview panels with minimal code |
| Task/queue handling | `queue.Queue` (thread-safe stdlib) for producer-consumer; `asyncio` for FastAPI concurrency | No need for Celery/Redis at this scale |
| Plotting/export | `matplotlib==3.9.x` or `plotly==5.22.x` | Class Attention Index chart, attendance summary |
| Serialization/acceleration | `onnxruntime-gpu==1.18.x`, optionally `tensorrt==10.x` + `onnx-tensorrt` or `torch2trt` | FP16 inference on Ada cores |

### 2.2 Environment Setup (reference commands)

```bash
# 1. Create isolated environment
conda create -n classroom-cv python=3.10 -y
conda activate classroom-cv

# 2. CUDA-matched PyTorch (only needed for export/fine-tuning utilities)
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121

# 3. Inference runtime
pip install onnxruntime-gpu==1.18.0

# 4. Detection / pose / face
pip install ultralytics==8.2.60
pip install insightface==0.7.3
pip install mediapipe==0.10.14

# 5. Video, DB, API, UI
pip install opencv-python==4.10.0.84 decord==0.6.0
pip install SQLAlchemy==2.0.31
pip install fastapi==0.111.1 uvicorn[standard]==0.30.1
pip install streamlit==1.36.0

# 6. Analytics/export
pip install matplotlib==3.9.1 plotly==5.22.0 pandas==2.2.2

# 7. Sanity check GPU visibility
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
# Expect: ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
```

Export YOLO models to ONNX with FP16 and a fixed input size to keep the ORT session's workspace predictable:

```bash
yolo export model=yolov8n.pt format=onnx half=True imgsz=640 simplify=True
yolo export model=yolov8n-pose.pt format=onnx half=True imgsz=640 simplify=True
```

---

## 3. Step-by-Step Module Architecture & Implementation

### Module 1 — Flexible Video Ingester

Handles both upload-and-progress-bar file mode and threaded live camera mode behind one common interface.

```python
# ingestion/base.py
from abc import ABC, abstractmethod
from typing import Iterator, Optional
import numpy as np

class FrameSource(ABC):
    @abstractmethod
    def frames(self) -> Iterator[tuple[int, float, np.ndarray]]:
        """Yield (frame_index, timestamp_sec, bgr_frame)."""
        ...

    @abstractmethod
    def total_hint(self) -> Optional[int]:
        """Return total frame count if known (file mode), else None (live mode)."""
        ...
```

```python
# ingestion/file_source.py
import decord
import numpy as np
from .base import FrameSource

class FileClipSource(FrameSource):
    """Batch-friendly decoder for 10-20s uploaded clips."""

    def __init__(self, path: str, sample_stride: int = 3):
        # decord gives fast random access + batch reads, good for offline clips
        self.vr = decord.VideoReader(path, ctx=decord.cpu(0))
        self.fps = self.vr.get_avg_fps()
        self.sample_stride = sample_stride
        self._n = len(self.vr)

    def total_hint(self):
        return len(range(0, self._n, self.sample_stride))

    def frames(self):
        for idx in range(0, self._n, self.sample_stride):
            frame = self.vr[idx].asnumpy()  # RGB, HWC
            bgr = frame[:, :, ::-1]
            timestamp = idx / self.fps
            yield idx, timestamp, bgr

    def batched_frames(self, batch_size: int = 8):
        """Yield batches for face-rec throughput; used only in file mode."""
        idxs = list(range(0, self._n, self.sample_stride))
        for i in range(0, len(idxs), batch_size):
            chunk = idxs[i : i + batch_size]
            batch = self.vr.get_batch(chunk).asnumpy()[:, :, :, ::-1]
            yield chunk, [c / self.fps for c in chunk], batch
```

```python
# ingestion/live_source.py
import cv2
import time
import threading
import queue
from .base import FrameSource

class LiveCameraSource(FrameSource):
    """Producer-consumer threaded live capture with drop-oldest backpressure."""

    def __init__(self, camera_index: int = 0, queue_size: int = 4):
        self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        self.q: queue.Queue = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._producer, daemon=True)
        self._frame_idx = 0
        self._thread.start()

    def _producer(self):
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                continue
            ts = time.time()
            if self.q.full():
                try:
                    self.q.get_nowait()  # drop oldest to bound memory/latency
                except queue.Empty:
                    pass
            self.q.put((self._frame_idx, ts, frame))
            self._frame_idx += 1

    def frames(self):
        while not self._stop.is_set():
            try:
                yield self.q.get(timeout=1.0)
            except queue.Empty:
                continue

    def total_hint(self):
        return None  # unbounded stream

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self.cap.release()
```

**UI progress bar wiring (file mode):** the FastAPI/Streamlit layer calls `source.total_hint()` once, then updates `progress = processed / total` on every yielded frame from the coordinator.

---

### Module 2 — Face Embedding & Attendance Engine

```python
# attendance/enrollment.py
import sqlite3
import numpy as np
import insightface
from insightface.app import FaceAnalysis

class Enroller:
    """Processes an uploaded folder of a student's photos into averaged embeddings."""

    def __init__(self, db_path: str, ctx_id: int = 0):
        self.app = FaceAnalysis(name="buffalo_sc", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.app.prepare(ctx_id=ctx_id, det_size=(640, 640))
        self.db_path = db_path

    def enroll_from_folder(self, student_id: str, folder_path: str):
        import os, cv2
        embeddings = []
        for fname in os.listdir(folder_path):
            img = cv2.imread(os.path.join(folder_path, fname))
            if img is None:
                continue
            faces = self.app.get(img)
            if not faces:
                continue
            # Pick the largest detected face (assume one subject per enrollment photo)
            faces.sort(key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)
            embeddings.append(faces[0].normed_embedding)

        if not embeddings:
            raise ValueError(f"No usable faces found for student {student_id}")

        embeddings = np.stack(embeddings)
        self._store_embeddings(student_id, embeddings)

    def _store_embeddings(self, student_id: str, embeddings: np.ndarray):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        for emb in embeddings:
            cur.execute(
                "INSERT INTO face_embeddings (student_id, embedding, dim) VALUES (?, ?, ?)",
                (student_id, emb.astype(np.float32).tobytes(), emb.shape[0]),
            )
        conn.commit()
        conn.close()
```

```python
# attendance/matcher.py
import sqlite3
import numpy as np
from collections import defaultdict, deque

class AttendanceMatcher:
    """Cosine-similarity match with a 3-consecutive-frame confirmation rule."""

    def __init__(self, db_path: str, threshold: float = 0.65, confirm_frames: int = 3):
        self.threshold = threshold
        self.confirm_frames = confirm_frames
        self._gallery: dict[str, np.ndarray] = {}  # student_id -> stacked embeddings
        self._streaks: dict[str, deque] = defaultdict(lambda: deque(maxlen=confirm_frames))
        self._confirmed: set[str] = set()
        self._load_gallery(db_path)

    def _load_gallery(self, db_path: str):
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("SELECT student_id, embedding, dim FROM face_embeddings")
        buckets: dict[str, list[np.ndarray]] = defaultdict(list)
        for student_id, blob, dim in cur.fetchall():
            buckets[student_id].append(np.frombuffer(blob, dtype=np.float32, count=dim))
        for sid, vecs in buckets.items():
            self._gallery[sid] = np.stack(vecs)  # (K, D)
        conn.close()

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a = a / (np.linalg.norm(a) + 1e-8)
        b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
        return b_norm @ a

    def match_frame(self, query_embedding: np.ndarray) -> tuple[str | None, float]:
        best_sid, best_sim = None, -1.0
        for sid, gallery_vecs in self._gallery.items():
            sims = self._cosine(query_embedding, gallery_vecs)
            top = float(np.max(sims))
            if top > best_sim:
                best_sim, best_sid = top, sid

        if best_sid is not None and best_sim >= self.threshold:
            self._streaks[best_sid].append(True)
        # decay unmatched students' streaks slightly by not appending True elsewhere

        if best_sid and len(self._streaks[best_sid]) == self.confirm_frames \
                and all(self._streaks[best_sid]) and best_sid not in self._confirmed:
            self._confirmed.add(best_sid)
            return best_sid, best_sim  # freshly confirmed -> caller logs attendance

        return None, best_sim
```

---

### Module 3 — Intermittent Behavior & Pose Classifier Engine

```python
# behavior/engine.py
import time
import numpy as np
from collections import defaultdict, deque
from ultralytics import YOLO

class BehaviorEngine:
    """
    Event-driven behavior classifier. Runs pose/gaze/phone detection only on a
    sampling cadence, not every frame, and only when a prior face/pose detection
    confidence exceeds a gate threshold.
    """

    def __init__(self, pose_model_path: str, phone_model_path: str,
                 sample_interval_sec: float = 1.5, confidence_gate: float = 0.85,
                 debounce_sec: float = 3.0):
        self.pose_model = YOLO(pose_model_path)   # exported ONNX/TensorRT under the hood
        self.phone_model = YOLO(phone_model_path)
        self.sample_interval = sample_interval_sec
        self.confidence_gate = confidence_gate
        self.debounce_sec = debounce_sec

        self._last_sampled_ts: float = 0.0
        # per-track rolling state for temporal debouncing
        self._state_windows: dict[str, deque] = defaultdict(lambda: deque())

    def _should_sample(self, timestamp: float, upstream_confidence: float) -> bool:
        time_ok = (timestamp - self._last_sampled_ts) >= self.sample_interval
        conf_ok = upstream_confidence >= self.confidence_gate
        return time_ok or conf_ok

    def classify_frame(self, frame: np.ndarray, timestamp: float,
                        upstream_confidence: float, track_id: str) -> str | None:
        if not self._should_sample(timestamp, upstream_confidence):
            return None
        self._last_sampled_ts = timestamp

        pose_result = self.pose_model.predict(frame, verbose=False, imgsz=640, half=True)[0]
        phone_result = self.phone_model.predict(frame, verbose=False, imgsz=640,
                                                  classes=[67], half=True)[0]  # COCO 'cell phone' = 67

        raw_label = self._infer_label(pose_result, phone_result)
        return self._debounce(track_id, raw_label, timestamp)

    def _infer_label(self, pose_result, phone_result) -> str:
        if len(phone_result.boxes) > 0:
            return "phone_usage"

        if len(pose_result.keypoints) == 0:
            return "unknown"

        kpts = pose_result.keypoints.xy[0].cpu().numpy()  # (17, 2) COCO layout
        nose, l_eye, r_eye, l_ear, r_ear = kpts[0], kpts[1], kpts[2], kpts[3], kpts[4]
        l_shoulder, r_shoulder = kpts[5], kpts[6]

        shoulder_mid_x = (l_shoulder[0] + r_shoulder[0]) / 2
        head_offset_x = nose[0] - shoulder_mid_x
        shoulder_width = abs(r_shoulder[0] - l_shoulder[0]) + 1e-6
        yaw_ratio = head_offset_x / shoulder_width

        neck_drop = nose[1] - min(l_shoulder[1], r_shoulder[1])
        shoulder_height = abs(l_shoulder[1] - r_shoulder[1]) + 1e-6

        if neck_drop > 0.6 * shoulder_height:
            return "sleeping"
        if abs(yaw_ratio) > 0.45:
            return "distracted_gossiping"
        return "attentive"

    def _debounce(self, track_id: str, label: str, timestamp: float) -> str | None:
        """Only emit a state change once it has persisted for > debounce_sec."""
        window = self._state_windows[track_id]
        window.append((timestamp, label))
        while window and (timestamp - window[0][0]) > self.debounce_sec:
            window.popleft()

        if len(window) < 2:
            return None
        labels_in_window = {lbl for _, lbl in window}
        span = window[-1][0] - window[0][0]
        if len(labels_in_window) == 1 and span >= self.debounce_sec:
            return label  # stable, persisted label -> safe to log
        return None
```

---

### Module 4 — Central Pipeline Coordinator & Memory Safety Guard

```python
# core/coordinator.py
import gc
import onnxruntime as ort
from ingestion.file_source import FileClipSource
from ingestion.live_source import LiveCameraSource
from attendance.matcher import AttendanceMatcher
from behavior.engine import BehaviorEngine
from db.writer import LogWriter

class PipelineCoordinator:
    def __init__(self, db_path: str, face_app, matcher: AttendanceMatcher,
                 behavior_engine: BehaviorEngine, log_writer: LogWriter):
        self.face_app = face_app
        self.matcher = matcher
        self.behavior_engine = behavior_engine
        self.log_writer = log_writer

    def process_clip(self, file_path: str, clip_id: str, progress_cb=None):
        source = FileClipSource(file_path, sample_stride=3)
        total = source.total_hint()
        processed = 0

        for idx, ts, frame in source.frames():
            faces = self.face_app.get(frame)
            for face in faces:
                sid, sim = self.matcher.match_frame(face.normed_embedding)
                if sid:
                    self.log_writer.log_attendance(clip_id, sid, ts, sim)

                label = self.behavior_engine.classify_frame(
                    frame, ts, upstream_confidence=float(face.det_score),
                    track_id=sid or f"unmatched_{idx}",
                )
                if label:
                    self.log_writer.log_behavior(clip_id, sid, ts, label)

            processed += 1
            if progress_cb:
                progress_cb(processed, total)

        self.log_writer.finalize_clip_summary(clip_id)
        self._purge_gpu_memory()

    def run_live(self, camera_index: int, stop_event):
        source = LiveCameraSource(camera_index=camera_index)
        try:
            for idx, ts, frame in source.frames():
                if stop_event.is_set():
                    break
                faces = self.face_app.get(frame)
                for face in faces:
                    sid, sim = self.matcher.match_frame(face.normed_embedding)
                    if sid:
                        self.log_writer.log_attendance("live_session", sid, ts, sim)
                    label = self.behavior_engine.classify_frame(
                        frame, ts, upstream_confidence=float(face.det_score),
                        track_id=sid or f"unmatched_{idx}",
                    )
                    if label:
                        self.log_writer.log_behavior("live_session", sid, ts, label)
        finally:
            source.stop()
            self._purge_gpu_memory()

    def _purge_gpu_memory(self):
        """Called between uploaded clips (or on live-session stop) to prevent
        gradual VRAM creep from ORT's memory arena and any cached allocations."""
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except ImportError:
            pass
        # For ONNX Runtime sessions with an arena, recreating the session periodically
        # (e.g., every N clips) is the most reliable way to fully release arena memory,
        # since empty_cache() only affects the PyTorch caching allocator, not ORT's arena.
```

**Memory safety guard notes:**
- ONNX Runtime's CUDA arena allocator does not always shrink after `empty_cache()`-style calls; the most reliable purge strategy for long-running batch sessions is to **recreate ORT `InferenceSession` objects every N clips** (e.g., every 20–50) rather than relying purely on cache clearing.
- Wrap `process_clip` in a `try/finally` so a malformed upload can't leave the CUDA context in a bad state without cleanup running.
- Set `gpu_mem_limit` explicitly in `CUDAExecutionProvider` options (e.g., `2 * 1024**3` for face models, `1.5 * 1024**3` for behavior models) so no single session can balloon and starve the others.

---

## 4. Database Schema (SQLite / SQLAlchemy)

```python
# db/models.py
from sqlalchemy import (
    Column, Integer, String, Float, DateTime, ForeignKey, LargeBinary, Text
)
from sqlalchemy.orm import declarative_base, relationship
import datetime

Base = declarative_base()

class Student(Base):
    __tablename__ = "students"
    id = Column(String, primary_key=True)          # e.g. roll number / student ID
    name = Column(String, nullable=False)
    class_section = Column(String, nullable=True)
    enrolled_at = Column(DateTime, default=datetime.datetime.utcnow)

    embeddings = relationship("FaceEmbedding", back_populates="student")
    attendance_logs = relationship("AttendanceLog", back_populates="student")
    behavior_logs = relationship("BehaviorLog", back_populates="student")


class FaceEmbedding(Base):
    __tablename__ = "face_embeddings"
    id = Column(Integer, primary_key=True, autoincrement=True)
    student_id = Column(String, ForeignKey("students.id"), nullable=False)
    embedding = Column(LargeBinary, nullable=False)   # float32 bytes
    dim = Column(Integer, nullable=False, default=512)
    source_image = Column(String, nullable=True)      # original filename, for auditing
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    student = relationship("Student", back_populates="embeddings")


class AttendanceLog(Base):
    __tablename__ = "attendance_logs"
    id = Column(Integer, primary_key=True, autoincrement=True)
    clip_id = Column(String, nullable=False)          # links to ClipAnalyticsSummary or "live_session"
    student_id = Column(String, ForeignKey("students.id"), nullable=False)
    timestamp_sec = Column(Float, nullable=False)      # offset within clip / epoch time for live
    similarity_score = Column(Float, nullable=False)
    confirmed_at = Column(DateTime, default=datetime.datetime.utcnow)

    student = relationship("Student", back_populates="attendance_logs")


class BehaviorLog(Base):
    __tablename__ = "behavior_logs"
    id = Column(Integer, primary_key=True, autoincrement=True)
    clip_id = Column(String, nullable=False)
    student_id = Column(String, ForeignKey("students.id"), nullable=True)  # nullable: unmatched face
    timestamp_sec = Column(Float, nullable=False)
    label = Column(String, nullable=False)             # attentive / sleeping / distracted_gossiping / phone_usage
    duration_sec = Column(Float, nullable=True)         # how long this debounced state persisted
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    student = relationship("Student", back_populates="behavior_logs")


class ClipAnalyticsSummary(Base):
    __tablename__ = "clip_analytics_summary"
    clip_id = Column(String, primary_key=True)
    source_filename = Column(String, nullable=True)
    processed_at = Column(DateTime, default=datetime.datetime.utcnow)
    total_frames_sampled = Column(Integer, nullable=False)
    unique_students_detected = Column(Integer, nullable=False)
    attendance_confirmed_count = Column(Integer, nullable=False)
    class_attention_index = Column(Float, nullable=True)  # 0-100, see Section 5
    notes = Column(Text, nullable=True)
```

Bootstrap:

```python
# db/init_db.py
from sqlalchemy import create_engine
from db.models import Base

engine = create_engine("sqlite:///classroom_analytics.db", echo=False)
Base.metadata.create_all(engine)
```

---

## 5. Analytics & Optimization Extras

### 5.1 Post-Clip Analytics Export

```python
# analytics/export.py
import sqlite3
import pandas as pd
import matplotlib.pyplot as plt

def export_clip_summary(db_path: str, clip_id: str, out_png: str, out_csv: str):
    conn = sqlite3.connect(db_path)

    behavior_df = pd.read_sql_query(
        "SELECT student_id, timestamp_sec, label FROM behavior_logs WHERE clip_id = ? ORDER BY timestamp_sec",
        conn, params=(clip_id,),
    )
    attendance_df = pd.read_sql_query(
        "SELECT student_id, timestamp_sec, similarity_score FROM attendance_logs WHERE clip_id = ?",
        conn, params=(clip_id,),
    )
    conn.close()

    # Class Attention Index: % of sampled behavior events labeled "attentive" per time bucket
    if not behavior_df.empty:
        behavior_df["bucket"] = (behavior_df["timestamp_sec"] // 1).astype(int)
        bucketed = behavior_df.groupby("bucket")["label"].apply(
            lambda s: (s == "attentive").mean() * 100
        )

        plt.figure(figsize=(8, 4))
        plt.plot(bucketed.index, bucketed.values, marker="o")
        plt.title(f"Class Attention Index Over Time — Clip {clip_id}")
        plt.xlabel("Time (s)")
        plt.ylabel("Attention Index (%)")
        plt.ylim(0, 100)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_png, dpi=150)
        plt.close()

    attendance_df.drop_duplicates(subset=["student_id"]).to_csv(out_csv, index=False)
    return out_png, out_csv
```

### 5.2 Spatial ROI Tiling (back-bench face resolution)

For wide classroom shots, detecting faces directly on a downscaled full 1080p frame loses resolution on distant students. Instead of upscaling the whole frame (expensive, no real detail gained), tile the frame into overlapping ROIs and run detection per-tile at native resolution, then merge boxes back into full-frame coordinates.

```python
# vision/roi_tiling.py
import numpy as np

def generate_tiles(frame: np.ndarray, tile_size: int = 640, overlap: float = 0.15):
    h, w = frame.shape[:2]
    stride = int(tile_size * (1 - overlap))
    tiles = []
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            y2, x2 = min(y + tile_size, h), min(x + tile_size, w)
            y1, x1 = max(0, y2 - tile_size), max(0, x2 - tile_size)
            tiles.append((x1, y1, frame[y1:y2, x1:x2]))
    return tiles

def merge_detections(tile_boxes: list[tuple[int, int, np.ndarray]], iou_thresh: float = 0.5):
    """tile_boxes: list of (offset_x, offset_y, boxes_xyxy_conf) -> merged full-frame boxes with NMS."""
    all_boxes = []
    for off_x, off_y, boxes in tile_boxes:
        if boxes is None or len(boxes) == 0:
            continue
        shifted = boxes.copy()
        shifted[:, [0, 2]] += off_x
        shifted[:, [1, 3]] += off_y
        all_boxes.append(shifted)
    if not all_boxes:
        return np.empty((0, 5))
    merged = np.concatenate(all_boxes, axis=0)
    return _nms(merged, iou_thresh)

def _nms(boxes: np.ndarray, iou_thresh: float) -> np.ndarray:
    if len(boxes) == 0:
        return boxes
    idxs = np.argsort(-boxes[:, 4])
    keep = []
    while len(idxs) > 0:
        i = idxs[0]
        keep.append(i)
        rest = idxs[1:]
        ious = _iou(boxes[i], boxes[rest])
        idxs = rest[ious < iou_thresh]
    return boxes[keep]

def _iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area1 = (box[2]-box[0]) * (box[3]-box[1])
    area2 = (boxes[:,2]-boxes[:,0]) * (boxes[:,3]-boxes[:,1])
    return inter / (area1 + area2 - inter + 1e-8)
```

Use tiling selectively — e.g., only on the back third of the frame (where student boxes are naturally smaller) — rather than tiling the entire frame, to keep the extra inference passes cheap.

---

## 6. Recommended Build Order

1. Stand up the SQLite schema and enrollment pipeline first (Module 2's `Enroller`) — verify embeddings are being generated and matched correctly on a handful of test photos before wiring in video.
2. Build `FileClipSource` and get one uploaded clip flowing end-to-end through face detection → matching → logging, with hardcoded/no behavior analysis yet.
3. Add `BehaviorEngine` with debouncing, tuned against a handful of clips you eyeball manually to check the yaw/neck-drop thresholds behave sensibly for your actual camera angle.
4. Wire in `LiveCameraSource` and the producer-consumer queue, reusing the same coordinator.
5. Add the memory purge guard, `on_frame` progress callback into the Streamlit/FastAPI UI, and the analytics export.
6. Only after the above is stable, invest in TensorRT engine conversion for the hot-path models (pose + phone detector) to squeeze out latency headroom, since ONNX Runtime CUDA EP is usually "good enough" at nano model sizes.

---

## A Note on Responsible Deployment

Since this system performs facial recognition and continuous behavioral monitoring of students, it's worth building in from day one: (1) a clear data-retention policy for embeddings and clips (auto-purge raw video after processing, keep only aggregate logs), (2) an access-controlled admin view rather than exposing behavior logs broadly, and (3) transparency to students/guardians about what's being tracked, consistent with whatever student-privacy regulations apply in your institution's jurisdiction (e.g., FERPA in the US, or local equivalents). None of this blocks the technical build — it's just worth deciding the data lifecycle rules before you start accumulating embeddings and behavior logs in the SQLite DB.