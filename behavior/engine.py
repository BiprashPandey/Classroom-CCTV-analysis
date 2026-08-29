"""Event-driven behavior classifier with temporal debouncing.

Runs pose/phone detection only on a sampling cadence and only when upstream
(face) confidence exceeds a gate threshold. State changes are emitted only
after a label persists for the debounce period.
"""

import time
from collections import defaultdict, deque

import numpy as np

try:
    from ultralytics import YOLO
    _HAS_ULTRAYTICS = True
except Exception:  # pragma: no cover - environment dependent
    YOLO = None
    _HAS_ULTRAYTICS = False


class BehaviorEngine:
    """Classifies a frame's subject into attentive / sleeping / gossiping / phone."""

    def __init__(
        self,
        pose_model_path: str,
        phone_model_path: str,
        sample_interval_sec: float = 1.5,
        confidence_gate: float = 0.85,
        debounce_sec: float = 3.0,
        device: str | None = None,
    ):
        if not _HAS_ULTRAYTICS:
            raise RuntimeError("ultralytics is not installed. Run: pip install ultralytics")

        self.device = self._resolve_device(device)
        self.pose_model = YOLO(pose_model_path)
        self.phone_model = YOLO(phone_model_path)
        self.sample_interval = sample_interval_sec
        self.confidence_gate = confidence_gate
        self.debounce_sec = debounce_sec

        self._last_sampled_ts: float = 0.0
        self._last_sampled_conf: float = 0.0
        # per-track rolling state for temporal debouncing
        self._state_windows: dict[str, deque] = defaultdict(lambda: deque())
        # per-track last computed orientation for the live overlay
        self._last_orientation: dict[str, str | None] = {}

    @staticmethod
    def _resolve_device(requested: str | None) -> str:
        """Return a valid YOLO/predict device string, degrading to CPU.

        Falls back to CPU when no explicit device is requested and CUDA is
        unavailable (e.g. a CPU-only torch build), so live/file processing
        does not crash with "Invalid CUDA device" errors.
        """
        if requested:
            return requested
        try:
            import torch
            if torch.cuda.is_available():
                return "0"
        except Exception:
            pass
        return "cpu"

    def _should_sample(self, timestamp: float, upstream_confidence: float) -> bool:
        time_ok = (timestamp - self._last_sampled_ts) >= self.sample_interval
        conf_ok = upstream_confidence >= self.confidence_gate
        return time_ok or conf_ok

    def classify_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        upstream_confidence: float,
        track_id: str,
    ) -> str | None:
        if not self._should_sample(timestamp, upstream_confidence):
            return None
        self._last_sampled_ts = timestamp
        self._last_sampled_conf = upstream_confidence

        pose_result = self.pose_model.predict(
            frame, verbose=False, imgsz=640, device=self.device
        )[0]
        phone_result = self.phone_model.predict(
            frame, verbose=False, imgsz=640, classes=[67], device=self.device
        )[0]  # COCO 'cell phone' = 67

        raw_label = self._infer_label(pose_result, phone_result)
        return self._debounce(track_id, raw_label, timestamp)

    def head_orientation(
        self,
        frame: np.ndarray,
        upstream_confidence: float,
        track_id: str,
    ) -> str | None:
        """Return a per-track display label: 'attentive', 'unattentive' or None.

        Runs inference on a light sampling cadence and caches the result so the
        label stays visible on the live feed between samples. A None confidence
        (no usable pose) yields None.
        """
        timestamp = time.time()
        if not self._should_sample(timestamp, upstream_confidence):
            return self._last_orientation.get(track_id)

        self._last_sampled_ts = timestamp
        self._last_sampled_conf = upstream_confidence

        try:
            pose_result = self.pose_model.predict(
                frame, verbose=False, imgsz=640, device=self.device
            )[0]
            raw = self._orientation_from_pose(pose_result)
        except Exception:
            raw = None

        self._last_orientation[track_id] = raw
        return raw

    def _orientation_from_pose(self, pose_result) -> str | None:
        """Classify head orientation as 'attentive' / 'unattentive' / None."""
        if len(pose_result.keypoints) == 0:
            return None

        kpts = pose_result.keypoints.xy[0].cpu().numpy()  # (17, 2) COCO layout
        try:
            nose = kpts[0]
            l_shoulder, r_shoulder = kpts[5], kpts[6]
        except IndexError:
            return None

        if nose[0] == 0 and nose[1] == 0:
            return None

        shoulder_mid_x = (l_shoulder[0] + r_shoulder[0]) / 2
        shoulder_width = abs(r_shoulder[0] - l_shoulder[0]) + 1e-6
        head_offset_x = nose[0] - shoulder_mid_x
        yaw_ratio = head_offset_x / shoulder_width

        if abs(yaw_ratio) > 0.45:
            return "unattentive"
        return "attentive"

    def _infer_label(self, pose_result, phone_result) -> str:
        if len(phone_result.boxes) > 0:
            return "phone_usage"

        if len(pose_result.keypoints) == 0:
            return "unknown"

        kpts = pose_result.keypoints.xy[0].cpu().numpy()  # (17, 2) COCO layout
        try:
            nose, l_eye, r_eye, l_ear, r_ear = kpts[0], kpts[1], kpts[2], kpts[3], kpts[4]
            l_shoulder, r_shoulder = kpts[5], kpts[6]
        except IndexError:
            # Pose model produced a person box without usable keypoints.
            return "unknown"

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

    def reset(self):
        self._last_sampled_ts = 0.0
        self._state_windows.clear()
