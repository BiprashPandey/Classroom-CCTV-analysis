"""Batch-friendly decoder for 10-20s uploaded clips.

Uses decord for fast random access + batch reads. Falls back to OpenCV if
decord is unavailable for the current video format.
"""

from typing import Iterator, Optional

import numpy as np

try:
    import decord
    _HAS_DECORD = True
except Exception:  # pragma: no cover - environment dependent
    _HAS_DECORD = False

import cv2

from .base import FrameSource


class FileClipSource(FrameSource):
    """Decodes an uploaded clip frame-by-frame at a fixed sampling stride."""

    def __init__(self, path: str, sample_stride: int = 3):
        self.path = path
        self.sample_stride = sample_stride

        if _HAS_DECORD:
            try:
                self.vr = decord.VideoReader(path, ctx=decord.cpu(0))
                self.fps = float(self.vr.get_avg_fps())
                self._n = len(self.vr)
                self._mode = "decord"
                return
            except Exception:
                pass

        # OpenCV fallback
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self._n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._mode = "opencv"

    def total_hint(self) -> Optional[int]:
        return len(range(0, self._n, self.sample_stride))

    def frames(self) -> Iterator[tuple[int, float, np.ndarray]]:
        if self._mode == "decord":
            for idx in range(0, self._n, self.sample_stride):
                frame = self.vr[idx].asnumpy()  # RGB, HWC
                bgr = frame[:, :, ::-1].copy()
                yield idx, idx / self.fps, bgr
        else:
            idx = 0
            while True:
                ok, frame = self.cap.read()
                if not ok:
                    break
                if idx % self.sample_stride == 0:
                    yield idx, self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, frame
                idx += 1
            self.cap.release()

    def batched_frames(self, batch_size: int = 8):
        """Yield batches [(idxs), (timestamps), array(B,H,W,C)] for throughput.

        Only supported by the decord backend.
        """
        if self._mode != "decord":
            idxs = []
            for idx, ts, bgr in self.frames():
                idxs.append((idx, ts, bgr))
                if len(idxs) == batch_size:
                    chunk_idx = [i for i, _, _ in idxs]
                    chunk_ts = [t for _, t, _ in idxs]
                    batch = np.stack([f for _, _, f in idxs])
                    yield chunk_idx, chunk_ts, batch
                    idxs = []
            if idxs:
                chunk_idx = [i for i, _, _ in idxs]
                chunk_ts = [t for _, t, _ in idxs]
                batch = np.stack([f for _, _, f in idxs])
                yield chunk_idx, chunk_ts, batch
            return

        sample_idxs = list(range(0, self._n, self.sample_stride))
        for i in range(0, len(sample_idxs), batch_size):
            chunk = sample_idxs[i : i + batch_size]
            batch = self.vr.get_batch(chunk).asnumpy()[:, :, :, ::-1]
            yield chunk, [c / self.fps for c in chunk], batch

    def close(self):
        if self._mode == "opencv":
            self.cap.release()
