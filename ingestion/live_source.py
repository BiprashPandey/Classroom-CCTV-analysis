"""Producer-consumer threaded live capture with drop-oldest backpressure."""

import queue
import threading
import time
from typing import Iterator, Optional

import cv2
import numpy as np

from .base import FrameSource


class LiveCameraSource(FrameSource):
    """Reads frames on a background thread into a bounded asyncio/queue.

    If the queue is full (consumer is slower than the camera), the oldest
    frame is dropped to bound memory and latency rather than blocking the
    producer indefinitely.
    """

    def __init__(self, camera_index: int = 0, queue_size: int = 4):
        self.camera_index = camera_index
        self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera index {camera_index}")

        self.q: queue.Queue = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._frame_idx = 0
        self._thread = threading.Thread(target=self._producer, daemon=True)
        self._thread.start()

    def _producer(self):
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            ts = time.time()
            if self.q.full():
                try:
                    self.q.get_nowait()  # drop oldest to bound memory/latency
                except queue.Empty:
                    pass
            self.q.put((self._frame_idx, ts, frame))
            self._frame_idx += 1

    def frames(self) -> Iterator[tuple[int, float, np.ndarray]]:
        while not self._stop.is_set():
            try:
                yield self.q.get(timeout=1.0)
            except queue.Empty:
                continue

    def total_hint(self) -> Optional[int]:
        return None  # unbounded stream

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self.cap.release()
