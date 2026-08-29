"""Common interface for frame sources (file clip or live camera)."""

from abc import ABC, abstractmethod
from typing import Iterator, Optional

import numpy as np


class FrameSource(ABC):
    """Provides a uniform iterator of (frame_index, timestamp_sec, bgr_frame).

    Subclasses implement either offline batch decoding (FileClipSource) or
    threaded live capture (LiveCameraSource). Both feed the same coordinator.
    """

    @abstractmethod
    def frames(self) -> Iterator[tuple[int, float, np.ndarray]]:
        """Yield (frame_index, timestamp_sec, bgr_frame)."""
        ...

    @abstractmethod
    def total_hint(self) -> Optional[int]:
        """Return total frame count if known (file mode), else None (live)."""
        ...
