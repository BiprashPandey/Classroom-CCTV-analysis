"""Cosine-similarity face matching with streak-based confirmation."""

import sqlite3
from collections import defaultdict, deque

import numpy as np


class AttendanceMatcher:
    """Matches query embeddings to a loaded gallery with a confirmation rule.

    A match is only confirmed (and thus logged) once the same best student has
    been seen consistently across `confirm_frames` consecutive match calls.
    """

    def __init__(self, db_path: str, threshold: float = 0.55, confirm_frames: int = 3):
        self.threshold = threshold
        self.confirm_frames = confirm_frames
        self._gallery: dict[str, np.ndarray] = {}  # student_id -> stacked (K, D)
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
        """Cosine similarity of vector a against rows of b."""
        a = a / (np.linalg.norm(a) + 1e-8)
        b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
        return b_norm @ a

    def refresh_gallery(self, db_path: str) -> None:
        """Reload gallery (call after enrolling new students at runtime)."""
        self._gallery.clear()
        self._load_gallery(db_path)

    def match_frame(self, query_embedding: np.ndarray) -> tuple[str | None, float]:
        """Return (current_best_student_id, best_sim) for this frame.

        This is a thin wrapper around :meth:`match_frame_with_runnerup`,
        discarding the runner-up similarity for backward compatibility.
        """
        best_sid, best_sim, _ = self.match_frame_with_runnerup(query_embedding)
        return best_sid, best_sim

    def match_frame_with_runnerup(self, query_embedding: np.ndarray) -> tuple[str | None, float, float]:
        """Return (best_student_id, best_sim, second_best_sim) for this frame.

        The student id is returned whenever the best match meets the threshold,
        so display code can keep labeling a matched face on every frame (not just
        the single frame where a fresh confirmation completes). Callers must
        dedupe attendance logging themselves (e.g. with a ``confirmed`` set).
        The second-best similarity lets active-learning decide how unambiguous
        the match is (the gap between best and runner-up).
        """
        best_sid, best_sim = None, -1.0
        second_sim = -1.0
        for sid, gallery_vecs in self._gallery.items():
            sims = self._cosine(query_embedding, gallery_vecs)
            top = float(np.max(sims))
            if top > best_sim:
                second_sim = best_sim
                best_sim, best_sid = top, sid
            elif top > second_sim:
                second_sim = top

        # Track the confirmation streak but never blank out an otherwise-valid
        # match. The caller decides whether to log attendance (once per student).
        if best_sid is not None and best_sim >= self.threshold:
            self._streaks[best_sid].append(True)
            for sid in self._gallery:
                if sid != best_sid and len(self._streaks[sid]):
                    to_pop = min(len(self._streaks[sid]), 1)
                    for _ in range(to_pop):
                        self._streaks[sid].popleft()
            if (
                len(self._streaks[best_sid]) == self.confirm_frames
                and all(self._streaks[best_sid])
                and best_sid not in self._confirmed
            ):
                self._confirmed.add(best_sid)
            return best_sid, best_sim, second_sim

        return None, best_sim, second_sim

    @property
    def confirmed_students(self) -> set[str]:
        return set(self._confirmed)
