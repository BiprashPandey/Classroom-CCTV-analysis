"""Face embedding enrollment pipeline using InsightFace.

Processes an uploaded folder (or a single image) of a student's photos and
stores averaged/lz4-precise float32 embeddings into SQLite.
"""

import os
from pathlib import Path

import numpy as np

try:
    import insightface
    from insightface.app import FaceAnalysis
    _HAS_INSIGHTFACE = True
except Exception:  # pragma: no cover - environment dependent
    FaceAnalysis = None
    _HAS_INSIGHTFACE = False


def build_face_app(model_name: str = "buffalo_sc",
                   providers=None,
                   det_size=(640, 640),
                   gpu_mem_limit=None):
    """Create a lazily-initialized InsightFace FaceAnalysis app.

    Raises a clear error if insightface is not installed or the model pack is
    missing on first call.
    """
    if not _HAS_INSIGHTFACE:
        raise RuntimeError(
            "insightface is not installed. Run: pip install insightface"
        )

    from config import ort_cuda_options

    provider_opts = providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]
    app = FaceAnalysis(name=model_name, providers=provider_opts)
    app.prepare(ctx_id=0, det_size=det_size)
    return app


class Enroller:
    """Processes a student's photos into averaged embeddings persisted to DB."""

    def __init__(self, db_path: str = None, face_app=None, app_model: str = "buffalo_sc"):
        self.db_path = str(db_path) if db_path else str(Path(__file__).resolve().parent.parent / "data" / "classroom_analytics.db")
        if face_app is not None:
            self.app = face_app
        else:
            self.app = build_face_app(app_model)

    @staticmethod
    def _embed_from_images(app, image_paths):
        """Return list of (normed_embedding, filename) for the largest face per image."""
        import cv2

        results = []
        for path in image_paths:
            img = cv2.imread(str(path))
            if img is None:
                continue
            faces = app.get(img)
            if not faces:
                continue
            faces.sort(
                key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                reverse=True,
            )
            results.append((faces[0].normed_embedding, Path(path).name))
        return results

    def _store_embeddings(self, student_id: str, embeddings: list[tuple[np.ndarray, str]]):
        """Insert student row + face embedding rows. Returns number inserted."""
        from sqlalchemy.orm import sessionmaker

        from db.init_db import get_engine
        from db.models import FaceEmbedding, Student

        session = sessionmaker(bind=get_engine(self.db_path), expire_on_commit=False)()
        try:
            existing = session.get(Student, student_id)
            if existing is None:
                session.add(Student(id=student_id, name=student_id))
                session.flush()

            count = 0
            for emb, fname in embeddings:
                session.add(FaceEmbedding(
                    student_id=student_id,
                    embedding=emb.astype(np.float32).tobytes(),
                    dim=int(emb.shape[0]),
                    source_image=fname,
                ))
                count += 1
            session.commit()
            return count
        finally:
            session.close()

    def enroll_from_folder(self, student_id: str, folder_path: str) -> int:
        """Enroll a student from all images in a folder. Returns faces stored."""
        folder = Path(folder_path)
        image_paths = [
            p for p in folder.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        ]
        if not image_paths:
            raise ValueError(f"No image files found in {folder_path}")

        results = self._embed_from_images(self.app, image_paths)
        if not results:
            raise ValueError(f"No usable faces found for student {student_id}")

        return self._store_embeddings(student_id, results)

    def enroll_from_image(self, student_id: str, image_path: str) -> int:
        """Enroll a student from a single image."""
        results = self._embed_from_images(self.app, [Path(image_path)])
        if not results:
            raise ValueError(f"No usable face found for student {student_id}")
        return self._store_embeddings(student_id, results)
