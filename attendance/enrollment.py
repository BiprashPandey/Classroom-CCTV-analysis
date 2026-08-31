"""Face embedding enrollment pipeline using InsightFace.

Processes an uploaded folder (or a single image) of a student's photos and
stores averaged/lz4-precise float32 embeddings into SQLite. Submitted photos
are copied into a persistent per-student photo directory so they remain
available for the teacher to review (Feature 3).
"""

import os
import shutil
import uuid
from pathlib import Path

import numpy as np

try:
    import insightface
    from insightface.app import FaceAnalysis
    _HAS_INSIGHTFACE = True
except Exception:  # pragma: no cover - environment dependent
    FaceAnalysis = None
    _HAS_INSIGHTFACE = False

import config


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
        """Insert student row + face embedding rows. Returns number inserted.

        ``embeddings`` is a list of (normed_embedding, source_image_relpath)
        pairs. The relpath is a ``student_id/<uuid>.jpg`` path guaranteed to
        exist on disk under the persistent student photo directory.
        """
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
            for emb, relpath in embeddings:
                session.add(FaceEmbedding(
                    student_id=student_id,
                    embedding=emb.astype(np.float32).tobytes(),
                    dim=int(emb.shape[0]),
                    source_image=relpath,
                ))
                count += 1
            session.commit()
            return count
        finally:
            session.close()

    @staticmethod
    def _persist_photo(student_id: str, src_path: Path) -> str:
        """Copy ``src_path`` into the student's permanent photo directory.

        Returns the relative path ``student_id/<uuid>.jpg`` used as the
        ``FaceEmbedding.source_image`` value (guaranteed to still exist on
        disk, unlike the deleted temp upload).
        """
        dest_dir = config.STUDENT_PHOTO_DIR / student_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        ext = src_path.suffix.lower() or ".jpg"
        if ext not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            ext = ".jpg"
        relpath = f"{student_id}/{uuid.uuid4().hex}.jpg"
        shutil.copyfile(src_path, config.STUDENT_PHOTO_DIR / relpath)
        return relpath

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

        embeddings = []
        for _emb, fname in results:
            src = folder / fname
            relpath = self._persist_photo(student_id, src)
            embeddings.append((_emb, relpath))
        return self._store_embeddings(student_id, embeddings)

    def enroll_from_image(self, student_id: str, image_path: str) -> int:
        """Enroll a student from a single image."""
        src = Path(image_path)
        results = self._embed_from_images(self.app, [src])
        if not results:
            raise ValueError(f"No usable face found for student {student_id}")
        relpath = self._persist_photo(student_id, src)
        embeddings = [(results[0][0], relpath)]
        return self._store_embeddings(student_id, embeddings)

    def delete_photo(self, student_id: str, filename: str) -> bool:
        """Remove a photo file and its corresponding FaceEmbedding row.

        Returns True if a row/file was removed, False if nothing matched.
        Triggers no matcher refresh — the caller does that after the DB change.
        """
        from sqlalchemy.orm import sessionmaker

        from db.init_db import get_engine
        from db.models import FaceEmbedding

        # The stored source_image is "student_id/<uuid>.jpg" (new) or a bare
        # filename (legacy). Match the row by either the full path or the bare
        # filename so deletes work across both layouts.
        filename_only = Path(filename).name
        relpath = filename if "/" in filename else f"{student_id}/{filename}"

        removed_row = False
        session = sessionmaker(bind=get_engine(self.db_path), expire_on_commit=False)()
        try:
            rows = session.query(FaceEmbedding).filter(
                FaceEmbedding.student_id == student_id,
                FaceEmbedding.source_image.in_([relpath, filename_only]),
            ).all()
            for row in rows:
                session.delete(row)
                removed_row = True
            session.commit()
        finally:
            session.close()

        # Remove the file from disk (best-effort, regardless of row presence).
        resolved = self._resolve_photo_path(student_id, relpath)
        removed_file = False
        if resolved is not None:
            try:
                resolved.unlink(missing_ok=True)
                removed_file = True
            except OSError:
                pass

        return removed_row or removed_file

    @staticmethod
    def _resolve_photo_path(student_id: str, source_image: str) -> Path | None:
        """Resolve an embedding's source_image to an existing photo file.

        Checks, in order:
          1. New F3 layout: ``data/student_photos/<source_image>`` where
             ``source_image`` is ``<student_id>/<uuid>.jpg``.
          2. New F3 with just the bare filename: ``data/student_photos/<student_id>/<filename>``.
          3. Legacy layout: search ``studentDetails/student_photos/**`` for a file
             whose basename equals ``source_image`` (pre-existing enrollments stored
             only the bare filename there).
        Returns the matched Path, or None.
        """
        if source_image:
            cand = config.STUDENT_PHOTO_DIR / source_image
            if cand.is_file():
                return cand
            cand2 = config.STUDENT_PHOTO_DIR / student_id / Path(source_image).name
            if cand2.is_file():
                return cand2

        # Legacy: search the student photos tree for the basename.
        details_root = config.STUDENT_DETAILS_PHOTO_DIR
        if details_root and details_root.is_dir():
            name = Path(source_image).name
            for sub in details_root.rglob("*"):
                if sub.is_file() and sub.name == name:
                    return sub
        return None

    def _physical_photo_paths(self, student_id: str) -> dict:
        """Map embedding source_image -> resolved physical Path for a student."""
        from sqlalchemy.orm import sessionmaker

        from db.init_db import get_engine
        from db.models import FaceEmbedding

        session = sessionmaker(bind=get_engine(self.db_path), expire_on_commit=False)()
        try:
            rows = session.query(FaceEmbedding).filter(
                FaceEmbedding.student_id == student_id,
            ).order_by(FaceEmbedding.created_at).all()
            mapping = {}
            for row in rows:
                if not row.source_image:
                    continue
                resolved = self._resolve_photo_path(student_id, row.source_image)
                if resolved is not None:
                    mapping[row.source_image] = resolved
            return mapping
        finally:
            session.close()

    def list_photos(self, student_id: str) -> list[dict]:
        """Return existing stored photos for a student as a list of dicts.

        Each dict: {"filename", "relpath", "uploaded_at"}. Reads the
        FaceEmbedding rows and returns their persisted (existent) source images,
        resolved across both the new persistent copy layout and the legacy
        studentDetails layout.
        """
        from sqlalchemy.orm import sessionmaker

        from db.init_db import get_engine
        from db.models import FaceEmbedding

        session = sessionmaker(bind=get_engine(self.db_path), expire_on_commit=False)()
        try:
            rows = session.query(FaceEmbedding).filter(
                FaceEmbedding.student_id == student_id,
            ).order_by(FaceEmbedding.created_at).all()
            photos = []
            seen = set()
            for row in rows:
                if not row.source_image:
                    continue
                relpath = row.source_image
                if relpath in seen:
                    continue
                seen.add(relpath)
                resolved = self._resolve_photo_path(student_id, relpath)
                if resolved is None:
                    continue
                photos.append({
                    "filename": Path(relpath).name,
                    "relpath": relpath,
                    "uploaded_at": row.created_at.isoformat() if row.created_at else None,
                })
            return photos
        finally:
            session.close()
