"""Application-wide lazy singletons: DB session, face app, matcher, etc.

Heavy models (face detector/recognizer) are loaded lazily and held in
module-level singletons so they are constructed once per process.
"""

import threading

from config import DB_PATH, INSIGHTFACE_MODEL_NAME, COSINE_THRESHOLD, CONFIRM_FRAMES
from db.init_db import init_db
from core.attendance.enrollment import build_face_app
from core.attendance.matcher import AttendanceMatcher

_lock = threading.Lock()
_face_app = None
_matcher = None

# InsightFace's ORT session is NOT thread-safe and cannot be called from
# multiple threads concurrently (e.g. a file/live pipeline and an enrollment,
# or two overlapping live sessions). Every caller of the shared `face_app`
# must hold this lock so inference and GPU purge never race.
FACE_APP_LOCK = threading.Lock()


def ensure_db() -> None:
    init_db(DB_PATH)


def get_db_path() -> str:
    return str(DB_PATH)


def get_face_app(force_refresh: bool = False):
    """Build + return the shared InsightFace app (primary face pipeline)."""
    global _face_app
    if _face_app is None or force_refresh:
        with _lock:
            if _face_app is None or force_refresh:
                _face_app = build_face_app(INSIGHTFACE_MODEL_NAME)
    return _face_app


def get_matcher(force_refresh: bool = False) -> AttendanceMatcher:
    """Return (and lazily refresh) the shared AttendanceMatcher over the DB."""
    global _matcher
    if _matcher is None or force_refresh:
        # Rebuild the gallery whenever it's missing or forced.
        _matcher = AttendanceMatcher(
            str(DB_PATH), threshold=COSINE_THRESHOLD, confirm_frames=CONFIRM_FRAMES
        )
    return _matcher


def refresh_matcher() -> None:
    """Force a gallery reload after new students are enrolled at runtime."""
    global _matcher
    get_matcher(force_refresh=True)
