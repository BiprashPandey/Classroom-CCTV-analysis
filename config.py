"""Central configuration for the Classroom Vision Analytics & Attendance System.

All knobs that affect VRAM, accuracy, and pipeline behavior live here so the
rest of the codebase stays clean. Values are tuned for an RTX 4050 (6 GB
VRAM) targeting < 4.5 GB peak usage.
"""

from pathlib import Path
import json
import os

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
EXPORT_DIR = BASE_DIR / "data" / "exports"
MODEL_DIR = BASE_DIR / "models"
STUDENT_PHOTO_DIR = DATA_DIR / "student_photos"
ACTIVE_LEARNING_CROP_DIR = DATA_DIR / "active_learning_crops"

# Legacy location where teachers previously enrolled student photos directly
# (e.g. studentDetails/student_photos/<folder>/). Used as a fallback when
# resolving photos that were enrolled before the persistent photo copy feature.
STUDENT_DETAILS_PHOTO_DIR = BASE_DIR / "studentDetails" / "student_photos"

DB_PATH = DATA_DIR / "classroom_analytics.db"

# --------------------------------------------------------------------------- #
# GPU runtime DLLs
# --------------------------------------------------------------------------- #
# onnxruntime-gpu loads CUDA/cuBLAS/cuDNN DLLs by searching PATH. When the
# nvidia-* wheels provide those DLLs inside the venv, prepend their bin
# directories so GPU inference works without a separately installed CUDA
# toolkit. Without this, onnxruntime reports CUDA "available" but fails to
# load it, causing the face/live-camera pipeline to stall.
def _add_nvidia_dll_dirs_to_path() -> None:
    site_parents = _find_site_packages_dirs()
    added = []
    for sp in site_parents:
        nvidia_root = sp / "nvidia"
        if not nvidia_root.is_dir():
            continue
        for pkg in ("cuda_runtime", "cublas", "cudnn", "cuda_nvrtc", "cufft"):
            b = nvidia_root / pkg / "bin"
            if b.is_dir() and str(b) not in os.environ.get("PATH", ""):
                added.append(str(b))
    if added:
        os.environ["PATH"] = ";".join(added) + ";" + os.environ.get("PATH", "")


def _find_site_packages_dirs():
    import site

    dirs = []
    for d in site.getsitepackages() if hasattr(site, "getsitepackages") else []:
        dirs.append(Path(d))
    # site-packages on Windows lives under Lib/site-packages in the venv.
    venv_site = BASE_DIR.parent / ".venv" / "Lib" / "site-packages"
    if venv_site.is_dir():
        dirs.append(venv_site)
    return dirs


_add_nvidia_dll_dirs_to_path()

# --------------------------------------------------------------------------- #
# Inference runtime
# --------------------------------------------------------------------------- #
# Use GPU when available, else fall back to CPU so the system is still usable
# on machines without an NVIDIA card (slow but functional).
ORT_PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]

# Cap the ONNX Runtime CUDA arena so no single session starves the others.
# Face models (detector + recognizer) get a smaller cap than behavior models.
FACE_GPU_MEM_LIMIT = 2 * 1024**3        # 2 GB
BEHAVIOR_GPU_MEM_LIMIT = 1.5 * 1024**3  # 1.5 GB

# Face detection provider options. `arena_extend_strategy` set to
# kSameAsRequested prevents ORT's default greedy arena reservation.
def ort_cuda_options(gpu_mem_limit: int) -> list[dict]:
    return [
        {
            "device_id": 0,
            "arena_extend_strategy": "kSameAsRequested",
            "gpu_mem_limit": gpu_mem_limit,
        },
        {},
    ]


# --------------------------------------------------------------------------- #
# Model paths
# --------------------------------------------------------------------------- #
# InsightFace model name (pre-downloaded to ~/.insightface or bundled).
INSIGHTFACE_MODEL_NAME = "buffalo_sc"

YOLO_POSE_MODEL = MODEL_DIR / "yolov8n-pose.pt"
YOLO_PHONE_MODEL = MODEL_DIR / "yolov8n.pt"

# COCO class id of "cell phone" (only used when the base yolov8n is not a
# fine-tuned phone detector). If you train a dedicated phone model, set this
# to None so all classes are considered.
PHONE_CLASS_ID = 67

# --------------------------------------------------------------------------- #
# Attendance parameters
# --------------------------------------------------------------------------- #
COSINE_THRESHOLD = 0.40     # similarity above this to consider a match
                            # (tuned down from 0.55: real camera faces measured
                            #  ~0.54-0.58 for a match, ~0.03-0.09 for non-matches)
CONFIRM_FRAMES = 3          # consecutive-frame confirmation rule

# --------------------------------------------------------------------------- #
# Behavior parameters
# --------------------------------------------------------------------------- #
BEHAVIOR_SAMPLE_INTERVAL_SEC = 1.5
BEHAVIOR_CONFIDENCE_GATE = 0.85
BEHAVIOR_DEBOUNCE_SEC = 3.0

# --------------------------------------------------------------------------- #
# Ingestion parameters
# --------------------------------------------------------------------------- #
FILE_SAMPLE_STRIDE = 3          # process every Nth frame of an uploaded clip
LIVE_QUEUE_SIZE = 4             # bounded producer-consumer queue depth
FACE_DET_SIZE = (640, 640)      # downscale detection input to stay memory-friendly

# --------------------------------------------------------------------------- #
# Checkpoint / state
# --------------------------------------------------------------------------- #
SESSION_STATE_PATH = DATA_DIR / "session_state.json"

def load_session_state() -> dict:
    if SESSION_STATE_PATH.exists():
        try:
            return json.loads(SESSION_STATE_PATH.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return {}
    return {}

def save_session_state(state: dict) -> None:
    SESSION_STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Live attention polling
# --------------------------------------------------------------------------- #
LIVE_ATTENTION_POLL_INTERVAL_SEC = 1.0

# --------------------------------------------------------------------------- #
# Active learning parameters
# --------------------------------------------------------------------------- #
ACTIVE_LEARNING_ENABLED = True
ACTIVE_LEARNING_MODE = "review"            # "review" | "auto"
ACTIVE_LEARNING_MIN_STREAK = 2
ACTIVE_LEARNING_MIN_GAP = 0.15
# Real InsightFace detector confidence for good faces measures ~0.60-0.85
# (median ~0.75), so 0.70 gates out garbage crops while keeping real faces.
ACTIVE_LEARNING_MIN_DET_SCORE = 0.40
# Only flag sims in [THRESHOLD, THRESHOLD + margin). With COSINE_THRESHOLD=0.40
# and real marginal camera matches ~0.42-0.55, 0.15 captures that range.
ACTIVE_LEARNING_LOW_SCORE_MARGIN = 0.15
ACTIVE_LEARNING_MAX_PER_STUDENT_PER_DAY = 3


def ensure_dirs() -> None:
    for d in (UPLOAD_DIR, EXPORT_DIR, MODEL_DIR, DATA_DIR, STUDENT_PHOTO_DIR, ACTIVE_LEARNING_CROP_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # Generate default ort provider options lazily on import.
    global ORT_PROVIDERS
    ORT_PROVIDERS = _resolve_providers()


def _resolve_providers() -> list:
    """Return provider option lists. On systems without CUDA, collapse to CPU."""
    try:
        import onnxruntime as ort

        available = ort.get_available_providers()
        providers = []
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
            providers.append("CPUExecutionProvider")
        else:
            # CPUExecutionProvider can technically run without any options.
            providers.append("CPUExecutionProvider")
        return providers
    except Exception:
        return ["CPUExecutionProvider"]
