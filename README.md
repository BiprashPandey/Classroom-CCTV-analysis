# Classroom Vision Analytics & Attendance System

Real-time and batch analysis of classroom CCTV footage: automatic attendance via
facial recognition and per-student behavior classification (attentive / sleeping /
distracted / phone-usage), with a web dashboard and analytics export.

Targets an NVIDIA RTX 4050 (6 GB VRAM) with a hard pipeline budget under 4.5 GB.

## Features

- **Two pipelines, one core** — offline batch processing of uploaded clips and
  live camera streaming share a single inference coordinator.
- **Face recognition attendance** — InsightFace (`buffalo_sc`) embeddings matched
  by cosine similarity with a multi-frame confirmation rule.
- **Behavior classification** — event-driven YOLOv8n-pose + phone detection with
  temporal debouncing (no per-frame overhead).
- **Analytics & export** — Class Attention Index chart (PNG) + attendance CSV.
- **Web UI** — Streamlit frontend over a FastAPI backend.
- **VRAM safety guard** — periodic CUDA cache purge to prevent gradual creep.

## Environment

- Python 3.10/3.11 (recommended), NVIDIA driver ≥ 551.x, CUDA 12.x + cuDNN.
- `onnxruntime-gpu` for GPU inference; falls back to CPU if no CUDA is present.

## Setup

Option A — one-click (Windows only):

```bash
setup.bat
```

Option B — manual with conda:

```bash
conda create -n classroom-cv python=3.10 -y
conda activate classroom-cv
pip install -r requirements.txt

# optional: GPU-pyTorch only if you fine-tune/export custom models
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121

# export YOLO models to ONNX (FP16)
python export_models.py
```

Sanity-check GPU visibility:

```bash
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
# Expect: ['CUDAExecutionProvider', 'CPUExecutionProvider']
```

## Running

Start the backend, then the frontend (two terminals):

```bash
python run_api.py                 # FastAPI on http://127.0.0.1:8000
streamlit run ui/app.py           # UI on http://localhost:8501
```

Or use the CLI for headless batch processing:

```bash
python cli.py health                                   # init DB + verify
python cli.py enroll folder --student 2001 --name Jane --folder ./photos/jane
python cli.py enroll image  --student 2001 --name Jane --image ./jane.jpg
python cli.py process --video ./lecture_clip.mp4       # batch attendance+behavior
python cli.py export --clip clip_abc123                # PNG chart + CSV
```

## Project structure

```
config.py            central configuration (paths, thresholds, VRAM caps)
app_context.py       lazy DB + model singletons for the API
ingestion/           FileClipSource (batch) & LiveCameraSource (threaded)
attendance/          Enroller (embeddings) & AttendanceMatcher (cosine + streaks)
behavior/            BehaviorEngine (pose/phone classification + debounce)
core/                PipelineCoordinator + LogWriter (DB writes + memory guard)
db/                  SQLAlchemy models + schema init
analytics/           attention chart + attendance CSV export
vision/              spatial ROI tiling for distant back-bench faces
ui/                  FastAPI (api.py) + Streamlit (app.py)
cli.py               offline command-line driver
run_api.py / run_ui.py   launcher scripts
```

## Responsible deployment note

The guide advises building in data governance from day one: retain only
aggregate logs (auto-purge raw video after processing), keep behavior logs
behind an access-controlled admin view, and be transparent to students and
guardians, consistent with FERPA or your local student-privacy regulations.
