"""Export YOLO models to ONNX (FP16) so ONNX Runtime can run them on GPU.

Usage:
  python export_models.py

Requires the ultralytics package. Downloads yolov8n.pt and yolov8n-pose.pt
on first run and writes ONNX files into models/.
"""

from pathlib import Path

import config


def main():
    config.ensure_dirs()
    from ultralytics import YOLO

    targets = [
        ("yolov8n.pt", config.YOLO_PHONE_MODEL.with_suffix(".onnx")),
        ("yolov8n-pose.pt", config.YOLO_POSE_MODEL.with_suffix(".onnx")),
    ]

    for src, out in targets:
        print(f"Exporting {src} -> {out}")
        model = YOLO(src)
        model.export(format="onnx", half=True, imgsz=640, simplify=True)
        print(f"Done: {out}")


if __name__ == "__main__":
    main()
