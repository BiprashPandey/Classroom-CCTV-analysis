"""Command-line driver for offline batch processing (no web server needed).

Examples:
  python cli.py enroll folder --student 2001 --name "Jane" --folder ./photos/jane
  python cli.py enroll image --student 2001 --name "Jane" --image ./jane.jpg
  python cli.py process --video ./clip.mp4
  python cli.py export --clip clip_abc123
"""

import argparse
import logging
import sys
from pathlib import Path

import config
from config import DB_PATH, UPLOAD_DIR, EXPORT_DIR, ensure_dirs

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("classroom-cli")


def cmd_health(_):
    from db.init_db import init_db
    ensure_dirs()
    init_db(DB_PATH)
    log.info("DB ready at %s", DB_PATH)
    return 0


def cmd_enroll(args):
    from attendance.enrollment import Enroller, build_face_app
    from db.init_db import init_db
    from db.models import Student
    ensure_dirs()
    init_db(DB_PATH)

    from sqlalchemy.orm import sessionmaker
    from sqlalchemy import create_engine
    Session = sessionmaker(bind=create_engine(f"sqlite:///{DB_PATH}"))
    with Session() as session:
        existing = session.get(Student, args.student)
        if existing is None:
            session.add(Student(id=args.student, name=args.name,
                                class_section=args.section))
        else:
            existing.name = args.name
            existing.class_section = args.section
        session.commit()

    face_app = build_face_app(config.INSIGHTFACE_MODEL_NAME)
    enroller = Enroller(db_path=str(DB_PATH), face_app=face_app)
    if args.mode == "folder":
        count = enroller.enroll_from_folder(args.student, args.folder)
    else:
        count = enroller.enroll_from_image(args.student, args.image)
    log.info("Enrolled student %s with %d face(s)", args.student, count)
    return 0


def cmd_process(args):
    from attendance.matcher import AttendanceMatcher
    from behavior.engine import BehaviorEngine
    from core.coordinator import PipelineCoordinator
    from core.db_writer import LogWriter
    from attendance.enrollment import build_face_app
    ensure_dirs()

    face_app = build_face_app(config.INSIGHTFACE_MODEL_NAME)
    matcher = AttendanceMatcher(str(DB_PATH), threshold=config.COSINE_THRESHOLD,
                                confirm_frames=config.CONFIRM_FRAMES)
    behavior = BehaviorEngine(
        pose_model_path=str(config.YOLO_POSE_MODEL),
        phone_model_path=str(config.YOLO_PHONE_MODEL),
        sample_interval_sec=config.BEHAVIOR_SAMPLE_INTERVAL_SEC,
        confidence_gate=config.BEHAVIOR_CONFIDENCE_GATE,
        debounce_sec=config.BEHAVIOR_DEBOUNCE_SEC,
    )
    writer = LogWriter(str(DB_PATH))
    coord = PipelineCoordinator(face_app, matcher, behavior, writer)

    video = Path(args.video)
    if not video.exists():
        log.error("Video not found: %s", video)
        return 1

    def cb(processed, total):
        pct = (processed / total * 100) if total else 0
        sys.stdout.write(f"\rProgress: {processed}/{total} ({pct:.0f}%)")
        sys.stdout.flush()

    clip_id, summary = coord.process_clip(str(video), progress_cb=cb,
                                          sample_stride=args.stride)
    print("\nDone:")
    print(f"  clip_id: {clip_id}")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return 0


def cmd_export(args):
    from analytics.export import export_clip_summary
    ensure_dirs()
    out_png = EXPORT_DIR / f"{args.clip}_attention.png"
    out_csv = EXPORT_DIR / f"{args.clip}_attendance.csv"
    export_clip_summary(str(DB_PATH), args.clip, str(out_png), str(out_csv))
    log.info("Exported PNG -> %s", out_png)
    log.info("Exported CSV -> %s", out_csv)
    return 0


def main():
    parser = argparse.ArgumentParser(prog="classroom-cli")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_health = sub.add_parser("health")
    p_health.set_defaults(func=cmd_health)

    p_enroll = sub.add_parser("enroll")
    p_enroll.add_argument("mode", choices=["image", "folder"])
    p_enroll.add_argument("--student", required=True)
    p_enroll.add_argument("--name", required=True)
    p_enroll.add_argument("--section", default=None)
    p_enroll.add_argument("--image")
    p_enroll.add_argument("--folder")
    p_enroll.set_defaults(func=cmd_enroll)

    p_proc = sub.add_parser("process")
    p_proc.add_argument("--video", required=True)
    p_proc.add_argument("--stride", type=int, default=config.FILE_SAMPLE_STRIDE)
    p_proc.set_defaults(func=cmd_process)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--clip", required=True)
    p_exp.set_defaults(func=cmd_export)

    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
