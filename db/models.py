"""SQLAlchemy ORM models for the classroom analytics database."""

import datetime

from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    DateTime,
    ForeignKey,
    LargeBinary,
    Text,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class Student(Base):
    __tablename__ = "students"

    id = Column(String, primary_key=True)  # e.g. roll number / student ID
    name = Column(String, nullable=False)
    class_section = Column(String, nullable=True)
    enrolled_at = Column(DateTime, default=datetime.datetime.utcnow)

    embeddings = relationship("FaceEmbedding", back_populates="student", cascade="all, delete-orphan")
    attendance_logs = relationship("AttendanceLog", back_populates="student", cascade="all, delete-orphan")
    behavior_logs = relationship("BehaviorLog", back_populates="student", cascade="all, delete-orphan")


class FaceEmbedding(Base):
    __tablename__ = "face_embeddings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    student_id = Column(String, ForeignKey("students.id"), nullable=False)
    embedding = Column(LargeBinary, nullable=False)  # float32 bytes
    dim = Column(Integer, nullable=False, default=512)
    source_image = Column(String, nullable=True)  # original filename, for auditing
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    student = relationship("Student", back_populates="embeddings")


class AttendanceLog(Base):
    __tablename__ = "attendance_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    clip_id = Column(String, nullable=False)  # links to ClipAnalyticsSummary or "live_session"
    student_id = Column(String, ForeignKey("students.id"), nullable=False)
    timestamp_sec = Column(Float, nullable=False)  # offset within clip / epoch time for live
    similarity_score = Column(Float, nullable=False)
    confirmed_at = Column(DateTime, default=datetime.datetime.utcnow)

    student = relationship("Student", back_populates="attendance_logs")


class BehaviorLog(Base):
    __tablename__ = "behavior_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    clip_id = Column(String, nullable=False)
    student_id = Column(String, ForeignKey("students.id"), nullable=True)  # nullable: unmatched face
    timestamp_sec = Column(Float, nullable=False)
    label = Column(String, nullable=False)  # attentive / sleeping / distracted_gossiping / phone_usage
    duration_sec = Column(Float, nullable=True)  # how long this debounced state persisted
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    student = relationship("Student", back_populates="behavior_logs")


class ClipAnalyticsSummary(Base):
    __tablename__ = "clip_analytics_summary"

    clip_id = Column(String, primary_key=True)
    source_filename = Column(String, nullable=True)
    processed_at = Column(DateTime, default=datetime.datetime.utcnow)
    total_frames_sampled = Column(Integer, nullable=False)
    unique_students_detected = Column(Integer, nullable=False)
    attendance_confirmed_count = Column(Integer, nullable=False)
    class_attention_index = Column(Float, nullable=True)  # 0-100
    notes = Column(Text, nullable=True)
