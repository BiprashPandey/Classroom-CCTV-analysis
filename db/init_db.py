"""Database engine, session factory, and schema initialization."""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from .models import Base


def get_engine(db_path: str, echo: bool = False):
    """Create an SQLAlchemy engine for the SQLite database at db_path."""
    if not str(db_path).startswith("sqlite"):
        # Accept a plain path string and normalize to a sqlite URL.
        url = f"sqlite:///{db_path}"
    else:
        url = db_path
    return create_engine(url, echo=echo)


def init_db(db_path: str) -> None:
    """Create all tables if they do not yet exist. Safe to call repeatedly."""
    engine = get_engine(db_path)
    Base.metadata.create_all(engine)


def session_factory(db_path: str) -> sessionmaker:
    engine = get_engine(db_path)
    return sessionmaker(bind=engine, expire_on_commit=False)


def get_session(db_path: str) -> Session:
    return session_factory(db_path)()
