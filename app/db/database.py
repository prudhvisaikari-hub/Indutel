import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

# Defaults to a local SQLite file so the project runs with zero external
# services. Point DATABASE_URL at a real Postgres instance in production —
# no code changes needed, SQLAlchemy handles both dialects.
#   e.g. postgresql+psycopg2://user:password@localhost:5432/induintel
# Resolve DB URL: env var overrides config, else use settings.postgres_url (PostgreSQL), else fallback to local SQLite for dev
from app.config import settings
env_url = os.getenv("DATABASE_URL")
if env_url:
    DATABASE_URL = env_url
elif getattr(settings, "postgres_url", None):
    DATABASE_URL = settings.postgres_url
else:
    DATABASE_URL = "sqlite:///./data/induintel.db"

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    from app.db import models  # noqa: F401 (register models on Base)
    Base.metadata.create_all(bind=engine)
