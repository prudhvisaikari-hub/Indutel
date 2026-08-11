from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import settings
from app.api.routes import router
from app.db.database import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
)

app.include_router(router)


@app.get("/health")
def health():
    return {"status": "healthy"}
