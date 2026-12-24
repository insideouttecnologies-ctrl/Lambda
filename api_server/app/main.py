"""Aplicação FastAPI do serviço de modelos locais."""

import sys
from contextlib import asynccontextmanager
from pathlib import Path

if __package__ in (None, ""):
    api_dir = Path(__file__).resolve().parents[1]
    project_root = api_dir.parent
    sys.path.insert(0, str(project_root))
    sys.path.insert(0, str(api_dir))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.database import Base, engine
from app.routers import auth, catalog, chats


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if (
        settings.jwt_secret_key == "SUBSTITUA_POR_UMA_CHAVE_ALEATORIA_FORTE"
        or len(settings.jwt_secret_key) < 32
    ):
        raise RuntimeError(
            "Defina JWT_SECRET_KEY no api_server/.env com pelo menos 32 caracteres aleatórios"
        )
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title="LAMBDA Model API",
    description="API autenticada para conversar com os modelos locais e ferramentas do projeto.",
    version="1.0.0",
    lifespan=lifespan,
)
if settings.allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )

app.include_router(auth.router)
app.include_router(catalog.router)
app.include_router(chats.router)


@app.get("/health", tags=["sistema"])
def health() -> dict[str, str]:
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
