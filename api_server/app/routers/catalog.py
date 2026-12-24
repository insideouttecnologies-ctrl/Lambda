"""Catálogo de modelos e ferramentas disponíveis."""

from fastapi import APIRouter

from app.schemas import ModelRead, ToolRead
from app.services.model_manager import list_models
from app.services.tools import list_tools


router = APIRouter(tags=["catálogo"])


@router.get("/models", response_model=list[ModelRead])
def models() -> list[dict]:
    return list_models()


@router.get("/tools", response_model=list[ToolRead])
def tools() -> list[dict[str, str]]:
    return list_tools()
