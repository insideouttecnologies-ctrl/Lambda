"""Registro extensível de ferramentas confiáveis executadas pelo servidor."""

import importlib.util
import logging
from dataclasses import dataclass
from typing import Callable

from app.config import API_DIR, settings
from tools.calculator import tentar_calcular
from tools.knowledge import buscar


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    should_run: Callable[[str], bool]
    handler: Callable[[str], str | None]


@dataclass(frozen=True)
class ToolResult:
    name: str
    description: str
    content: str


_registry: dict[str, Tool] = {}


def register_tool(
    name: str,
    description: str,
    should_run: Callable[[str], bool],
) -> Callable[[Callable[[str], str | None]], Callable[[str], str | None]]:
    """Decorator para registrar uma ferramenta implementada em Python.

    Plugins são código confiável do servidor e devem ser instalados por um operador.
    """

    def decorator(handler: Callable[[str], str | None]) -> Callable[[str], str | None]:
        if name in _registry:
            raise ValueError(f"Ferramenta já registrada: {name}")
        _registry[name] = Tool(name, description, should_run, handler)
        return handler

    return decorator


@register_tool(
    "calculadora",
    "Calcula expressões aritméticas simples encontradas na mensagem.",
    lambda text: any(char.isdigit() for char in text)
    and any(operator in text for operator in "+-*/%^"),
)
def _calculator_tool(text: str) -> str | None:
    return tentar_calcular(text)


@register_tool(
    "conhecimento",
    "Busca exemplos relacionados no dataset JSONL local do projeto.",
    lambda _text: True,
)
def _knowledge_tool(text: str) -> str | None:
    path = settings.resolve_project_path(settings.knowledge_dataset_path)
    matches = buscar(text, str(path))
    if not matches:
        return None
    return "\n".join(
        f"Pergunta relacionada: {question}\nResposta confirmada: {answer}"
        for question, answer in matches
    )


def _load_plugins() -> None:
    plugin_dir = API_DIR / "app" / "tool_plugins"
    plugin_dir.mkdir(parents=True, exist_ok=True)
    for plugin_file in sorted(plugin_dir.glob("*.py")):
        if plugin_file.name.startswith("_"):
            continue
        module_name = f"api_tool_plugin_{plugin_file.stem}"
        spec = importlib.util.spec_from_file_location(module_name, plugin_file)
        if spec is None or spec.loader is None:
            logger.warning("Plugin de ferramenta ignorado: %s", plugin_file.name)
            continue
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception:
            logger.exception("Falha ao carregar plugin de ferramenta %s", plugin_file.name)


_load_plugins()


def list_tools() -> list[dict[str, str]]:
    return [
        {"name": tool.name, "description": tool.description}
        for tool in _registry.values()
    ]


def execute_tools(text: str, selected_names: list[str] | None = None) -> list[ToolResult]:
    if selected_names is not None:
        unknown = set(selected_names) - _registry.keys()
        if unknown:
            raise ValueError(f"Ferramentas desconhecidas: {', '.join(sorted(unknown))}")
    selected = set(selected_names) if selected_names is not None else _registry.keys()
    results: list[ToolResult] = []
    for tool in _registry.values():
        if tool.name not in selected or not tool.should_run(text):
            continue
        try:
            result = tool.handler(text)
        except Exception:
            logger.exception("Falha na ferramenta %s", tool.name)
            continue
        if result:
            results.append(ToolResult(tool.name, tool.description, result))
    return results
