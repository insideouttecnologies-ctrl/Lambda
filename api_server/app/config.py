"""Configurações carregadas do arquivo .env do servidor."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


API_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = API_DIR.parent


class Settings(BaseSettings):
    database_url: str = (
        "mysql+pymysql://root:@127.0.0.1:3306/lambda_ai?charset=utf8mb4"
    )
    jwt_secret_key: str = "SUBSTITUA_POR_UMA_CHAVE_ALEATORIA_FORTE"
    access_token_expire_minutes: int = 60
    default_model: str = "qwen2.5-1.5b-lambda"
    max_new_tokens: int = 512
    max_context_tokens: int = 8192
    max_message_chars: int = 12000
    knowledge_dataset_path: str = "../lambda_dataset.json"
    cors_origins: str = ""

    model_config = SettingsConfigDict(
        env_file=API_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def allowed_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def resolve_project_path(self, configured_path: str) -> Path:
        path = Path(configured_path)
        return path if path.is_absolute() else (API_DIR / path).resolve()


settings = Settings()
