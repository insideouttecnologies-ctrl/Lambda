"""Modelos de entrada e saída da API."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: EmailStr
    created_at: datetime


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class ChatCreate(BaseModel):
    title: str = Field(default="Nova conversa", min_length=1, max_length=200)
    model_id: str | None = None
    system_prompt: str | None = Field(default=None, max_length=12000)


class ChatUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    model_id: str | None = None
    system_prompt: str | None = Field(default=None, max_length=12000)


class ChatRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    model_id: str
    system_prompt: str | None
    created_at: datetime
    updated_at: datetime


class MessageRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    role: str
    content: str
    tool_name: str | None
    model_id: str | None
    metadata_json: dict | None
    created_at: datetime


class ChatDetail(ChatRead):
    messages: list[MessageRead]


class SendMessage(BaseModel):
    content: str = Field(min_length=1)
    max_new_tokens: int | None = Field(default=None, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0, le=2)
    top_p: float = Field(default=0.95, gt=0, le=1)
    tools: list[str] | None = None


class StreamMessage(BaseModel):
    content: str | None = Field(default=None, min_length=1)
    regenerate: bool = False
    regenerate_message_id: int | None = Field(default=None, ge=1)
    max_new_tokens: int | None = Field(default=None, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0, le=2)
    top_p: float = Field(default=0.95, gt=0, le=1)
    tools: list[str] | None = None


class ModelRead(BaseModel):
    id: str
    name: str
    description: str
    available: bool
    supports_tools: bool = True


class ToolRead(BaseModel):
    name: str
    description: str
