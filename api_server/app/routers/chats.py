"""Conversas, histórico completo e geração de respostas."""

import logging
import json

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.database import SessionLocal, get_db
from app.dependencies import get_current_user
from app.models import Chat, Message, User, utc_now
from app.schemas import (
    ChatCreate,
    ChatDetail,
    ChatRead,
    ChatUpdate,
    MessageRead,
    SendMessage,
    StreamMessage,
)
from app.services.model_manager import PROFILES, generate, get_profile, stream_generate
from app.services.tools import execute_tools


router = APIRouter(prefix="/chats", tags=["conversas"])
logger = logging.getLogger(__name__)


def _owned_chat(db: Session, chat_id: int, user_id: int) -> Chat:
    chat = db.scalar(
        select(Chat).where(Chat.id == chat_id, Chat.owner_id == user_id)
    )
    if chat is None:
        raise HTTPException(status_code=404, detail="Conversa não encontrada")
    return chat


@router.post("", response_model=ChatRead, status_code=status.HTTP_201_CREATED)
def create_chat(
    payload: ChatCreate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> Chat:
    model_id = payload.model_id or settings.default_model
    if model_id not in PROFILES:
        raise HTTPException(status_code=404, detail="Modelo desconhecido")
    chat = Chat(
        owner_id=user.id,
        title=payload.title,
        model_id=model_id,
        system_prompt=payload.system_prompt,
    )
    db.add(chat)
    db.commit()
    db.refresh(chat)
    return chat


@router.get("", response_model=list[ChatRead])
def list_chats(
    db: Session = Depends(get_db), user: User = Depends(get_current_user)
) -> list[Chat]:
    return list(
        db.scalars(
            select(Chat)
            .where(Chat.owner_id == user.id)
            .order_by(Chat.updated_at.desc(), Chat.id.desc())
        )
    )


@router.get("/{chat_id}", response_model=ChatDetail)
def get_chat(
    chat_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> Chat:
    return _owned_chat(db, chat_id, user.id)


@router.patch("/{chat_id}", response_model=ChatRead)
def update_chat(
    chat_id: int,
    payload: ChatUpdate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> Chat:
    chat = _owned_chat(db, chat_id, user.id)
    changes = payload.model_dump(exclude_unset=True)
    if "model_id" in changes and changes["model_id"] is not None:
        if changes["model_id"] not in PROFILES:
            raise HTTPException(status_code=404, detail="Modelo desconhecido")
    for field, value in changes.items():
        setattr(chat, field, value)
    chat.updated_at = utc_now()
    db.commit()
    db.refresh(chat)
    return chat


@router.delete("/{chat_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_chat(
    chat_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> None:
    chat = _owned_chat(db, chat_id, user.id)
    db.delete(chat)
    db.commit()


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
def delete_all_chats(
    db: Session = Depends(get_db), user: User = Depends(get_current_user)
) -> None:
    chats = list(db.scalars(select(Chat).where(Chat.owner_id == user.id)))
    for chat in chats:
        db.delete(chat)
    db.commit()


@router.patch("/{chat_id}/messages/{message_id}/rating")
def rate_message(
    chat_id: int,
    message_id: int,
    payload: dict,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> dict:
    _owned_chat(db, chat_id, user.id)
    rating = payload.get("rating")
    if rating not in (None, "up", "down"):
        raise HTTPException(status_code=422, detail="Avaliação deve ser up, down ou null")
    message = db.scalar(
        select(Message).where(Message.id == message_id, Message.chat_id == chat_id)
    )
    if message is None or message.role != "assistant":
        raise HTTPException(status_code=404, detail="Resposta não encontrada")
    metadata = dict(message.metadata_json or {})
    if rating is None:
        metadata.pop("rating", None)
    else:
        metadata["rating"] = rating
    message.metadata_json = metadata or None
    db.commit()
    return {"ok": True, "messageId": str(message_id), "rating": rating}


@router.post("/{chat_id}/messages", response_model=list[MessageRead])
async def send_message(
    chat_id: int,
    payload: SendMessage,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> list[Message]:
    if len(payload.content) > settings.max_message_chars:
        raise HTTPException(status_code=413, detail="Mensagem excede o limite de tamanho")
    chat = _owned_chat(db, chat_id, user.id)
    try:
        get_profile(chat.model_id)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    user_message = Message(chat_id=chat.id, role="user", content=payload.content)
    db.add(user_message)
    chat.updated_at = utc_now()
    db.commit()
    db.refresh(user_message)

    try:
        tool_results = execute_tools(payload.content, payload.tools)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    for result in tool_results:
        db.add(
            Message(
                chat_id=chat.id,
                role="tool",
                tool_name=result.name,
                content=result.content,
                metadata_json={"description": result.description},
            )
        )
    db.commit()

    history = list(
        db.scalars(
            select(Message)
            .where(Message.chat_id == chat.id)
            .order_by(Message.created_at, Message.id)
        )
    )
    prompt_messages: list[dict[str, str]] = []
    if chat.system_prompt:
        prompt_messages.append({"role": "system", "content": chat.system_prompt})
    prompt_messages.extend(
        {
            "role": message.role,
            "content": message.content,
            **({"tool_name": message.tool_name} if message.tool_name else {}),
        }
        for message in history
    )
    try:
        response = await run_in_threadpool(
            generate,
            chat.model_id,
            prompt_messages,
            max_new_tokens=payload.max_new_tokens,
            temperature=payload.temperature,
            top_p=payload.top_p,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Falha na inferência do modelo %s", chat.model_id)
        raise HTTPException(status_code=500, detail="Falha durante a geração do modelo") from exc

    assistant_message = Message(
        chat_id=chat.id,
        role="assistant",
        content=response,
        model_id=chat.model_id,
        metadata_json={
            "max_new_tokens": payload.max_new_tokens or settings.max_new_tokens,
            "temperature": payload.temperature,
            "top_p": payload.top_p,
        },
    )
    db.add(assistant_message)
    chat.updated_at = utc_now()
    db.commit()
    db.refresh(assistant_message)
    db.refresh(chat)
    persisted = [user_message]
    persisted.extend(
        message
        for message in db.scalars(
            select(Message)
            .where(Message.chat_id == chat.id, Message.id > user_message.id)
            .order_by(Message.created_at, Message.id)
        )
    )
    return persisted


@router.post(
    "/{chat_id}/messages/stream",
    responses={
        200: {
            "description": "Eventos SSE: messages, token, done ou error.",
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        }
    },
)
async def stream_message(
    chat_id: int,
    payload: StreamMessage,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> StreamingResponse:
    if not payload.regenerate and not payload.content:
        raise HTTPException(status_code=422, detail="A mensagem não pode ser vazia")
    if payload.content and len(payload.content) > settings.max_message_chars:
        raise HTTPException(status_code=413, detail="Mensagem excede o limite de tamanho")
    chat = _owned_chat(db, chat_id, user.id)

    user_message = None
    if payload.regenerate:
        if payload.regenerate_message_id is None:
            raise HTTPException(status_code=422, detail="ID da resposta para regenerar ausente")
        target = db.scalar(
            select(Message).where(
                Message.id == payload.regenerate_message_id,
                Message.chat_id == chat.id,
                Message.role == "assistant",
            )
        )
        if target is None:
            raise HTTPException(status_code=404, detail="Resposta para regenerar não encontrada")
        previous_messages = list(
            db.scalars(
                select(Message)
                .where(Message.chat_id == chat.id)
                .order_by(Message.created_at, Message.id)
            )
        )
        previous_user = next(
            (
                message
                for message in reversed(previous_messages)
                if message.role == "user" and message.id < target.id
            ),
            None,
        )
        if previous_user is None:
            raise HTTPException(status_code=422, detail="Não há mensagem de usuário para regenerar")
        payload.content = previous_user.content
        for message in previous_messages:
            if message.id >= target.id:
                db.delete(message)
        db.commit()

    try:
        get_profile(chat.model_id)
        tool_results = (
            []
            if payload.regenerate
            else execute_tools(payload.content or "", payload.tools)
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if not payload.regenerate:
        user_message = Message(chat_id=chat.id, role="user", content=payload.content or "")
        db.add(user_message)
    tool_messages = [
        Message(
            chat_id=chat.id,
            role="tool",
            tool_name=result.name,
            content=result.content,
            metadata_json={"description": result.description},
        )
        for result in tool_results
    ]
    db.add_all(tool_messages)
    chat.updated_at = utc_now()
    db.commit()
    if user_message is not None:
        db.refresh(user_message)
    for tool_message in tool_messages:
        db.refresh(tool_message)

    history = list(
        db.scalars(
            select(Message)
            .where(Message.chat_id == chat.id)
            .order_by(Message.created_at, Message.id)
        )
    )
    prompt_messages: list[dict[str, str]] = []
    if chat.system_prompt:
        prompt_messages.append({"role": "system", "content": chat.system_prompt})
    prompt_messages.extend(
        {
            "role": message.role,
            "content": message.content,
            **({"tool_name": message.tool_name} if message.tool_name else {}),
        }
        for message in history
    )
    model_id = chat.model_id
    system_config = {
        "max_new_tokens": payload.max_new_tokens or settings.max_new_tokens,
        "temperature": payload.temperature,
        "top_p": payload.top_p,
    }

    def encode_event(event_name: str, data) -> str:
        serialized = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        return f"event: {event_name}\ndata: {serialized}\n\n"

    def message_payload(message: Message) -> dict:
        return MessageRead.model_validate(message).model_dump(mode="json")

    def event_stream():
        yield encode_event(
            "messages",
            ([message_payload(user_message)] if user_message is not None else [])
            + [message_payload(message) for message in tool_messages],
        )
        response_parts: list[str] = []
        try:
            for fragment in stream_generate(
                model_id,
                prompt_messages,
                max_new_tokens=payload.max_new_tokens,
                temperature=payload.temperature,
                top_p=payload.top_p,
            ):
                if fragment:
                    response_parts.append(fragment)
                    yield encode_event("token", {"text": fragment})

            with SessionLocal() as persist_db:
                persisted_chat = persist_db.get(Chat, chat_id)
                if persisted_chat is None or persisted_chat.owner_id != user.id:
                    yield encode_event(
                        "error", {"detail": "A conversa foi removida durante a geração."}
                    )
                    return
                assistant_message = Message(
                    chat_id=chat_id,
                    role="assistant",
                    content="".join(response_parts),
                    model_id=model_id,
                    metadata_json=system_config,
                )
                persist_db.add(assistant_message)
                persisted_chat.updated_at = utc_now()
                persist_db.commit()
                persist_db.refresh(assistant_message)
                final_message = message_payload(assistant_message)
            yield encode_event("done", final_message)
        except Exception:
            logger.exception("Falha durante streaming do modelo %s", model_id)
            yield encode_event(
                "error", {"detail": "Falha durante a geração do modelo."}
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )
