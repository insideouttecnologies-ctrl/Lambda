"""Carregamento tardio e inferência do único modelo local LAMBDA Qwen 1.5B."""

import gc
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock, Thread

import torch
import transformers
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

from app.config import PROJECT_ROOT, settings


@dataclass(frozen=True)
class ModelProfile:
    id: str
    name: str
    description: str
    model_path: Path
    adapter_path: Path

    @property
    def available(self) -> bool:
        has_weights = self.model_path.is_dir() and any(
            (self.model_path / filename).exists()
            for filename in (
                "model.safetensors",
                "pytorch_model.bin",
                "model.safetensors.index.json",
            )
        )
        return has_weights and self.adapter_path.is_dir() and (
            self.adapter_path / "adapter_config.json"
        ).is_file() and (self.adapter_path / "adapter_model.safetensors").is_file()


PROFILE = ModelProfile(
    id="qwen2.5-1.5b-lambda",
    name="LAMBDA LoRA (Qwen 2.5 1.5B)",
    description="Qwen 2.5 1.5B Instruct com o adaptador LoRA local do LAMBDA.",
    model_path=PROJECT_ROOT / "models" / "qwen2.5-1.5b-instruct",
    adapter_path=PROJECT_ROOT / "models" / "lambda-qwen-1.5b-lora",
)
PROFILES = {PROFILE.id: PROFILE}


@dataclass
class LoadedModel:
    model: object
    tokenizer: object
    device: torch.device


_loaded: dict[str, LoadedModel] = {}
_load_lock = Lock()
_inference_lock = Lock()


def list_models() -> list[dict]:
    return [
        {
            "id": PROFILE.id,
            "name": PROFILE.name,
            "description": PROFILE.description,
            "available": PROFILE.available,
        }
    ]


def get_profile(model_id: str) -> ModelProfile:
    if model_id != PROFILE.id:
        raise ValueError(f"Modelo desconhecido: {model_id}")
    if not PROFILE.available:
        raise FileNotFoundError(
            "Os pesos Qwen 1.5B ou o adaptador LoRA LAMBDA não foram encontrados"
        )
    return PROFILE


def _load_profile(profile: ModelProfile) -> LoadedModel:
    with _load_lock:
        if profile.id in _loaded:
            return _loaded[profile.id]
        _loaded.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        tokenizer = AutoTokenizer.from_pretrained(
            str(profile.model_path), local_files_only=True
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.truncation_side = "left"

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        transformers_major = int(transformers.__version__.split(".", 1)[0])
        dtype_option = "dtype" if transformers_major >= 5 else "torch_dtype"
        model = AutoModelForCausalLM.from_pretrained(
            str(profile.model_path),
            local_files_only=True,
            low_cpu_mem_usage=True,
            **{dtype_option: dtype},
        )
        model = PeftModel.from_pretrained(
            model, str(profile.adapter_path), local_files_only=True
        )
        model.to(device)
        model.eval()
        loaded = LoadedModel(model, tokenizer, device)
        _loaded[profile.id] = loaded
        return loaded


def _to_prompt_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for message in messages:
        role = message["role"]
        content = message["content"]
        if role == "tool":
            role = "user"
            content = (
                f"Resultado da ferramenta "
                f"{message.get('tool_name', 'desconhecida')}:\n{content}"
            )
        normalized.append({"role": role, "content": content})
    return normalized


def generate(
    model_id: str,
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int | None = None,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> str:
    profile = get_profile(model_id)
    with _inference_lock:
        loaded = _load_profile(profile)
        return _generate_with_loaded_model(
            loaded,
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )


def _generate_with_loaded_model(
    loaded: LoadedModel,
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int | None,
    temperature: float,
    top_p: float,
) -> str:
    tokenizer = loaded.tokenizer
    prompt_messages = _to_prompt_messages(messages)
    generation_limit = max_new_tokens or settings.max_new_tokens
    context_limit = max(256, settings.max_context_tokens - generation_limit)

    encoded = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        truncation=True,
        max_length=context_limit,
    )
    input_ids = encoded["input_ids"].to(loaded.device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(loaded.device)

    generation_options = {
        "max_new_tokens": generation_limit,
        "do_sample": temperature > 0,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
    }
    if temperature > 0:
        generation_options.update(temperature=temperature, top_p=top_p)

    with torch.inference_mode():
        output = loaded.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **generation_options,
        )
    new_tokens = output[0, input_ids.shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def stream_generate(
    model_id: str,
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int | None = None,
    temperature: float = 0.7,
    top_p: float = 0.95,
):
    """Gera e entrega fragmentos de texto conforme o modelo os produz."""
    profile = get_profile(model_id)
    with _inference_lock:
        loaded = _load_profile(profile)
        tokenizer = loaded.tokenizer
        prompt_messages = _to_prompt_messages(messages)
        generation_limit = max_new_tokens or settings.max_new_tokens
        context_limit = max(256, settings.max_context_tokens - generation_limit)
        encoded = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            truncation=True,
            max_length=context_limit,
        )
        input_ids = encoded["input_ids"].to(loaded.device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(loaded.device)

        streamer = TextIteratorStreamer(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        stop_event = Event()
        errors: list[Exception] = []

        class StopOnDisconnect(StoppingCriteria):
            def __call__(self, _input_ids, _scores, **_kwargs) -> bool:
                return stop_event.is_set()

        generation_options = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": generation_limit,
            "do_sample": temperature > 0,
            "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
            "streamer": streamer,
            "stopping_criteria": StoppingCriteriaList([StopOnDisconnect()]),
        }
        if temperature > 0:
            generation_options.update(temperature=temperature, top_p=top_p)

        def run_generation() -> None:
            try:
                with torch.inference_mode():
                    loaded.model.generate(**generation_options)
            except Exception as error:
                errors.append(error)
                streamer.end()

        worker = Thread(
            target=run_generation,
            name="lambda-model-generation",
            daemon=True,
        )
        worker.start()
        try:
            yield from streamer
            worker.join()
            if errors:
                raise RuntimeError("Falha durante a geração do modelo") from errors[0]
        finally:
            stop_event.set()
