"""OpenAI-compatible local server for a real chat model and real embeddings."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
CHAT_MODEL = os.environ.get(
    "CHAT_MODEL",
    os.path.join(ROOT, "models", "Qwen2.5-1.5B-Instruct"),
)
EMBED_MODEL = os.environ.get(
    "EMBED_MODEL",
    os.path.join(ROOT, "models", "bge-small-en-v1.5"),
)
HOST = os.environ.get("LOCAL_LLM_HOST", "127.0.0.1")
PORT = int(os.environ.get("LOCAL_LLM_PORT", "8765"))

app = FastAPI()
_lock = threading.Lock()
_tokenizer = None
_model = None
_embedder = None


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_models() -> None:
    global _tokenizer, _model, _embedder
    if _model is not None:
        return
    device = _device()
    print(f"Loading chat model {CHAT_MODEL} on {device}...", flush=True)
    _tokenizer = AutoTokenizer.from_pretrained(CHAT_MODEL, trust_remote_code=True, local_files_only=True)
    dtype = torch.float16 if device == "cuda" else torch.float32
    _model = AutoModelForCausalLM.from_pretrained(
        CHAT_MODEL,
        dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
        local_files_only=True,
        use_kernels=False,
    )
    if device == "cpu":
        _model.to(device)
    _model.eval()
    print(f"Loading embedding model {EMBED_MODEL}...", flush=True)
    embed_device = "cpu" if device == "cuda" else device
    _embedder = SentenceTransformer(EMBED_MODEL, device=embed_device, local_files_only=True)
    print("Local models ready.", flush=True)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str | None = None
    messages: list[dict[str, Any]]
    temperature: float | None = 0
    max_tokens: int | None = 1024
    max_completion_tokens: int | None = None
    response_format: dict[str, Any] | None = None


class EmbedRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str | None = None
    input: str | list[str]


def _schema_instruction(response_format: dict[str, Any] | None) -> str:
    if not response_format:
        return ""
    kind = response_format.get("type")
    if kind == "json_object":
        return "\nReturn only valid JSON. Do not wrap it in markdown."
    if kind == "json_schema":
        schema = response_format.get("json_schema", {}).get("schema", response_format.get("json_schema"))
        return (
            "\nReturn only valid JSON that matches this schema. "
            "Do not wrap it in markdown.\n"
            + json.dumps(schema)
        )
    return ""


def _schema_object(response_format: dict[str, Any] | None) -> dict[str, Any] | None:
    if not response_format or response_format.get("type") != "json_schema":
        return None
    schema = response_format.get("json_schema", {}).get("schema", response_format.get("json_schema"))
    return schema if isinstance(schema, dict) else None


def _coerce_json(value: Any, schema: dict[str, Any] | None) -> Any:
    if schema is None:
        return value
    if schema.get("type") == "object" and isinstance(value, list):
        properties = schema.get("properties") or {}
        array_keys = [key for key, spec in properties.items() if isinstance(spec, dict) and spec.get("type") == "array"]
        if len(array_keys) == 1:
            return {array_keys[0]: value}
    return value


def _extract_json(text: str, response_format: dict[str, Any] | None = None) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    schema = _schema_object(response_format)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
        if not match:
            raise
        parsed = json.loads(match.group(1))
    parsed = _coerce_json(parsed, schema)
    return json.dumps(parsed)


def generate(messages: list[dict[str, Any]], temperature: float, max_tokens: int, response_format: dict[str, Any] | None) -> str:
    load_models()
    prompt_messages = [dict(m) for m in messages]
    extra = _schema_instruction(response_format)
    if extra:
        if prompt_messages and prompt_messages[0].get("role") == "system":
            prompt_messages[0]["content"] = str(prompt_messages[0].get("content", "")) + extra
        else:
            prompt_messages.insert(0, {"role": "system", "content": extra.strip()})

    text = _tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = _tokenizer(text, return_tensors="pt")
    inputs = {k: v.to(_model.device) for k, v in inputs.items()}
    gen_kwargs = {
        "max_new_tokens": max_tokens or 1024,
        "pad_token_id": _tokenizer.eos_token_id,
        "do_sample": bool(temperature and temperature > 0),
    }
    if gen_kwargs["do_sample"]:
        gen_kwargs["temperature"] = temperature

    attempts = 3 if response_format else 1
    last_error = None
    for _ in range(attempts):
        with _lock:
            with torch.no_grad():
                output = _model.generate(**inputs, **gen_kwargs)
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        decoded = _tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        if not response_format:
            return decoded
        try:
            coerced = _extract_json(decoded, response_format)
            print(f"JSON response: {coerced[:500]}", flush=True)
            return coerced
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            prompt_messages.append({"role": "assistant", "content": decoded})
            prompt_messages.append({"role": "user", "content": "That was not valid JSON. Return only the JSON object."})
            text = _tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
            inputs = _tokenizer(text, return_tensors="pt")
            inputs = {k: v.to(_model.device) for k, v in inputs.items()}
    raise RuntimeError(f"Model did not return valid JSON: {last_error}")


@app.on_event("startup")
def _startup() -> None:
    load_models()


@app.get("/v1/models")
def models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {"id": CHAT_MODEL, "object": "model"},
            {"id": EMBED_MODEL, "object": "model"},
        ],
    }


@app.post("/v1/chat/completions")
def chat(req: ChatRequest) -> dict[str, Any]:
    content = generate(
        req.messages,
        temperature=0 if req.temperature is None else req.temperature,
        max_tokens=min(req.max_tokens or req.max_completion_tokens or 1024, 4096),
        response_format=req.response_format,
    )
    return {
        "id": f"chatcmpl-local-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model or CHAT_MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


@app.post("/v1/embeddings")
def embeddings(req: EmbedRequest) -> dict[str, Any]:
    load_models()
    texts = [req.input] if isinstance(req.input, str) else list(req.input)
    vectors = _embedder.encode(texts, normalize_embeddings=True).tolist()
    return {
        "object": "list",
        "model": req.model or EMBED_MODEL,
        "data": [
            {"object": "embedding", "index": i, "embedding": vector}
            for i, vector in enumerate(vectors)
        ],
    }


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
