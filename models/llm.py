"""Chat model construction, structured output and streaming for both providers."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Sequence
from typing import Any, Literal, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ValidationError

from config.settings import get_settings
from services.errors import AgentError, classify_error, with_retries

Role = Literal["text", "vision"]
SchemaT = TypeVar("SchemaT", bound=BaseModel)


def service_name(role: Role) -> str:
    provider = "Ollama" if get_settings().model_provider == "ollama" else "Hugging Face"
    return f"The {role} model on {provider}"


def build_chat_model(role: Role, *, temperature: float, max_tokens: int) -> BaseChatModel:
    settings = get_settings()
    model = settings.vision_model if role == "vision" else settings.text_model
    if settings.model_provider == "ollama":
        return ChatOllama(
            model=model,
            base_url=settings.ollama_base_url,
            temperature=temperature,
            num_predict=max_tokens,
            num_ctx=settings.ollama_num_ctx,
            # Small vision models can loop on cluttered photos; the penalty breaks the repetition.
            repeat_penalty=1.15,
            reasoning=False,
            client_kwargs={"timeout": settings.request_timeout},
        )
    if settings.hf_token is None:
        raise AgentError("auth", "HF_TOKEN is not set, so Hugging Face models cannot be called.")
    endpoint = HuggingFaceEndpoint(
        repo_id=model,
        provider=settings.hf_inference_provider,
        task="conversational",
        huggingfacehub_api_token=settings.hf_token.get_secret_value(),
        timeout=settings.request_timeout,
    )
    return ChatHuggingFace(llm=endpoint, temperature=temperature, max_tokens=max_tokens)


def _strict_schema(schema: type[BaseModel]) -> dict[str, Any]:
    """JSON schema with every field required.

    Pydantic leaves fields that have defaults optional, and small models then skip them.
    """
    json_schema = schema.model_json_schema()
    for part in (json_schema, *json_schema.get("$defs", {}).values()):
        if "properties" in part:
            part["required"] = list(part["properties"])
            part["additionalProperties"] = False
    return json_schema


def _with_schema(model: BaseChatModel, schema: type[BaseModel]) -> Runnable[Any, AIMessage]:
    json_schema = _strict_schema(schema)
    if get_settings().model_provider == "ollama":
        return model.bind(format=json_schema)
    return model.bind(
        response_format={
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "schema": json_schema},
        }
    )


async def _invoke(runnable: Runnable[Any, Any], messages: Sequence[BaseMessage], role: Role, run_name: str) -> Any:
    settings = get_settings()
    config = {"run_name": run_name, "metadata": {"provider": settings.model_provider, "role": role}}
    return await with_retries(
        lambda: runnable.ainvoke(list(messages), config),
        service=service_name(role),
        timeout=settings.request_timeout,
        retries=settings.max_retries,
        delay=settings.retry_delay,
    )


def parse_json(text: str, schema: type[SchemaT]) -> SchemaT:
    """Validate the first JSON object in `text`, tolerating code fences and surrounding prose."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    start = text.find("{")
    if start >= 0:
        try:
            value, _ = json.JSONDecoder().raw_decode(text[start:])
            return schema.model_validate(value)
        except (json.JSONDecodeError, ValidationError):
            pass
    raise AgentError("malformed_response", "The model returned an unreadable answer.", retryable=True)


async def call_structured(
    messages: Sequence[BaseMessage], schema: type[SchemaT], *, role: Role = "text", run_name: str
) -> SchemaT:
    """Low-temperature call that returns a validated `schema` instance."""
    settings = get_settings()
    model = build_chat_model(
        role,
        temperature=settings.extraction_temperature,
        max_tokens=settings.extraction_max_output_tokens,
    )
    try:
        reply = await _invoke(_with_schema(model, schema), messages, role, run_name)
    except AgentError as error:
        if error.kind != "invalid_request":
            raise
        # Some hosted providers reject `response_format`. The prompt already asks for JSON, so the
        # call is repeated without that parameter and the text is validated the same way.
        reply = await _invoke(model, messages, role, run_name)
    return parse_json(reply.text, schema)


async def call_with_tools(
    messages: Sequence[BaseMessage], tools: Sequence[BaseTool], *, run_name: str
) -> AIMessage:
    """Low-temperature call in which the model may request tools."""
    settings = get_settings()
    model = build_chat_model(
        "text", temperature=settings.extraction_temperature, max_tokens=settings.max_output_tokens
    )
    return await _invoke(model.bind_tools(list(tools)), messages, "text", run_name)


async def stream_text(messages: Sequence[BaseMessage], *, run_name: str) -> AsyncIterator[str]:
    """Yield user-facing text at the moderate temperature.

    Failures are retried only before the first token: restarting later would repeat visible text.
    """
    settings = get_settings()
    model = build_chat_model(
        "text", temperature=settings.temperature, max_tokens=settings.max_output_tokens
    )
    if not settings.streaming_enabled:
        yield (await _invoke(model, messages, "text", run_name)).text
        return

    config = {"run_name": run_name, "metadata": {"provider": settings.model_provider}}
    stream: AsyncIterator[Any] | None = None

    async def first_chunk() -> Any:
        nonlocal stream
        stream = model.astream(list(messages), config)
        return await anext(stream, None)

    chunk = await with_retries(
        first_chunk,
        service=service_name("text"),
        timeout=settings.request_timeout,
        retries=settings.max_retries,
        delay=settings.retry_delay,
    )
    while chunk is not None and stream is not None:
        if chunk.text:
            yield chunk.text
        try:
            async with asyncio.timeout(settings.request_timeout):
                chunk = await anext(stream, None)
        except Exception as error:
            raise classify_error(error, service_name("text")) from error
