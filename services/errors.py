"""Typed failures and one bounded retry helper shared by model and search calls."""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")


class AgentError(Exception):
    """A failure with a message that is safe to show to the user."""

    def __init__(self, kind: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.retryable = retryable


def _status_code(error: BaseException) -> int | None:
    for candidate in (error, getattr(error, "response", None)):
        code = getattr(candidate, "status_code", None)
        if isinstance(code, int) and code > 0:
            return code
    return None


def classify_error(error: BaseException, service: str) -> AgentError:
    """Map a provider exception to an [`AgentError`].

    Matching uses status codes and class names because the Ollama, Hugging Face and Tavily clients
    are built on different HTTP libraries. The raw exception text is never copied into the message:
    it can contain request details.
    """
    if isinstance(error, AgentError):
        return error
    name = type(error).__name__.lower()
    code = _status_code(error)
    if isinstance(error, TimeoutError) or "timeout" in name or code in (408, 504):
        return AgentError("timeout", f"{service} took too long to respond.", retryable=True)
    if code == 402:
        return AgentError("billing", f"{service} needs paid credits for this request.")
    if code == 429 or "usagelimit" in name:
        # Tavily reports an exhausted plan with this class; waiting a few seconds cannot fix that.
        return AgentError("rate_limit", f"{service} is rate limiting requests.", retryable=code == 429)
    if code in (401, 403) or "apikey" in name or "forbidden" in name:
        return AgentError("auth", f"{service} rejected the API key.")
    if code == 404:
        return AgentError("not_found", f"{service} does not have the configured model.")
    if code is not None and 400 <= code < 500 or "badrequest" in name:
        return AgentError("invalid_request", f"{service} rejected the request.")
    if code is not None and code >= 500:
        return AgentError("server", f"{service} had a server error.", retryable=True)
    if isinstance(error, ConnectionError) or "connect" in name:
        return AgentError("unavailable", f"{service} could not be reached.", retryable=True)
    return AgentError("unexpected", f"{service} failed unexpectedly ({type(error).__name__}).")


async def with_retries(
    call: Callable[[], Awaitable[T]], *, service: str, timeout: float, retries: int, delay: float
) -> T:
    """Run `call` with a timeout, retrying only transient failures with exponential backoff."""
    attempt = 0
    while True:
        try:
            async with asyncio.timeout(timeout):
                return await call()
        except Exception as error:
            failure = classify_error(error, service)
            if not failure.retryable or attempt >= retries:
                raise failure from error
            wait = delay * 2**attempt * random.uniform(0.8, 1.2)
            logger.warning("%s: %s; retrying in %.1fs", service, failure.kind, wait)
            attempt += 1
            await asyncio.sleep(wait)
