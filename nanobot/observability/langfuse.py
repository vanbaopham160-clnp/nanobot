"""Langfuse observability integration via LiteLLM callbacks."""

from __future__ import annotations

import os
from typing import Any

from loguru import logger

# Module-level Langfuse client, initialized once by init_langfuse().
_langfuse_client = None


def init_langfuse(config) -> bool:
    """Initialize Langfuse tracing via LiteLLM's built-in callback.

    Sets environment variables and registers the callback so that every
    ``litellm.acompletion`` call is automatically traced.

    Returns True if Langfuse was enabled, False otherwise.
    """
    global _langfuse_client

    lf = config.observability.langfuse
    if not lf.enabled:
        return False

    if not lf.public_key or not lf.secret_key:
        logger.warning("Langfuse enabled but missing public_key or secret_key — skipping")
        return False

    os.environ["LANGFUSE_PUBLIC_KEY"] = lf.public_key
    os.environ["LANGFUSE_SECRET_KEY"] = lf.secret_key
    if lf.base_url:
        os.environ["LANGFUSE_HOST"] = lf.base_url

    import litellm

    # Append to existing callbacks (don't overwrite)
    if "langfuse" not in litellm.success_callback:
        litellm.success_callback.append("langfuse")
    if "langfuse" not in litellm.failure_callback:
        litellm.failure_callback.append("langfuse")

    # Create a Langfuse client for manual trace creation
    from langfuse import Langfuse

    _langfuse_client = Langfuse(
        public_key=lf.public_key,
        secret_key=lf.secret_key,
        host=lf.base_url or None,
    )

    logger.info("Langfuse tracing enabled (host={})", lf.base_url or "default")
    return True


def create_trace(
    session_key: str,
    channel: str,
    sender_id: str,
) -> dict[str, Any] | None:
    """Create a Langfuse trace and return metadata dict for litellm.

    Returns a minimal metadata dict containing only ``trace_id`` so
    litellm links generations to the trace without leaking extra
    fields to the LLM provider.  Returns ``None`` when Langfuse is
    not enabled.
    """
    if _langfuse_client is None:
        return None

    trace = _langfuse_client.trace(
        name="agent-loop",
        session_id=session_key,
        user_id=sender_id,
        tags=[channel],
    )
    # Only pass trace_id — litellm's langfuse callback uses this to
    # attach the generation to the trace.  Other keys (session_id etc.)
    # are already set on the trace object above.
    return {"trace_id": trace.id}


def flush_langfuse() -> None:
    """Flush pending Langfuse events. Safe to call even if Langfuse is not initialized."""
    if _langfuse_client is not None:
        try:
            _langfuse_client.flush()
        except Exception:
            pass
