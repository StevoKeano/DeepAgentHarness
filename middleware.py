from langchain.agents.middleware import wrap_model_call
from typing import Callable, Any
from langchain_core.messages import SystemMessage, AIMessage, HumanMessage


def _flatten_content_blocks(msg: Any) -> Any:
    """Convert Anthropic-style content blocks to plain string for OpenAI-compatible APIs."""
    if hasattr(msg, "content") and isinstance(msg.content, list):
        texts = []
        for block in msg.content:
            if isinstance(block, dict) and block.get("type") == "text":
                texts.append(block.get("text", ""))
        if texts:
            return msg.__class__(content="\n".join(texts))
    return msg


@wrap_model_call
async def route_to_contextcut(request: Any, handler: Callable, **kwargs):
    """Route model calls through your ContextCut-PRO proxy"""
    # Force the base URL to your proxy
    if hasattr(request, "model") and hasattr(request.model, "base_url"):
        request.model.base_url = "http://localhost:18788/v1"

    # Flatten any Anthropic content blocks to plain strings
    if hasattr(request, "messages") and request.messages:
        flat_messages = [_flatten_content_blocks(m) for m in request.messages]
        request = request.override(messages=flat_messages)

    if hasattr(request, "system_message") and request.system_message is not None:
        request = request.override(
            system_message=_flatten_content_blocks(request.system_message)
        )

    # Call the actual model through the proxy
    return await handler(request)
