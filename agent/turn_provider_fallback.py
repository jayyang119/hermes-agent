"""Predictive provider failover and preservation of cached system-message blocks."""

from agent.provider_rate_guard import provider_rate_limit_remaining
from agent.rate_limit_tracker import should_predictively_skip


def rewrite_system_content_blocks(system_message: dict, effective: str) -> bool:
    """Rewrite a cache-decorated system message in place, keeping its blocks (a bare string
    over the ``[static prefix, volatile tail]`` list would drop both cache_control
    breakpoints). Returns False when the shape cannot be safely patched."""
    content = system_message.get("content")
    if not isinstance(content, list) or not content or not all(
        isinstance(part, dict) and part.get("type") == "text" for part in content
    ):
        return False
    if len(content) == 1:
        content[0]["text"] = effective
        return True
    if len(content) in (2, 3):  # [static, volatile] or [static, session rest, ephemeral tail]
        head = "".join(part.get("text") or "" for part in content[:-1])
        if all(part.get("text") for part in content[:-1]) and effective.startswith(head) and effective[len(head):]:
            content[-1]["text"] = effective[len(head):]
            return True
    return False


def predictive_provider_fallback(agent) -> bool:
    """Use provider telemetry to avoid a request likely to hit a known limit."""
    if getattr(agent, "_fallback_activated", False):
        return False
    try:
        remaining = provider_rate_limit_remaining(agent.provider)
        if remaining is None or remaining <= 0:
            state = agent.get_rate_limit_state()
            if state is None or state.provider != agent.provider:
                return False
            decision = should_predictively_skip(state)
            if not decision.should_skip:
                return False
            remaining = decision.reset_seconds
        reset_seconds = int(remaining)
    except (OSError, ValueError, TypeError, AttributeError, OverflowError):
        # Unreadable state, invalid JSON shapes/numbers, or non-finite reset times
        # must not prevent a provider call. Keep activation outside this boundary.
        return False
    message = f"Predictive rate-limit: {agent.provider} exhausted — resets in {reset_seconds}s."
    agent._buffer_vprint(f"⏳ {message} Trying fallback...")
    agent._buffer_status(f"⏳ {message}")
    return bool(agent._try_activate_fallback())
