"""Operator-selected backend for local per-task delegation routing."""
from collections.abc import Mapping
from typing import Any

from agent.delegation_provider import DelegationProvider


class LocalRoutingProvider(DelegationProvider):
    @property
    def name(self) -> str:
        return "local-routing"

    @property
    def summary(self) -> str:
        return "Allow each delegated task to choose a model, provider, or reasoning effort."

    def task_parameters(self, config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        return {
            "route_model": {"type": "string", "description": "Model for this child task."},
            "route_provider": {"type": "string", "description": "Configured provider for this child task."},
            "reasoning_effort": {"type": "string", "description": "Reasoning effort for this child task."},
        }

    def description(self, config: Mapping[str, Any]) -> str:
        return "Specify route_provider, route_model, or reasoning_effort inside tasks to override delegation defaults."

    def route_task(self, task: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
        route = {key: value for key, value in config.items() if key != "service_tier"}
        provider = (task.get("route_provider") or "").strip()
        model = (task.get("route_model") or "").strip()
        effort = (task.get("reasoning_effort") or "").strip()
        if provider and provider.casefold() != str(route.get("provider") or "").strip().casefold():
            for key in ("base_url", "api_key", "api_mode", "request_overrides", "fallback_providers", "model"):
                route.pop(key, None)
            route["provider"] = provider
            route["fallback_providers"] = []
        if model:
            route["model"] = model
        if effort:
            route["reasoning_effort"] = effort
        return route


def register(ctx) -> None:
    ctx.register_delegation_provider(LocalRoutingProvider())
