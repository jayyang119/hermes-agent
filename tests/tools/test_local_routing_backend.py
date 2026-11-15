import importlib

from agent.delegation_provider import RESERVED_TASK_PARAMETERS

provider = importlib.import_module("plugins.delegation.local-routing").LocalRoutingProvider()


def test_local_route_fields_are_supported_plugin_parameters():
    fields = provider.task_parameters({})
    assert fields.keys().isdisjoint(RESERVED_TASK_PARAMETERS)
    assert set(fields) == {"route_model", "route_provider", "reasoning_effort"}


def test_provider_only_route_uses_its_own_credentials_and_model():
    baseline = {
        "provider": "old", "model": "old-model", "base_url": "http://localhost",
        "api_key": "fixture-key", "api_mode": "chat_completions",
        "request_overrides": {"test": True}, "fallback_providers": [],
        "reasoning_effort": "low",
    }
    assert provider.route_task({"route_provider": "new"}, baseline) == {
        "provider": "new", "reasoning_effort": "low", "fallback_providers": [],
    }


def test_explicit_model_and_effort_override_defaults():
    assert provider.route_task(
        {"route_model": "small", "reasoning_effort": "high"},
        {"provider": "same", "model": "large", "reasoning_effort": "low"},
    ) == {"provider": "same", "model": "small", "reasoning_effort": "high"}
