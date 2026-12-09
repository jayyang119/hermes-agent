"""Predictive fallback uses real profile-scoped telemetry without hiding activation errors."""

import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.provider_rate_guard import provider_rate_limit_remaining, record_provider_rate_limit
from agent.rate_limit_tracker import RateLimitBucket, RateLimitState
from agent.turn_provider_fallback import predictive_provider_fallback


def _agent():
    state = RateLimitState(
        provider="test-provider", captured_at=time.time(),
        requests_min=RateLimitBucket(limit=100, remaining=0, reset_seconds=60, captured_at=time.time()),
    )
    return SimpleNamespace(
        provider=state.provider, _fallback_activated=False,
        get_rate_limit_state=Mock(return_value=state),
        _buffer_vprint=Mock(), _buffer_status=Mock(), _try_activate_fallback=Mock(return_value=True),
    )


@pytest.mark.parametrize("persisted", [False, True])
def test_exhausted_provider_activates_fallback_and_preserves_telemetry(tmp_path, monkeypatch, persisted):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = _agent()
    if persisted:
        record_provider_rate_limit(agent.provider, agent.get_rate_limit_state())
        agent.get_rate_limit_state.reset_mock()
    assert predictive_provider_fallback(agent) is True
    agent._try_activate_fallback.assert_called_once_with()
    if persisted:
        agent.get_rate_limit_state.assert_not_called()
        assert provider_rate_limit_remaining(agent.provider) > 0


@pytest.mark.parametrize("active,provider,remaining,missing,accepts", [
    (True, "test-provider", 0, False, True),
    (False, "other-provider", 0, False, True),
    (False, "test-provider", 99, False, True),
    (False, "test-provider", 0, True, True),
    (False, "test-provider", 0, False, False),
])
def test_unavailable_fallback_or_irrelevant_telemetry_does_not_switch(active, provider, remaining, missing, accepts):
    agent = _agent()
    agent._fallback_activated = active
    state = agent.get_rate_limit_state.return_value
    state.provider = provider
    state.requests_min.remaining = remaining
    if missing:
        agent.get_rate_limit_state.return_value = None
    agent._try_activate_fallback.return_value = accepts
    assert predictive_provider_fallback(agent) is False
    assert agent._try_activate_fallback.call_count == (0 if accepts else 1)


@pytest.mark.parametrize("payload", [b'[]', b'{', b'{"reset_at": "bad"}', b'{"reset_at": Infinity}', b'\xff'])
def test_corrupt_persisted_telemetry_does_not_block_calls(tmp_path, monkeypatch, payload):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "rate_limits" / "test-provider.json"
    path.parent.mkdir()
    path.write_bytes(payload)
    agent = _agent()
    agent.get_rate_limit_state.return_value = None
    assert predictive_provider_fallback(agent) is False
    agent._try_activate_fallback.assert_not_called()


def test_unreadable_state_does_not_block_calls(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "rate_limits" / "test-provider.json").mkdir(parents=True)
    assert predictive_provider_fallback(_agent()) is False


def test_activation_failure_is_not_misclassified_as_bad_telemetry():
    agent = _agent()
    agent._try_activate_fallback.side_effect = RuntimeError("activation failed")
    with pytest.raises(RuntimeError, match="activation failed"):
        predictive_provider_fallback(agent)


def test_retry_loop_restarts_before_building_a_request(monkeypatch):
    from agent import conversation_loop
    from agent.turn_retry_state import TurnRetryState

    agent = _agent()
    retry = TurnRetryState(primary_recovery_attempted=True)
    state = SimpleNamespace(
        retry_count=1, max_retries=3, compression_attempts=2, _retry=retry,
        active_system_prompt="system", api_messages=[], messages=[],
        conversation_history=[], api_call_count=0,
    )
    build = Mock(side_effect=AssertionError("exhausted primary must not build a request"))
    monkeypatch.setattr(conversation_loop, "build_api_request", build)
    assert conversation_loop._run_api_retry_loop(agent, state) is None
    build.assert_not_called()
    agent._try_activate_fallback.assert_called_once_with()
    assert retry.restart_with_rebuilt_messages is True
    assert retry.primary_recovery_attempted is False
    assert state.retry_count == state.compression_attempts == 0
    assert state.active_system_prompt == "system"
