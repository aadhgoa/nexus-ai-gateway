from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.routing.schemas import (
    AUTO_MODEL_ID,
    ApiKeyRoutingPolicy,
    ModelCapability,
    ModelProfile,
    ModelTier,
    RoutingDecision,
    RoutingMode,
    RoutingRequest,
    RoutingStrategy,
)


def test_model_tier_ordering() -> None:
    assert ModelTier.SMALL < ModelTier.MEDIUM < ModelTier.LARGE


def test_model_profile_accepts_valid_definition() -> None:
    profile = ModelProfile(
        model_id="gpt-4o-mini",
        provider="openai",
        tier=ModelTier.SMALL,
        capabilities=frozenset({ModelCapability.TEXT, ModelCapability.TOOL_CALLING}),
        cost_per_1m_tokens=Decimal("0.15"),
        latency_ms=200,
    )

    assert profile.model_id == "gpt-4o-mini"
    assert profile.provider == "openai"
    assert profile.tier is ModelTier.SMALL
    assert profile.cost_per_1m_tokens == Decimal("0.15")
    assert profile.latency_ms == 200


def test_model_profile_accepts_zero_cost_for_local_models() -> None:
    profile = ModelProfile(
        model_id="local-llama",
        provider="ollama",
        tier=ModelTier.SMALL,
        capabilities=frozenset({ModelCapability.TEXT}),
        cost_per_1m_tokens=Decimal("0"),
        latency_ms=80,
    )

    assert profile.cost_per_1m_tokens == Decimal("0")


def test_model_profile_is_immutable_and_forbids_extra_fields() -> None:
    profile = ModelProfile(
        model_id="gpt-4o-mini",
        provider="openai",
        tier=ModelTier.SMALL,
        capabilities=frozenset({ModelCapability.TEXT}),
        cost_per_1m_tokens=Decimal("0.15"),
        latency_ms=200,
    )

    with pytest.raises(ValidationError):
        profile.provider = "anthropic"  # type: ignore[misc]

    with pytest.raises(ValidationError):
        ModelProfile(
            model_id="gpt-4o-mini",
            provider="openai",
            tier=ModelTier.SMALL,
            capabilities=frozenset({ModelCapability.TEXT}),
            cost_per_1m_tokens=Decimal("0.15"),
            latency_ms=200,
            unknown="value",  # type: ignore[call-arg]
        )


@pytest.mark.parametrize("invalid_id", ["", "   ", " gpt-4o", "gpt-4o ", AUTO_MODEL_ID])
def test_model_profile_rejects_invalid_model_id(invalid_id: str) -> None:
    with pytest.raises(ValidationError):
        ModelProfile(
            model_id=invalid_id,
            provider="openai",
            tier=ModelTier.SMALL,
            capabilities=frozenset({ModelCapability.TEXT}),
            cost_per_1m_tokens=Decimal("0.15"),
            latency_ms=200,
        )


@pytest.mark.parametrize("invalid_provider", ["", "   ", " openai", "openai "])
def test_model_profile_rejects_invalid_provider(invalid_provider: str) -> None:
    with pytest.raises(ValidationError):
        ModelProfile(
            model_id="gpt-4o-mini",
            provider=invalid_provider,
            tier=ModelTier.SMALL,
            capabilities=frozenset({ModelCapability.TEXT}),
            cost_per_1m_tokens=Decimal("0.15"),
            latency_ms=200,
        )


def test_model_profile_rejects_empty_capabilities() -> None:
    with pytest.raises(ValidationError):
        ModelProfile(
            model_id="gpt-4o-mini",
            provider="openai",
            tier=ModelTier.SMALL,
            capabilities=frozenset(),
            cost_per_1m_tokens=Decimal("0.15"),
            latency_ms=200,
        )


@pytest.mark.parametrize(
    "invalid_cost",
    [Decimal("-0.01"), Decimal("NaN"), Decimal("Infinity")],
)
def test_model_profile_rejects_invalid_cost(invalid_cost: Decimal) -> None:
    with pytest.raises(ValidationError):
        ModelProfile(
            model_id="gpt-4o-mini",
            provider="openai",
            tier=ModelTier.SMALL,
            capabilities=frozenset({ModelCapability.TEXT}),
            cost_per_1m_tokens=invalid_cost,
            latency_ms=200,
        )


@pytest.mark.parametrize("invalid_latency", [0, -10])
def test_model_profile_rejects_non_positive_latency(invalid_latency: int) -> None:
    with pytest.raises(ValidationError):
        ModelProfile(
            model_id="gpt-4o-mini",
            provider="openai",
            tier=ModelTier.SMALL,
            capabilities=frozenset({ModelCapability.TEXT}),
            cost_per_1m_tokens=Decimal("0.15"),
            latency_ms=invalid_latency,
        )


def test_policy_defaults_fail_closed() -> None:
    policy = ApiKeyRoutingPolicy()

    assert policy.enabled is False
    assert policy.allowed_models == frozenset()
    assert policy.max_tier is ModelTier.LARGE
    assert policy.strategy is RoutingStrategy.BALANCED


def test_policy_accepts_enabled_with_allowlist() -> None:
    policy = ApiKeyRoutingPolicy(
        enabled=True,
        allowed_models=frozenset({"gpt-4o-mini", "gpt-4o"}),
        max_tier=ModelTier.MEDIUM,
        strategy=RoutingStrategy.COST_OPTIMIZED,
    )

    assert policy.enabled is True
    assert policy.max_tier is ModelTier.MEDIUM


def test_policy_rejects_enabled_with_empty_allowlist() -> None:
    with pytest.raises(ValidationError, match=r"allowed_models must not be empty"):
        ApiKeyRoutingPolicy(enabled=True, allowed_models=frozenset())


@pytest.mark.parametrize("invalid_id", ["", "   ", " gpt-4o", "gpt-4o ", AUTO_MODEL_ID])
def test_policy_rejects_invalid_allowed_model_entry(invalid_id: str) -> None:
    with pytest.raises(ValidationError):
        ApiKeyRoutingPolicy(
            enabled=True,
            allowed_models=frozenset({invalid_id}),
        )


def test_routing_request_defaults_and_auto_mode() -> None:
    request = RoutingRequest(model=AUTO_MODEL_ID)

    assert request.model == AUTO_MODEL_ID
    assert request.required_capabilities == frozenset({ModelCapability.TEXT})
    assert request.min_tier is ModelTier.SMALL


@pytest.mark.parametrize("invalid_model", ["", "   ", " auto", "auto "])
def test_routing_request_rejects_invalid_model(invalid_model: str) -> None:
    with pytest.raises(ValidationError):
        RoutingRequest(model=invalid_model)


def test_routing_request_rejects_empty_required_capabilities() -> None:
    with pytest.raises(ValidationError):
        RoutingRequest(model=AUTO_MODEL_ID, required_capabilities=frozenset())


def test_routing_decision_accepts_valid_outcome() -> None:
    decision = RoutingDecision(
        selected_model_id="gpt-4o-mini",
        provider="openai",
        tier=ModelTier.SMALL,
        mode=RoutingMode.AUTO,
        reason="lowest cost eligible model for text request",
    )

    assert decision.mode is RoutingMode.AUTO
    assert decision.selected_model_id == "gpt-4o-mini"


@pytest.mark.parametrize("invalid_model", ["", "   ", AUTO_MODEL_ID])
def test_routing_decision_rejects_invalid_selected_model(invalid_model: str) -> None:
    with pytest.raises(ValidationError):
        RoutingDecision(
            selected_model_id=invalid_model,
            provider="openai",
            tier=ModelTier.SMALL,
            mode=RoutingMode.AUTO,
            reason="selected",
        )


def test_routing_decision_rejects_empty_reason() -> None:
    with pytest.raises(ValidationError):
        RoutingDecision(
            selected_model_id="gpt-4o-mini",
            provider="openai",
            tier=ModelTier.SMALL,
            mode=RoutingMode.EXPLICIT,
            reason="   ",
        )
