from decimal import Decimal

import pytest

from app.routing.exceptions import (
    ModelNotFoundError,
    NoEligibleModelError,
    RoutingPolicyError,
)
from app.routing.policy import filter_eligible_models, resolve_explicit_model
from app.routing.schemas import (
    AUTO_MODEL_ID,
    ApiKeyRoutingPolicy,
    ModelCapability,
    ModelProfile,
    ModelTier,
    RoutingMode,
    RoutingRequest,
)


def _registry() -> dict[str, ModelProfile]:
    models = [
        ModelProfile(
            model_id="small-text",
            provider="openai",
            tier=ModelTier.SMALL,
            capabilities=frozenset({ModelCapability.TEXT}),
            cost_per_1m_tokens=Decimal("0.15"),
            latency_ms=150,
        ),
        ModelProfile(
            model_id="medium-vision",
            provider="openai",
            tier=ModelTier.MEDIUM,
            capabilities=frozenset({ModelCapability.TEXT, ModelCapability.VISION}),
            cost_per_1m_tokens=Decimal("2.50"),
            latency_ms=280,
        ),
        ModelProfile(
            model_id="large-reasoning",
            provider="anthropic",
            tier=ModelTier.LARGE,
            capabilities=frozenset(
                {
                    ModelCapability.TEXT,
                    ModelCapability.TOOL_CALLING,
                    ModelCapability.REASONING,
                }
            ),
            cost_per_1m_tokens=Decimal("15.00"),
            latency_ms=500,
        ),
        ModelProfile(
            model_id="secret-internal",
            provider="internal",
            tier=ModelTier.LARGE,
            capabilities=frozenset({ModelCapability.TEXT}),
            cost_per_1m_tokens=Decimal("1.00"),
            latency_ms=200,
        ),
    ]
    return {model.model_id: model for model in models}


def test_explicit_model_returns_decision_when_permitted() -> None:
    policy = ApiKeyRoutingPolicy(
        allowed_models=frozenset({"medium-vision"}),
        max_tier=ModelTier.MEDIUM,
    )
    request = RoutingRequest(
        model="medium-vision",
        required_capabilities=frozenset({ModelCapability.TEXT, ModelCapability.VISION}),
        min_tier=ModelTier.SMALL,
    )

    decision = resolve_explicit_model(request, policy, _registry())

    assert decision.selected_model_id == "medium-vision"
    assert decision.provider == "openai"
    assert decision.tier is ModelTier.MEDIUM
    assert decision.mode is RoutingMode.EXPLICIT


def test_explicit_model_rejects_auto_sentinel() -> None:
    policy = ApiKeyRoutingPolicy(
        enabled=True,
        allowed_models=frozenset({"small-text"}),
    )
    request = RoutingRequest(model=AUTO_MODEL_ID)

    with pytest.raises(ValueError, match=r"cannot handle model='auto'"):
        resolve_explicit_model(request, policy, _registry())


@pytest.mark.parametrize("model_id", ["secret-internal", "does-not-exist"])
def test_explicit_model_checks_allowlist_before_registry_to_prevent_enumeration(
    model_id: str,
) -> None:
    policy = ApiKeyRoutingPolicy(allowed_models=frozenset({"small-text"}))
    request = RoutingRequest(model=model_id)

    with pytest.raises(RoutingPolicyError, match="is not permitted for this API key"):
        resolve_explicit_model(request, policy, _registry())


def test_explicit_model_raises_not_found_when_allowed_but_missing_from_registry() -> (
    None
):
    policy = ApiKeyRoutingPolicy(allowed_models=frozenset({"retired-model"}))
    request = RoutingRequest(model="retired-model")

    with pytest.raises(ModelNotFoundError, match="is not registered"):
        resolve_explicit_model(request, policy, _registry())


def test_explicit_model_rejects_model_exceeding_max_tier() -> None:
    policy = ApiKeyRoutingPolicy(
        allowed_models=frozenset({"large-reasoning"}),
        max_tier=ModelTier.MEDIUM,
    )
    request = RoutingRequest(model="large-reasoning")

    with pytest.raises(RoutingPolicyError, match="exceeds max_tier 'MEDIUM'"):
        resolve_explicit_model(request, policy, _registry())


def test_explicit_model_rejects_min_tier_exceeding_max_tier() -> None:
    policy = ApiKeyRoutingPolicy(
        allowed_models=frozenset({"small-text"}),
        max_tier=ModelTier.MEDIUM,
    )
    request = RoutingRequest(model="small-text", min_tier=ModelTier.LARGE)

    with pytest.raises(RoutingPolicyError, match="exceeds max_tier 'MEDIUM'"):
        resolve_explicit_model(request, policy, _registry())


def test_explicit_model_rejects_model_below_min_tier() -> None:
    policy = ApiKeyRoutingPolicy(
        allowed_models=frozenset({"small-text"}),
        max_tier=ModelTier.LARGE,
    )
    request = RoutingRequest(model="small-text", min_tier=ModelTier.MEDIUM)

    with pytest.raises(NoEligibleModelError, match="below requested min_tier 'MEDIUM'"):
        resolve_explicit_model(request, policy, _registry())


def test_explicit_model_rejects_missing_capabilities() -> None:
    policy = ApiKeyRoutingPolicy(allowed_models=frozenset({"small-text"}))
    request = RoutingRequest(
        model="small-text",
        required_capabilities=frozenset({ModelCapability.TEXT, ModelCapability.VISION}),
    )

    with pytest.raises(NoEligibleModelError, match="vision"):
        resolve_explicit_model(request, policy, _registry())


def test_filter_eligible_models_rejects_non_auto_request() -> None:
    policy = ApiKeyRoutingPolicy(
        enabled=True,
        allowed_models=frozenset({"small-text"}),
    )
    request = RoutingRequest(model="small-text")

    with pytest.raises(ValueError, match=r"requires model='auto'"):
        filter_eligible_models(request, policy, _registry())


def test_filter_eligible_models_rejects_when_auto_routing_disabled() -> None:
    policy = ApiKeyRoutingPolicy(
        enabled=False,
        allowed_models=frozenset({"small-text"}),
    )
    request = RoutingRequest(model=AUTO_MODEL_ID)

    with pytest.raises(RoutingPolicyError, match="disabled for this API key"):
        filter_eligible_models(request, policy, _registry())


def test_filter_eligible_models_rejects_when_min_tier_exceeds_max_tier() -> None:
    policy = ApiKeyRoutingPolicy(
        enabled=True,
        allowed_models=frozenset({"small-text", "medium-vision"}),
        max_tier=ModelTier.MEDIUM,
    )
    request = RoutingRequest(model=AUTO_MODEL_ID, min_tier=ModelTier.LARGE)

    with pytest.raises(RoutingPolicyError, match="exceeds max_tier 'MEDIUM'"):
        filter_eligible_models(request, policy, _registry())


def test_filter_eligible_models_returns_sorted_permitted_candidates() -> None:
    policy = ApiKeyRoutingPolicy(
        enabled=True,
        allowed_models=frozenset(
            {"medium-vision", "small-text", "large-reasoning", "missing-model"}
        ),
        max_tier=ModelTier.MEDIUM,
    )
    request = RoutingRequest(
        model=AUTO_MODEL_ID,
        required_capabilities=frozenset({ModelCapability.TEXT}),
        min_tier=ModelTier.SMALL,
    )

    eligible = filter_eligible_models(request, policy, _registry())

    assert [model.model_id for model in eligible] == ["small-text", "medium-vision"]


def test_filter_eligible_models_rejects_when_no_allowed_model_has_capability() -> None:
    policy = ApiKeyRoutingPolicy(
        enabled=True,
        allowed_models=frozenset({"small-text"}),
        max_tier=ModelTier.LARGE,
    )
    request = RoutingRequest(
        model=AUTO_MODEL_ID,
        required_capabilities=frozenset({ModelCapability.TEXT, ModelCapability.VISION}),
    )

    with pytest.raises(NoEligibleModelError, match="No permitted model satisfies"):
        filter_eligible_models(request, policy, _registry())
