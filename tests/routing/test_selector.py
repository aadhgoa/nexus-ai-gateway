from decimal import Decimal

import pytest

from app.routing.exceptions import (
    NoEligibleModelError,
    RoutingPolicyError,
)
from app.routing.schemas import (
    AUTO_MODEL_ID,
    ApiKeyRoutingPolicy,
    ModelCapability,
    ModelProfile,
    ModelTier,
    RoutingMode,
    RoutingRequest,
    RoutingStrategy,
)
from app.routing.selector import route_request, select_model


def _model(
    model_id: str,
    tier: ModelTier,
    cost: str,
    latency_ms: int,
    capabilities: frozenset[ModelCapability] | None = None,
    provider: str = "openai",
) -> ModelProfile:
    return ModelProfile(
        model_id=model_id,
        provider=provider,
        tier=tier,
        capabilities=capabilities or frozenset({ModelCapability.TEXT}),
        cost_per_1m_tokens=Decimal(cost),
        latency_ms=latency_ms,
    )


def test_select_model_rejects_empty_candidates() -> None:
    with pytest.raises(ValueError, match=r"candidates must not be empty\."):
        select_model([], RoutingStrategy.BALANCED)


def test_cost_optimized_picks_cheapest_then_fastest_then_id() -> None:
    candidates = [
        _model("small-slow", ModelTier.SMALL, "0.50", 400),
        _model("medium-promo-cheap", ModelTier.MEDIUM, "0.20", 300),
        _model("small-fast", ModelTier.SMALL, "0.20", 150),
        _model("a-small-fast", ModelTier.SMALL, "0.20", 150),
    ]

    decision = select_model(candidates, RoutingStrategy.COST_OPTIMIZED)

    assert decision.selected_model_id == "a-small-fast"
    assert decision.mode is RoutingMode.AUTO
    assert "cost_optimized" in decision.reason
    assert "candidates=4" in decision.reason


def test_quality_first_picks_highest_tier_then_cheapest_then_fastest() -> None:
    candidates = [
        _model("small", ModelTier.SMALL, "0.10", 100),
        _model("large-expensive", ModelTier.LARGE, "15.00", 500),
        _model("large-slow", ModelTier.LARGE, "10.00", 600),
        _model("large-best", ModelTier.LARGE, "10.00", 400),
    ]

    decision = select_model(candidates, RoutingStrategy.QUALITY_FIRST)

    assert decision.selected_model_id == "large-best"
    assert decision.tier is ModelTier.LARGE
    assert "quality_first" in decision.reason


def test_balanced_normalizes_units_so_latency_does_not_swamp_cost() -> None:
    # Raw 0.5*cost + 0.5*latency would wrongly pick B (132.50 < 150.075).
    candidates = [
        _model("cheap-a", ModelTier.SMALL, "0.15", 300),
        _model("expensive-b", ModelTier.LARGE, "15.00", 250),
    ]

    decision = select_model(candidates, RoutingStrategy.BALANCED)

    assert decision.selected_model_id == "cheap-a"


def test_balanced_picks_middle_model_over_cost_and_latency_extremes() -> None:
    candidates = [
        _model("small-slow", ModelTier.SMALL, "0.15", 300),
        _model("medium-balanced", ModelTier.MEDIUM, "1.50", 280),
        _model("large-expensive", ModelTier.LARGE, "15.00", 250),
    ]

    decision = select_model(candidates, RoutingStrategy.BALANCED)

    assert decision.selected_model_id == "medium-balanced"
    assert "balanced" in decision.reason


def test_balanced_handles_single_and_tied_candidates_deterministically() -> None:
    single = [_model("only-model", ModelTier.MEDIUM, "2.00", 200)]
    assert select_model(single, RoutingStrategy.BALANCED).selected_model_id == (
        "only-model"
    )

    tied = [
        _model("z-model", ModelTier.MEDIUM, "2.00", 200),
        _model("a-model", ModelTier.MEDIUM, "2.00", 200),
    ]
    assert select_model(tied, RoutingStrategy.BALANCED).selected_model_id == "a-model"


def test_route_request_dispatches_auto_and_explicit_modes() -> None:
    models = [
        _model("small", ModelTier.SMALL, "0.15", 150),
        _model("medium", ModelTier.MEDIUM, "2.00", 250),
        _model(
            "large-vision",
            ModelTier.LARGE,
            "12.00",
            400,
            capabilities=frozenset({ModelCapability.TEXT, ModelCapability.VISION}),
        ),
    ]
    registry = {model.model_id: model for model in models}

    auto_policy = ApiKeyRoutingPolicy(
        enabled=True,
        allowed_models=frozenset({"small", "medium"}),
        max_tier=ModelTier.MEDIUM,
        strategy=RoutingStrategy.QUALITY_FIRST,
    )
    auto_decision = route_request(
        RoutingRequest(model=AUTO_MODEL_ID),
        auto_policy,
        registry,
    )
    assert auto_decision.selected_model_id == "medium"
    assert auto_decision.mode is RoutingMode.AUTO

    explicit_decision = route_request(
        RoutingRequest(model="small"),
        auto_policy,
        registry,
    )
    assert explicit_decision.selected_model_id == "small"
    assert explicit_decision.mode is RoutingMode.EXPLICIT


def test_route_request_enforces_policy_before_selection() -> None:
    models = [
        _model("small", ModelTier.SMALL, "0.15", 150),
        _model(
            "large-vision",
            ModelTier.LARGE,
            "12.00",
            400,
            capabilities=frozenset({ModelCapability.TEXT, ModelCapability.VISION}),
        ),
    ]
    registry = {model.model_id: model for model in models}

    disabled_policy = ApiKeyRoutingPolicy(
        enabled=False,
        allowed_models=frozenset({"small"}),
    )
    with pytest.raises(RoutingPolicyError, match="disabled"):
        route_request(RoutingRequest(model=AUTO_MODEL_ID), disabled_policy, registry)

    capped_policy = ApiKeyRoutingPolicy(
        enabled=True,
        allowed_models=frozenset({"small", "large-vision"}),
        max_tier=ModelTier.MEDIUM,
    )
    with pytest.raises(RoutingPolicyError, match="exceeds max_tier 'MEDIUM'"):
        route_request(
            RoutingRequest(model=AUTO_MODEL_ID, min_tier=ModelTier.LARGE),
            capped_policy,
            registry,
        )

    with pytest.raises(NoEligibleModelError):
        route_request(
            RoutingRequest(
                model=AUTO_MODEL_ID,
                required_capabilities=frozenset(
                    {ModelCapability.TEXT, ModelCapability.VISION}
                ),
            ),
            capped_policy,
            registry,
        )
