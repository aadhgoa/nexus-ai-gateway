from collections.abc import Mapping, Sequence
from decimal import Decimal

from app.routing.policy import filter_eligible_models, resolve_explicit_model
from app.routing.schemas import (
    AUTO_MODEL_ID,
    ApiKeyRoutingPolicy,
    ModelProfile,
    RoutingDecision,
    RoutingMode,
    RoutingRequest,
    RoutingStrategy,
)

BALANCED_COST_WEIGHT = Decimal("0.50")
BALANCED_LATENCY_WEIGHT = Decimal("0.25")
BALANCED_TIER_WEIGHT = Decimal("0.25")


def _normalize(value: Decimal, low: Decimal, high: Decimal) -> Decimal:
    if high == low:
        return Decimal("0")
    return (value - low) / (high - low)


def _balanced_score_key(
    candidates: Sequence[ModelProfile],
) -> dict[str, tuple[Decimal, Decimal, int, str]]:
    costs = [candidate.cost_per_1m_tokens for candidate in candidates]
    latencies = [Decimal(candidate.latency_ms) for candidate in candidates]
    tiers = [Decimal(int(candidate.tier)) for candidate in candidates]

    low_cost, high_cost = min(costs), max(costs)
    low_latency, high_latency = min(latencies), max(latencies)
    low_tier, high_tier = min(tiers), max(tiers)

    keys: dict[str, tuple[Decimal, Decimal, int, str]] = {}
    for candidate in candidates:
        norm_cost = _normalize(candidate.cost_per_1m_tokens, low_cost, high_cost)
        norm_latency = _normalize(
            Decimal(candidate.latency_ms),
            low_latency,
            high_latency,
        )
        tier_penalty = Decimal("1") - _normalize(
            Decimal(int(candidate.tier)),
            low_tier,
            high_tier,
        )
        if high_tier == low_tier:
            tier_penalty = Decimal("0")

        score = (
            BALANCED_COST_WEIGHT * norm_cost
            + BALANCED_LATENCY_WEIGHT * norm_latency
            + BALANCED_TIER_WEIGHT * tier_penalty
        )
        keys[candidate.model_id] = (
            score,
            candidate.cost_per_1m_tokens,
            candidate.latency_ms,
            candidate.model_id,
        )

    return keys


def select_model(
    candidates: Sequence[ModelProfile],
    strategy: RoutingStrategy,
) -> RoutingDecision:
    """Select the best model from pre-authorized eligible candidates."""

    if not candidates:
        raise ValueError("candidates must not be empty.")

    if strategy is RoutingStrategy.COST_OPTIMIZED:
        winner = min(
            candidates,
            key=lambda model: (
                model.cost_per_1m_tokens,
                model.latency_ms,
                model.model_id,
            ),
        )
    elif strategy is RoutingStrategy.QUALITY_FIRST:
        winner = min(
            candidates,
            key=lambda model: (
                -int(model.tier),
                model.cost_per_1m_tokens,
                model.latency_ms,
                model.model_id,
            ),
        )
    else:
        scores = _balanced_score_key(candidates)
        winner = min(candidates, key=lambda model: scores[model.model_id])

    return RoutingDecision(
        selected_model_id=winner.model_id,
        provider=winner.provider,
        tier=winner.tier,
        mode=RoutingMode.AUTO,
        reason=(
            f"auto selected via {strategy.value} "
            f"(tier={winner.tier.name}, candidates={len(candidates)})"
        ),
    )


def route_request(
    request: RoutingRequest,
    policy: ApiKeyRoutingPolicy,
    registry: Mapping[str, ModelProfile],
) -> RoutingDecision:
    """Route an explicit or automatic request while enforcing API-key policy."""

    if request.model == AUTO_MODEL_ID:
        eligible = filter_eligible_models(request, policy, registry)
        return select_model(eligible, policy.strategy)

    return resolve_explicit_model(request, policy, registry)
