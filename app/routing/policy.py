from collections.abc import Mapping

from app.routing.exceptions import (
    ModelNotFoundError,
    NoEligibleModelError,
    RoutingPolicyError,
)
from app.routing.schemas import (
    AUTO_MODEL_ID,
    ApiKeyRoutingPolicy,
    ModelProfile,
    RoutingDecision,
    RoutingMode,
    RoutingRequest,
)


def resolve_explicit_model(
    request: RoutingRequest,
    policy: ApiKeyRoutingPolicy,
    registry: Mapping[str, ModelProfile],
) -> RoutingDecision:
    """Authorize an explicit model request and return its routing decision.

    Allowlist membership is checked before registry lookup to avoid leaking
    the existence of unauthorized or internal models.
    """

    if request.model == AUTO_MODEL_ID:
        raise ValueError("resolve_explicit_model cannot handle model='auto'.")

    if request.model not in policy.allowed_models:
        raise RoutingPolicyError(
            f"Model '{request.model}' is not permitted for this API key."
        )

    profile = registry.get(request.model)
    if profile is None:
        raise ModelNotFoundError(f"Model '{request.model}' is not registered.")

    if profile.tier > policy.max_tier:
        raise RoutingPolicyError(
            f"Model '{profile.model_id}' exceeds max_tier '{policy.max_tier.name}'."
        )

    if request.min_tier > policy.max_tier:
        raise RoutingPolicyError(
            f"Requested min_tier '{request.min_tier.name}' exceeds "
            f"max_tier '{policy.max_tier.name}'."
        )

    if profile.tier < request.min_tier:
        raise NoEligibleModelError(
            f"Model '{profile.model_id}' is below requested "
            f"min_tier '{request.min_tier.name}'."
        )

    if not request.required_capabilities.issubset(profile.capabilities):
        missing = ", ".join(
            sorted(
                cap.value
                for cap in request.required_capabilities - profile.capabilities
            )
        )
        raise NoEligibleModelError(
            f"Model '{profile.model_id}' lacks required capabilities: {missing}."
        )

    return RoutingDecision(
        selected_model_id=profile.model_id,
        provider=profile.provider,
        tier=profile.tier,
        mode=RoutingMode.EXPLICIT,
        reason="explicit model permitted by policy",
    )


def filter_eligible_models(
    request: RoutingRequest,
    policy: ApiKeyRoutingPolicy,
    registry: Mapping[str, ModelProfile],
) -> list[ModelProfile]:
    """Return permitted models eligible for intelligent routing.

    Results are ordered deterministically by ``(tier, model_id)`` so ranking
    never depends on set or dict iteration order.
    """

    if request.model != AUTO_MODEL_ID:
        raise ValueError("filter_eligible_models requires model='auto'.")

    if not policy.enabled:
        raise RoutingPolicyError("Intelligent routing is disabled for this API key.")

    if request.min_tier > policy.max_tier:
        raise RoutingPolicyError(
            f"Requested min_tier '{request.min_tier.name}' exceeds "
            f"max_tier '{policy.max_tier.name}'."
        )

    eligible: list[ModelProfile] = []
    for model_id in policy.allowed_models:
        profile = registry.get(model_id)
        if profile is None:
            continue
        if not (request.min_tier <= profile.tier <= policy.max_tier):
            continue
        if not request.required_capabilities.issubset(profile.capabilities):
            continue
        eligible.append(profile)

    if not eligible:
        raise NoEligibleModelError(
            "No permitted model satisfies tier and capability requirements."
        )

    return sorted(eligible, key=lambda profile: (profile.tier, profile.model_id))
