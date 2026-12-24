from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class GuardrailAction(StrEnum):
    """Action applied when a guardrail rule matches."""

    ALLOW = "allow"
    WARN = "warn"
    REDACT = "redact"
    BLOCK = "block"


_ACTION_STRICTNESS: dict[GuardrailAction, int] = {
    GuardrailAction.ALLOW: 0,
    GuardrailAction.WARN: 1,
    GuardrailAction.REDACT: 2,
    GuardrailAction.BLOCK: 3,
}


class GuardrailStage(StrEnum):
    """Execution stage for guardrail inspection."""

    INPUT = "input"
    OUTPUT = "output"


class GuardrailFinding(BaseModel):
    """Safe, PII-free audit record emitted by a guardrail check."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_name: str = Field(min_length=1)
    category: str = Field(min_length=1)
    action: GuardrailAction
    stage: GuardrailStage
    match_count: int = Field(default=1, ge=1)


class GuardrailPolicy(BaseModel):
    """Versioned guardrail policy controlling input and output safety."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int = Field(default=1, ge=1)
    allow_key_overrides: bool = False
    max_input_chars: int = Field(default=32_000, gt=0)
    pii_action: GuardrailAction = GuardrailAction.REDACT
    prompt_injection_action: GuardrailAction = GuardrailAction.BLOCK
    require_json_output: bool = False


class GuardrailPolicyOverride(BaseModel):
    """Optional API-key-level override layered onto an organization policy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_input_chars: int | None = Field(default=None, gt=0)
    pii_action: GuardrailAction | None = None
    prompt_injection_action: GuardrailAction | None = None
    require_json_output: bool | None = None


class GuardrailEvaluationResult(BaseModel):
    """Outcome of inspecting content through a guardrail pipeline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    allowed: bool
    stage: GuardrailStage
    policy_version: int = Field(ge=1)
    findings: tuple[GuardrailFinding, ...] = ()


def resolve_effective_policy(
    org_policy: GuardrailPolicy,
    override: GuardrailPolicyOverride | None = None,
) -> GuardrailPolicy:
    """Resolve org-level policy with an optional API-key override.

    When ``org_policy.allow_key_overrides`` is ``False``, overrides may only
    tighten protections; attempting to weaken any rule raises ``ValueError``.
    """

    if override is None:
        return org_policy

    effective_max_chars = (
        override.max_input_chars
        if override.max_input_chars is not None
        else org_policy.max_input_chars
    )
    effective_pii = (
        override.pii_action
        if override.pii_action is not None
        else org_policy.pii_action
    )
    effective_injection = (
        override.prompt_injection_action
        if override.prompt_injection_action is not None
        else org_policy.prompt_injection_action
    )
    effective_json = (
        override.require_json_output
        if override.require_json_output is not None
        else org_policy.require_json_output
    )

    if not org_policy.allow_key_overrides:
        if effective_max_chars > org_policy.max_input_chars:
            raise ValueError(
                "API-key override cannot increase max_input_chars above org policy."
            )
        if (
            _ACTION_STRICTNESS[effective_pii]
            < _ACTION_STRICTNESS[org_policy.pii_action]
        ):
            raise ValueError("API-key override cannot weaken org pii_action.")
        if (
            _ACTION_STRICTNESS[effective_injection]
            < _ACTION_STRICTNESS[org_policy.prompt_injection_action]
        ):
            raise ValueError(
                "API-key override cannot weaken org prompt_injection_action."
            )
        if org_policy.require_json_output and not effective_json:
            raise ValueError("API-key override cannot disable org require_json_output.")

    return GuardrailPolicy(
        version=org_policy.version,
        allow_key_overrides=org_policy.allow_key_overrides,
        max_input_chars=effective_max_chars,
        pii_action=effective_pii,
        prompt_injection_action=effective_injection,
        require_json_output=effective_json,
    )
