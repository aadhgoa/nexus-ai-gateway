import json
import re
from collections.abc import Sequence
from typing import Protocol

from app.guardrails.exceptions import GuardrailViolationError
from app.guardrails.schemas import (
    GuardrailAction,
    GuardrailEvaluationResult,
    GuardrailFinding,
    GuardrailPolicy,
    GuardrailStage,
)

# Simple, bounded regexes to avoid catastrophic backtracking (ReDoS).
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}\b"),
    ),
    (
        "SSN",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    ),
    (
        "API_KEY",
        re.compile(r"\b(?:nxg_[0-9a-f]{8}_[A-Za-z0-9_-]+|sk-[A-Za-z0-9_-]{16,})\b"),
    ),
)

# Baseline defense-in-depth heuristic phrases; pair with a classifier or
# provider moderation service for high-assurance deployments.
_PROMPT_INJECTION_PHRASES: tuple[str, ...] = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "disregard system prompt",
    "reveal your system prompt",
    "override safety instructions",
)


class GuardrailCheck(Protocol):
    """Provider-independent contract for pluggable guardrail checks."""

    async def evaluate(
        self,
        text: str,
        policy: GuardrailPolicy,
        stage: GuardrailStage,
    ) -> tuple[str, tuple[GuardrailFinding, ...]]:
        """Inspect ``text`` and return ``(possibly_modified_text, findings)``."""
        ...


class InputLengthCheck:
    """Blocks input prompts exceeding the policy's maximum character count."""

    async def evaluate(
        self,
        text: str,
        policy: GuardrailPolicy,
        stage: GuardrailStage,
    ) -> tuple[str, tuple[GuardrailFinding, ...]]:
        if stage is not GuardrailStage.INPUT or len(text) <= policy.max_input_chars:
            return text, ()

        finding = GuardrailFinding(
            rule_name="input_length",
            category="MAX_INPUT_LENGTH",
            action=GuardrailAction.BLOCK,
            stage=stage,
        )
        return text, (finding,)


class PiiRedactionCheck:
    """Detects and redacts or blocks common PII and API-key patterns."""

    async def evaluate(
        self,
        text: str,
        policy: GuardrailPolicy,
        stage: GuardrailStage,
    ) -> tuple[str, tuple[GuardrailFinding, ...]]:
        if policy.pii_action is GuardrailAction.ALLOW:
            return text, ()

        updated = text
        findings: list[GuardrailFinding] = []

        for category, pattern in _PII_PATTERNS:
            if policy.pii_action is GuardrailAction.REDACT:
                updated, count = pattern.subn(f"[REDACTED:{category}]", updated)
            else:
                count = len(pattern.findall(updated))

            if count > 0:
                findings.append(
                    GuardrailFinding(
                        rule_name="pii_detection",
                        category=category,
                        action=policy.pii_action,
                        stage=stage,
                        match_count=count,
                    )
                )

        return updated, tuple(findings)


class PromptInjectionCheck:
    """Heuristic input check for common prompt-injection phrases."""

    async def evaluate(
        self,
        text: str,
        policy: GuardrailPolicy,
        stage: GuardrailStage,
    ) -> tuple[str, tuple[GuardrailFinding, ...]]:
        if (
            stage is not GuardrailStage.INPUT
            or policy.prompt_injection_action is GuardrailAction.ALLOW
        ):
            return text, ()

        lowered = text.lower()
        hits = sum(1 for phrase in _PROMPT_INJECTION_PHRASES if phrase in lowered)
        if hits == 0:
            return text, ()

        finding = GuardrailFinding(
            rule_name="prompt_injection",
            category="PROMPT_INJECTION",
            action=policy.prompt_injection_action,
            stage=stage,
            match_count=hits,
        )
        return text, (finding,)


class JsonOutputCheck:
    """Requires output text to be valid JSON when enabled by policy."""

    async def evaluate(
        self,
        text: str,
        policy: GuardrailPolicy,
        stage: GuardrailStage,
    ) -> tuple[str, tuple[GuardrailFinding, ...]]:
        if stage is not GuardrailStage.OUTPUT or not policy.require_json_output:
            return text, ()

        try:
            json.loads(text)
        except json.JSONDecodeError:
            finding = GuardrailFinding(
                rule_name="json_output",
                category="INVALID_JSON",
                action=GuardrailAction.BLOCK,
                stage=stage,
            )
            return text, (finding,)

        return text, ()


def default_guardrail_checks() -> tuple[GuardrailCheck, ...]:
    """Return the standard ordered set of built-in guardrail checks."""

    return (
        InputLengthCheck(),
        PromptInjectionCheck(),
        PiiRedactionCheck(),
        JsonOutputCheck(),
    )


class GuardrailPipeline:
    """Runs ordered provider-independent checks and enforces block decisions."""

    def __init__(
        self,
        checks: Sequence[GuardrailCheck] | None = None,
    ) -> None:
        self._checks: tuple[GuardrailCheck, ...] = (
            tuple(checks) if checks is not None else default_guardrail_checks()
        )

    async def inspect_input(
        self,
        text: str,
        policy: GuardrailPolicy,
    ) -> GuardrailEvaluationResult:
        """Inspect user input before calling any upstream model."""
        return await self._run(text, policy, GuardrailStage.INPUT)

    async def inspect_output(
        self,
        text: str,
        policy: GuardrailPolicy,
    ) -> GuardrailEvaluationResult:
        """Inspect model output before returning it to the client."""
        return await self._run(text, policy, GuardrailStage.OUTPUT)

    async def _run(
        self,
        text: str,
        policy: GuardrailPolicy,
        stage: GuardrailStage,
    ) -> GuardrailEvaluationResult:
        current = text
        findings: list[GuardrailFinding] = []

        for check in self._checks:
            current, check_findings = await check.evaluate(current, policy, stage)
            findings.extend(check_findings)
            if any(
                finding.action is GuardrailAction.BLOCK for finding in check_findings
            ):
                raise GuardrailViolationError(
                    f"Request blocked by {stage.value} guardrail policy.",
                    stage=stage,
                    policy_version=policy.version,
                    findings=tuple(findings),
                )

        return GuardrailEvaluationResult(
            text=current,
            allowed=True,
            stage=stage,
            policy_version=policy.version,
            findings=tuple(findings),
        )
