from app.guardrails.schemas import GuardrailFinding, GuardrailStage


class GuardrailViolationError(Exception):
    """Raised when a guardrail blocks input or output content.

    Stores only safe finding metadata — never raw prompts, PII, or secrets.
    """

    def __init__(
        self,
        message: str,
        *,
        stage: GuardrailStage,
        policy_version: int,
        findings: tuple[GuardrailFinding, ...],
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.policy_version = policy_version
        self.findings = findings
