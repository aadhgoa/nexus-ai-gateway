class BudgetError(Exception):
    """Base error for budget enforcement and reservation failures."""


class BudgetNotFoundError(BudgetError):
    """Raised when a budget account or reservation does not exist."""


class BudgetExceededError(BudgetError):
    """Raised when a reservation would exceed the account's budget limit."""


class InvalidReservationStateError(BudgetError):
    """Raised when a reservation transition is not permitted."""


class IdempotencyConflictError(BudgetError):
    """Raised when an idempotency key is reused with different parameters."""
