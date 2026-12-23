class RoutingError(Exception):
    """Base error for model-routing failures."""


class RoutingPolicyError(RoutingError):
    """Raised when a routing request violates an API key's routing policy."""


class ModelNotFoundError(RoutingError):
    """Raised when an explicitly requested model is not registered."""


class NoEligibleModelError(RoutingError):
    """Raised when no permitted model satisfies request requirements."""
