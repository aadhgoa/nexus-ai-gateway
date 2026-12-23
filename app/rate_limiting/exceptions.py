class RateLimiterCapacityError(Exception):
    """Raised when the in-memory rate limiter cannot admit a new key."""
