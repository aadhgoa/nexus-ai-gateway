class AuthenticationError(Exception):
    """Raised when an API key cannot be authenticated.

    Callers should map every authentication failure to a uniform HTTP 401
    response so key status (missing, revoked, expired) is never leaked.
    """
