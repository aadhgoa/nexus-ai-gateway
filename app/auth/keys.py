import hashlib
import hmac
import secrets
import string

from pydantic import BaseModel, ConfigDict, Field

API_KEY_SCHEME_PREFIX = "nxg"
PUBLIC_ID_BYTES = 4  # 8 lowercase hex characters
SECRET_BYTES = 32  # 256 bits of CSPRNG entropy
MIN_PEPPER_LENGTH = 32

_HEX_CHARS = frozenset(string.hexdigits.lower())


class GeneratedApiKey(BaseModel):
    """Newly issued API key bundle returned once at creation time."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    plaintext_key: str = Field(repr=False)
    key_prefix: str
    key_hash: str


def _validate_pepper(pepper: str) -> bytes:
    if len(pepper) < MIN_PEPPER_LENGTH:
        raise ValueError(
            f"API key pepper must be at least {MIN_PEPPER_LENGTH} characters long."
        )
    return pepper.encode("utf-8")


def parse_api_key_prefix(raw_key: str) -> str | None:
    """Return the public ``nxg_<8-hex>`` prefix if format is valid, else ``None``."""

    if not raw_key or raw_key != raw_key.strip():
        return None

    # Use maxsplit=2 because token_urlsafe secrets can contain underscores.
    parts = raw_key.split("_", maxsplit=2)
    if len(parts) != 3:
        return None

    scheme, public_id, secret = parts
    if scheme != API_KEY_SCHEME_PREFIX:
        return None
    if len(public_id) != PUBLIC_ID_BYTES * 2:
        return None
    if not all(char in _HEX_CHARS for char in public_id):
        return None
    if not secret:
        return None

    return f"{API_KEY_SCHEME_PREFIX}_{public_id}"


def hash_api_key(raw_key: str, *, pepper: str) -> str:
    """Compute the keyed HMAC-SHA256 hex digest of an API key."""

    pepper_bytes = _validate_pepper(pepper)
    if not raw_key or raw_key != raw_key.strip():
        raise ValueError("API key must not be empty or padded with whitespace.")

    return hmac.new(
        pepper_bytes,
        raw_key.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def generate_api_key(*, pepper: str) -> GeneratedApiKey:
    """Generate a new high-entropy API key and its HMAC-SHA256 digest."""

    _validate_pepper(pepper)

    public_id = secrets.token_hex(PUBLIC_ID_BYTES)
    secret = secrets.token_urlsafe(SECRET_BYTES)
    key_prefix = f"{API_KEY_SCHEME_PREFIX}_{public_id}"
    plaintext_key = f"{key_prefix}_{secret}"
    key_hash = hash_api_key(plaintext_key, pepper=pepper)

    return GeneratedApiKey(
        plaintext_key=plaintext_key,
        key_prefix=key_prefix,
        key_hash=key_hash,
    )


def verify_api_key(raw_key: str, expected_hash: str, *, pepper: str) -> bool:
    """Verify an API key against its stored HMAC-SHA256 digest in constant time."""

    pepper_bytes = _validate_pepper(pepper)
    if parse_api_key_prefix(raw_key) is None or not expected_hash:
        return False

    candidate = hmac.new(
        pepper_bytes,
        raw_key.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(candidate, expected_hash)
