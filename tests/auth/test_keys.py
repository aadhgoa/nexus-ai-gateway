import pytest

from app.auth.keys import (
    generate_api_key,
    hash_api_key,
    parse_api_key_prefix,
    verify_api_key,
)

TEST_PEPPER = "p" * 32
OTHER_PEPPER = "q" * 32


def test_generate_api_key_returns_valid_bundle_and_hides_secret_in_repr() -> None:
    generated = generate_api_key(pepper=TEST_PEPPER)

    assert generated.plaintext_key.startswith(f"{generated.key_prefix}_")
    assert parse_api_key_prefix(generated.plaintext_key) == generated.key_prefix
    assert len(generated.key_hash) == 64
    assert generated.plaintext_key not in repr(generated)
    assert generated.plaintext_key not in str(generated)
    assert generated.key_prefix in repr(generated)


def test_generate_api_key_produces_unique_keys() -> None:
    first = generate_api_key(pepper=TEST_PEPPER)
    second = generate_api_key(pepper=TEST_PEPPER)

    assert first.plaintext_key != second.plaintext_key
    assert first.key_hash != second.key_hash


def test_parse_api_key_prefix_allows_underscores_in_secret() -> None:
    key = "nxg_0123abcd_part1_part2_part3"
    assert parse_api_key_prefix(key) == "nxg_0123abcd"


@pytest.mark.parametrize(
    "invalid_key",
    [
        "",
        "   ",
        " nxg_0123abcd_secret",
        "nxg_0123abcd_secret ",
        "sk_0123abcd_secret",
        "nxg_0123abc_secret",
        "nxg_0123ABCD_secret",
        "nxg_zzzzzzzz_secret",
        "nxg_0123abcd_",
        "nxg_0123abcd",
    ],
)
def test_parse_api_key_prefix_rejects_malformed_keys(invalid_key: str) -> None:
    assert parse_api_key_prefix(invalid_key) is None


def test_hash_api_key_is_deterministic_and_pepper_sensitive() -> None:
    generated = generate_api_key(pepper=TEST_PEPPER)

    first = hash_api_key(generated.plaintext_key, pepper=TEST_PEPPER)
    second = hash_api_key(generated.plaintext_key, pepper=TEST_PEPPER)
    different_pepper = hash_api_key(generated.plaintext_key, pepper=OTHER_PEPPER)

    assert first == second == generated.key_hash
    assert different_pepper != first


def test_verify_api_key_accepts_valid_and_rejects_invalid_or_wrong_pepper() -> None:
    generated = generate_api_key(pepper=TEST_PEPPER)

    assert (
        verify_api_key(
            generated.plaintext_key,
            generated.key_hash,
            pepper=TEST_PEPPER,
        )
        is True
    )
    assert (
        verify_api_key(
            f"{generated.plaintext_key}x",
            generated.key_hash,
            pepper=TEST_PEPPER,
        )
        is False
    )
    assert (
        verify_api_key(
            generated.plaintext_key,
            generated.key_hash,
            pepper=OTHER_PEPPER,
        )
        is False
    )
    assert (
        verify_api_key(
            "not-a-valid-key",
            generated.key_hash,
            pepper=TEST_PEPPER,
        )
        is False
    )
    assert (
        verify_api_key(
            generated.plaintext_key,
            "",
            pepper=TEST_PEPPER,
        )
        is False
    )


@pytest.mark.parametrize("short_pepper", ["", "too-short", "x" * 31])
def test_rejects_weak_pepper(short_pepper: str) -> None:
    with pytest.raises(ValueError, match="at least 32 characters"):
        generate_api_key(pepper=short_pepper)

    with pytest.raises(ValueError, match="at least 32 characters"):
        hash_api_key("nxg_0123abcd_secret", pepper=short_pepper)

    with pytest.raises(ValueError, match="at least 32 characters"):
        verify_api_key("nxg_0123abcd_secret", "a" * 64, pepper=short_pepper)
