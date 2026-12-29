"""
security/phi_encryption.py

Field-level AES-256-GCM authenticated encryption/decryption for patient PII/PHI
(`patient_name`, `mrn`, `dob`) and deterministic HMAC-SHA256 blind indexing for
encrypted MRN equality lookups.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
from typing import Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_CIPHER_PREFIX = "enc:v1:"
_NONCE_SIZE = 12


def _is_production_env() -> bool:
    return (
        os.environ.get("FLASK_ENV", "").strip().lower() == "production"
        or os.environ.get("ENV", "").strip().lower() == "production"
    )


def _decode_or_derive_key(raw_env: str, purpose: str) -> bytes:
    raw = (raw_env or "").strip()
    if raw:
        # Try 64-char hex (32 bytes)
        if len(raw) == 64:
            try:
                return bytes.fromhex(raw)
            except ValueError:
                pass
        # Try URL-safe/standard base64
        try:
            decoded = base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))
            if len(decoded) == 32:
                return decoded
        except Exception:
            pass
        # Derive deterministic 32-byte key from non-empty secret string
        return hashlib.sha256(f"{purpose}:{raw}".encode("utf-8")).digest()

    if _is_production_env():
        raise RuntimeError(
            f"Production security error: {purpose} key environment variable must be configured."
        )

    # Safe deterministic fallback key derivation for local dev/test environments only
    seed = os.environ.get("FLASK_SECRET_KEY", "neuromed-ai-dev-phi-fallback-key")
    return hashlib.pbkdf2_hmac(
        "sha256",
        seed.encode("utf-8"),
        f"neuromed-{purpose}-salt".encode("utf-8"),
        100_000,
        dklen=32,
    )


def get_phi_encryption_key() -> bytes:
    return _decode_or_derive_key(os.environ.get("NEUROMED_PHI_KEY", ""), "phi-aes-gcm")


def get_hmac_blind_index_key() -> bytes:
    return _decode_or_derive_key(os.environ.get("NEUROMED_HMAC_KEY", ""), "phi-hmac-idx")


def encrypt_phi(plaintext: Optional[str], key: Optional[bytes] = None) -> Optional[str]:
    """
    Encrypts a string value with AES-256-GCM.
    Returns None for None inputs; idempotent if already prefixed with `enc:v1:`.
    """
    if plaintext is None:
        return None
    s = str(plaintext)
    if s.startswith(_CIPHER_PREFIX):
        return s
    aes_key = key if key is not None else get_phi_encryption_key()
    if len(aes_key) != 32:
        raise ValueError("AES-256-GCM key must be exactly 32 bytes.")
    nonce = os.urandom(_NONCE_SIZE)
    ct = AESGCM(aes_key).encrypt(nonce, s.encode("utf-8"), None)
    token = base64.urlsafe_b64encode(nonce + ct).decode("ascii")
    return f"{_CIPHER_PREFIX}{token}"


def decrypt_phi(ciphertext: Optional[str], key: Optional[bytes] = None) -> Optional[str]:
    """
    Decrypts an `enc:v1:` AES-256-GCM string.
    Returns None for None inputs; returns non-prefixed legacy strings unchanged.
    """
    if ciphertext is None:
        return None
    s = str(ciphertext)
    if not s.startswith(_CIPHER_PREFIX):
        return s
    aes_key = key if key is not None else get_phi_encryption_key()
    if len(aes_key) != 32:
        raise ValueError("AES-256-GCM key must be exactly 32 bytes.")
    raw = base64.urlsafe_b64decode(s[len(_CIPHER_PREFIX):].encode("ascii"))
    if len(raw) <= _NONCE_SIZE:
        raise ValueError("Malformed encrypted PHI payload.")
    nonce, ct = raw[:_NONCE_SIZE], raw[_NONCE_SIZE:]
    pt = AESGCM(aes_key).decrypt(nonce, ct, None)
    return pt.decode("utf-8")


def compute_mrn_blind_index(mrn: Optional[str], hmac_key: Optional[bytes] = None) -> Optional[str]:
    """
    Computes deterministic normalized HMAC-SHA256 hex digest for encrypted MRN lookups.
    """
    if mrn is None:
        return None
    normalized = str(mrn).strip().upper()
    if not normalized:
        return None
    key = hmac_key if hmac_key is not None else get_hmac_blind_index_key()
    return hmac.new(key, normalized.encode("utf-8"), hashlib.sha256).hexdigest()
