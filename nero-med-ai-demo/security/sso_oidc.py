"""
security/sso_oidc.py

Enterprise OIDC / SMART-on-FHIR SSO Provider Handler for NeuroMed AI.
Supports:
- PKCE (`S256`) challenge generation & verification
- RFC 7519 JWT signature & claim verification (`HS256` and `RS256` via `cryptography`)
- Strict MFA enforcement (`amr` claim verification)
- IdP group-to-RBAC role mapping (`admin`, `clinician`, `lab_staff`, `technician`)
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa


class OIDCAuthenticationError(PermissionError):
    """Raised when OIDC ID token, PKCE, MFA, or RBAC group validation fails."""


DEFAULT_GROUP_ROLE_MAP: Dict[str, str] = {
    "neuromed-admins": "admin",
    "chief-doctors": "admin",
    "admin": "admin",
    "neuromed-clinicians": "clinician",
    "hepatology-clinicians": "clinician",
    "neurology-clinicians": "clinician",
    "clinician": "clinician",
    "neuromed-lab": "lab_staff",
    "lab-staff": "lab_staff",
    "lab_staff": "lab_staff",
    "neuromed-technicians": "technician",
    "technician": "technician",
}

MFA_AMR_VALUES = {
    "mfa",
    "otp",
    "totp",
    "hwk",
    "fido",
    "webauthn",
    "swk",
    "sms",
    "rsa",
    "kba",
    "sc",
}

ROLE_PRECEDENCE = ("admin", "clinician", "lab_staff", "technician")


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padded = data + "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def generate_pkce_pair() -> Tuple[str, str]:
    """Generates `(code_verifier, code_challenge)` using RFC 7636 S256."""
    verifier = _b64url_encode(secrets.token_bytes(48))
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = _b64url_encode(digest)
    return verifier, challenge


def verify_pkce_challenge(code_verifier: str, code_challenge: str) -> bool:
    """Verifies a PKCE code_verifier against an S256 code_challenge."""
    if not code_verifier or not code_challenge:
        return False
    expected = _b64url_encode(hashlib.sha256(code_verifier.encode("ascii")).digest())
    return hmac.compare_digest(expected, code_challenge)


def map_idp_groups_to_role(
    groups: Sequence[str],
    group_role_map: Optional[Dict[str, str]] = None,
) -> str:
    """Maps IdP group claims to a canonical NeuroMed AI RBAC role."""
    mapping = {k.lower(): v for k, v in (group_role_map or DEFAULT_GROUP_ROLE_MAP).items()}
    matched_roles = set()
    for g in groups or []:
        role = mapping.get(str(g).strip().lower())
        if role:
            matched_roles.add(role)
    for candidate in ROLE_PRECEDENCE:
        if candidate in matched_roles:
            return candidate
    raise OIDCAuthenticationError("User IdP groups do not map to any authorized NeuroMed AI RBAC role.")


def create_signed_jwt(
    claims: Dict[str, Any],
    signing_key: Union[str, bytes, rsa.RSAPrivateKey],
    algorithm: str = "HS256",
) -> str:
    """Creates a signed JWT (`HS256` or `RS256`) for OIDC flows and testing."""
    header = {"alg": algorithm, "typ": "JWT"}
    h_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64url_encode(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")

    if algorithm == "HS256":
        key_bytes = signing_key.encode("utf-8") if isinstance(signing_key, str) else signing_key
        sig = hmac.new(key_bytes, signing_input, hashlib.sha256).digest()
    elif algorithm == "RS256":
        if isinstance(signing_key, (str, bytes)):
            key_bytes = signing_key.encode("utf-8") if isinstance(signing_key, str) else signing_key
            priv = serialization.load_pem_private_key(key_bytes, password=None)
        else:
            priv = signing_key
        sig = priv.sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
    else:
        raise ValueError(f"Unsupported JWT algorithm: {algorithm}")

    return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}"


def validate_oidc_id_token(
    id_token: str,
    issuer: str,
    audience: str,
    verification_key: Union[str, bytes, rsa.RSAPublicKey],
    algorithms: Sequence[str] = ("HS256", "RS256"),
    require_mfa: bool = True,
    group_role_map: Optional[Dict[str, str]] = None,
    clock_skew_seconds: int = 30,
) -> Dict[str, Any]:
    """
    Validates an OIDC ID token signature, standard claims (`iss`, `aud`, `exp`, `nbf`),
    enforces MFA (`amr` claim), and resolves the user's NeuroMed AI RBAC role.
    """
    if not id_token or not isinstance(id_token, str) or id_token.count(".") != 2:
        raise OIDCAuthenticationError("Malformed OIDC ID token.")

    h_b64, p_b64, s_b64 = id_token.split(".")
    try:
        header = json.loads(_b64url_decode(h_b64))
        claims = json.loads(_b64url_decode(p_b64))
        sig = _b64url_decode(s_b64)
    except Exception as exc:
        raise OIDCAuthenticationError(f"Failed to decode OIDC token: {exc}") from exc

    alg = header.get("alg")
    if alg not in algorithms:
        raise OIDCAuthenticationError(f"Disallowed or unsupported JWT algorithm: {alg}")

    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    if alg == "HS256":
        key_bytes = verification_key.encode("utf-8") if isinstance(verification_key, str) else verification_key
        expected_sig = hmac.new(key_bytes, signing_input, hashlib.sha256).digest()
        if not hmac.compare_digest(sig, expected_sig):
            raise OIDCAuthenticationError("Invalid OIDC token signature (HS256).")
    elif alg == "RS256":
        if isinstance(verification_key, (str, bytes)):
            key_bytes = verification_key.encode("utf-8") if isinstance(verification_key, str) else verification_key
            pub = serialization.load_pem_public_key(key_bytes)
        else:
            pub = verification_key
        try:
            pub.verify(sig, signing_input, padding.PKCS1v15(), hashes.SHA256())
        except InvalidSignature as exc:
            raise OIDCAuthenticationError("Invalid OIDC token signature (RS256).") from exc

    now = time.time()
    if claims.get("iss") != issuer:
        raise OIDCAuthenticationError(f"OIDC issuer mismatch: expected '{issuer}'.")

    aud_claim = claims.get("aud")
    if isinstance(aud_claim, list):
        aud_ok = audience in aud_claim
    else:
        aud_ok = aud_claim == audience
    if not aud_ok:
        raise OIDCAuthenticationError(f"OIDC audience mismatch: expected '{audience}'.")

    exp = claims.get("exp")
    if exp is None or float(exp) + clock_skew_seconds < now:
        raise OIDCAuthenticationError("OIDC ID token has expired.")

    nbf = claims.get("nbf")
    if nbf is not None and float(nbf) - clock_skew_seconds > now:
        raise OIDCAuthenticationError("OIDC ID token is not yet valid.")

    # Strict MFA enforcement via `amr` claim
    amr_raw = claims.get("amr") or []
    if not isinstance(amr_raw, list):
        amr_raw = [amr_raw]
    amr_norm = {str(x).strip().lower() for x in amr_raw}
    if require_mfa and not (amr_norm & MFA_AMR_VALUES):
        raise OIDCAuthenticationError(
            "MFA verification failed: OIDC token 'amr' claim lacks a recognized multi-factor authentication method."
        )

    groups = claims.get("groups") or claims.get("roles") or []
    if isinstance(groups, str):
        groups = [groups]
    role = map_idp_groups_to_role(groups, group_role_map=group_role_map)

    return {
        "sub": claims.get("sub"),
        "email": claims.get("email"),
        "username": claims.get("preferred_username") or claims.get("email") or claims.get("sub"),
        "full_name": claims.get("name") or claims.get("preferred_username") or claims.get("sub"),
        "role": role,
        "groups": list(groups),
        "amr": list(amr_norm),
    }
