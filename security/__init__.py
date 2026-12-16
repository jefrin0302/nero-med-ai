"""
security

Phase 5 (Enterprise Security & Compliance) hardening package for NeuroMed AI:
- Field-level AES-256-GCM PHI encryption & HMAC-SHA256 blind indexing (`phi_encryption.py`)
- PHI log redaction filter & Safe Harbor scrubber (`phi_redactor.py`)
- Enterprise OIDC / SMART SSO with PKCE & strict MFA (`sso_oidc.py`)
- Tamper-evident SHA-256 hash-chained audit ledger (`audit_ledger.py`)
"""

from security.phi_encryption import (
    compute_mrn_blind_index,
    decrypt_phi,
    encrypt_phi,
)
from security.phi_redactor import (
    PHIRedactionFilter,
    install_phi_redaction_filter,
    redact_phi_text,
)
from security.sso_oidc import (
    OIDCAuthenticationError,
    create_signed_jwt,
    generate_pkce_pair,
    map_idp_groups_to_role,
    validate_oidc_id_token,
    verify_pkce_challenge,
)
from security.audit_ledger import (
    GENESIS_HASH,
    compute_audit_entry_hash,
    verify_audit_chain,
)

__all__ = [
    "encrypt_phi",
    "decrypt_phi",
    "compute_mrn_blind_index",
    "redact_phi_text",
    "PHIRedactionFilter",
    "install_phi_redaction_filter",
    "OIDCAuthenticationError",
    "generate_pkce_pair",
    "verify_pkce_challenge",
    "map_idp_groups_to_role",
    "create_signed_jwt",
    "validate_oidc_id_token",
    "GENESIS_HASH",
    "compute_audit_entry_hash",
    "verify_audit_chain",
]
