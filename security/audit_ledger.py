"""
security/audit_ledger.py

Tamper-Evident SHA-256 Hash-Chained Audit Ledger for NeuroMed AI.
Computes chained hashes (`prev_hash` + row fields -> `entry_hash`) and verifies
end-to-end chain integrity across `audit_logs` in SQLite.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Any, Dict, Optional


GENESIS_HASH = "0" * 64


def compute_audit_entry_hash(
    prev_hash: Optional[str],
    user_id: Optional[int],
    username: Optional[str],
    action: str,
    resource_id: Optional[str],
    ip_address: Optional[str],
    status: str,
    details: Optional[str],
    created_at: str,
) -> str:
    """Computes deterministic SHA-256 hash linking an audit record to `prev_hash`."""
    canonical = json.dumps(
        {
            "prev_hash": prev_hash or GENESIS_HASH,
            "user_id": user_id,
            "username": username,
            "action": action,
            "resource_id": resource_id,
            "ip_address": ip_address,
            "status": status,
            "details": details,
            "created_at": created_at,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_audit_chain(db_path: str) -> Dict[str, Any]:
    """
    Verifies the integrity of the SHA-256 hash chain in `audit_logs`.
    Returns `{"valid": bool, "checked_entries": int, "broken_log_id": Optional[int], "reason": Optional[str]}`.
    """
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(audit_logs);")
        cols = {row[1] for row in cursor.fetchall()}
        if "prev_hash" not in cols or "entry_hash" not in cols:
            return {
                "valid": False,
                "checked_entries": 0,
                "broken_log_id": None,
                "reason": "audit_logs schema is missing prev_hash / entry_hash columns.",
            }

        cursor.execute(
            """
            SELECT log_id, user_id, username, action, resource_id, ip_address,
                   status, details, created_at, prev_hash, entry_hash
            FROM audit_logs
            ORDER BY log_id ASC;
            """
        )
        rows = cursor.fetchall()
        expected_prev = GENESIS_HASH
        checked = 0

        for row in rows:
            log_id = row["log_id"]
            if row["prev_hash"] != expected_prev:
                return {
                    "valid": False,
                    "checked_entries": checked,
                    "broken_log_id": log_id,
                    "reason": f"Chain break at log_id={log_id}: prev_hash mismatch.",
                }
            recomputed = compute_audit_entry_hash(
                prev_hash=row["prev_hash"],
                user_id=row["user_id"],
                username=row["username"],
                action=row["action"],
                resource_id=row["resource_id"],
                ip_address=row["ip_address"],
                status=row["status"],
                details=row["details"],
                created_at=row["created_at"],
            )
            if row["entry_hash"] != recomputed:
                return {
                    "valid": False,
                    "checked_entries": checked,
                    "broken_log_id": log_id,
                    "reason": f"Tampered payload at log_id={log_id}: entry_hash mismatch.",
                }
            expected_prev = row["entry_hash"]
            checked += 1

        return {
            "valid": True,
            "checked_entries": checked,
            "broken_log_id": None,
            "reason": None,
        }
    finally:
        conn.close()
