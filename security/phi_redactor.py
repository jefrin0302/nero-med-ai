"""
security/phi_redactor.py

PHI Redaction Logging Filter & String Sanitizer.
Strips SSNs, MRNs / Patient IDs, emails, phone numbers, dates of birth,
and labeled patient names from application logs and outbound RAG telemetry.
"""

from __future__ import annotations

import logging
import re
from typing import Any, List, Tuple


_REDACTION_PATTERNS: List[Tuple[re.Pattern, str]] = [
    # SSN (XXX-XX-XXXX)
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED-SSN]"),
    # Labeled MRN or internal NEUROMED IDs
    (re.compile(r"\b(?:MRN|Medical\s+Record(?:\s+(?:Number|No|#))?|Patient\s+ID)\s*[:=#-]?\s*[A-Za-z0-9_-]{3,}\b", re.IGNORECASE), "[REDACTED-MRN]"),
    (re.compile(r"\bNEUROMED\d{3,}\b", re.IGNORECASE), "[REDACTED-MRN]"),
    # Email addresses
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED-EMAIL]"),
    # US/International Phone Numbers (avoid matching short decimal lab numbers)
    (re.compile(r"(?:\+?1[-.\s]?)?\(?\b\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"), "[REDACTED-PHONE]"),
    # Labeled Dates of Birth
    (re.compile(r"\b(?:DOB|Date\s+of\s+Birth|Birth\s*Date)\s*[:=#-]?\s*(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b", re.IGNORECASE), "[REDACTED-DOB]"),
    # Labeled Patient Names
    (re.compile(r"\b(?:patient[_\s]?name)\s*[:=]\s*['\"]?([A-Za-z][A-Za-z .'-]{1,60})['\"]?", re.IGNORECASE), "patient_name=[REDACTED-NAME]"),
]


def redact_phi_text(text: Any) -> Any:
    """Redacts HIPAA identifiers from a string while preserving non-string values."""
    if text is None or not isinstance(text, str):
        return text
    sanitized = text
    for pattern, replacement in _REDACTION_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


class PHIRedactionFilter(logging.Filter):
    """Python logging.Filter that scrubs PHI from log messages and format arguments."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_phi_text(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: (redact_phi_text(v) if isinstance(v, str) else v)
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    redact_phi_text(a) if isinstance(a, str) else a
                    for a in record.args
                )
        return True


def install_phi_redaction_filter(logger_obj: logging.Logger | None = None) -> PHIRedactionFilter:
    """Installs a PHIRedactionFilter idempotently on the target or root logger."""
    target = logger_obj or logging.getLogger()
    for flt in target.filters:
        if isinstance(flt, PHIRedactionFilter):
            return flt
    new_filter = PHIRedactionFilter()
    target.addFilter(new_filter)
    return new_filter
