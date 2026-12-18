"""
fhir_integration/unit_converter.py

Deterministic UCUM unit converter normalizing SI and US conventional units
into the canonical US conventional units expected by `PatientClinicalSchema`
and `config/clinical_thresholds.yaml`.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Dict, Optional, Tuple

import yaml


DEFAULT_TERMINOLOGY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config",
    "terminology_mappings.yaml",
)


class UnsupportedUnitError(ValueError):
    """Raised when an inbound FHIR Observation uses an unknown or incompatible UCUM unit."""


@lru_cache(maxsize=4)
def load_terminology_mappings(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Loads LOINC, SNOMED CT, RxNorm, and UCUM conversion tables from YAML."""
    path = config_path or DEFAULT_TERMINOLOGY_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Terminology mappings configuration not found at: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML structure in terminology mappings file: {path}")
    return data


def _normalize_ucum_string(raw_unit: Optional[str]) -> str:
    if raw_unit is None:
        return ""
    u = str(raw_unit).strip()
    # Normalize micro symbols (µ U+00B5 and μ U+03BC) to ASCII 'u'
    u = u.replace("\u00b5", "u").replace("\u03bc", "u")
    # Remove spaces around slashes or parentheses
    u = u.replace(" ", "")
    return u.lower()


def convert_to_canonical_unit(
    analyte_key: str,
    value: float,
    ucum_unit: Optional[str],
    mappings: Optional[Dict[str, Any]] = None,
) -> Tuple[float, str]:
    """
    Converts `value` in `ucum_unit` to the canonical US unit for `analyte_key`.
    Returns `(converted_value, canonical_unit)`.
    Raises `UnsupportedUnitError` if `analyte_key` or `ucum_unit` is unsupported.
    """
    cfg = mappings or load_terminology_mappings()
    ucum_cfg = cfg.get("ucum_conversions", {})
    if analyte_key not in ucum_cfg:
        raise UnsupportedUnitError(f"No UCUM conversion specification defined for analyte '{analyte_key}'.")

    spec = ucum_cfg[analyte_key]
    canonical_unit = spec["canonical_unit"]
    factors: Dict[str, float] = {str(k).lower(): float(v) for k, v in spec["factors"].items()}

    norm_unit = _normalize_ucum_string(ucum_unit)
    if norm_unit not in factors:
        raise UnsupportedUnitError(
            f"Unsupported UCUM unit '{ucum_unit}' for analyte '{analyte_key}'. "
            f"Accepted units: {sorted(factors.keys())}"
        )

    converted = round(float(value) * factors[norm_unit], 4)
    return converted, canonical_unit
