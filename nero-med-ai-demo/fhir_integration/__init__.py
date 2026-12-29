"""
fhir_integration

Phase 4 (US Healthcare Integration) package for NeuroMed AI:
- UCUM unit conversion (`unit_converter.py`)
- Bidirectional USCDI v3 / HL7 FHIR R4 Bundle mapper (`fhir_r4_mapper.py`)
- HL7 CDS Hooks 2.0 & SMART on FHIR handlers (`cds_hooks.py`)
"""

from fhir_integration.unit_converter import (
    UnsupportedUnitError,
    convert_to_canonical_unit,
    load_terminology_mappings,
)
from fhir_integration.fhir_r4_mapper import (
    build_fhir_risk_assessment,
    fhir_bundle_to_patient_schema,
)
from fhir_integration.cds_hooks import (
    get_cds_services_discovery,
    get_smart_configuration,
    handle_order_select_hook,
    handle_patient_view_hook,
)

__all__ = [
    "UnsupportedUnitError",
    "convert_to_canonical_unit",
    "load_terminology_mappings",
    "fhir_bundle_to_patient_schema",
    "build_fhir_risk_assessment",
    "get_cds_services_discovery",
    "get_smart_configuration",
    "handle_patient_view_hook",
    "handle_order_select_hook",
]
