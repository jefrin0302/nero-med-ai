"""
database.py

Patient Database & Assessment History Layer for NeuroMed AI.
Provides:
1. Normalized SQLite persistence for patient demographics and assessment history.
2. Thread-safe, concurrency-guarded sequential Patient ID generation (e.g. NEUROMED001, NEUROMED002).
3. Preservation of all 23 clinical inputs in their exact canonical definitions.
4. Strict preservation of missing values as None (SQL NULL) without zero-fabrication.
5. Foreign key constraint enforcement (PRAGMA foreign_keys = ON) and transaction rollbacks on failure.
6. Reusable for both production runtime and isolated test environments via configurable db_path.
"""

import os
import sqlite3
import json
import re
import csv
import io
import logging
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timezone
from contextlib import contextmanager

from werkzeug.security import generate_password_hash, check_password_hash

from clinical_schema import load_clinical_thresholds
from security.audit_ledger import GENESIS_HASH, compute_audit_entry_hash, verify_audit_chain
from security.phi_redactor import redact_phi_text

logger = logging.getLogger("wilson_database")

DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wilson_records.db")

# Canonical mapping of the exact 23 clinical features to assessment table columns
FEATURE_TO_COL_MAP = {
    "Age": "age",
    "Sex": "sex",
    "Ceruloplasmin Level": "ceruloplasmin_level",
    "Copper in Blood Serum": "copper_blood_serum",
    "Free Copper in Blood Serum": "free_copper_blood_serum",
    "Copper in Urine": "copper_urine",
    "ALT": "alt",
    "AST": "ast",
    "Total Bilirubin": "total_bilirubin",
    "Albumin": "albumin",
    "Alkaline Phosphatase (ALP)": "alkaline_phosphatase_alp",
    "Prothrombin Time / INR": "prothrombin_time_inr",
    "Gamma-Glutamyl Transferase (GGT)": "gamma_glutamyl_transferase_ggt",
    "Kayser-Fleischer Rings": "kayser_fleischer_rings",
    "Neurological Symptoms Score": "neurological_symptoms_score",
    "Psychiatric Symptoms": "psychiatric_symptoms",
    "Cognitive Function Score": "cognitive_function_score",
    "Family History": "family_history",
    "ATB7B Gene Mutation": "atb7b_gene_mutation",
    "Region": "region",
    "Socioeconomic Status": "socioeconomic_status",
    "Alcohol Use": "alcohol_use",
    "BMI": "bmi"
}

COL_TO_FEATURE_MAP = {v: k for k, v in FEATURE_TO_COL_MAP.items()}

def _build_biomarker_specs_from_config() -> List[Tuple[str, str, str, str, bool]]:
    """Builds canonical BIOMARKER_SPECS from externalized config/clinical_thresholds.yaml."""
    ranges = load_clinical_thresholds()["reference_ranges"]
    return [
        (
            "Ceruloplasmin Level",
            "ceruloplasmin_level",
            "mg/dL",
            f"{ranges['ceruloplasmin']['normal_min']} – {ranges['ceruloplasmin']['normal_max']}",
            False,
        ),
        (
            "Copper in Urine (24h)",
            "copper_urine",
            "µg/24h",
            f"< {ranges['urinary_copper_24h']['normal_lt']}",
            True,
        ),
        (
            "Free Copper in Serum",
            "free_copper_blood_serum",
            "µg/dL",
            f"{ranges['free_serum_copper']['normal_min']} – {ranges['free_serum_copper']['normal_max']}",
            True,
        ),
        (
            "Copper in Blood Serum",
            "copper_blood_serum",
            "µg/dL",
            f"{ranges['total_serum_copper']['normal_min']} – {ranges['total_serum_copper']['normal_max']}",
            True,
        ),
        (
            "ALT (SGPT)",
            "alt",
            "U/L",
            f"{ranges['alt']['normal_min']} – {ranges['alt']['normal_max']}",
            True,
        ),
        (
            "AST (SGOT)",
            "ast",
            "U/L",
            f"{ranges['ast']['normal_min']} – {ranges['ast']['normal_max']}",
            True,
        ),
        (
            "Total Bilirubin",
            "total_bilirubin",
            "mg/dL",
            f"{ranges['total_bilirubin']['normal_min']} – {ranges['total_bilirubin']['normal_max']}",
            True,
        ),
        (
            "Serum Albumin",
            "albumin",
            "g/dL",
            f"{ranges['albumin']['normal_min']} – {ranges['albumin']['normal_max']}",
            False,
        ),
        (
            "Alkaline Phosphatase (ALP)",
            "alkaline_phosphatase_alp",
            "U/L",
            f"{ranges['alkaline_phosphatase_alp']['normal_min']} – {ranges['alkaline_phosphatase_alp']['normal_max']}",
            True,
        ),
        (
            "Prothrombin Time (INR)",
            "prothrombin_time_inr",
            "Ratio",
            f"{ranges['prothrombin_time_inr']['normal_min']} – {ranges['prothrombin_time_inr']['normal_max']}",
            True,
        ),
        (
            "GGT",
            "gamma_glutamyl_transferase_ggt",
            "U/L",
            f"{ranges['gamma_glutamyl_transferase_ggt']['normal_min']} – {ranges['gamma_glutamyl_transferase_ggt']['normal_max']}",
            True,
        ),
        (
            "Neurological Score",
            "neurological_symptoms_score",
            f"Score ({int(ranges['neurological_symptoms_score']['scale_min'])}-{int(ranges['neurological_symptoms_score']['scale_max'])})",
            "0 (Normal)",
            True,
        ),
        (
            "Cognitive Score",
            "cognitive_function_score",
            f"Score ({int(ranges['cognitive_function_score']['scale_min'])}-{int(ranges['cognitive_function_score']['scale_max'])})",
            f"{int(ranges['cognitive_function_score']['scale_min'])} – {int(ranges['cognitive_function_score']['scale_max'])}",
            False,
        ),
    ]


# Canonical biomarker specifications for clinical reporting, longitudinal tracking, and delta calculations
BIOMARKER_SPECS = _build_biomarker_specs_from_config()


def build_parameters_dict(inputs: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Generates structured key-value parameter metadata dictionary for report persistence."""
    params = {}
    if not isinstance(inputs, dict):
        return params
    for label, col, unit, ref_range, lower_is_better in BIOMARKER_SPECS:
        canonical_name = COL_TO_FEATURE_MAP.get(col, label)
        val = inputs.get(col) if col in inputs else inputs.get(canonical_name)
        if val is None:
            val = inputs.get(label)
        try:
            num_val = float(val) if val is not None and str(val).strip() != "" else None
        except (ValueError, TypeError):
            num_val = None
        params[col] = {
            "label": label,
            "column": col,
            "value": num_val if num_val is not None else val,
            "unit": unit,
            "reference_range": ref_range,
            "lower_is_better": lower_is_better
        }
    return params


def get_db_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """
    Creates and returns a connection to the SQLite database.
    Always enforces PRAGMA foreign_keys = ON and enables dictionary-like Row access.
    """
    target_path = db_path or DEFAULT_DB_PATH
    conn = sqlite3.connect(target_path, timeout=30.0)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def open_db(db_path: Optional[str] = None):
    """Context manager that guarantees the SQLite connection is closed upon exit."""
    conn = get_db_connection(db_path)
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: Optional[str] = None) -> None:
    """
    Initializes the database schema if tables do not exist.
    Creates patients and assessments tables along with performance indexes.
    """
    target_path = db_path or DEFAULT_DB_PATH
    db_dir = os.path.dirname(os.path.abspath(target_path))
    if db_dir and not os.path.exists(db_dir):
        os.makedirs(db_dir, exist_ok=True)

    with open_db(target_path) as conn:
        cursor = conn.cursor()

        # 1. Patients Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS patients (
                patient_id TEXT PRIMARY KEY,
                patient_name TEXT NOT NULL,
                age REAL,
                sex TEXT,
                region TEXT,
                ses TEXT,
                bmi REAL,
                alcohol_use TEXT,
                patient_name_enc TEXT,
                mrn_enc TEXT,
                mrn_blind_idx TEXT,
                dob_enc TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        cursor.execute("PRAGMA table_info(patients);")
        pat_cols = {row[1] for row in cursor.fetchall()}
        for col_def in (
            ("patient_name_enc", "TEXT"),
            ("mrn_enc", "TEXT"),
            ("mrn_blind_idx", "TEXT"),
            ("dob_enc", "TEXT"),
        ):
            if pat_cols and col_def[0] not in pat_cols:
                cursor.execute(f"ALTER TABLE patients ADD COLUMN {col_def[0]} {col_def[1]};")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_patients_mrn_blind_idx ON patients(mrn_blind_idx);")

        # 2. Assessments Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS assessments (
                assessment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                
                -- Exact 23 Clinical Input Parameters
                age REAL,
                sex TEXT,
                ceruloplasmin_level REAL,
                copper_blood_serum REAL,
                free_copper_blood_serum REAL,
                copper_urine REAL,
                alt REAL,
                ast REAL,
                total_bilirubin REAL,
                albumin REAL,
                alkaline_phosphatase_alp REAL,
                prothrombin_time_inr REAL,
                gamma_glutamyl_transferase_ggt REAL,
                kayser_fleischer_rings INTEGER,
                neurological_symptoms_score REAL,
                psychiatric_symptoms INTEGER,
                cognitive_function_score REAL,
                family_history INTEGER,
                atb7b_gene_mutation INTEGER,
                region TEXT,
                socioeconomic_status TEXT,
                alcohol_use TEXT,
                bmi REAL,
                
                -- Model Prediction and Clinical Evaluation Outputs
                prediction_text TEXT,
                prediction_label INTEGER,
                probability REAL,
                bilstm_prob REAL,
                svm_prob REAL,
                logreg_prob REAL,
                leipzig_score INTEGER,
                shap_waterfall_path TEXT,
                model_version TEXT DEFAULT 'v2.0.0-calibrated',
                test_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                test_type TEXT DEFAULT 'Clinical Diagnostic Assessment',
                parameters_json TEXT,
                
                -- Structured Inputs Snapshot (JSON)
                inputs_json TEXT,
                
                FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
            );
        """)

        # Schema migration check: ensure model_version and rf_prob columns exist on existing assessments tables
        cursor.execute("PRAGMA table_info(assessments);")
        existing_cols = [row[1] for row in cursor.fetchall()]
        if existing_cols and "model_version" not in existing_cols:
            cursor.execute("ALTER TABLE assessments ADD COLUMN model_version TEXT DEFAULT 'v1.0.0';")
        if existing_cols and "rf_prob" not in existing_cols:
            cursor.execute("ALTER TABLE assessments ADD COLUMN rf_prob REAL;")
        if existing_cols and "xgb_prob" not in existing_cols:
            cursor.execute("ALTER TABLE assessments ADD COLUMN xgb_prob REAL;")
        if existing_cols and "test_date" not in existing_cols:
            cursor.execute("ALTER TABLE assessments ADD COLUMN test_date TIMESTAMP;")
        if existing_cols and "test_type" not in existing_cols:
            cursor.execute("ALTER TABLE assessments ADD COLUMN test_type TEXT DEFAULT 'Clinical Diagnostic Assessment';")
        if existing_cols and "parameters_json" not in existing_cols:
            cursor.execute("ALTER TABLE assessments ADD COLUMN parameters_json TEXT;")

        # Indexes for fast querying
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_assessments_patient_id ON assessments(patient_id);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_assessments_created_at ON assessments(created_at);")

        # 3. Users Table (RBAC Authentication)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                full_name TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('admin', 'clinician', 'lab_staff', 'technician')),
                is_active INTEGER NOT NULL DEFAULT 1,
                must_change_password INTEGER NOT NULL DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_users_username ON users(username);")

        # Schema migration check: ensure users table supports 'technician' role
        cursor.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='users';")
        user_sql_row = cursor.fetchone()
        if user_sql_row and user_sql_row[0] and "'technician'" not in user_sql_row[0]:
            cursor.execute("""
                CREATE TABLE users_migrated (
                    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    full_name TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('admin', 'clinician', 'lab_staff', 'technician')),
                    is_active INTEGER NOT NULL DEFAULT 1,
                    must_change_password INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cursor.execute("INSERT INTO users_migrated SELECT * FROM users;")
            cursor.execute("DROP TABLE users;")
            cursor.execute("ALTER TABLE users_migrated RENAME TO users;")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_users_username ON users(username);")

        # 4. Security Audit Log Table (Tamper-Evident SHA-256 Hash Chain)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS audit_logs (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                username TEXT,
                action TEXT NOT NULL,
                resource_id TEXT,
                ip_address TEXT,
                status TEXT NOT NULL,
                details TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                prev_hash TEXT,
                entry_hash TEXT,
                FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE SET NULL
            );
        """)
        cursor.execute("PRAGMA table_info(audit_logs);")
        audit_cols = {row[1] for row in cursor.fetchall()}
        if audit_cols and "prev_hash" not in audit_cols:
            cursor.execute("ALTER TABLE audit_logs ADD COLUMN prev_hash TEXT;")
        if audit_cols and "entry_hash" not in audit_cols:
            cursor.execute("ALTER TABLE audit_logs ADD COLUMN entry_hash TEXT;")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_audit_created_at ON audit_logs(created_at);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_audit_user_id ON audit_logs(user_id);")

        # 5. RAG Document Governance Table (Chief Doctor Authorization Gatekeeper)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS rag_documents (
                doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL UNIQUE,
                original_filename TEXT NOT NULL,
                title TEXT NOT NULL,
                file_path TEXT NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                file_hash_sha256 TEXT NOT NULL,
                uploaded_by_id INTEGER,
                uploaded_by_name TEXT,
                review_status TEXT NOT NULL DEFAULT 'pending_approval' CHECK(review_status IN ('pending_approval', 'approved', 'rejected')),
                reviewed_by_id INTEGER,
                reviewed_by_name TEXT,
                review_notes TEXT,
                passages_count INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                reviewed_at TIMESTAMP,
                FOREIGN KEY (uploaded_by_id) REFERENCES users(user_id) ON DELETE SET NULL,
                FOREIGN KEY (reviewed_by_id) REFERENCES users(user_id) ON DELETE SET NULL
            );
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_rag_docs_status ON rag_documents(review_status);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_rag_docs_filename ON rag_documents(filename);")

        # 6. Persistent Chat Sessions Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                username TEXT NOT NULL,
                title TEXT NOT NULL,
                patient_id TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
            );
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_chat_sessions_user_id ON chat_sessions(user_id);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_chat_sessions_updated_at ON chat_sessions(updated_at);")

        # 7. Turn-by-Turn Chat Messages Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                citations_json TEXT,
                synthesis_engine TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id) ON DELETE CASCADE
            );
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_chat_messages_session_id ON chat_messages(session_id);")

        # 8. RAG Query Telemetry & Audit Logs Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS rag_query_logs (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                username TEXT,
                session_id TEXT,
                query_text TEXT NOT NULL,
                response_text TEXT NOT NULL,
                synthesis_engine TEXT NOT NULL,
                citation_valid INTEGER NOT NULL DEFAULT 1,
                fallback_reason TEXT,
                retrieved_passages_count INTEGER DEFAULT 0,
                sources_cited_json TEXT,
                latency_ms REAL,
                validation_status TEXT,
                validation_details_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE SET NULL,
                FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id) ON DELETE SET NULL
            );
        """)
        # Idempotent schema migration for pre-existing rag_query_logs tables
        cursor.execute("PRAGMA table_info(rag_query_logs);")
        existing_rag_log_cols = [row[1] for row in cursor.fetchall()]
        if existing_rag_log_cols and "validation_status" not in existing_rag_log_cols:
            cursor.execute("ALTER TABLE rag_query_logs ADD COLUMN validation_status TEXT;")
        if existing_rag_log_cols and "validation_details_json" not in existing_rag_log_cols:
            cursor.execute("ALTER TABLE rag_query_logs ADD COLUMN validation_details_json TEXT;")

        cursor.execute("CREATE INDEX IF NOT EXISTS idx_rag_query_logs_created_at ON rag_query_logs(created_at);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_rag_query_logs_engine ON rag_query_logs(synthesis_engine);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_rag_query_logs_validation_status ON rag_query_logs(validation_status);")

        # 9. Certified Patient Laboratory Reports Table (Lab Staff Workstation)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS lab_reports (
                report_id INTEGER PRIMARY KEY AUTOINCREMENT,
                report_number TEXT NOT NULL UNIQUE,
                patient_id TEXT NOT NULL,
                patient_name TEXT NOT NULL,
                technician_id INTEGER,
                technician_name TEXT,
                sample_type TEXT DEFAULT 'Venous Blood & 24h Urine',
                collection_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                reporting_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                validation_status TEXT DEFAULT 'Certified',
                
                -- Clinical Biomarkers
                age REAL,
                sex TEXT,
                ceruloplasmin_level REAL,
                copper_blood_serum REAL,
                free_copper_blood_serum REAL,
                copper_urine REAL,
                alt REAL,
                ast REAL,
                total_bilirubin REAL,
                albumin REAL,
                alkaline_phosphatase_alp REAL,
                prothrombin_time_inr REAL,
                gamma_glutamyl_transferase_ggt REAL,
                kayser_fleischer_rings INTEGER,
                neurological_symptoms_score REAL,
                psychiatric_symptoms INTEGER,
                cognitive_function_score REAL,
                family_history INTEGER,
                atb7b_gene_mutation INTEGER,
                region TEXT,
                socioeconomic_status TEXT,
                alcohol_use TEXT,
                bmi REAL,
                
                specimen_notes TEXT,
                test_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                test_type TEXT DEFAULT 'Pathology Laboratory Report',
                parameters_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE,
                FOREIGN KEY (technician_id) REFERENCES users(user_id) ON DELETE SET NULL
            );
        """)

        # Schema migration check for lab_reports
        cursor.execute("PRAGMA table_info(lab_reports);")
        existing_lab_cols = [row[1] for row in cursor.fetchall()]
        if existing_lab_cols and "test_date" not in existing_lab_cols:
            cursor.execute("ALTER TABLE lab_reports ADD COLUMN test_date TIMESTAMP;")
        if existing_lab_cols and "test_type" not in existing_lab_cols:
            cursor.execute("ALTER TABLE lab_reports ADD COLUMN test_type TEXT DEFAULT 'Pathology Laboratory Report';")
        if existing_lab_cols and "parameters_json" not in existing_lab_cols:
            cursor.execute("ALTER TABLE lab_reports ADD COLUMN parameters_json TEXT;")

        # Backfill legacy assessments records missing test_date, test_type, or parameters_json
        cursor.execute("""
            SELECT assessment_id, created_at, inputs_json, 
                   ceruloplasmin_level, copper_blood_serum, free_copper_blood_serum, copper_urine,
                   alt, ast, total_bilirubin, albumin, alkaline_phosphatase_alp,
                   prothrombin_time_inr, gamma_glutamyl_transferase_ggt, kayser_fleischer_rings,
                   neurological_symptoms_score, psychiatric_symptoms, cognitive_function_score,
                   family_history, atb7b_gene_mutation, parameters_json, test_date, test_type
            FROM assessments 
            WHERE parameters_json IS NULL OR test_date IS NULL OR test_type IS NULL;
        """)
        legacy_assessments = cursor.fetchall()
        for row in legacy_assessments:
            aid = row["assessment_id"] if isinstance(row, sqlite3.Row) else row[0]
            raw_inputs = row["inputs_json"] if isinstance(row, sqlite3.Row) else row[2]
            p_json_cur = row["parameters_json"] if isinstance(row, sqlite3.Row) else row[20]

            inputs_dict = {}
            if raw_inputs:
                try:
                    inputs_dict = json.loads(raw_inputs) if isinstance(raw_inputs, str) else dict(raw_inputs)
                except Exception:
                    inputs_dict = {}
            if not inputs_dict:
                col_keys = [
                    "ceruloplasmin_level", "copper_blood_serum", "free_copper_blood_serum", "copper_urine",
                    "alt", "ast", "total_bilirubin", "albumin", "alkaline_phosphatase_alp",
                    "prothrombin_time_inr", "gamma_glutamyl_transferase_ggt", "kayser_fleischer_rings",
                    "neurological_symptoms_score", "psychiatric_symptoms", "cognitive_function_score",
                    "family_history", "atb7b_gene_mutation"
                ]
                for k in col_keys:
                    val = row[k] if isinstance(row, sqlite3.Row) else None
                    if val is not None:
                        inputs_dict[k] = val

            new_p_json = p_json_cur
            if not new_p_json:
                p_dict = build_parameters_dict(inputs_dict)
                new_p_json = json.dumps(p_dict, default=str)

            cursor.execute("""
                UPDATE assessments 
                SET test_date = COALESCE(test_date, created_at, CURRENT_TIMESTAMP),
                    test_type = COALESCE(test_type, 'Clinical Diagnostic Assessment'),
                    parameters_json = ?
                WHERE assessment_id = ?;
            """, (new_p_json, aid))

        # Backfill legacy lab_reports records missing test_date, test_type, or parameters_json
        cursor.execute("""
            SELECT report_id, created_at, reporting_date, collection_date,
                   ceruloplasmin_level, copper_blood_serum, free_copper_blood_serum, copper_urine,
                   alt, ast, total_bilirubin, albumin, alkaline_phosphatase_alp,
                   prothrombin_time_inr, gamma_glutamyl_transferase_ggt, kayser_fleischer_rings,
                   neurological_symptoms_score, psychiatric_symptoms, cognitive_function_score,
                   family_history, atb7b_gene_mutation, parameters_json, test_date, test_type
            FROM lab_reports 
            WHERE parameters_json IS NULL OR test_date IS NULL OR test_type IS NULL;
        """)
        legacy_labs = cursor.fetchall()
        for row in legacy_labs:
            rid = row["report_id"] if isinstance(row, sqlite3.Row) else row[0]
            p_json_cur = row["parameters_json"] if isinstance(row, sqlite3.Row) else row[21]
            col_keys = [
                "ceruloplasmin_level", "copper_blood_serum", "free_copper_blood_serum", "copper_urine",
                "alt", "ast", "total_bilirubin", "albumin", "alkaline_phosphatase_alp",
                "prothrombin_time_inr", "gamma_glutamyl_transferase_ggt", "kayser_fleischer_rings",
                "neurological_symptoms_score", "psychiatric_symptoms", "cognitive_function_score",
                "family_history", "atb7b_gene_mutation"
            ]
            inputs_dict = {}
            for k in col_keys:
                val = row[k] if isinstance(row, sqlite3.Row) else None
                if val is not None:
                    inputs_dict[k] = val

            new_p_json = p_json_cur
            if not new_p_json:
                p_dict = build_parameters_dict(inputs_dict)
                new_p_json = json.dumps(p_dict, default=str)

            cursor.execute("""
                UPDATE lab_reports 
                SET test_date = COALESCE(test_date, reporting_date, collection_date, created_at, CURRENT_TIMESTAMP),
                    test_type = COALESCE(test_type, 'Pathology Laboratory Report'),
                    parameters_json = ?
                WHERE report_id = ?;
            """, (new_p_json, rid))

        cursor.execute("CREATE INDEX IF NOT EXISTS idx_lab_reports_patient ON lab_reports(patient_id);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_lab_reports_number ON lab_reports(report_number);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_lab_reports_created ON lab_reports(created_at);")

        conn.commit()
    logger.info("Database initialized successfully at: %s", target_path)


def _compute_next_id_from_cursor(cursor: sqlite3.Cursor, prefix: str = "NEUROMED") -> str:
    """Helper to compute the next sequential formatted ID within an active cursor."""
    cursor.execute("SELECT patient_id FROM patients WHERE patient_id LIKE ?", (f"{prefix}%",))
    rows = cursor.fetchall()
    max_num = 0
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    for r in rows:
        pid = r["patient_id"] if isinstance(r, sqlite3.Row) else r[0]
        match = pattern.match(pid)
        if match:
            num = int(match.group(1))
            if num > max_num:
                max_num = num
    next_num = max_num + 1
    width = max(3, len(str(next_num)))
    return f"{prefix}{next_num:0{width}d}"


def get_next_patient_id(db_path: Optional[str] = None, prefix: str = "NEUROMED") -> str:
    """
    Returns the next sequential patient ID (e.g. NEUROMED001).
    Does not allocate or lock the ID; intended for UI display preview.
    """
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        return _compute_next_id_from_cursor(cursor, prefix=prefix)


def create_or_update_patient(
    patient_data: Dict[str, Any],
    db_path: Optional[str] = None,
    prefix: str = "NEUROMED"
) -> Dict[str, Any]:
    """
    Creates a new patient or updates an existing patient's demographic profile.
    If patient_id is not provided or set to 'auto', safely generates the next sequential ID
    within a transaction, retrying in case of collision.
    """
    name = (patient_data.get("patient_name") or "").strip()
    if not name:
        raise ValueError("Patient Name is required and cannot be empty.")

    requested_id = (patient_data.get("patient_id") or "").strip()
    age = patient_data.get("Age") if "Age" in patient_data else patient_data.get("age")
    sex = patient_data.get("Sex") if "Sex" in patient_data else patient_data.get("sex")
    region = patient_data.get("Region") if "Region" in patient_data else patient_data.get("region")
    ses = patient_data.get("Socioeconomic Status") if "Socioeconomic Status" in patient_data else patient_data.get("ses")
    bmi = patient_data.get("BMI") if "BMI" in patient_data else patient_data.get("bmi")
    alcohol = patient_data.get("Alcohol Use") if "Alcohol Use" in patient_data else patient_data.get("alcohol_use")

    target_path = db_path or DEFAULT_DB_PATH
    conn = get_db_connection(target_path)

    try:
        cursor = conn.cursor()
        # If specific ID was requested, check if it already exists
        if requested_id and requested_id.upper() != "AUTO":
            cursor.execute("SELECT * FROM patients WHERE patient_id = ?", (requested_id,))
            existing = cursor.fetchone()
            if existing:
                # Update demographic info
                cursor.execute("""
                    UPDATE patients
                    SET patient_name = ?,
                        age = COALESCE(?, age),
                        sex = COALESCE(?, sex),
                        region = COALESCE(?, region),
                        ses = COALESCE(?, ses),
                        bmi = COALESCE(?, bmi),
                        alcohol_use = COALESCE(?, alcohol_use),
                        updated_at = CURRENT_TIMESTAMP
                    WHERE patient_id = ?;
                """, (name, age, sex, region, ses, bmi, alcohol, requested_id))
                conn.commit()
                return get_patient_by_id(requested_id, db_path=target_path)
            else:
                # Insert with requested ID
                cursor.execute("""
                    INSERT INTO patients (patient_id, patient_name, age, sex, region, ses, bmi, alcohol_use)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """, (requested_id, name, age, sex, region, ses, bmi, alcohol))
                conn.commit()
                return get_patient_by_id(requested_id, db_path=target_path)

        # Auto-generation loop with retry to guarantee concurrency safety
        max_attempts = 5
        for attempt in range(max_attempts):
            try:
                cursor.execute("BEGIN IMMEDIATE;")
                new_id = _compute_next_id_from_cursor(cursor, prefix=prefix)
                cursor.execute("""
                    INSERT INTO patients (patient_id, patient_name, age, sex, region, ses, bmi, alcohol_use)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """, (new_id, name, age, sex, region, ses, bmi, alcohol))
                conn.commit()
                return get_patient_by_id(new_id, db_path=target_path)
            except sqlite3.IntegrityError:
                conn.rollback()
                if attempt == max_attempts - 1:
                    raise
        raise RuntimeError("Failed to allocate a unique patient ID after multiple attempts.")
    finally:
        conn.close()


def get_patient_by_id(patient_id: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Retrieves a single patient record by ID, or None if not found."""
    if not patient_id:
        return None
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id.strip(),))
        row = cursor.fetchone()
        if not row:
            return None
        return dict(row)


def delete_patient(patient_id: str, db_path: Optional[str] = None) -> bool:
    """
    Permanently deletes a patient record from SQLite along with all cascaded entities:
    - Certified lab reports in lab_reports
    - Historical diagnostic assessments in assessments
    - Cleans up patient association in chat_sessions (sets patient_id = NULL)
    - Deletes baseline patient profile in patients
    
    Returns True if the patient existed and was successfully deleted, False otherwise.
    All operations are executed within a single transaction with rollback on failure.
    """
    if not patient_id or not patient_id.strip():
        return False
        
    pid = patient_id.strip()
    target_path = db_path or DEFAULT_DB_PATH
    
    with open_db(target_path) as conn:
        cursor = conn.cursor()
        
        # Check patient existence
        cursor.execute("SELECT patient_id, patient_name FROM patients WHERE patient_id = ?;", (pid,))
        patient = cursor.fetchone()
        if not patient:
            return False
            
        # Clean up cascaded entities explicitly to guarantee integrity regardless of PRAGMA foreign_keys state
        cursor.execute("DELETE FROM lab_reports WHERE patient_id = ?;", (pid,))
        cursor.execute("DELETE FROM assessments WHERE patient_id = ?;", (pid,))
        cursor.execute("UPDATE chat_sessions SET patient_id = NULL WHERE patient_id = ?;", (pid,))
        cursor.execute("DELETE FROM patients WHERE patient_id = ?;", (pid,))
        
        conn.commit()
        return True


def get_all_patients(
    db_path: Optional[str] = None,
    search: Optional[str] = None,
    risk_filter: Optional[str] = None,
    sort_by: Optional[str] = "created_desc",
    page: Optional[int] = None,
    per_page: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Retrieves all patients with summary statistics of their most recent assessment.
    Supports search by patient ID / name, filtering by prediction risk category,
    sorting, and optional pagination.
    """
    base_query = """
        WITH patient_summaries AS (
            SELECT 
                p.patient_id,
                p.patient_name,
                p.age,
                p.sex,
                p.region,
                p.bmi,
                p.created_at,
                COUNT(a.assessment_id) as assessment_count,
                MAX(a.created_at) as latest_assessment_date,
                (
                    SELECT a2.assessment_id 
                    FROM assessments a2 
                    WHERE a2.patient_id = p.patient_id 
                    ORDER BY a2.created_at DESC, a2.assessment_id DESC 
                    LIMIT 1
                ) as latest_assessment_id,
                (
                    SELECT a2.prediction_text 
                    FROM assessments a2 
                    WHERE a2.patient_id = p.patient_id 
                    ORDER BY a2.created_at DESC, a2.assessment_id DESC 
                    LIMIT 1
                ) as latest_prediction_text,
                (
                    SELECT a2.probability 
                    FROM assessments a2 
                    WHERE a2.patient_id = p.patient_id 
                    ORDER BY a2.created_at DESC, a2.assessment_id DESC 
                    LIMIT 1
                ) as latest_probability,
                (
                    SELECT a2.leipzig_score 
                    FROM assessments a2 
                    WHERE a2.patient_id = p.patient_id 
                    ORDER BY a2.created_at DESC, a2.assessment_id DESC 
                    LIMIT 1
                ) as latest_leipzig_score,
                (
                    SELECT a2.model_version 
                    FROM assessments a2 
                    WHERE a2.patient_id = p.patient_id 
                    ORDER BY a2.created_at DESC, a2.assessment_id DESC 
                    LIMIT 1
                ) as latest_model_version
            FROM patients p
            LEFT JOIN assessments a ON p.patient_id = a.patient_id
            GROUP BY p.patient_id
        )
        SELECT * FROM patient_summaries
    """
    where_clauses = []
    params: List[Any] = []

    if search and search.strip():
        term = f"%{search.strip()}%"
        where_clauses.append("(patient_id LIKE ? OR patient_name LIKE ?)")
        params.extend([term, term])

    if risk_filter and risk_filter.strip().lower() not in ("all", ""):
        rf = risk_filter.strip().lower()
        if rf in ("high", "high_risk", "positive"):
            where_clauses.append("(latest_prediction_text LIKE '%High%' OR latest_probability >= 0.5)")
        elif rf in ("low", "low_risk", "negative"):
            where_clauses.append("(latest_prediction_text LIKE '%Low%' OR (latest_probability IS NOT NULL AND latest_probability < 0.5))")
        elif rf in ("unassessed", "none", "pending"):
            where_clauses.append("(assessment_count = 0)")

    query = base_query
    if where_clauses:
        query += " WHERE " + " AND ".join(where_clauses)

    # Sorting
    sort_key = (sort_by or "created_desc").lower().strip()
    if sort_key == "created_asc":
        query += " ORDER BY created_at ASC"
    elif sort_key == "name_asc":
        query += " ORDER BY patient_name COLLATE NOCASE ASC"
    elif sort_key == "name_desc":
        query += " ORDER BY patient_name COLLATE NOCASE DESC"
    elif sort_key == "risk_desc":
        query += " ORDER BY latest_probability DESC, created_at DESC"
    else:
        query += " ORDER BY created_at DESC"

    # Pagination
    if page is not None and per_page is not None and per_page > 0:
        offset = max(0, (page - 1) * per_page)
        query += " LIMIT ? OFFSET ?"
        params.extend([per_page, offset])

    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(query, params)
        rows = cursor.fetchall()
        return [dict(r) for r in rows]


def save_assessment(
    patient_id: str,
    clinical_inputs: Dict[str, Any],
    prediction_results: Dict[str, Any],
    db_path: Optional[str] = None
) -> int:
    """
    Saves an assessment record linked via foreign key to patient_id.
    Strictly preserves missing values as None (SQL NULL) without zero fabrication.
    Rolls back transaction on any failure. Returns new assessment_id.
    """
    if not patient_id or not patient_id.strip():
        raise ValueError("Cannot save assessment: missing required patient_id.")
    if not isinstance(clinical_inputs, dict):
        raise ValueError("Cannot save assessment: clinical_inputs must be a dictionary.")

    pid = patient_id.strip()
    target_path = db_path or DEFAULT_DB_PATH
    conn = get_db_connection(target_path)

    try:
        cursor = conn.cursor()

        # Verify patient exists
        cursor.execute("SELECT patient_id FROM patients WHERE patient_id = ?", (pid,))
        if not cursor.fetchone():
            raise ValueError(f"Foreign key violation: Patient '{pid}' does not exist.")

        # Map the 23 clinical input fields
        cols = ["patient_id"]
        placeholders = ["?"]
        values = [pid]

        for feature_name, col_name in FEATURE_TO_COL_MAP.items():
            val = clinical_inputs.get(feature_name)
            # Clean empty strings into None
            if val is not None and str(val).strip() == "":
                val = None
            cols.append(col_name)
            placeholders.append("?")
            values.append(val)

        # Extract model outputs without fabricating any missing elements
        pred_text = prediction_results.get("prediction_text")
        pred_label = prediction_results.get("prediction_label")
        prob = prediction_results.get("probability")
        leipzig = prediction_results.get("leipzig_score")
        shap_path = prediction_results.get("shap_waterfall_path")

        mb = prediction_results.get("model_breakdown") or {}
        bilstm_prob = mb.get("bilstm")
        xgb_prob = mb.get("xgb")
        svm_prob = mb.get("svm")
        rf_prob = mb.get("rf")
        logreg_prob = mb.get("logreg")

        # Create structured JSON snapshot of inputs for exact auditability
        inputs_json = json.dumps(clinical_inputs, default=str)
        model_ver = prediction_results.get("model_version") or "v4.0.0-robust-stacking"

        cols.extend([
            "prediction_text", "prediction_label", "probability",
            "bilstm_prob", "svm_prob", "logreg_prob",
            "leipzig_score", "shap_waterfall_path", "inputs_json",
            "model_version"
        ])
        placeholders.extend(["?", "?", "?", "?", "?", "?", "?", "?", "?", "?"])
        values.extend([
            pred_text, pred_label, prob,
            bilstm_prob, svm_prob, logreg_prob,
            leipzig, shap_path, inputs_json,
            model_ver
        ])

        # Check if optional and migrated columns exist in schema
        cursor.execute("PRAGMA table_info(assessments);")
        existing_cols = [row[1] for row in cursor.fetchall()]
        if "rf_prob" in existing_cols:
            cols.append("rf_prob")
            placeholders.append("?")
            values.append(rf_prob)
        if "xgb_prob" in existing_cols:
            cols.append("xgb_prob")
            placeholders.append("?")
            values.append(xgb_prob)
        if "test_date" in existing_cols:
            test_date = prediction_results.get("test_date") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cols.append("test_date")
            placeholders.append("?")
            values.append(test_date)
        if "test_type" in existing_cols:
            test_type = prediction_results.get("test_type") or "Clinical Diagnostic Assessment"
            cols.append("test_type")
            placeholders.append("?")
            values.append(test_type)
        if "parameters_json" in existing_cols:
            params_dict = build_parameters_dict(clinical_inputs)
            cols.append("parameters_json")
            placeholders.append("?")
            values.append(json.dumps(params_dict, default=str))

        sql = f"INSERT INTO assessments ({', '.join(cols)}) VALUES ({', '.join(placeholders)});"
        cursor.execute(sql, values)
        new_assessment_id = cursor.lastrowid
        conn.commit()
        return new_assessment_id
    except Exception as e:
        conn.rollback()
        logger.warning("Failed to save assessment for patient %s: %s", pid, e)
        raise
    finally:
        conn.close()


def get_assessment_by_id(assessment_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Retrieves an individual assessment record by assessment_id."""
    if not assessment_id:
        return None
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT a.*, p.patient_name 
            FROM assessments a
            JOIN patients p ON a.patient_id = p.patient_id
            WHERE a.assessment_id = ?;
        """, (assessment_id,))
        row = cursor.fetchone()
        if not row:
            return None
        res = dict(row)
        if res.get("inputs_json"):
            try:
                res["inputs_dict"] = json.loads(res["inputs_json"])
            except Exception:
                res["inputs_dict"] = {}
        if not res.get("inputs_dict"):
            reconstructed = {}
            for col_name, feature_name in COL_TO_FEATURE_MAP.items():
                if col_name in res and res[col_name] is not None:
                    reconstructed[feature_name] = res[col_name]
            res["inputs_dict"] = reconstructed
        return res


def get_patient_history(patient_id: str, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Retrieves all historical assessments for a patient, ordered by newest first.
    Never overwrites historical data.
    """
    if not patient_id:
        return []
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM assessments 
            WHERE patient_id = ? 
            ORDER BY created_at DESC, assessment_id DESC;
        """, (patient_id.strip(),))
        rows = cursor.fetchall()
        history = []
        for r in rows:
            d = dict(r)
            if d.get("inputs_json"):
                try:
                    d["inputs_dict"] = json.loads(d["inputs_json"])
                except Exception:
                    d["inputs_dict"] = {}
            if not d.get("inputs_dict"):
                reconstructed = {}
                for col_name, feature_name in COL_TO_FEATURE_MAP.items():
                    if col_name in d and d[col_name] is not None:
                        reconstructed[feature_name] = d[col_name]
                d["inputs_dict"] = reconstructed
            history.append(d)
        return history


# ==============================================================================
# DATABASE BACKUP HELPER (CRASH-CONSISTENT NATIVE SQLITE BACKUP)
# ==============================================================================

def backup_database(db_path: Optional[str] = None, target_backup_path: Optional[str] = None) -> str:
    """
    Creates an online, crash-consistent backup of the SQLite database
    using SQLite's native backup API (source_conn.backup(dest_conn)).
    Avoids corrupted snapshot risks associated with naive file-copying while writes are active.
    """
    source_path = db_path or DEFAULT_DB_PATH
    if not os.path.exists(source_path):
        raise FileNotFoundError(f"Source database '{source_path}' does not exist.")

    if not target_backup_path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target_backup_path = f"{source_path}.backup_{timestamp}"

    backup_dir = os.path.dirname(os.path.abspath(target_backup_path))
    if backup_dir and not os.path.exists(backup_dir):
        os.makedirs(backup_dir, exist_ok=True)

    with open_db(source_path) as src_conn:
        dest_conn = sqlite3.connect(target_backup_path)
        try:
            src_conn.backup(dest_conn)
        finally:
            dest_conn.close()

    logger.info("Database backed up successfully to: %s", target_backup_path)
    return target_backup_path


# ==============================================================================
# USER MANAGEMENT & AUTHENTICATION HELPERS
# ==============================================================================

def create_user(
    username: str,
    password: str,
    full_name: str,
    role: str,
    db_path: Optional[str] = None,
    must_change_password: int = 0
) -> Dict[str, Any]:
    """
    Creates a new user account with a secure scrypt password hash.
    Enforces minimum length and allowed roles.
    """
    clean_user = (username or "").strip()
    if not clean_user or len(clean_user) < 3:
        raise ValueError("Username must be at least 3 characters.")
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    clean_name = (full_name or "").strip()
    if not clean_name:
        raise ValueError("Full Name is required.")
    clean_role = (role or "").strip().lower()
    if clean_role not in ('admin', 'clinician', 'lab_staff', 'technician'):
        raise ValueError("Role must be 'admin', 'clinician', 'lab_staff', or 'technician'.")

    pw_hash = generate_password_hash(password, method="scrypt")
    target_path = db_path or DEFAULT_DB_PATH

    with open_db(target_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT user_id FROM users WHERE username = ?", (clean_user,))
        if cursor.fetchone():
            raise ValueError(f"Username '{clean_user}' already exists.")

        cursor.execute("""
            INSERT INTO users (username, password_hash, full_name, role, is_active, must_change_password)
            VALUES (?, ?, ?, ?, 1, ?);
        """, (clean_user, pw_hash, clean_name, clean_role, must_change_password))
        conn.commit()
        new_id = cursor.lastrowid

    return get_user_by_id(new_id, db_path=target_path)


def get_user_by_id(user_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Retrieves user by ID (excludes password_hash from return dict for safety)."""
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT user_id, username, full_name, role, is_active, must_change_password, created_at, updated_at
            FROM users WHERE user_id = ?;
        """, (user_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def get_user_by_username(username: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Retrieves user by username (excludes password_hash from return dict for safety)."""
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT user_id, username, full_name, role, is_active, must_change_password, created_at, updated_at
            FROM users WHERE username = ?;
        """, ((username or "").strip(),))
        row = cursor.fetchone()
        return dict(row) if row else None


def verify_user_credentials(
    username: str,
    password: str,
    db_path: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    Verifies username and password using constant-time hash check.
    Returns user dict (without password_hash) if credentials are valid and user is_active == 1.
    Returns None if invalid or deactivated.
    """
    clean_user = (username or "").strip()
    if not clean_user or not password:
        return None

    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT user_id, username, password_hash, full_name, role, is_active, must_change_password
            FROM users WHERE username = ?;
        """, (clean_user,))
        row = cursor.fetchone()
        if not row:
            return None

        # Check password hash
        if check_password_hash(row["password_hash"], password):
            if row["is_active"] != 1:
                return None  # Deactivated account
            return {
                "user_id": row["user_id"],
                "username": row["username"],
                "full_name": row["full_name"],
                "role": row["role"],
                "is_active": row["is_active"],
                "must_change_password": row["must_change_password"]
            }
        return None


def list_all_users(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Lists all users ordered by creation date (excludes password hashes)."""
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT user_id, username, full_name, role, is_active, must_change_password, created_at, updated_at
            FROM users ORDER BY created_at DESC;
        """)
        return [dict(r) for r in cursor.fetchall()]


def set_user_active_status(user_id: int, is_active: bool, db_path: Optional[str] = None) -> bool:
    """Toggles active/deactivated status of a user."""
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            UPDATE users SET is_active = ?, updated_at = CURRENT_TIMESTAMP WHERE user_id = ?;
        """, (1 if is_active else 0, user_id))
        conn.commit()
        return cursor.rowcount > 0


def reset_user_password(
    user_id: int,
    new_password: str,
    db_path: Optional[str] = None,
    must_change_password: bool = True
) -> bool:
    """Resets user password with a new scrypt hash."""
    if not new_password or len(new_password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    pw_hash = generate_password_hash(new_password, method="scrypt")
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            UPDATE users 
            SET password_hash = ?, 
                must_change_password = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE user_id = ?;
        """, (pw_hash, 1 if must_change_password else 0, user_id))
        conn.commit()
        return cursor.rowcount > 0


def change_user_password(
    user_id: int,
    old_password: str,
    new_password: str,
    db_path: Optional[str] = None
) -> Tuple[bool, str]:
    """
    Validates current password and updates to new password with scrypt hash.
    Clears must_change_password flag to 0.
    Enforces minimum length of 8 characters and prevents password reuse.
    """
    if not old_password:
        return False, "Current password is required."
    if not new_password or len(new_password) < 8:
        return False, "New password must be at least 8 characters."
    if old_password == new_password:
        return False, "New password cannot be the same as your current password."

    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT password_hash, is_active FROM users WHERE user_id = ?;", (user_id,))
        row = cursor.fetchone()
        if not row:
            return False, "User not found."
        if row["is_active"] != 1:
            return False, "Account is deactivated."
        if not check_password_hash(row["password_hash"], old_password):
            return False, "Current password is incorrect."

        new_hash = generate_password_hash(new_password, method="scrypt")
        cursor.execute("""
            UPDATE users
            SET password_hash = ?,
                must_change_password = 0,
                updated_at = CURRENT_TIMESTAMP
            WHERE user_id = ?;
        """, (new_hash, user_id))
        conn.commit()
        return True, "Password changed successfully."


def ensure_default_accounts(db_path: Optional[str] = None) -> None:
    """
    Ensures standard clinical system accounts exist with authorized default credentials:
    - clinician: Clinician123! (role: clinician)
    - admin: ChiefDoctor123! (role: admin)
    - lab_staff: Labstaff123! (role: lab_staff)
    - technician: Technician123! (role: technician)
    """
    defaults = [
        ("clinician", "Clinician123!", "Dr. Clinician", "clinician"),
        ("admin", "ChiefDoctor123!", "Chief Doctor Admin", "admin"),
        ("lab_staff", "Labstaff123!", "Laboratory Staff", "lab_staff"),
        ("technician", "Technician123!", "Alex Rivera (RAG Systems Technician)", "technician"),
    ]
    target_path = db_path or DEFAULT_DB_PATH
    for uname, pwd, name, role in defaults:
        u = get_user_by_username(uname, db_path=target_path)
        if not u:
            try:
                create_user(
                    username=uname,
                    password=pwd,
                    full_name=name,
                    role=role,
                    db_path=target_path,
                    must_change_password=0
                )
            except Exception as e:
                logger.warning("Could not auto-create default user %s: %s", uname, e)
        else:
            if u.get("is_active") == 0:
                set_user_active_status(u["user_id"], is_active=True, db_path=target_path)
            if not verify_user_credentials(uname, pwd, db_path=target_path):
                reset_user_password(u["user_id"], pwd, db_path=target_path, must_change_password=False)


# ==============================================================================
# AUDIT LOGGING HELPERS
# ==============================================================================

def log_audit_event(
    action: Optional[str] = None,
    status: str = "SUCCESS",
    username: Optional[str] = None,
    user_id: Optional[int] = None,
    resource_id: Optional[str] = None,
    ip_address: Optional[str] = None,
    details: Optional[str] = None,
    db_path: Optional[str] = None,
    **kwargs
) -> int:
    """
    Records an immutable, tamper-evident SHA-256 hash-chained audit event in SQLite.
    Scrubs accidental PHI patterns from details via `redact_phi_text`.
    Never pass plaintext passwords or raw clinical biomarkers to details.
    """
    actual_action = action or kwargs.get("event_type") or "UNKNOWN_ACTION"
    safe_details = redact_phi_text(details) if isinstance(details, str) else details
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    target_path = db_path or DEFAULT_DB_PATH
    try:
        with open_db(target_path) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            cursor = conn.cursor()
            cursor.execute("SELECT entry_hash FROM audit_logs ORDER BY log_id DESC LIMIT 1;")
            prev_row = cursor.fetchone()
            prev_hash = prev_row["entry_hash"] if (prev_row and prev_row["entry_hash"]) else GENESIS_HASH
            entry_hash = compute_audit_entry_hash(
                prev_hash=prev_hash,
                user_id=user_id,
                username=username,
                action=actual_action,
                resource_id=resource_id,
                ip_address=ip_address,
                status=status,
                details=safe_details,
                created_at=created_at,
            )
            cursor.execute("""
                INSERT INTO audit_logs (
                    user_id, username, action, resource_id, ip_address,
                    status, details, created_at, prev_hash, entry_hash
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """, (
                user_id, username, actual_action, resource_id, ip_address,
                status, safe_details, created_at, prev_hash, entry_hash
            ))
            conn.commit()
            return cursor.lastrowid
    except Exception as e:
        logger.warning("Failed to record audit log: %s", e)
        return -1


def verify_audit_log_integrity(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Verifies SHA-256 hash-chain integrity across all rows in `audit_logs`."""
    return verify_audit_chain(db_path or DEFAULT_DB_PATH)


def get_recent_audit_logs(limit: int = 100, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieves recent audit log events."""
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT log_id, user_id, username, action, resource_id, ip_address, status, details, created_at
            FROM audit_logs ORDER BY created_at DESC, log_id DESC LIMIT ?;
        """, (limit,))
        return [dict(r) for r in cursor.fetchall()]


# ==============================================================================
# RAG DOCUMENT GOVERNANCE (CHIEF DOCTOR AUTHORIZATION GATEKEEPER)
# ==============================================================================

def create_rag_document_submission(
    filename_or_data: Any,
    original_filename: Optional[str] = None,
    title: Optional[str] = None,
    file_path: Optional[str] = None,
    file_size_bytes: Optional[int] = None,
    file_hash_sha256: Optional[str] = None,
    uploaded_by_id: Optional[int] = None,
    uploaded_by_name: Optional[str] = None,
    db_path: Optional[str] = None
) -> int:
    """Inserts a new clinician document submission in 'pending_approval' status."""
    if isinstance(filename_or_data, dict):
        d = filename_or_data
        fn = d.get("filename")
        orig_fn = d.get("original_filename", fn)
        t = d.get("title", fn)
        fp = d.get("file_path")
        fsz = d.get("file_size_bytes", 0)
        fhash = d.get("file_hash_sha256")
        uid = d.get("uploaded_by_id")
        uname = d.get("uploaded_by_name")
        target_db = db_path or d.get("db_path")
    else:
        fn = filename_or_data
        orig_fn = original_filename
        t = title
        fp = file_path
        fsz = file_size_bytes
        fhash = file_hash_sha256
        uid = uploaded_by_id
        uname = uploaded_by_name
        target_db = db_path

    with open_db(target_db) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO rag_documents (
                filename, original_filename, title, file_path, file_size_bytes,
                file_hash_sha256, uploaded_by_id, uploaded_by_name, review_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending_approval');
        """, (
            fn, orig_fn, t, fp, fsz,
            fhash, uid, uname
        ))
        conn.commit()
        return cursor.lastrowid


def get_rag_documents(
    status: Optional[str] = None,
    db_path: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Retrieves RAG documents, optionally filtered by review_status ('pending_approval', 'approved', 'rejected')."""
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        if status:
            cursor.execute("""
                SELECT * FROM rag_documents WHERE review_status = ? ORDER BY created_at DESC;
            """, (status,))
        else:
            cursor.execute("""
                SELECT * FROM rag_documents ORDER BY created_at DESC;
            """)
        return [dict(r) for r in cursor.fetchall()]


def get_rag_document_by_id(doc_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Retrieves a single RAG document record by doc_id."""
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM rag_documents WHERE doc_id = ?;", (doc_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def update_rag_document_status(
    doc_id: int,
    status: str,
    reviewed_by_id: Optional[int] = None,
    reviewed_by_name: Optional[str] = None,
    review_notes: Optional[str] = None,
    passages_count: Optional[int] = None,
    file_path: Optional[str] = None,
    db_path: Optional[str] = None
) -> bool:
    """Updates review_status ('approved' or 'rejected') with Chief Doctor review metadata."""
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        updates = [
            "review_status = ?",
            "reviewed_by_id = ?",
            "reviewed_by_name = ?",
            "review_notes = ?",
            "reviewed_at = CURRENT_TIMESTAMP",
        ]
        params: List[Any] = [status, reviewed_by_id, reviewed_by_name, review_notes]
        if passages_count is not None:
            updates.append("passages_count = ?")
            params.append(passages_count)
        if file_path is not None:
            updates.append("file_path = ?")
            params.append(file_path)
        params.append(doc_id)
        cursor.execute(f"UPDATE rag_documents SET {', '.join(updates)} WHERE doc_id = ?;", params)
        conn.commit()
        return cursor.rowcount > 0


# ==============================================================================
# MULTI-SESSION PERSISTENT CHAT DATABASE LAYER
# ==============================================================================

def create_or_get_chat_session(
    session_id: str,
    user_id: int,
    username: str,
    title: str = "New Consultation",
    patient_id: Optional[str] = None,
    db_path: Optional[str] = None
) -> Dict[str, Any]:
    """Retrieves an existing chat session or creates a new persistent session."""
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM chat_sessions WHERE session_id = ?;", (session_id,))
        row = cursor.fetchone()
        if row:
            return dict(row)

        cursor.execute("""
            INSERT INTO chat_sessions (session_id, user_id, username, title, patient_id)
            VALUES (?, ?, ?, ?, ?);
        """, (session_id, user_id, username, title, patient_id))
        conn.commit()
        cursor.execute("SELECT * FROM chat_sessions WHERE session_id = ?;", (session_id,))
        return dict(cursor.fetchone())


def get_user_chat_sessions(
    user_id: int,
    db_path: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Retrieves all chat sessions for a specific user, sorted newest first."""
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT s.*, 
                   (SELECT COUNT(*) FROM chat_messages m WHERE m.session_id = s.session_id) AS message_count
            FROM chat_sessions s
            WHERE s.user_id = ?
            ORDER BY s.updated_at DESC, s.created_at DESC;
        """, (user_id,))
        return [dict(r) for r in cursor.fetchall()]


def get_chat_session_by_id(session_id: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Retrieves a single chat session by session_id."""
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM chat_sessions WHERE session_id = ?;", (session_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def update_chat_session_title(session_id: str, title: str, db_path: Optional[str] = None) -> bool:
    """Updates the title of a chat session."""
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            UPDATE chat_sessions
            SET title = ?, updated_at = CURRENT_TIMESTAMP
            WHERE session_id = ?;
        """, (title, session_id))
        conn.commit()
        return cursor.rowcount > 0


def add_chat_message(
    session_id: str,
    role: str,
    content: str,
    citations_json: Optional[str] = None,
    synthesis_engine: Optional[str] = None,
    db_path: Optional[str] = None
) -> int:
    """Appends a turn (user or assistant) to the persistent chat session and bumps updated_at."""
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO chat_messages (session_id, role, content, citations_json, synthesis_engine)
            VALUES (?, ?, ?, ?, ?);
        """, (session_id, role, content, citations_json, synthesis_engine))
        cursor.execute("""
            UPDATE chat_sessions SET updated_at = CURRENT_TIMESTAMP WHERE session_id = ?;
        """, (session_id,))
        conn.commit()
        return cursor.lastrowid


def get_chat_session_messages(
    session_id: str,
    db_path: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Retrieves all chronologically ordered messages in a chat session."""
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM chat_messages WHERE session_id = ? ORDER BY created_at ASC, message_id ASC;
        """, (session_id,))
        return [dict(r) for r in cursor.fetchall()]


def delete_chat_session(
    session_id: str,
    user_id: Optional[int] = None,
    db_path: Optional[str] = None
) -> bool:
    """Deletes a chat session and cascades deletion of its messages."""
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        if user_id:
            cursor.execute("DELETE FROM chat_sessions WHERE session_id = ? AND user_id = ?;", (session_id, user_id))
        else:
            cursor.execute("DELETE FROM chat_sessions WHERE session_id = ?;", (session_id,))
        conn.commit()
        return cursor.rowcount > 0


# ==============================================================================
# RAG QUERY TELEMETRY & OBSERVABILITY
# ==============================================================================

def _serialize_validation_details(details: Any) -> Optional[str]:
    """Serializes GroundingReport or dict validation details into compact JSON safely."""
    if details is None:
        return None
    if isinstance(details, str):
        stripped = details.strip()
        return stripped if stripped else None
    if hasattr(details, "to_dict") and callable(details.to_dict):
        details = details.to_dict()
    try:
        return json.dumps(details, separators=(",", ":"), ensure_ascii=False, default=str)
    except Exception:
        return json.dumps({"raw": str(details)}, separators=(",", ":"), ensure_ascii=False)


def log_rag_query(
    query_text: str,
    response_text: str,
    synthesis_engine: str,
    citation_valid: int = 1,
    fallback_reason: Optional[str] = None,
    retrieved_passages_count: int = 0,
    sources_cited_json: Optional[str] = None,
    latency_ms: Optional[float] = None,
    user_id: Optional[int] = None,
    username: Optional[str] = None,
    session_id: Optional[str] = None,
    validation_status: Optional[str] = None,
    validation_details_json: Optional[Any] = None,
    db_path: Optional[str] = None
) -> int:
    """Records real-time RAG query telemetry and grounding validation details."""
    resolved_status = validation_status
    if not resolved_status and isinstance(validation_details_json, dict):
        resolved_status = validation_details_json.get("validation_status")
    elif not resolved_status and hasattr(validation_details_json, "validation_status"):
        resolved_status = getattr(validation_details_json, "validation_status", None)

    serialized_details = _serialize_validation_details(validation_details_json)

    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO rag_query_logs (
                user_id, username, session_id, query_text, response_text,
                synthesis_engine, citation_valid, fallback_reason,
                retrieved_passages_count, sources_cited_json, latency_ms,
                validation_status, validation_details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """, (
            user_id, username, session_id, query_text, response_text,
            synthesis_engine, citation_valid, fallback_reason,
            retrieved_passages_count, sources_cited_json, latency_ms,
            resolved_status, serialized_details
        ))
        conn.commit()
        return cursor.lastrowid


def get_rag_metrics_summary(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Calculates aggregate quality, performance, and grounding validation metrics for the RAG monitor dashboard."""
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT 
                COUNT(*) AS total_queries,
                SUM(CASE WHEN citation_valid = 1 THEN 1 ELSE 0 END) AS valid_citations,
                SUM(CASE WHEN synthesis_engine = 'extractive' THEN 1 ELSE 0 END) AS fallback_count,
                SUM(CASE WHEN synthesis_engine = 'gemini' THEN 1 ELSE 0 END) AS gemini_count,
                AVG(latency_ms) AS avg_latency_ms
            FROM rag_query_logs;
        """)
        row = cursor.fetchone()
        total = row["total_queries"] or 0
        valid = row["valid_citations"] or 0
        fallbacks = row["fallback_count"] or 0
        gemini = row["gemini_count"] or 0
        avg_latency = round(row["avg_latency_ms"] or 0.0, 1)

        pass_rate = round((valid / total) * 100, 1) if total > 0 else 100.0
        fallback_rate = round((fallbacks / total) * 100, 1) if total > 0 else 0.0

        # Query guideline citations distribution
        cursor.execute("""
            SELECT sources_cited_json FROM rag_query_logs WHERE sources_cited_json IS NOT NULL;
        """)
        guideline_counts = {"AASLD": 0, "EASL-ERN": 0, "NIH": 0, "INASL/CPG": 0, "Other": 0}
        for log_row in cursor.fetchall():
            try:
                sources = json.loads(log_row[0]) if log_row[0] else []
                for s in sources:
                    src_str = s.get("source", "").lower() if isinstance(s, dict) else str(s).lower()
                    if "aasld" in src_str:
                        guideline_counts["AASLD"] += 1
                    elif "easl" in src_str:
                        guideline_counts["EASL-ERN"] += 1
                    elif "nih" in src_str:
                        guideline_counts["NIH"] += 1
                    elif "clinical practice" in src_str or "inasl" in src_str:
                        guideline_counts["INASL/CPG"] += 1
                    else:
                        guideline_counts["Other"] += 1
            except Exception:
                pass

        # Grounding validation telemetry aggregation (handles legacy NULL rows safely)
        validation_status_counts: Dict[str, int] = {
            "VERIFIED_GROUNDED": 0,
            "PARTIAL_GROUNDED": 0,
            "UNGROUNDED": 0,
            "CONTRADICTED": 0,
            "ABSTAINED": 0,
        }
        validated_count = 0
        claim_ratios: List[float] = []

        cursor.execute("PRAGMA table_info(rag_query_logs);")
        cols = {r[1] for r in cursor.fetchall()}
        if "validation_status" in cols and "validation_details_json" in cols:
            cursor.execute("""
                SELECT validation_status, validation_details_json
                FROM rag_query_logs
                WHERE validation_status IS NOT NULL OR validation_details_json IS NOT NULL;
            """)
            for v_row in cursor.fetchall():
                v_status = v_row["validation_status"] if isinstance(v_row, sqlite3.Row) else v_row[0]
                v_details_raw = v_row["validation_details_json"] if isinstance(v_row, sqlite3.Row) else v_row[1]

                parsed_details = None
                if v_details_raw:
                    try:
                        parsed = json.loads(v_details_raw) if isinstance(v_details_raw, str) else v_details_raw
                        if isinstance(parsed, dict):
                            parsed_details = parsed
                    except Exception:
                        parsed_details = None

                if not v_status and parsed_details:
                    v_status = parsed_details.get("validation_status")

                if v_status:
                    v_status_str = str(v_status).strip()
                    if v_status_str:
                        validated_count += 1
                        validation_status_counts[v_status_str] = validation_status_counts.get(v_status_str, 0) + 1

                if parsed_details is not None:
                    ratio = parsed_details.get("grounded_claim_ratio")
                    if ratio is None:
                        ratio = parsed_details.get("claim_support_ratio")
                    if ratio is not None:
                        try:
                            claim_ratios.append(float(ratio))
                        except (TypeError, ValueError):
                            pass

        verified_count = validation_status_counts.get("VERIFIED_GROUNDED", 0)
        verified_grounded_rate = round((verified_count / validated_count) * 100, 1) if validated_count > 0 else 0.0
        avg_grounded_claim_ratio = round(sum(claim_ratios) / len(claim_ratios), 4) if claim_ratios else 0.0

        return {
            "total_queries": total,
            "valid_citations": valid,
            "pass_rate_pct": pass_rate,
            "fallback_count": fallbacks,
            "fallback_rate_pct": fallback_rate,
            "gemini_count": gemini,
            "avg_latency_ms": avg_latency,
            "guideline_counts": guideline_counts,
            "validated_queries_count": validated_count,
            "validation_status_counts": validation_status_counts,
            "verified_grounded_rate": verified_grounded_rate,
            "grounded_response_rate": verified_grounded_rate,
            "contraindication_block_count": validation_status_counts.get("CONTRADICTED", 0),
            "abstention_count": validation_status_counts.get("ABSTAINED", 0),
            "avg_grounded_claim_ratio": avg_grounded_claim_ratio,
        }


def get_recent_rag_queries(
    limit: int = 50,
    offset: int = 0,
    db_path: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Retrieves paginated recent RAG queries with telemetry."""
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM rag_query_logs ORDER BY created_at DESC, log_id DESC LIMIT ? OFFSET ?;
        """, (limit, offset))
        return [dict(r) for r in cursor.fetchall()]


# ==============================================================================
# LABORATORY WORKSTATION & LONGITUDINAL PATIENT COMPARISON
# ==============================================================================

def _generate_next_lab_report_number(cursor: sqlite3.Cursor) -> str:
    """Helper to compute sequential lab report accession numbers (e.g., LAB-2026-0001)."""
    current_year = datetime.now().year
    prefix = f"LAB-{current_year}-"
    cursor.execute("SELECT report_number FROM lab_reports WHERE report_number LIKE ? ORDER BY report_id DESC LIMIT 1;", (f"{prefix}%",))
    row = cursor.fetchone()
    if row and row["report_number"]:
        try:
            last_seq = int(row["report_number"].split("-")[-1])
            next_seq = last_seq + 1
        except Exception:
            next_seq = 1
    else:
        next_seq = 1
    return f"{prefix}{next_seq:04d}"


def create_lab_report(
    data: Dict[str, Any],
    db_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Creates and persists a certified patient laboratory report.
    Guarantees patient registration / update in patients table.
    Enforces HIPAA audit trail logging.
    """
    patient_id = (data.get("patient_id") or "").strip()
    patient_name = (data.get("patient_name") or "").strip() or "Anonymous Patient"

    target_path = db_path or DEFAULT_DB_PATH
    conn = get_db_connection(target_path)

    try:
        cursor = conn.cursor()

        # If patient_id was not explicitly passed, generate next sequential ID
        if not patient_id:
            patient_id = _compute_next_id_from_cursor(cursor)

        # 1. Ensure patient exists in patients table
        cursor.execute("SELECT patient_id FROM patients WHERE patient_id = ?;", (patient_id,))
        existing_patient = cursor.fetchone()
        if not existing_patient:
            cursor.execute("""
                INSERT INTO patients (patient_id, patient_name, age, sex, region, ses, bmi, alcohol_use)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """, (
                patient_id,
                patient_name,
                data.get("age"),
                data.get("sex"),
                data.get("region"),
                data.get("ses") or data.get("socioeconomic_status"),
                data.get("bmi"),
                str(data.get("alcohol_use")) if data.get("alcohol_use") is not None else None
            ))
        else:
            # Update baseline demographics if provided
            cursor.execute("""
                UPDATE patients SET
                    patient_name = COALESCE(?, patient_name),
                    age = COALESCE(?, age),
                    sex = COALESCE(?, sex),
                    updated_at = CURRENT_TIMESTAMP
                WHERE patient_id = ?;
            """, (patient_name, data.get("age"), data.get("sex"), patient_id))

        # 2. Generate unique report accession number
        report_num = _generate_next_lab_report_number(cursor)

        # 3. Insert lab report
        lab_test_date = data.get("test_date") or data.get("reporting_date") or data.get("collection_date") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lab_test_type = data.get("test_type") or "Pathology Laboratory Report"
        lab_params_dict = build_parameters_dict(data)
        lab_params_json = json.dumps(lab_params_dict, default=str)

        cursor.execute("""
            INSERT INTO lab_reports (
                report_number, patient_id, patient_name, technician_id, technician_name,
                sample_type, validation_status,
                age, sex, ceruloplasmin_level, copper_blood_serum, free_copper_blood_serum,
                copper_urine, alt, ast, total_bilirubin, albumin, alkaline_phosphatase_alp,
                prothrombin_time_inr, gamma_glutamyl_transferase_ggt, kayser_fleischer_rings,
                neurological_symptoms_score, psychiatric_symptoms, cognitive_function_score,
                family_history, atb7b_gene_mutation, region, socioeconomic_status,
                alcohol_use, bmi, specimen_notes,
                test_date, test_type, parameters_json
            ) VALUES (
                ?, ?, ?, ?, ?,
                ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?
            );
        """, (
            report_num,
            patient_id,
            patient_name,
            data.get("technician_id"),
            data.get("technician_name") or "Lab Technician",
            data.get("sample_type", "Venous Blood & 24h Urine"),
            data.get("validation_status", "Certified"),
            data.get("age"),
            data.get("sex"),
            data.get("ceruloplasmin_level"),
            data.get("copper_blood_serum"),
            data.get("free_copper_blood_serum"),
            data.get("copper_urine"),
            data.get("alt"),
            data.get("ast"),
            data.get("total_bilirubin"),
            data.get("albumin"),
            data.get("alkaline_phosphatase_alp"),
            data.get("prothrombin_time_inr"),
            data.get("gamma_glutamyl_transferase_ggt"),
            data.get("kayser_fleischer_rings"),
            data.get("neurological_symptoms_score"),
            data.get("psychiatric_symptoms"),
            data.get("cognitive_function_score"),
            data.get("family_history"),
            data.get("atb7b_gene_mutation"),
            data.get("region"),
            data.get("socioeconomic_status") or data.get("ses"),
            str(data.get("alcohol_use")) if data.get("alcohol_use") is not None else None,
            data.get("bmi"),
            data.get("specimen_notes"),
            lab_test_date,
            lab_test_type,
            lab_params_json
        ))

        report_id = cursor.lastrowid
        conn.commit()

        # Audit event
        log_audit_event(
            action="LAB_REPORT_CREATED",
            status="SUCCESS",
            user_id=data.get("technician_id"),
            username=data.get("technician_name") or "lab_staff",
            details=f"Generated certified laboratory report #{report_num} for patient {patient_id} ({patient_name})",
            db_path=target_path
        )

        return get_lab_report_by_id(report_id, db_path=target_path)
    except Exception as e:
        conn.rollback()
        logger.exception("Failed to create lab report for patient %s: %s", patient_id, e)
        raise
    finally:
        conn.close()


def get_lab_reports(
    patient_id: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    db_path: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Retrieves list of lab reports, optionally filtered by patient_id."""
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        if patient_id and patient_id.strip():
            cursor.execute("""
                SELECT * FROM lab_reports 
                WHERE patient_id = ? 
                ORDER BY collection_date DESC, report_id DESC 
                LIMIT ? OFFSET ?;
            """, (patient_id.strip(), limit, offset))
        else:
            cursor.execute("""
                SELECT * FROM lab_reports 
                ORDER BY collection_date DESC, report_id DESC 
                LIMIT ? OFFSET ?;
            """, (limit, offset))
        return [dict(r) for r in cursor.fetchall()]


def get_lab_report_by_id(report_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Retrieves an individual certified laboratory report by report_id."""
    if not report_id:
        return None
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM lab_reports WHERE report_id = ?;", (report_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def get_latest_lab_report_for_patient(patient_id: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Retrieves the most recent verified lab report for 1-click clinical assessment pre-fill."""
    if not patient_id:
        return None
    with open_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM lab_reports 
            WHERE patient_id = ? 
            ORDER BY collection_date DESC, report_id DESC 
            LIMIT 1;
        """, (patient_id.strip(),))
        row = cursor.fetchone()
        return dict(row) if row else None


def get_patient_comparison_data(
    patient_id: str,
    id1: int,
    id2: int,
    comparison_type: str = "assessments",
    db_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Computes side-by-side longitudinal parameter deltas, percentage changes,
    and therapeutic trajectory between two assessment or lab records for the same patient.
    """
    if not patient_id:
        raise ValueError("Missing patient_id for longitudinal comparison.")

    target_path = db_path or DEFAULT_DB_PATH
    patient = get_patient_by_id(patient_id, db_path=target_path)
    if not patient:
        raise ValueError(f"Patient {patient_id} not found.")

    is_assessment = comparison_type in ("assessment", "assessments")

    # Safe integer parsing
    int_id1 = None
    int_id2 = None
    try:
        if id1 is not None:
            int_id1 = int(id1)
    except (ValueError, TypeError):
        pass
    try:
        if id2 is not None:
            int_id2 = int(id2)
    except (ValueError, TypeError):
        pass

    if is_assessment:
        history = get_patient_history(patient_id, db_path=target_path)
        if (not int_id1 or not int_id2) and len(history) >= 2:
            # history is sorted newest first
            int_id1 = history[-1]["assessment_id"]
            int_id2 = history[0]["assessment_id"]
        rec1 = get_assessment_by_id(int_id1, db_path=target_path) if int_id1 else None
        rec2 = get_assessment_by_id(int_id2, db_path=target_path) if int_id2 else None
    else:
        reports = get_lab_reports(patient_id=patient_id, db_path=target_path)
        if (not int_id1 or not int_id2) and len(reports) >= 2:
            int_id1 = reports[-1]["report_id"]
            int_id2 = reports[0]["report_id"]
        rec1 = get_lab_report_by_id(int_id1, db_path=target_path) if int_id1 else None
        rec2 = get_lab_report_by_id(int_id2, db_path=target_path) if int_id2 else None

    if not rec1 or not rec2:
        raise ValueError("Both comparison records must exist in the database.")

    # Chronological sort: earlier record is baseline (t1), later is follow-up (t2)
    date_key = "created_at" if is_assessment else "collection_date"
    date1 = str(rec1.get(date_key) or "")
    date2 = str(rec2.get(date_key) or "")

    if date1 > date2:
        baseline, followup = rec2, rec1
        base_id, follow_id = int_id2, int_id1
        base_date, follow_date = date2, date1
    else:
        baseline, followup = rec1, rec2
        base_id, follow_id = int_id1, int_id2
        base_date, follow_date = date1, date2

    # Track biological biomarkers with clinical units and interpretation direction
    BIOMARKER_SPECS = [
        ("Ceruloplasmin Level", "ceruloplasmin_level", "mg/dL", "20.0 – 40.0", False),
        ("Copper in Urine (24h)", "copper_urine", "µg/24h", "< 40.0", True),
        ("Free Copper in Serum", "free_copper_blood_serum", "µg/dL", "5.0 – 15.0", True),
        ("Copper in Blood Serum", "copper_blood_serum", "µg/dL", "70.0 – 140.0", True),
        ("ALT (SGPT)", "alt", "U/L", "7.0 – 56.0", True),
        ("AST (SGOT)", "ast", "U/L", "10.0 – 40.0", True),
        ("Total Bilirubin", "total_bilirubin", "mg/dL", "0.1 – 1.2", True),
        ("Serum Albumin", "albumin", "g/dL", "3.5 – 5.0", False),
        ("Alkaline Phosphatase (ALP)", "alkaline_phosphatase_alp", "U/L", "44.0 – 147.0", True),
        ("Prothrombin Time (INR)", "prothrombin_time_inr", "Ratio", "0.8 – 1.1", True),
        ("GGT", "gamma_glutamyl_transferase_ggt", "U/L", "9.0 – 48.0", True),
        ("Neurological Score", "neurological_symptoms_score", "Score (0-10)", "0 (Normal)", True),
        ("Cognitive Score", "cognitive_function_score", "Score (0-10)", "0 (Normal)", True)
    ]

    matrix = []
    improved_count = 0
    worsened_count = 0

    for label, col, unit, ref_range, lower_is_better in BIOMARKER_SPECS:
        v1 = baseline.get(col)
        v2 = followup.get(col)

        if v1 is None and v2 is None:
            continue

        try:
            f1 = float(v1) if v1 is not None else None
            f2 = float(v2) if v2 is not None else None
        except (ValueError, TypeError):
            f1, f2 = None, None

        if f1 is not None and f2 is not None:
            delta = round(f2 - f1, 2)
            pct = round(((f2 - f1) / abs(f1)) * 100, 1) if f1 != 0 else 0.0

            if abs(delta) < 0.01:
                status = "stable"
                status_label = "Stable"
                status_badge = "badge-neutral"
                icon = "▬"
            elif (delta < 0 and lower_is_better) or (delta > 0 and not lower_is_better):
                status = "improved"
                status_label = "Improving"
                status_badge = "badge-improved"
                icon = "▼" if lower_is_better else "▲"
                improved_count += 1
            else:
                status = "worsened"
                status_label = "Elevated"
                status_badge = "badge-worsened"
                icon = "▲" if lower_is_better else "▼"
                worsened_count += 1
        else:
            delta, pct = None, None
            status, status_label, status_badge, icon = "unknown", "N/A", "badge-neutral", "—"

        matrix.append({
            "label": label,
            "unit": unit,
            "reference_range": ref_range,
            "baseline_val": v1,
            "followup_val": v2,
            "delta": delta,
            "pct_change": pct,
            "status": status,
            "status_label": status_label,
            "status_badge": status_badge,
            "icon": icon
        })

    # Summary Trajectory Text
    u_copper_drop = False
    for m in matrix:
        if "Urine" in m["label"] and m["status"] == "improved":
            u_copper_drop = True

    if improved_count > worsened_count and u_copper_drop:
        overall_trend = "Therapeutic Response Confirmed"
        overall_badge = "badge-improved"
        clinical_synthesis = (
            "Marked therapeutic response: Reduction in 24-hour urinary copper excretion and normalization of hepatic enzymes "
            "indicates effective decoppering and clinical response to prescribed chelation / zinc maintenance therapy."
        )
    elif worsened_count > improved_count:
        overall_trend = "Elevated Biomarkers / Disease Activity"
        overall_badge = "badge-worsened"
        clinical_synthesis = (
            "Caution: Biomarker trajectories demonstrate increased copper accumulation or hepatic enzyme elevation. "
            "Review patient medication compliance, dosage adequacy, or intercurrent hepatic stress."
        )
    else:
        overall_trend = "Stable Longitudinal Baseline"
        overall_badge = "badge-neutral"
        clinical_synthesis = (
            "Longitudinal parameters demonstrate stable clinical baseline between the two evaluation periods."
        )

    return {
        "patient": patient,
        "comparison_type": comparison_type,
        "baseline": {
            "id": base_id,
            "date": base_date[:16] if base_date else "Baseline",
            "prediction_text": baseline.get("prediction_text"),
            "probability": baseline.get("probability"),
            "leipzig_score": baseline.get("leipzig_score"),
            "report_number": baseline.get("report_number")
        },
        "followup": {
            "id": follow_id,
            "date": follow_date[:16] if follow_date else "Follow-up",
            "prediction_text": followup.get("prediction_text"),
            "probability": followup.get("probability"),
            "leipzig_score": followup.get("leipzig_score"),
            "report_number": followup.get("report_number")
        },
        "matrix": matrix,
        "improved_count": improved_count,
        "worsened_count": worsened_count,
        "overall_trend": overall_trend,
        "overall_badge": overall_badge,
        "clinical_synthesis": clinical_synthesis
    }


def _parse_record_datetime(val: Any) -> Optional[datetime]:
    """Helper to safely parse timestamps from SQLite records across multiple formats."""
    if not val:
        return None
    val_str = str(val).strip()
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%B %d, %Y — %H:%M",
        "%B %d, %Y - %H:%M",
        "%B %d, %Y"
    ):
        try:
            return datetime.strptime(val_str, fmt)
        except ValueError:
            continue
    return None


def get_patient_longitudinal_series(
    patient_id: str,
    record_ids: Optional[List[int]] = None,
    comparison_type: str = "assessment",
    db_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Computes multi-visit longitudinal comparison series across all patient test records.
    Supports 1-visit (baseline), 2-visit (pairwise delta), and 3+-visit side-by-side matrices.
    Calculates absolute delta, percentage variation, directional clinical trajectory,
    and relative Day offsets (e.g. Day 1, Day 15, Day 20).
    """
    if not patient_id:
        raise ValueError("Missing required patient_id.")

    target_path = db_path or DEFAULT_DB_PATH
    patient = get_patient_by_id(patient_id, db_path=target_path)
    if not patient:
        raise ValueError(f"Patient {patient_id} not found.")

    is_assessment = comparison_type in ("assessment", "assessments")
    if is_assessment:
        # History is returned newest-first; reverse to get chronological oldest-first (Day 1 -> Day N)
        raw_records = get_patient_history(patient_id, db_path=target_path)[::-1]
        date_key = "created_at"
        id_key = "assessment_id"
    else:
        raw_reports = get_lab_reports(patient_id=patient_id, limit=200, db_path=target_path)[::-1]
        raw_records = raw_reports
        date_key = "collection_date"
        id_key = "report_id"

    # Filter by specific record_ids if requested (e.g., user selected specific records)
    if record_ids:
        filter_set = {int(x) for x in record_ids if x is not None}
        records = [r for r in raw_records if r.get(id_key) in filter_set]
    else:
        records = raw_records

    if not records:
        return {
            "patient": patient,
            "comparison_type": comparison_type,
            "total_visits": 0,
            "has_multiple_visits": False,
            "visits": [],
            "parameters": [],
            "improved_count": 0,
            "worsened_count": 0,
            "overall_trend": "No Reports Recorded",
            "overall_badge": "badge-neutral",
            "clinical_synthesis": "No historical diagnostic reports found for this patient.",
            "all_assessments": get_patient_history(patient_id, db_path=target_path),
            "all_lab_reports": get_lab_reports(patient_id=patient_id, db_path=target_path)
        }

    # Baseline timestamp for relative Day calculations
    base_dt = _parse_record_datetime(records[0].get("test_date") or records[0].get(date_key) or records[0].get("created_at"))

    visits = []
    for idx, rec in enumerate(records):
        rec_dt = _parse_record_datetime(rec.get("test_date") or rec.get(date_key) or rec.get("created_at"))
        
        if base_dt and rec_dt:
            days_diff = (rec_dt.date() - base_dt.date()).days
            if idx == 0:
                day_label = "Day 1"
                visit_day_label = "Visit 1 (Day 1)"
            elif days_diff > 0:
                day_label = f"Day {days_diff + 1}"
                visit_day_label = f"Visit {idx + 1} (Day {days_diff + 1})"
            else:
                day_label = "Day 1"
                visit_day_label = f"Visit {idx + 1} (Day 1)"
        else:
            day_label = f"Day {idx + 1}"
            visit_day_label = f"Visit {idx + 1}"

        raw_date_str = str(rec.get("test_date") or rec.get(date_key) or rec.get("created_at") or "")
        clean_date = raw_date_str[:10] if len(raw_date_str) >= 10 else raw_date_str

        visits.append({
            "index": idx,
            "visit_number": idx + 1,
            "record_id": rec.get(id_key),
            "report_number": rec.get("report_number") or f"REC-{rec.get(id_key)}",
            "day_label": day_label,
            "visit_day_label": visit_day_label,
            "header_title": f"{visit_day_label} - {clean_date}" if clean_date else visit_day_label,
            "date": clean_date,
            "full_timestamp": raw_date_str[:16],
            "prediction_text": rec.get("prediction_text"),
            "probability": rec.get("probability"),
            "leipzig_score": rec.get("leipzig_score")
        })

    # Parameter longitudinal matrix
    param_rows = []
    improved_count = 0
    worsened_count = 0

    for label, col, unit, ref_range, lower_is_better in BIOMARKER_SPECS:
        values = []
        for rec in records:
            val = rec.get(col)
            if val is None and "inputs_dict" in rec:
                feature_key = COL_TO_FEATURE_MAP.get(col, label)
                val = rec["inputs_dict"].get(feature_key)
            try:
                num_val = float(val) if val is not None and str(val).strip() != "" else None
            except (ValueError, TypeError):
                num_val = None
            values.append(num_val)

        # Check if parameter was measured in at least one visit
        if all(v is None for v in values):
            continue

        latest_delta = None
        latest_pct = None
        trend_status = "baseline"
        trend_badge = "badge-neutral"
        trend_text = "Baseline"
        trend_icon = "•"

        if len(records) >= 2:
            v_prev = values[-2]
            v_curr = values[-1]

            if v_prev is not None and v_curr is not None:
                latest_delta = round(v_curr - v_prev, 2)
                latest_pct = round(((v_curr - v_prev) / abs(v_prev)) * 100, 1) if v_prev != 0 else 0.0

                if abs(latest_delta) < 0.01:
                    trend_status = "stable"
                    trend_badge = "badge-neutral"
                    trend_text = "No Change"
                    trend_icon = "▬"
                elif (latest_delta < 0 and lower_is_better) or (latest_delta > 0 and not lower_is_better):
                    trend_status = "improved"
                    trend_badge = "badge-improved"
                    arrow = "↓" if latest_delta < 0 else "↑"
                    sign = "+" if latest_delta > 0 else ""
                    trend_text = f"{arrow} {sign}{latest_delta} ({sign}{latest_pct}%)"
                    trend_icon = arrow
                    improved_count += 1
                else:
                    trend_status = "worsened"
                    trend_badge = "badge-worsened"
                    arrow = "↑" if latest_delta > 0 else "↓"
                    sign = "+" if latest_delta > 0 else ""
                    trend_text = f"{arrow} {sign}{latest_delta} ({sign}{latest_pct}%)"
                    trend_icon = arrow
                    worsened_count += 1
            else:
                trend_status = "unknown"
                trend_badge = "badge-neutral"
                trend_text = "—"
                trend_icon = "—"

        param_rows.append({
            "label": label,
            "column": col,
            "unit": unit,
            "reference_range": ref_range,
            "lower_is_better": lower_is_better,
            "values": values,
            "visit_values": values,
            "latest_delta": latest_delta,
            "latest_pct": latest_pct,
            "trend_status": trend_status,
            "trend_badge": trend_badge,
            "trend_text": trend_text,
            "trend_icon": trend_icon
        })

    # Overall clinical trajectory synthesis
    n_visits = len(records)
    if n_visits >= 2:
        if improved_count > worsened_count:
            overall_trend = "Therapeutic Response Confirmed"
            overall_badge = "badge-improved"
            clinical_synthesis = (
                f"Therapeutic response confirmed across {n_visits} evaluation periods: "
                "Progressive decoppering and normalization of hepatic/neurological biomarkers indicate effective therapy."
            )
        elif worsened_count > improved_count:
            overall_trend = "Elevated Biomarkers / Disease Activity"
            overall_badge = "badge-worsened"
            clinical_synthesis = (
                f"Biomarker trajectory across {n_visits} evaluation periods demonstrates elevated copper excretion or hepatic stress. "
                "Review patient medication compliance, dosage adequacy, or intercurrent hepatic stress."
            )
        else:
            overall_trend = "Stable Longitudinal Baseline"
            overall_badge = "badge-neutral"
            clinical_synthesis = (
                f"Longitudinal monitoring across {n_visits} evaluation periods demonstrates a stable clinical baseline."
            )
    else:
        overall_trend = "Baseline Assessment Recorded"
        overall_badge = "badge-neutral"
        clinical_synthesis = (
            "Baseline patient assessment recorded. Subsequent follow-up tests under this Patient ID will automatically "
            "calculate longitudinal deltas, percentage variations, and therapeutic trajectory curves."
        )

    return {
        "patient": patient,
        "comparison_type": comparison_type,
        "total_visits": n_visits,
        "has_multiple_visits": n_visits >= 2,
        "visits": visits,
        "parameters": param_rows,
        "improved_count": improved_count,
        "worsened_count": worsened_count,
        "overall_trend": overall_trend,
        "overall_badge": overall_badge,
        "clinical_synthesis": clinical_synthesis,
        "all_assessments": get_patient_history(patient_id, db_path=target_path),
        "all_lab_reports": get_lab_reports(patient_id=patient_id, db_path=target_path)
    }


# ==============================================================================
# CHIEF DOCTOR GOVERNANCE & SYSTEM OBSERVABILITY HELPERS
# ==============================================================================

def get_system_health_stats(db_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Computes real-time system metrics, table row counts, SQLite database file size,
    and storage health for Chief Doctor system monitoring.
    """
    target_path = db_path or DEFAULT_DB_PATH
    db_size_bytes = 0
    if os.path.exists(target_path):
        db_size_bytes = os.path.getsize(target_path)
    
    db_size_kb = round(db_size_bytes / 1024, 2)
    db_size_mb = round(db_size_bytes / (1024 * 1024), 2)

    with open_db(target_path) as conn:
        cursor = conn.cursor()
        
        # Table counts
        def _count(table: str) -> int:
            try:
                cursor.execute(f"SELECT COUNT(*) FROM {table};")
                return cursor.fetchone()[0]
            except Exception:
                return 0

        counts = {
            "users": _count("users"),
            "patients": _count("patients"),
            "assessments": _count("assessments"),
            "rag_documents": _count("rag_documents"),
            "rag_query_logs": _count("rag_query_logs"),
            "audit_logs": _count("audit_logs"),
            "lab_reports": _count("lab_reports"),
            "chat_sessions": _count("chat_sessions"),
            "chat_messages": _count("chat_messages")
        }

        # Role breakdown
        cursor.execute("SELECT role, COUNT(*) FROM users GROUP BY role;")
        role_counts = {r[0]: r[1] for r in cursor.fetchall()}

        # Active vs deactivated users
        cursor.execute("SELECT is_active, COUNT(*) FROM users GROUP BY is_active;")
        active_counts = {r[0]: r[1] for r in cursor.fetchall()}

        # SQLite integrity check
        cursor.execute("PRAGMA integrity_check;")
        integrity_row = cursor.fetchone()
        integrity_status = integrity_row[0] if integrity_row else "unknown"

        # PRAGMA foreign_keys
        cursor.execute("PRAGMA foreign_keys;")
        fk_row = cursor.fetchone()
        foreign_keys_enabled = bool(fk_row[0]) if fk_row else False

        # SQLite Version
        cursor.execute("SELECT sqlite_version();")
        sqlite_ver = cursor.fetchone()[0]

    return {
        "db_path": target_path,
        "db_size_bytes": db_size_bytes,
        "db_size_kb": db_size_kb,
        "db_size_mb": db_size_mb,
        "db_integrity": integrity_status,
        "foreign_keys_enabled": foreign_keys_enabled,
        "sqlite_version": sqlite_ver,
        "table_counts": counts,
        "role_breakdown": role_counts,
        "active_users_count": active_counts.get(1, 0),
        "deactivated_users_count": active_counts.get(0, 0),
        "status": "HEALTHY" if integrity_status == "ok" else "DEGRADED"
    }


def get_filtered_audit_logs(
    limit: int = 100,
    offset: int = 0,
    action: Optional[str] = None,
    status: Optional[str] = None,
    username: Optional[str] = None,
    search: Optional[str] = None,
    db_path: Optional[str] = None
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Retrieves filterable, searchable, and paginated audit logs for the Chief Doctor.
    Returns (records, total_matching_count).
    """
    target_path = db_path or DEFAULT_DB_PATH
    conditions = []
    params: List[Any] = []

    if action:
        conditions.append("action = ?")
        params.append(action.strip())

    if status:
        conditions.append("status = ?")
        params.append(status.strip())

    if username:
        conditions.append("username LIKE ?")
        params.append(f"%{username.strip()}%")

    if search:
        s = f"%{search.strip()}%"
        conditions.append("(action LIKE ? OR details LIKE ? OR username LIKE ? OR resource_id LIKE ?)")
        params.extend([s, s, s, s])

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    with open_db(target_path) as conn:
        cursor = conn.cursor()

        # Count total matching
        cursor.execute(f"SELECT COUNT(*) FROM audit_logs {where_clause};", tuple(params))
        total_count = cursor.fetchone()[0]

        # Fetch page
        query = f"""
            SELECT log_id, user_id, username, action, resource_id, ip_address, status, details, created_at
            FROM audit_logs
            {where_clause}
            ORDER BY created_at DESC, log_id DESC
            LIMIT ? OFFSET ?;
        """
        cursor.execute(query, tuple(params + [limit, offset]))
        records = [dict(r) for r in cursor.fetchall()]

    return records, total_count


def export_audit_logs_csv(limit: int = 2000, db_path: Optional[str] = None) -> str:
    """Generates RFC 4180 compliant CSV string of immutable audit logs."""
    target_path = db_path or DEFAULT_DB_PATH
    output = io.StringIO()
    writer = csv.writer(output, quoting=csv.QUOTE_MINIMAL)
    writer.writerow(["Log ID", "Timestamp (UTC)", "Actor Username", "Action", "Status", "IP Address", "Resource ID", "Details"])

    with open_db(target_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT log_id, created_at, username, action, status, ip_address, resource_id, details
            FROM audit_logs
            ORDER BY created_at DESC, log_id DESC
            LIMIT ?;
        """, (limit,))
        for r in cursor.fetchall():
            writer.writerow([
                r["log_id"],
                r["created_at"],
                r["username"] or "ANONYMOUS",
                r["action"],
                r["status"],
                r["ip_address"] or "N/A",
                r["resource_id"] or "N/A",
                (r["details"] or "").replace("\n", " ")
            ])

    return output.getvalue()


def get_admin_overview_metrics(db_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Computes aggregated high-level KPIs for the Chief Doctor executive overview.
    Strictly derived from live database records.
    """
    target_path = db_path or DEFAULT_DB_PATH
    with open_db(target_path) as conn:
        cursor = conn.cursor()

        # 1. Patients total
        cursor.execute("SELECT COUNT(*) FROM patients;")
        total_patients = cursor.fetchone()[0]

        # 2. Total assessments & Wilson Positive counts
        cursor.execute("SELECT COUNT(*), SUM(CASE WHEN prediction_label = 1 THEN 1 ELSE 0 END) FROM assessments;")
        row_assess = cursor.fetchone()
        total_assessments = row_assess[0] if row_assess else 0
        positive_assessments = row_assess[1] if (row_assess and row_assess[1]) else 0

        # 3. High risk patients count (probability >= 0.70)
        cursor.execute("SELECT COUNT(DISTINCT patient_id) FROM assessments WHERE probability >= 0.70;")
        high_risk_patients = cursor.fetchone()[0]

        # 4. Registered users breakdown
        cursor.execute("SELECT COUNT(*), SUM(CASE WHEN is_active = 1 THEN 1 ELSE 0 END) FROM users;")
        row_users = cursor.fetchone()
        total_users = row_users[0] if row_users else 0
        active_users = row_users[1] if (row_users and row_users[1]) else 0

        cursor.execute("SELECT COUNT(*) FROM users WHERE role = 'clinician' AND is_active = 1;")
        active_clinicians = cursor.fetchone()[0]

        # 5. RAG Guidelines status
        cursor.execute("""
            SELECT 
                SUM(CASE WHEN review_status = 'pending_approval' THEN 1 ELSE 0 END),
                SUM(CASE WHEN review_status = 'approved' THEN 1 ELSE 0 END),
                SUM(CASE WHEN review_status = 'rejected' THEN 1 ELSE 0 END)
            FROM rag_documents;
        """)
        row_docs = cursor.fetchone()
        pending_guidelines = (row_docs[0] or 0) if row_docs else 0
        approved_guidelines = (row_docs[1] or 0) if row_docs else 0
        rejected_guidelines = (row_docs[2] or 0) if row_docs else 0

        # 6. Recent security audit events in the past 24 hours
        cursor.execute("""
            SELECT COUNT(*) FROM audit_logs 
            WHERE created_at >= datetime('now', '-1 day');
        """)
        events_24h = cursor.fetchone()[0]

        # 7. Recent denied / security warnings in the past 24 hours
        cursor.execute("""
            SELECT COUNT(*) FROM audit_logs 
            WHERE status = 'DENIED' AND created_at >= datetime('now', '-1 day');
        """)
        security_warnings_24h = cursor.fetchone()[0]

        # 8. Certified lab reports total
        cursor.execute("SELECT COUNT(*) FROM lab_reports;")
        total_lab_reports = cursor.fetchone()[0]

    return {
        "total_patients": total_patients,
        "total_assessments": total_assessments,
        "positive_assessments": positive_assessments,
        "high_risk_patients": high_risk_patients,
        "total_users": total_users,
        "active_users": active_users,
        "active_clinicians": active_clinicians,
        "pending_guidelines": pending_guidelines,
        "approved_guidelines": approved_guidelines,
        "rejected_guidelines": rejected_guidelines,
        "events_24h": events_24h,
        "security_warnings_24h": security_warnings_24h,
        "total_lab_reports": total_lab_reports
    }



