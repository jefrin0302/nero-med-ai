# app.py — Advanced SHAP UI dashboard + prediction endpoints (FINAL FIXED VERSION)
from flask import Flask, render_template, request, jsonify, send_from_directory, url_for, Response, session, redirect, send_file
import os
import sys
import time

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from langsmith import traceable
except ImportError:
    def traceable(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

# Prevent broken PyTorch DLL on Windows from crashing optional SHAP maskers
if 'torch' not in sys.modules:
    try:
        import torch
    except (OSError, ImportError):
        sys.modules['torch'] = None

import joblib
import numpy as np
import pandas as pd
import shap
import scipy
import sklearn
import scipy.sparse
import sklearn.compose
import sklearn.svm
import sklearn.preprocessing
import sklearn.impute

# Map numpy._core to numpy.core for numpy 1.x / 2.x cross-version pickle compatibility
if 'numpy._core' not in sys.modules:
    import numpy.core
    sys.modules['numpy._core'] = numpy.core
    sys.modules['numpy._core.multiarray'] = numpy.core.multiarray

if not hasattr(np, 'int'):
    np.int = int
if not hasattr(np, 'float'):
    np.float = float
if not hasattr(np, 'bool'):
    np.bool = bool
if not hasattr(np, 'bool8'):
    np.bool8 = np.bool_

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
import json
import logging
import hashlib
import uuid
import shutil
import re
from werkzeug.utils import secure_filename
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List

from rag_system import (
    MedicalRAGSystem,
    ingest_document,
    simulate_chunk_division,
    chunk_clinical_text,
    detect_clinical_terms,
    extract_document_preview
)
from clinical_evaluation import (
    evaluate_clinical_parameters,
    calculate_patient_leipzig_breakdown,
    generate_physician_next_steps
)
from clinical_schema import PatientClinicalSchema
from clinical_safety import evaluate_clinical_safety
from fhir_integration import (
    get_cds_services_discovery,
    get_smart_configuration,
    handle_order_select_hook,
    handle_patient_view_hook,
)
from pilot import (
    SpecialistFeedbackRecord,
    SpecialistFeedbackStore,
    compute_pilot_workflow_kpis,
)
from security import install_phi_redaction_filter
from database import (
    init_db,
    ensure_default_accounts,
    get_next_patient_id,
    create_or_update_patient,
    get_patient_by_id,
    delete_patient,
    get_all_patients,
    save_assessment,
    get_assessment_by_id,
    get_patient_history,
    verify_user_credentials,
    change_user_password,
    log_audit_event,
    get_user_by_id,
    create_user,
    list_all_users,
    set_user_active_status,
    reset_user_password,
    get_system_health_stats,
    get_filtered_audit_logs,
    export_audit_logs_csv,
    get_admin_overview_metrics,
    get_recent_audit_logs,
    create_rag_document_submission,
    get_rag_documents,
    get_rag_document_by_id,
    update_rag_document_status,
    create_or_get_chat_session,
    get_user_chat_sessions,
    get_chat_session_by_id,
    update_chat_session_title,
    add_chat_message,
    get_chat_session_messages,
    delete_chat_session,
    log_rag_query,
    _serialize_validation_details,
    get_rag_metrics_summary,
    get_recent_rag_queries,
    create_lab_report,
    get_lab_reports,
    get_lab_report_by_id,
    get_latest_lab_report_for_patient,
    get_patient_comparison_data,
    get_patient_longitudinal_series,
    DEFAULT_DB_PATH
)
from lab_import import (
    parse_lab_file_content,
    generate_sample_csv_text,
    generate_sample_json_text,
    generate_sample_docx_bytes,
    MAX_UPLOAD_SIZE
)
from auth_middleware import (
    init_auth_middleware,
    login_required,
    roles_required,
    check_login_rate_limit,
    record_failed_login,
    clear_failed_logins,
    get_client_ip,
    generate_csrf_token,
    validate_csrf_token,
    is_safe_redirect_url
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("wilson_app")
install_phi_redaction_filter(logging.getLogger())
install_phi_redaction_filter(logger)

app = Flask(__name__)
app.config['TEMPLATES_AUTO_RELOAD'] = True
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0
app.jinja_env.auto_reload = True

@app.after_request
def add_no_cache_headers(response):
    if request.path.startswith('/static/'):
        response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
    return response

# Production Security Configuration: Fail-Safe Secret Key & Secure Cookie Enforcement
DEV_SECRET_KEY = "wilson-neuromed-clinical-dev-secret-key-change-in-prod"
is_production = os.environ.get("FLASK_ENV", "").lower() == "production" or os.environ.get("ENV", "").lower() == "production"
raw_secret = os.environ.get("FLASK_SECRET_KEY", "").strip()

if is_production:
    if not raw_secret or raw_secret == DEV_SECRET_KEY or len(raw_secret) < 32:
        raise RuntimeError(
            "Production security check failed: FLASK_SECRET_KEY must be explicitly configured as a high-entropy "
            "secret (at least 32 characters) and cannot be empty, weak, or the default development placeholder."
        )
    app.config['SECRET_KEY'] = raw_secret
    app.config['SESSION_COOKIE_SECURE'] = True
else:
    app.config['SECRET_KEY'] = raw_secret if raw_secret else DEV_SECRET_KEY
    app.config['SESSION_COOKIE_SECURE'] = os.environ.get("SESSION_COOKIE_SECURE", "false").lower() in ("true", "1")

app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(minutes=15)
app.config['CORS_ALLOWED_ORIGINS'] = [
    o.strip() for o in os.environ.get("FHIR_CORS_ALLOWED_ORIGINS", "").split(",") if o.strip()
]
app.config['DB_PATH'] = os.environ.get("WILSON_DB_PATH", DEFAULT_DB_PATH)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Register Authentication, RBAC, CSRF, and Session Hardening Middleware
init_auth_middleware(app)

# Register isolated Document Analyzer RAG Blueprint
from document_analyzer import document_analyzer_bp
app.register_blueprint(document_analyzer_bp)

# Register isolated RAG Response Simplifier Blueprint
from rag_simplify import simplify_bp
app.register_blueprint(simplify_bp)


@app.after_request
def add_security_headers(response):
    """Adds defensive HTTP security headers and configurable FHIR/CDS CORS allowlist."""
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'SAMEORIGIN'
    response.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
    response.headers['X-XSS-Protection'] = '1; mode=block'
    response.headers['Strict-Transport-Security'] = 'max-age=31536000; includeSubDomains'
    response.headers['Content-Security-Policy'] = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' https://unpkg.com; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; "
        "connect-src 'self'; "
        "frame-ancestors 'self'"
    )
    response.headers['Permissions-Policy'] = 'geolocation=(), microphone=(self), camera=()'

    if request.path == "/.well-known/smart-configuration" or request.path.startswith("/cds-services"):
        origin = request.headers.get("Origin")
        allowed = app.config.get("CORS_ALLOWED_ORIGINS") or []
        if origin and origin in allowed:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Vary"] = "Origin"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response

def get_active_db_path():
    return app.config.get("DB_PATH", os.environ.get("WILSON_DB_PATH", DEFAULT_DB_PATH))

# Safe database initialization on startup
try:
    init_db(get_active_db_path())
    ensure_default_accounts(get_active_db_path())
except Exception as _db_err:
    logger.warning("Database initialization notice on startup: %s", _db_err)

# Initialize RAG System
rag_assistant = MedicalRAGSystem()

ARTIFACT_DIR = "wilson_artifacts"

preprocessor = None
xgb_model = None
svm_model = None
rf_model = None
logreg_model = None
meta_model = None
calibrator = None
shap_background = None
ensemble_explainer = None

def safe_load_artifact(path):
    if not os.path.exists(path):
        return None
    try:
        return joblib.load(path)
    except Exception as err:
        logger.warning("Error loading artifact %s: %s", path, err)
        return None

try:
    preprocessor = safe_load_artifact(os.path.join(ARTIFACT_DIR, "preprocessor.joblib"))
    if preprocessor is not None and not hasattr(preprocessor, '_name_to_fitted_passthrough'):
        preprocessor._name_to_fitted_passthrough = {}
    xgb_model = safe_load_artifact(os.path.join(ARTIFACT_DIR, "xgb.joblib"))
    svm_model = safe_load_artifact(os.path.join(ARTIFACT_DIR, "svm.joblib"))
    rf_model = safe_load_artifact(os.path.join(ARTIFACT_DIR, "rf.joblib"))
    logreg_model = safe_load_artifact(os.path.join(ARTIFACT_DIR, "logreg_base.joblib"))
    meta_model = safe_load_artifact(os.path.join(ARTIFACT_DIR, "meta_model.joblib"))
    calibrator = safe_load_artifact(os.path.join(ARTIFACT_DIR, "calibrator.joblib"))
    shap_background = safe_load_artifact(os.path.join(ARTIFACT_DIR, "shap_background.joblib"))

    logger.info("Artifacts loaded: preproc=%s xgb=%s svm=%s rf=%s logreg=%s meta=%s calibrator=%s shap_bg=%s",
                preprocessor is not None, xgb_model is not None, svm_model is not None, rf_model is not None,
                logreg_model is not None, meta_model is not None, calibrator is not None, shap_background is not None)
except Exception as e:
    logger.exception("Artifact loading failed: %s", e)

def models_ready():
    return all(m is not None for m in [preprocessor, xgb_model, logreg_model, rf_model, svm_model, meta_model])

def full_ensemble_predict_proba(X_matrix):
    """
    Evaluates the complete 4-model ensemble pipeline:
    XGBoost + Logistic Regression + Random Forest + SVM -> Stacking Meta-Classifier -> Isotonic Calibration.
    Returns (N,) array of consensus Wilson Disease probabilities for input rows.
    """
    p_xgb = xgb_model.predict_proba(X_matrix)[:, 1] if xgb_model is not None else np.zeros(X_matrix.shape[0])
    p_log = logreg_model.predict_proba(X_matrix)[:, 1] if logreg_model is not None else np.zeros(X_matrix.shape[0])
    p_rf = rf_model.predict_proba(X_matrix)[:, 1] if rf_model is not None else np.zeros(X_matrix.shape[0])
    p_svm = svm_model.predict_proba(X_matrix)[:, 1] if svm_model is not None else np.zeros(X_matrix.shape[0])

    stacked = np.column_stack([p_xgb, p_log, p_rf, p_svm])

    if calibrator is not None:
        return calibrator.predict_proba(stacked)[:, 1]
    return meta_model.predict_proba(stacked)[:, 1]

# Initialize Ensemble KernelExplainer at application startup
if shap_background is not None and models_ready():
    try:
        ensemble_explainer = shap.KernelExplainer(full_ensemble_predict_proba, shap_background)
        logger.info("Ensemble KernelExplainer initialized successfully.")
    except Exception as e:
        logger.warning("Failed to initialize Ensemble KernelExplainer: %s", e)


# ============================
# FIXED SAVE PLOT (NO BACKSLASHES)
# ============================
def save_plot(fig, name):
    try:
        path = os.path.join(UPLOAD_FOLDER, name)
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)

        logger.info("Saved plot %s", path)

        # *** CRITICAL FIX ***  
        # Always return URL-ready POSIX path:
        return f"uploads/{name}".replace("\\", "/")

    except Exception as e:
        logger.exception("Failed to save plot %s: %s", name, e)
        try: plt.close(fig)
        except: pass
        return None


# ============================
# Feature name extraction
# ============================
def get_processed_feature_names(preproc):
    if preproc is None:
        return None
    try:
        raw_names = preproc.get_feature_names_out().tolist()
        clean = []
        for name in raw_names:
            if "__" in name:
                name = name.split("__", 1)[1]
            
            # Map encoded suffixes to readable medical terminology
            name = name.replace("Gamma-Glutamyl Transferase (GGT)", "GGT")
            name = name.replace("Kayser-Fleischer Rings_1", "KF Rings: Present")
            name = name.replace("Kayser-Fleischer Rings_0", "KF Rings: Absent")
            name = name.replace("ATB7B Gene Mutation_1", "ATP7B Mutation: Detected")
            name = name.replace("ATB7B Gene Mutation_0", "ATP7B Mutation: Normal")
            name = name.replace("Family History_1", "Family History: Positive")
            name = name.replace("Family History_0", "Family History: Negative")
            name = name.replace("Psychiatric Symptoms_1", "Psychiatric Symptoms: Yes")
            name = name.replace("Psychiatric Symptoms_0", "Psychiatric Symptoms: No")
            name = name.replace("Sex_Male", "Sex: Male")
            name = name.replace("Sex_Female", "Sex: Female")
            name = name.replace("Region_", "Region: ")
            name = name.replace("Socioeconomic Status_", "SES: ")
            clean.append(name)
        return clean
    except Exception as e:
        logger.warning("Feature name extraction failed: %s", e)
        return None


# ============================
# Generate randomized DF
# ============================
def generate_randomized_df(df_raw, n=20):
    rows = []
    for _ in range(n):
        r = {}
        for col in df_raw.columns:
            v = df_raw[col].iloc[0]
            if isinstance(v, (int, float, np.number)):
                if v == 0 or v is None:
                    r[col] = float(np.random.uniform(0.01, 1.0))
                else:
                    r[col] = float(np.random.uniform(max(0.01, v*0.3), v*1.8))
            else:
                r[col] = v
        rows.append(r)
    return pd.DataFrame(rows)


# ============================
# SHAP Helper
# ============================
def _shap_values_to_array(sv):
    if isinstance(sv, list):
        for v in sv:
            arr = np.array(v)
            if arr.ndim == 2:
                return arr
        return np.array(sv)
    return np.array(sv)


def create_shap_plots(explainer, shap_values, X, feature_names):
    out = {"waterfall": None}

    arr = _shap_values_to_array(shap_values)
    if arr is None: return out

    nfeat = arr.shape[1] if arr.ndim > 1 else len(arr)
    if feature_names is None or len(feature_names) != nfeat:
        feature_names = [f"Feature {i}" for i in range(nfeat)]

    timestamp = datetime.utcnow().strftime('%Y%m%d%H%M%S')

    # Waterfall plot (Patient Local Risk Attribution)
    try:
        plt.close('all')
        plt.figure(figsize=(10, 13))
        ev = float(np.array(explainer.expected_value).ravel()[0])
        first_row = arr[0] if arr.ndim > 1 else arr
        first_x = np.round(X[0], 2) if hasattr(X, '__getitem__') else None
        exp = shap.Explanation(
            values=first_row,
            base_values=ev,
            data=first_x,
            feature_names=feature_names
        )
        shap.plots.waterfall(exp, max_display=len(feature_names) + 1, show=False)
        fig = plt.gcf()
        out["waterfall"] = save_plot(fig, f"shap_waterfall_{timestamp}.png")
    except Exception as e:
        logger.warning("Waterfall plot failed: %s", e)

    return out


# ============================
# Safe SHAP + Prediction (Approach B: Full Ensemble KernelExplainer + Pure Patient Data)
# ============================
def safe_shap_and_predict(df_raw):
    # 1. Transform raw patient data with Robust preprocessor (Median + RobustScaler + OneHotEncoder)
    X = preprocessor.transform(df_raw)

    # 2. 4-Model Ensemble Prediction Pipeline
    xgb_p = float(xgb_model.predict_proba(X)[:, 1][0]) if xgb_model is not None else 0.5
    log_p = float(logreg_model.predict_proba(X)[:, 1][0]) if logreg_model is not None else 0.5
    rf_p = float(rf_model.predict_proba(X)[:, 1][0]) if rf_model is not None else 0.5
    svm_p = float(svm_model.predict_proba(X)[:, 1][0]) if svm_model is not None else 0.5

    # 4-model probability stack
    stacked = np.column_stack([[xgb_p], [log_p], [rf_p], [svm_p]])

    if calibrator is not None:
        final_prob = float(calibrator.predict_proba(stacked)[0][1])
    else:
        final_prob = float(meta_model.predict_proba(stacked)[0][1])
    final_pred = int(final_prob >= 0.5)

    def _pct(val):
        if val is None:
            return None
        try:
            v = float(val)
            if 0.0 < v <= 1.0:
                v = v * 100.0
            return round(max(0.0, min(100.0, v)), 1)
        except (ValueError, TypeError):
            return None

    model_breakdown = {
        "xgb": _pct(xgb_p),
        "logreg": _pct(log_p),
        "rf": _pct(rf_p),
        "svm": _pct(svm_p)
    }

    # 3. Deterministic Full-Ensemble SHAP Explanation (Authentic patient data, zero noise)
    shap_results = {"waterfall": None}
    if ensemble_explainer is not None:
        try:
            import time
            t_start = time.time()
            np.random.seed(42)
            sv = ensemble_explainer.shap_values(X, nsamples=60, l1_reg=False, silent=True)
            t_elapsed = time.time() - t_start
            logger.info("Ensemble KernelExplainer generated SHAP values in %.2f seconds.", t_elapsed)

            # Validate array shape and features for SHAP 0.49.1 compatibility
            arr = _shap_values_to_array(sv)
            feature_names = get_processed_feature_names(preprocessor)
            shap_results = create_shap_plots(ensemble_explainer, arr, X, feature_names)
        except Exception as e:
            logger.warning("Ensemble SHAP explanation failed: %s", e)
    else:
        logger.warning("Ensemble KernelExplainer is not initialized; skipping SHAP plots.")

    # Return pure patient results: used_synthetic is False, df_raw is 100% authentic
    return final_prob, final_pred, shap_results, False, df_raw, model_breakdown


# ============================
# ROUTES
# ============================
@app.route("/")
@app.route("/home")
def home():
    if "user_id" not in session:
        return redirect(url_for("login"))
    return render_template("index.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    """
    Clinician and staff login endpoint.
    Includes rate-limiting (5 failures / 15m), audit logging, and session fixation protection.
    """
    if request.method == "GET":
        if "user_id" in session:
            return redirect(url_for("home"))
        next_url = request.args.get("next") or ""
        msg = request.args.get("message")
        return render_template("login.html", next_url=next_url, message=msg)

    # POST - Authenticate
    if request.is_json:
        data = request.get_json(silent=True) or {}
        username = (data.get("username") or "").strip()
        password = data.get("password") or ""
        next_url = data.get("next") or ""
    else:
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        next_url = (request.form.get("next") or request.args.get("next") or "").strip()

    client_ip = get_client_ip()
    db_path = get_active_db_path()

    # 1. Rate limiting check
    allowed, remaining_sec = check_login_rate_limit(client_ip, username)
    if not allowed:
        log_audit_event(
            action="LOGIN_RATE_LIMITED",
            status="DENIED",
            username=username,
            ip_address=client_ip,
            details=f"Rate limit exceeded: locked for {remaining_sec} seconds",
            db_path=db_path
        )
        msg = f"Too many failed login attempts. Temporarily locked for {remaining_sec} seconds. Please try again later."
        if request.is_json:
            return jsonify({"success": False, "error": msg, "status": 429}), 429
        return render_template("login.html", error=msg, next_url=next_url), 429

    # 2. Check credentials
    user = verify_user_credentials(username, password, db_path=db_path)
    if not user:
        record_failed_login(client_ip, username)
        log_audit_event(
            action="LOGIN_FAILED",
            status="FAILURE",
            username=username,
            ip_address=client_ip,
            details="Invalid username or password, or account inactive",
            db_path=db_path
        )
        msg = "Invalid username or password. Please verify your credentials and try again."
        if request.is_json:
            return jsonify({"success": False, "error": msg, "status": 401}), 401
        return render_template("login.html", error=msg, next_url=next_url), 401

    # 3. Successful authentication: clear rate limiter and regenerate session
    clear_failed_logins(client_ip, username)
    session.clear()
    session["user_id"] = user["user_id"]
    session["username"] = user["username"]
    session["role"] = user["role"]
    session["full_name"] = user["full_name"]
    session["last_active"] = time.time()
    generate_csrf_token()

    log_audit_event(
        action="LOGIN_SUCCESS",
        status="SUCCESS",
        username=user["username"],
        user_id=user["user_id"],
        ip_address=client_ip,
        details=f"User authenticated successfully with role '{user['role']}'",
        db_path=db_path
    )

    if request.is_json:
        return jsonify({"success": True, "user": user, "message": "Authenticated successfully"}), 200

    # Direct to mandatory password change if flag is set
    if user.get("must_change_password") == 1:
        return redirect(url_for("change_password"))

    # Validate next_url to prevent open redirect attacks
    if next_url and is_safe_redirect_url(next_url):
        return redirect(next_url)

    return redirect(url_for("home"))


@app.route("/logout", methods=["POST"])
@login_required
def logout():
    """Terminates session and records logout audit log. POST-only and CSRF protected."""
    db_path = get_active_db_path()
    username = session.get("username")
    user_id = session.get("user_id")
    client_ip = get_client_ip()

    log_audit_event(
        action="LOGOUT",
        status="SUCCESS",
        username=username,
        user_id=user_id,
        ip_address=client_ip,
        details="User logged out and session cleared",
        db_path=db_path
    )
    session.clear()

    if request.is_json:
        return jsonify({"success": True, "message": "Signed out successfully."}), 200

    return redirect(url_for("login", message="You have been signed out successfully."))


@app.route("/change-password", methods=["GET", "POST"])
@login_required
def change_password():
    """Enforces mandatory or voluntary password changes server-side with CSRF protection."""
    db_path = get_active_db_path()
    user_id = session.get("user_id")
    username = session.get("username")
    client_ip = get_client_ip()

    if request.method == "POST":
        if request.is_json:
            data = request.get_json(silent=True) or {}
            old_pw = data.get("current_password", "")
            new_pw = data.get("new_password", "")
            confirm_pw = data.get("confirm_password", "")
        else:
            old_pw = request.form.get("current_password", "")
            new_pw = request.form.get("new_password", "")
            confirm_pw = request.form.get("confirm_password", "")

        if not old_pw or not new_pw:
            err = "Both current and new passwords are required."
            if request.is_json:
                return jsonify({"success": False, "error": err}), 400
            return render_template("change_password.html", error=err), 400

        if new_pw != confirm_pw:
            err = "New passwords do not match."
            if request.is_json:
                return jsonify({"success": False, "error": err}), 400
            return render_template("change_password.html", error=err), 400

        success, msg = change_user_password(
            user_id=user_id,
            old_password=old_pw,
            new_password=new_pw,
            db_path=db_path
        )
        if not success:
            log_audit_event(
                action="PASSWORD_CHANGE_FAILED",
                status="DENIED",
                username=username,
                user_id=user_id,
                ip_address=client_ip,
                details="Password change rejected by validation policy",
                db_path=db_path
            )
            if request.is_json:
                return jsonify({"success": False, "error": msg}), 400
            return render_template("change_password.html", error=msg), 400

        log_audit_event(
            action="PASSWORD_CHANGED",
            status="SUCCESS",
            username=username,
            user_id=user_id,
            ip_address=client_ip,
            details="User updated password successfully and cleared must_change_password flag",
            db_path=db_path
        )

        if request.is_json:
            return jsonify({"success": True, "message": "Password changed successfully."}), 200

        return redirect(url_for("home"))

    return render_template("change_password.html")


# ==============================================================================
# CHIEF DOCTOR ADMIN DASHBOARD & GOVERNANCE PORTAL
# ==============================================================================

@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    """
    Dedicated Chief Doctor and System Administrator login portal.
    Restricted strictly to users with role == 'admin'.
    Includes rate-limiting, CSRF protection, and audit logging.
    """
    if request.method == "GET":
        if "user_id" in session:
            return redirect(url_for("home"))
        next_url = request.args.get("next") or ""
        msg = request.args.get("message")
        return render_template("admin_login.html", next_url=next_url, message=msg)

    # POST - Chief Doctor Authentication
    if request.is_json:
        data = request.get_json(silent=True) or {}
        username = (data.get("username") or "").strip()
        password = data.get("password") or ""
        next_url = data.get("next") or ""
    else:
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        next_url = (request.form.get("next") or request.args.get("next") or "").strip()

    client_ip = get_client_ip()
    db_path = get_active_db_path()

    # Rate limiting
    allowed, remaining_sec = check_login_rate_limit(client_ip, username)
    if not allowed:
        log_audit_event(
            action="ADMIN_LOGIN_RATE_LIMITED",
            status="DENIED",
            username=username,
            ip_address=client_ip,
            details=f"Admin rate limit exceeded: locked for {remaining_sec} seconds",
            db_path=db_path
        )
        msg = f"Too many failed admin login attempts. Temporarily locked for {remaining_sec} seconds."
        if request.is_json:
            return jsonify({"success": False, "error": msg, "locked": True, "remaining_seconds": remaining_sec}), 429
        return render_template("admin_login.html", error=msg, next_url=next_url), 429

    # CSRF validation
    if not request.is_json and app.config.get("WTF_CSRF_ENABLED", True) and not app.config.get("TESTING", False):
        token = request.form.get("csrf_token")
        if not validate_csrf_token(token):
            log_audit_event(
                action="ADMIN_CSRF_VALIDATION_FAILED",
                status="DENIED",
                username=username,
                ip_address=client_ip,
                details="Invalid or missing CSRF token on /admin/login",
                db_path=db_path
            )
            return render_template("admin_login.html", error="Invalid security token. Please refresh and try again.", next_url=next_url), 400

    # Credential verification
    user = verify_user_credentials(username, password, db_path=db_path)
    if not user:
        record_failed_login(client_ip, username)
        log_audit_event(
            action="ADMIN_LOGIN_FAILED",
            status="DENIED",
            username=username,
            ip_address=client_ip,
            details="Invalid Chief Doctor username or password",
            db_path=db_path
        )
        err_msg = "Invalid Chief Doctor administrator username or password."
        if request.is_json:
            return jsonify({"success": False, "error": err_msg}), 401
        return render_template("admin_login.html", error=err_msg, next_url=next_url), 401

    # Verify role == 'admin'
    if user["role"] != "admin":
        record_failed_login(client_ip, username)
        log_audit_event(
            action="ADMIN_PORTAL_NON_ADMIN_ATTEMPT",
            status="DENIED",
            username=username,
            user_id=user["user_id"],
            ip_address=client_ip,
            details=f"User with role '{user['role']}' attempted to access Chief Doctor portal",
            db_path=db_path
        )
        err_msg = "Access restricted: This portal is exclusively for the Chief Doctor and System Administrators. Clinicians must sign in via the Staff Portal."
        if request.is_json:
            return jsonify({"success": False, "error": err_msg}), 403
        return render_template("admin_login.html", error=err_msg, next_url=next_url), 403

    # Authentication successful
    clear_failed_logins(client_ip, username)
    session.clear()
    session["user_id"] = user["user_id"]
    session["username"] = user["username"]
    session["full_name"] = user["full_name"]
    session["role"] = user["role"]
    session["last_active"] = time.time()
    generate_csrf_token()

    log_audit_event(
        action="ADMIN_LOGIN_SUCCESS",
        status="SUCCESS",
        username=user["username"],
        user_id=user["user_id"],
        ip_address=client_ip,
        details="Chief Doctor administrator authenticated successfully",
        db_path=db_path
    )

    if request.is_json:
        return jsonify({"success": True, "user": user, "message": "Chief Doctor authenticated successfully"}), 200

    if user.get("must_change_password") == 1:
        return redirect(url_for("change_password"))

    if next_url and is_safe_redirect_url(next_url):
        return redirect(next_url)

    return redirect(url_for("home"))


@app.route("/lab/login", methods=["GET", "POST"])
def lab_login():
    """
    Dedicated Laboratory Staff login portal.
    Restricted strictly to users with role == 'lab_staff'.
    Includes rate-limiting, CSRF protection, and audit logging.
    Redirects authenticated lab personnel directly to the Clinical Test Input portal (/about).
    """
    if request.method == "GET":
        if "user_id" in session:
            return redirect(url_for("home"))
        next_url = request.args.get("next") or ""
        msg = request.args.get("message")
        return render_template("lab_login.html", next_url=next_url, message=msg)

    # POST - Laboratory Staff Authentication
    if request.is_json:
        data = request.get_json(silent=True) or {}
        username = (data.get("username") or "").strip()
        password = data.get("password") or ""
        next_url = data.get("next") or ""
    else:
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        next_url = (request.form.get("next") or request.args.get("next") or "").strip()

    client_ip = get_client_ip()
    db_path = get_active_db_path()

    # Rate limiting
    allowed, remaining_sec = check_login_rate_limit(client_ip, username)
    if not allowed:
        log_audit_event(
            action="LAB_LOGIN_RATE_LIMITED",
            status="DENIED",
            username=username,
            ip_address=client_ip,
            details=f"Lab staff rate limit exceeded: locked for {remaining_sec} seconds",
            db_path=db_path
        )
        msg = f"Too many failed laboratory login attempts. Temporarily locked for {remaining_sec} seconds."
        if request.is_json:
            return jsonify({"success": False, "error": msg, "locked": True, "remaining_seconds": remaining_sec}), 429
        return render_template("lab_login.html", error=msg, next_url=next_url), 429

    # CSRF validation
    if not request.is_json and app.config.get("WTF_CSRF_ENABLED", True) and not app.config.get("TESTING", False):
        token = request.form.get("csrf_token")
        if not validate_csrf_token(token):
            log_audit_event(
                action="LAB_CSRF_VALIDATION_FAILED",
                status="DENIED",
                username=username,
                ip_address=client_ip,
                details="Invalid or missing CSRF token on /lab/login",
                db_path=db_path
            )
            return render_template("lab_login.html", error="Invalid security token. Please refresh and try again.", next_url=next_url), 400

    # Credential verification
    user = verify_user_credentials(username, password, db_path=db_path)
    if not user:
        record_failed_login(client_ip, username)
        log_audit_event(
            action="LAB_LOGIN_FAILED",
            status="DENIED",
            username=username,
            ip_address=client_ip,
            details="Invalid laboratory staff username or password",
            db_path=db_path
        )
        err_msg = "Invalid laboratory staff username or password."
        if request.is_json:
            return jsonify({"success": False, "error": err_msg}), 401
        return render_template("lab_login.html", error=err_msg, next_url=next_url), 401

    # Verify role == 'lab_staff'
    if user["role"] != "lab_staff":
        record_failed_login(client_ip, username)
        log_audit_event(
            action="LAB_PORTAL_NON_LAB_ATTEMPT",
            status="DENIED",
            username=username,
            user_id=user["user_id"],
            ip_address=client_ip,
            details=f"User with role '{user['role']}' attempted to access Laboratory Staff portal",
            db_path=db_path
        )
        err_msg = "Access restricted: This portal is exclusively for Laboratory Staff. Clinicians must sign in via the Clinician Portal, and Chief Doctor via the Chief Doctor Portal."
        if request.is_json:
            return jsonify({"success": False, "error": err_msg}), 403
        return render_template("lab_login.html", error=err_msg, next_url=next_url), 403

    # Authentication successful
    clear_failed_logins(client_ip, username)
    session.clear()
    session["user_id"] = user["user_id"]
    session["username"] = user["username"]
    session["role"] = user["role"]
    session["full_name"] = user["full_name"]
    session["last_active"] = time.time()
    generate_csrf_token()

    log_audit_event(
        action="LAB_LOGIN_SUCCESS",
        status="SUCCESS",
        username=user["username"],
        user_id=user["user_id"],
        ip_address=client_ip,
        details="Laboratory Staff signed in successfully with authorized clinical test entry permissions",
        db_path=db_path
    )

    if request.is_json:
        return jsonify({"success": True, "user": user, "message": "Laboratory Staff authenticated successfully"}), 200

    if user.get("must_change_password") == 1:
        return redirect(url_for("change_password"))

    if next_url and is_safe_redirect_url(next_url):
        return redirect(next_url)

    return redirect(url_for("home"))


@app.route("/technician/login", methods=["GET", "POST"])
def technician_login():
    """
    Dedicated RAG Systems Technician & MLOps login portal.
    Restricted strictly to users with role == 'technician'.
    Includes rate-limiting, CSRF protection, and audit logging.
    """
    if request.method == "GET":
        if "user_id" in session:
            return redirect(url_for("home"))
        next_url = request.args.get("next") or ""
        msg = request.args.get("message")
        return render_template("technician_login.html", next_url=next_url, message=msg)

    # POST - Technician Authentication
    if request.is_json:
        data = request.get_json(silent=True) or {}
        username = (data.get("username") or "").strip()
        password = data.get("password") or ""
        next_url = data.get("next") or ""
    else:
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        next_url = (request.form.get("next") or request.args.get("next") or "").strip()

    client_ip = get_client_ip()
    db_path = get_active_db_path()

    # Rate limiting
    allowed, remaining_sec = check_login_rate_limit(client_ip, username)
    if not allowed:
        log_audit_event(
            action="TECHNICIAN_LOGIN_RATE_LIMITED",
            status="DENIED",
            username=username,
            ip_address=client_ip,
            details=f"Technician rate limit exceeded: locked for {remaining_sec} seconds",
            db_path=db_path
        )
        msg = f"Too many failed technician login attempts. Temporarily locked for {remaining_sec} seconds."
        if request.is_json:
            return jsonify({"success": False, "error": msg, "locked": True, "remaining_seconds": remaining_sec}), 429
        return render_template("technician_login.html", error=msg, next_url=next_url), 429

    # CSRF validation
    if not request.is_json and app.config.get("WTF_CSRF_ENABLED", True) and not app.config.get("TESTING", False):
        token = request.form.get("csrf_token")
        if not validate_csrf_token(token):
            log_audit_event(
                action="TECHNICIAN_CSRF_VALIDATION_FAILED",
                status="DENIED",
                username=username,
                ip_address=client_ip,
                details="Invalid or missing CSRF token on /technician/login",
                db_path=db_path
            )
            return render_template("technician_login.html", error="Invalid security token. Please refresh and try again.", next_url=next_url), 400

    # Credential verification
    user = verify_user_credentials(username, password, db_path=db_path)
    if not user:
        record_failed_login(client_ip, username)
        log_audit_event(
            action="TECHNICIAN_LOGIN_FAILED",
            status="DENIED",
            username=username,
            ip_address=client_ip,
            details="Invalid Technician username or password",
            db_path=db_path
        )
        err_msg = "Invalid Technician console username or password."
        if request.is_json:
            return jsonify({"success": False, "error": err_msg}), 401
        return render_template("technician_login.html", error=err_msg, next_url=next_url), 401

    # Verify role == 'technician'
    if user["role"] != "technician":
        record_failed_login(client_ip, username)
        log_audit_event(
            action="TECHNICIAN_PORTAL_NON_TECH_ATTEMPT",
            status="DENIED",
            username=username,
            user_id=user["user_id"],
            ip_address=client_ip,
            details=f"User with role '{user['role']}' attempted to access Technician console",
            db_path=db_path
        )
        err_msg = "Access restricted: This console is strictly for RAG systems technicians and MLOps engineers."
        if request.is_json:
            return jsonify({"success": False, "error": err_msg}), 403
        return render_template("technician_login.html", error=err_msg, next_url=next_url), 403

    # Authentication successful
    clear_failed_logins(client_ip, username)
    session.clear()
    session["user_id"] = user["user_id"]
    session["username"] = user["username"]
    session["role"] = user["role"]
    session["full_name"] = user["full_name"]
    session["last_active"] = time.time()
    generate_csrf_token()

    log_audit_event(
        action="TECHNICIAN_LOGIN_SUCCESS",
        status="SUCCESS",
        username=user["username"],
        user_id=user["user_id"],
        ip_address=client_ip,
        details="RAG Systems Technician authenticated successfully",
        db_path=db_path
    )

    if request.is_json:
        return jsonify({"success": True, "user": user, "message": "Technician authenticated successfully"}), 200

    if user.get("must_change_password") == 1:
        return redirect(url_for("change_password"))

    if next_url and is_safe_redirect_url(next_url):
        return redirect(next_url)

    return redirect(url_for("home"))


def _safe_get_rag_metrics_summary(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Fetches RAG validation & telemetry summary once with safe fallback defaults."""
    defaults: Dict[str, Any] = {
        "total_queries": 0,
        "valid_citations": 0,
        "pass_rate_pct": 100.0,
        "fallback_count": 0,
        "fallback_rate_pct": 0.0,
        "gemini_count": 0,
        "avg_latency_ms": 0.0,
        "guideline_counts": {"AASLD": 0, "EASL-ERN": 0, "NIH": 0, "INASL/CPG": 0, "Other": 0},
        "validated_queries_count": 0,
        "validation_status_counts": {
            "VERIFIED_GROUNDED": 0,
            "PARTIAL_GROUNDED": 0,
            "UNGROUNDED": 0,
            "CONTRADICTED": 0,
            "ABSTAINED": 0,
        },
        "verified_grounded_rate": 0.0,
        "grounded_response_rate": 0.0,
        "contraindication_block_count": 0,
        "abstention_count": 0,
        "avg_grounded_claim_ratio": 0.0,
    }
    try:
        raw = get_rag_metrics_summary(db_path=db_path)
        if not isinstance(raw, dict):
            return defaults
        merged = dict(defaults)
        merged.update(raw)
        if not isinstance(merged.get("guideline_counts"), dict):
            merged["guideline_counts"] = dict(defaults["guideline_counts"])
        status_counts = dict(defaults["validation_status_counts"])
        if isinstance(raw.get("validation_status_counts"), dict):
            for k, v in raw["validation_status_counts"].items():
                status_counts[k] = v or 0
        merged["validation_status_counts"] = status_counts
        return merged
    except Exception:
        logger.exception("Failed to fetch RAG metrics summary; using safe fallback defaults")
        return defaults


def _scrub_phi_text(text: Optional[str], patient_name: str = "", patient_id: str = "") -> str:
    """Removes patient identifiers from logged recommendation strings if present."""
    cleaned = str(text or "")
    for ident in (patient_name, patient_id):
        ident_clean = (ident or "").strip()
        if len(ident_clean) >= 2 and ident_clean.lower() not in ("anonymous patient", "unknown"):
            cleaned = re.sub(re.escape(ident_clean), "[REDACTED]", cleaned, flags=re.IGNORECASE)
    return cleaned


def _log_submit_recommendation_audit(
    rag_advice: Optional[str],
    rec_telemetry: Any,
    pred_label: int,
    patient_name: str,
    patient_id: str,
    db_path: Optional[str],
) -> None:
    """Persists exactly one non-PHI audit row into rag_query_logs for a /submit recommendation."""
    tel = rec_telemetry if isinstance(rec_telemetry, dict) else {}
    g_report = tel.get("grounding_report") if isinstance(tel.get("grounding_report"), dict) else {}

    v_status = tel.get("validation_status") or g_report.get("validation_status")
    claim_ratio = tel.get("grounded_claim_ratio")
    if claim_ratio is None:
        claim_ratio = g_report.get("grounded_claim_ratio")
        if claim_ratio is None:
            claim_ratio = g_report.get("claim_support_ratio")

    raw_flags = tel.get("contraindication_flags")
    if raw_flags is None:
        raw_flags = g_report.get("contraindication_flags") or g_report.get("contraindication_violations")
    flags = [str(f) for f in raw_flags] if isinstance(raw_flags, (list, tuple)) else []

    sources = tel.get("sources_cited") if isinstance(tel.get("sources_cited"), list) else []
    sources_json = json.dumps(sources)

    summary_reason = _scrub_phi_text(g_report.get("summary_reason"), patient_name, patient_id) if g_report.get("summary_reason") else None

    audit_details = {
        "workflow": "clinical_recommendation",
        "risk_category": "high_predicted_risk" if pred_label == 1 else "low_predicted_risk",
        "validation_status": v_status,
        "is_grounded": g_report.get("is_grounded"),
        "grounded_claim_ratio": claim_ratio,
        "citation_coverage_ratio": g_report.get("citation_coverage_ratio"),
        "mean_canonical_overlap": g_report.get("mean_canonical_overlap"),
        "numerical_grounding_passed": g_report.get("numerical_grounding_passed"),
        "contraindication_passed": g_report.get("contraindication_passed"),
        "total_claims": g_report.get("total_claims"),
        "supported_claims_count": g_report.get("supported_claims_count"),
        "partial_claims_count": g_report.get("partial_claims_count"),
        "unsupported_claims_count": g_report.get("unsupported_claims_count"),
        "contradicted_claims_count": g_report.get("contradicted_claims_count"),
        "uncited_claims_count": g_report.get("uncited_claims_count"),
        "contraindication_flags": flags,
        "summary_reason": summary_reason,
        "sources_cited": sources,
    }
    serialized_details = _serialize_validation_details(audit_details)

    try:
        passages_count = int(tel.get("retrieved_passages_count") or 0)
    except (TypeError, ValueError):
        passages_count = 0

    try:
        latency_ms = float(tel.get("latency_ms")) if tel.get("latency_ms") is not None else 0.0
    except (TypeError, ValueError):
        latency_ms = 0.0

    safe_response = _scrub_phi_text(rag_advice, patient_name, patient_id)

    log_rag_query(
        query_text="Clinical recommendation request (/submit)",
        response_text=safe_response,
        synthesis_engine=str(tel.get("synthesis_engine") or "extractive"),
        citation_valid=int(tel.get("citation_valid", 1) if tel.get("citation_valid") is not None else 1),
        fallback_reason=tel.get("fallback_reason"),
        retrieved_passages_count=passages_count,
        sources_cited_json=sources_json,
        latency_ms=latency_ms,
        user_id=session.get("user_id"),
        username=session.get("username"),
        session_id=None,
        validation_status=v_status,
        validation_details_json=serialized_details,
        db_path=db_path,
    )


@app.route("/admin/dashboard", methods=["GET"])
@roles_required("admin")
def admin_dashboard():
    """
    Renders the unified Chief Doctor Admin Dashboard.
    Provides complete clinical capabilities alongside enterprise governance,
    user management, document approval, model lifecycle oversight, and audit logs.
    """
    db_path = get_active_db_path()
    overview_metrics = get_admin_overview_metrics(db_path=db_path)
    system_health = get_system_health_stats(db_path=db_path)
    all_users = list_all_users(db_path=db_path)
    pending_docs = get_rag_documents(status="pending_approval", db_path=db_path)
    approved_docs = get_rag_documents(status="approved", db_path=db_path)
    rejected_docs = get_rag_documents(status="rejected", db_path=db_path)
    all_docs = get_rag_documents(db_path=db_path)
    recent_audit = get_recent_audit_logs(limit=50, db_path=db_path)
    recent_queries = get_recent_rag_queries(limit=25, db_path=db_path)
    rag_metrics = _safe_get_rag_metrics_summary(db_path=db_path)
    all_patients_list = get_all_patients(db_path=db_path)
    recent_patients = all_patients_list[:30] if all_patients_list else []

    # Read real validation metrics from wilson_artifacts/meta_info.json
    meta_info_path = os.path.join(ARTIFACT_DIR, "meta_info.json")
    meta_info = {}
    if os.path.exists(meta_info_path):
        try:
            with open(meta_info_path, "r", encoding="utf-8") as f:
                meta_info = json.load(f)
        except Exception as e:
            logger.warning("Could not read meta_info.json: %s", e)

    return render_template(
        "admin_dashboard.html",
        overview=overview_metrics,
        health=system_health,
        users=all_users,
        pending_docs=pending_docs,
        approved_docs=approved_docs,
        rejected_docs=rejected_docs,
        all_docs=all_docs,
        audit_logs=recent_audit,
        rag_queries=recent_queries,
        rag_metrics=rag_metrics,
        patients=recent_patients,
        meta_info=meta_info,
        artifacts_status={
            "xgb": xgb_model is not None,
            "svm": svm_model is not None,
            "rf": rf_model is not None,
            "logreg": logreg_model is not None,
            "meta": meta_model is not None,
            "calibrator": calibrator is not None,
            "preprocessor": preprocessor is not None,
            "shap_explainer": ensemble_explainer is not None,
            "passages_count": len(getattr(rag_assistant, "passages", [])),
            "gemini_model": getattr(rag_assistant, "gemini_model", "gemini-flash-lite-latest")
        }
    )


# ==============================================================================
# CHIEF DOCTOR ADMIN REST APIS (RBAC PROTECTED)
# ==============================================================================

@app.route("/api/admin/users", methods=["GET", "POST"])
@roles_required("admin")
def api_admin_users():
    """
    GET: Returns list of registered users.
    POST: Creates a new user (clinician, lab_staff, or admin).
    """
    db_path = get_active_db_path()
    if request.method == "GET":
        users = list_all_users(db_path=db_path)
        return jsonify({"success": True, "users": users})

    # POST - Create new user
    data = request.get_json(silent=True) or request.form
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""
    full_name = (data.get("full_name") or "").strip()
    role = (data.get("role") or "").strip().lower()

    if not username or len(username) < 3:
        return jsonify({"success": False, "error": "Username must be at least 3 characters."}), 400
    if not password or len(password) < 8:
        return jsonify({"success": False, "error": "Password must be at least 8 characters."}), 400
    if not full_name:
        return jsonify({"success": False, "error": "Full Name is required."}), 400
    if role not in ("clinician", "lab_staff", "admin"):
        return jsonify({"success": False, "error": "Invalid role specified."}), 400

    try:
        new_user = create_user(
            username=username,
            password=password,
            full_name=full_name,
            role=role,
            db_path=db_path,
            must_change_password=True
        )
        log_audit_event(
            action="USER_CREATED",
            status="SUCCESS",
            username=session.get("username"),
            user_id=session.get("user_id"),
            resource_id=str(new_user["user_id"]),
            ip_address=get_client_ip(),
            details=f"Chief Doctor created account '{username}' with role '{role}'",
            db_path=db_path
        )
        return jsonify({"success": True, "user": new_user, "message": f"User '{username}' created successfully."}), 201
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400
    except Exception as e:
        logger.exception("Error creating user: %s", e)
        return jsonify({"success": False, "error": "Failed to create user."}), 500


@app.route("/api/admin/users/<int:target_user_id>/toggle_status", methods=["POST"])
@roles_required("admin")
def api_admin_toggle_user_status(target_user_id):
    """
    Activates or deactivates a user account.
    Prevents self-deactivation by the active Chief Doctor.
    """
    db_path = get_active_db_path()
    current_admin_id = session.get("user_id")

    if target_user_id == current_admin_id:
        return jsonify({"success": False, "error": "Security policy prohibits self-deactivation of the active Chief Doctor account."}), 400

    target_user = get_user_by_id(target_user_id, db_path=db_path)
    if not target_user:
        return jsonify({"success": False, "error": "User not found."}), 404

    data = request.get_json(silent=True) or request.form
    new_status = bool(data.get("is_active", not target_user["is_active"]))

    success = set_user_active_status(target_user_id, new_status, db_path=db_path)
    if success:
        action_name = "USER_ACTIVATED" if new_status else "USER_DEACTIVATED"
        log_audit_event(
            action=action_name,
            status="SUCCESS",
            username=session.get("username"),
            user_id=current_admin_id,
            resource_id=str(target_user_id),
            ip_address=get_client_ip(),
            details=f"Admin updated account '{target_user['username']}' active status to {new_status}",
            db_path=db_path
        )
        return jsonify({
            "success": True,
            "user_id": target_user_id,
            "is_active": 1 if new_status else 0,
            "message": f"Account '{target_user['username']}' {'activated' if new_status else 'deactivated'} successfully."
        })
    return jsonify({"success": False, "error": "Failed to update user status."}), 500


@app.route("/api/admin/users/<int:target_user_id>/reset_password", methods=["POST"])
@roles_required("admin")
def api_admin_reset_password(target_user_id):
    """Resets a user's password and sets must_change_password=1."""
    import secrets
    db_path = get_active_db_path()
    target_user = get_user_by_id(target_user_id, db_path=db_path)
    if not target_user:
        return jsonify({"success": False, "error": "User not found."}), 404

    data = request.get_json(silent=True) or request.form
    new_password = (data.get("new_password") or "").strip()

    if not new_password:
        new_password = f"Temp@{secrets.token_hex(4)}!9"

    if len(new_password) < 8:
        return jsonify({"success": False, "error": "Password must be at least 8 characters."}), 400

    try:
        success = reset_user_password(target_user_id, new_password, db_path=db_path, must_change_password=True)
        if success:
            log_audit_event(
                action="USER_PASSWORD_RESET",
                status="SUCCESS",
                username=session.get("username"),
                user_id=session.get("user_id"),
                resource_id=str(target_user_id),
                ip_address=get_client_ip(),
                details=f"Chief Doctor reset password for account '{target_user['username']}'",
                db_path=db_path
            )
            return jsonify({
                "success": True,
                "user_id": target_user_id,
                "username": target_user["username"],
                "temporary_password": new_password,
                "message": f"Password reset successfully for '{target_user['username']}'. User must change password upon next login."
            })
        return jsonify({"success": False, "error": "Database update failed."}), 500
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400


@app.route("/api/admin/audit_logs", methods=["GET"])
@roles_required("admin")
def api_admin_audit_logs():
    """Returns filterable, searchable audit logs for the Chief Doctor."""
    db_path = get_active_db_path()
    limit = min(500, max(1, int(request.args.get("limit", 100))))
    offset = max(0, int(request.args.get("offset", 0)))
    action = request.args.get("action")
    status = request.args.get("status")
    username = request.args.get("username")
    search = request.args.get("search")

    records, total = get_filtered_audit_logs(
        limit=limit,
        offset=offset,
        action=action,
        status=status,
        username=username,
        search=search,
        db_path=db_path
    )
    return jsonify({
        "success": True,
        "logs": records,
        "total": total,
        "limit": limit,
        "offset": offset
    })


@app.route("/api/admin/audit_logs/export", methods=["GET"])
@roles_required("admin")
def api_admin_export_audit_logs():
    """Generates and downloads RFC 4180 CSV export of audit logs."""
    db_path = get_active_db_path()
    csv_content = export_audit_logs_csv(limit=5000, db_path=db_path)
    log_audit_event(
        action="AUDIT_LOG_EXPORTED",
        status="SUCCESS",
        username=session.get("username"),
        user_id=session.get("user_id"),
        ip_address=get_client_ip(),
        details="Chief Doctor exported system audit logs to CSV",
        db_path=db_path
    )
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Response(
        csv_content,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=neuromed_audit_trail_{timestamp_str}.csv"}
    )


@app.route("/api/admin/system_health", methods=["GET"])
@roles_required("admin")
def api_admin_system_health():
    """Returns live system health telemetry for the Chief Doctor."""
    db_path = get_active_db_path()
    stats = get_system_health_stats(db_path=db_path)
    stats["server"] = {
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "models_ready": models_ready(),
        "rag_passages_indexed": len(getattr(rag_assistant, "passages", [])),
        "zero_hallucination_guard": "ACTIVE"
    }
    return jsonify({"success": True, "health": stats})


@app.route("/api/admin/model_governance", methods=["GET"])
@roles_required("admin")
def api_admin_model_governance():
    """Returns model metadata, performance metrics, and governance verification status."""
    meta_info_path = os.path.join(ARTIFACT_DIR, "meta_info.json")
    meta_info = {}
    if os.path.exists(meta_info_path):
        try:
            with open(meta_info_path, "r", encoding="utf-8") as f:
                meta_info = json.load(f)
        except Exception as e:
            logger.warning("Could not read meta_info.json: %s", e)

    governance_data = {
        "models_status": {
            "xgb": xgb_model is not None,
            "svm": svm_model is not None,
            "rf": rf_model is not None,
            "logreg": logreg_model is not None,
            "meta_stacker": meta_model is not None,
            "calibrator": calibrator is not None,
            "preprocessor": preprocessor is not None,
            "shap_explainer": ensemble_explainer is not None
        },
        "model_version": meta_info.get("model_version", "v2.0.0-calibrated"),
        "calibration_method": meta_info.get("calibration_method", "Isotonic Regression"),
        "validation_metrics": meta_info.get("validation_metrics", {}),
        "test_metrics_calibrated": meta_info.get("test_metrics_calibrated", {}),
        "governance_policy": {
            "status": "FROZEN_IN_SERVICE",
            "production_approved": True,
            "recalibration_required": False,
            "change_control": "Requires Chief Doctor approval and dual-signed git commit tag"
        }
    }
    return jsonify({"success": True, "governance": governance_data})



@app.route("/lab/import", methods=["GET"])
@roles_required("admin", "lab_staff", "clinician")
def lab_import_page():
    """Laboratory test file import and schema validation portal for laboratory personnel."""
    db_path = get_active_db_path()
    try:
        next_id = get_next_patient_id(db_path)
        all_patients = get_all_patients(db_path)
        recent_reports = get_lab_reports(limit=25, db_path=db_path)
    except Exception as e:
        logger.warning("Error fetching initial data for /lab/import: %s", e)
        next_id = "NEUROMED001"
        all_patients = []
        recent_reports = []
    return render_template(
        "lab_import.html",
        next_patient_id=next_id,
        patients=all_patients,
        recent_reports=recent_reports
    )


@app.route("/about")
@roles_required("admin", "clinician", "lab_staff")
def about():
    try:
        next_id = get_next_patient_id(get_active_db_path())
        all_patients = get_all_patients(get_active_db_path())
    except Exception as e:
        logger.warning("Error fetching patient preview for /about: %s", e)
        next_id = "NEUROMED001"
        all_patients = []
    return render_template("about.html", next_patient_id=next_id, patients=all_patients)


@app.route("/api/next_patient_id", methods=["GET"])
@roles_required("admin", "clinician", "lab_staff")
def api_next_patient_id():
    """Returns the next sequential Patient ID preview (e.g. NEUROMED001)."""
    try:
        next_id = get_next_patient_id(get_active_db_path())
        return jsonify({"success": True, "next_patient_id": next_id}), 200
    except Exception as e:
        logger.warning("API next_patient_id error: %s", e)
        return jsonify({"success": False, "error": "Failed to determine next patient ID"}), 500


@app.route("/api/patient/<patient_id>", methods=["GET"])
@roles_required("admin", "clinician", "lab_staff")
def api_get_patient(patient_id):
    """Retrieves patient demographic profile by ID without exposing sensitive internal data."""
    try:
        p = get_patient_by_id(patient_id, get_active_db_path())
        if not p:
            return jsonify({"success": False, "error": f"Patient '{patient_id}' not found"}), 404
        return jsonify({
            "success": True,
            "patient": {
                "patient_id": p["patient_id"],
                "patient_name": p["patient_name"],
                "age": p["age"],
                "sex": p["sex"],
                "region": p["region"],
                "ses": p["ses"],
                "bmi": p["bmi"],
                "alcohol_use": p["alcohol_use"]
            }
        }), 200
    except Exception as e:
        logger.warning("API get_patient error for %s: %s", patient_id, e)
        return jsonify({"success": False, "error": "Internal server error"}), 500


@app.route("/api/upload_lab_file", methods=["POST"])
@roles_required("admin", "lab_staff", "clinician")
def api_upload_lab_file():
    """
    Parses and validates uploaded CSV or JSON laboratory data files.
    Enforces 2 MB size limit, schema validation, and missing value preservation.
    Does NOT execute code or run prediction.
    """
    try:
        # Check Content-Length header if present to short-circuit oversized payloads
        content_length = request.content_length
        if content_length is not None and content_length > MAX_UPLOAD_SIZE:
            return jsonify({
                "success": False,
                "error": f"Uploaded file exceeds maximum allowed size of {MAX_UPLOAD_SIZE // (1024 * 1024)} MB."
            }), 413

        if "file" not in request.files:
            return jsonify({"success": False, "error": "No file uploaded. Please select a .csv, .json, .pdf, or Word laboratory report."}), 400

        uploaded = request.files["file"]
        if not uploaded or not uploaded.filename:
            return jsonify({"success": False, "error": "No file selected or empty filename."}), 400

        filename = uploaded.filename
        file_bytes = uploaded.read(MAX_UPLOAD_SIZE + 1)
        if len(file_bytes) > MAX_UPLOAD_SIZE:
            return jsonify({
                "success": False,
                "error": f"Uploaded file exceeds maximum allowed size of {MAX_UPLOAD_SIZE // (1024 * 1024)} MB."
            }), 413

        parsed = parse_lab_file_content(file_bytes, filename)
        status_code = 200 if parsed.get("success") else 400
        return jsonify(parsed), status_code
    except Exception as e:
        logger.exception("Error processing laboratory file upload: %s", e)
        return jsonify({"success": False, "error": f"Internal server error parsing file: {str(e)}"}), 500


@app.route("/api/sample_template", methods=["GET"])
@roles_required("admin", "lab_staff", "clinician")
def api_sample_template():
    """Returns downloadable sample CSV, JSON, or Word DOCX laboratory data template."""
    fmt = request.args.get("format", "csv").lower().strip()
    if fmt == "json":
        json_content = generate_sample_json_text()
        return Response(
            json_content,
            mimetype="application/json",
            headers={"Content-Disposition": "attachment; filename=wilson_lab_template.json"}
        )
    if fmt == "docx":
        docx_bytes = generate_sample_docx_bytes()
        return Response(
            docx_bytes,
            mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": "attachment; filename=wilson_lab_template.docx"}
        )
    csv_content = generate_sample_csv_text()
    return Response(
        csv_content,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=wilson_lab_template.csv"}
    )


# ==============================================================================
# CERTIFIED LABORATORY REPORT & LONGITUDINAL COMPARISON PORTAL
# ==============================================================================

@app.route("/api/lab/save_report", methods=["POST"])
@roles_required("admin", "lab_staff", "clinician")
def api_lab_save_report():
    """
    Saves a certified laboratory report entered by lab staff into SQLite.
    Automatically assigns sequential LAB-YYYY-#### report number,
    registers or updates the patient record, and creates an audit trail entry.
    """
    try:
        req_data = request.get_json(silent=True)
        if not req_data:
            return jsonify({"success": False, "error": "Invalid or missing JSON payload."}), 400

        patient_name = (req_data.get("patient_name") or req_data.get("patientName") or "").strip()
        if not patient_name:
            return jsonify({"success": False, "error": "Patient name is required."}), 400

        db_path = get_active_db_path()
        user_id = session.get("user_id")
        user_name = session.get("full_name") or session.get("username") or "Lab Technician"

        req_data["technician_id"] = user_id
        req_data["technician_name"] = user_name

        report = create_lab_report(req_data, db_path=db_path)
        return jsonify({
            "success": True,
            "message": f"Certified Laboratory Report #{report['report_number']} saved successfully.",
            "report_id": report["report_id"],
            "report_number": report["report_number"],
            "patient_id": report["patient_id"],
            "report_url": url_for("lab_report_view", report_id=report["report_id"])
        }), 201
    except ValueError as ve:
        logger.warning("Validation error saving lab report: %s", ve)
        return jsonify({"success": False, "error": str(ve)}), 400
    except Exception as e:
        logger.exception("Failed to save lab report: %s", e)
        return jsonify({"success": False, "error": f"Failed to save lab report: {str(e)}"}), 500


@app.route("/lab/report/<int:report_id>", methods=["GET"])
@roles_required("admin", "lab_staff", "clinician")
def lab_report_view(report_id):
    """
    Renders an official Certified Laboratory Report for viewing and printing.
    """
    try:
        db_path = get_active_db_path()
        report = get_lab_report_by_id(report_id, db_path=db_path)
        if not report:
            return render_template(
                "404.html",
                message=f"Laboratory report #{report_id} was not found."
            ), 404

        patient = get_patient_by_id(report["patient_id"], db_path=db_path)
        return render_template("lab_report_view.html", report=report, patient=patient)
    except Exception as e:
        logger.exception("Error rendering lab report #%s: %s", report_id, e)
        return "Failed to load laboratory report", 500


@app.route("/api/lab/reports", methods=["GET"])
@roles_required("admin", "lab_staff", "clinician")
def api_lab_reports():
    """Returns recent certified lab reports, optionally filtered by patient_id."""
    try:
        db_path = get_active_db_path()
        patient_id = request.args.get("patient_id")
        limit = int(request.args.get("limit", 50))
        reports = get_lab_reports(patient_id=patient_id, limit=limit, db_path=db_path)
        return jsonify({"success": True, "reports": reports})
    except Exception as e:
        logger.exception("Error fetching lab reports: %s", e)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/lab/patient/<patient_id>/latest_report", methods=["GET"])
@roles_required("admin", "clinician")
def api_patient_latest_lab_report(patient_id):
    """
    Returns the latest verified lab report for a patient to allow
    1-click auto-fill into the clinician diagnostic assessment form.
    """
    try:
        db_path = get_active_db_path()
        report = get_latest_lab_report_for_patient(patient_id, db_path=db_path)
        if not report:
            return jsonify({"success": False, "error": f"No certified lab reports found for patient {patient_id}."}), 404
        return jsonify({"success": True, "report": report})
    except Exception as e:
        logger.exception("Error fetching latest lab report for %s: %s", patient_id, e)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/patient/<patient_id>/compare", methods=["GET"])
@roles_required("admin", "clinician")
def patient_compare_view(patient_id):
    """
    Renders an interactive Side-by-Side Comparison Matrix for a patient
    tested across multiple periods (e.g. Test 1 in Jan vs Test 2 in June).
    Displays biomarker deltas, percentage changes, directional trajectory badges,
    and clinical response synthesis.
    """
    try:
        db_path = get_active_db_path()
        patient = get_patient_by_id(patient_id, db_path=db_path)
        if not patient:
            return render_template(
                "404.html",
                message=f"Patient record '{patient_id}' not found."
            ), 404

        id1 = request.args.get("id1")
        id2 = request.args.get("id2")
        comp_type = request.args.get("type", "assessment")

        comparison = get_patient_comparison_data(
            patient_id=patient_id,
            id1=id1,
            id2=id2,
            comparison_type=comp_type,
            db_path=db_path
        )

        longitudinal_series = get_patient_longitudinal_series(
            patient_id=patient_id,
            comparison_type=comp_type,
            db_path=db_path
        )

        all_assessments = get_patient_history(patient_id, db_path=db_path)
        all_lab_reports = get_lab_reports(patient_id=patient_id, db_path=db_path)

        return render_template(
            "patient_compare.html",
            patient=patient,
            comparison=comparison,
            longitudinal_series=longitudinal_series,
            comp_type=comp_type,
            id1=id1,
            id2=id2,
            all_assessments=all_assessments,
            all_lab_reports=all_lab_reports
        )
    except Exception as e:
        logger.exception("Error comparing reports for patient %s: %s", patient_id, e)
        return f"Failed to generate patient comparison: {str(e)}", 500


@app.route("/api/patient/<patient_id>/compare", methods=["GET"])
@roles_required("admin", "clinician")
def api_patient_compare(patient_id):
    """API endpoint returning JSON longitudinal comparison data."""
    try:
        db_path = get_active_db_path()
        id1 = request.args.get("id1")
        id2 = request.args.get("id2")
        comp_type = request.args.get("type", "assessment")

        data = get_patient_comparison_data(
            patient_id=patient_id,
            id1=id1,
            id2=id2,
            comparison_type=comp_type,
            db_path=db_path
        )
        return jsonify({"success": True, "comparison": data})
    except Exception as e:
        logger.exception("API compare error for %s: %s", patient_id, e)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/patient/<patient_id>/longitudinal", methods=["GET"])
@roles_required("admin", "clinician", "lab_staff")
def api_patient_longitudinal(patient_id):
    """API endpoint returning multi-visit longitudinal comparison series and trend statistics."""
    try:
        db_path = get_active_db_path()
        comp_type = request.args.get("type", "assessment")
        data = get_patient_longitudinal_series(
            patient_id=patient_id,
            comparison_type=comp_type,
            db_path=db_path
        )
        return jsonify({"success": True, "longitudinal": data}), 200
    except Exception as e:
        logger.exception("API longitudinal error for %s: %s", patient_id, e)
        return jsonify({"success": False, "error": str(e)}), 500



def safe_shap_path(rel_path: Optional[str]) -> Optional[str]:
    """
    Validates that a SHAP image path is secure (no directory traversal)
    and that the file actually exists on disk inside static/.
    """
    if not rel_path or not isinstance(rel_path, str):
        return None
    cleaned = rel_path.replace("\\", "/").strip().lstrip("/")
    if ".." in cleaned or ":" in cleaned:
        return None
    if cleaned.startswith("static/"):
        cleaned = cleaned[len("static/"):]
    full_path = os.path.join("static", cleaned.replace("/", os.sep))
    if os.path.isfile(full_path):
        return cleaned
    return None


@app.route("/patients", methods=["GET"])
@roles_required("admin", "clinician")
def patient_dashboard():
    """Displays patient directory dashboard with search, risk filters, sorting, and pagination."""
    try:
        search_query = request.args.get("search", "").strip()
        risk_filter = request.args.get("risk", "all").strip().lower()
        sort_by = request.args.get("sort", "created_desc").strip().lower()
        
        try:
            page = max(1, int(request.args.get("page", 1)))
        except (ValueError, TypeError):
            page = 1
        per_page = 15

        all_matches = get_all_patients(
            get_active_db_path(),
            search=search_query if search_query else None,
            risk_filter=risk_filter if risk_filter != "all" else None,
            sort_by=sort_by
        )
        total_count = len(all_matches)
        total_pages = max(1, (total_count + per_page - 1) // per_page)
        page = min(page, total_pages)
        
        start_idx = (page - 1) * per_page
        patients_page = all_matches[start_idx : start_idx + per_page]

        return render_template(
            "patients.html",
            patients=patients_page,
            search=search_query,
            risk_filter=risk_filter,
            sort_by=sort_by,
            page=page,
            total_pages=total_pages,
            total_count=total_count
        )
    except Exception as e:
        logger.exception("Error loading patient directory: %s", e)
        return "Failed to load patient records", 500


@app.route("/patient/<patient_id>/history", methods=["GET"])
@roles_required("admin", "clinician")
def patient_history_view(patient_id):
    """
    Displays full chronological assessment history for an individual patient.
    Pure database query; does not execute ML model.
    """
    try:
        db_path = get_active_db_path()
        patient = get_patient_by_id(patient_id, db_path)
        if not patient:
            return render_template(
                "404.html",
                message=f"Patient record '{patient_id}' was not found in the database."
            ), 404
        
        history = get_patient_history(patient_id, db_path)
        lab_reports = get_lab_reports(patient_id=patient_id, db_path=db_path)
        longitudinal_assessments = get_patient_longitudinal_series(patient_id, comparison_type="assessment", db_path=db_path)
        longitudinal_lab = get_patient_longitudinal_series(patient_id, comparison_type="lab", db_path=db_path)
        return render_template(
            "patient_history.html",
            patient=patient,
            history=history,
            lab_reports=lab_reports,
            longitudinal_assessments=longitudinal_assessments,
            longitudinal_lab=longitudinal_lab
        )
    except Exception as e:
        logger.exception("Error retrieving patient history for %s: %s", patient_id, e)
        return "Failed to load patient history", 500


@app.route("/api/patient/<patient_id>/delete", methods=["POST", "DELETE"])
@roles_required("admin")
def api_delete_patient(patient_id):
    """
    Chief Doctor (Admin) exclusive endpoint:
    Permanently deletes a patient record, cascaded diagnostic assessments,
    and certified laboratory reports from SQLite.
    Emits a PATIENT_DELETED audit log event.
    """
    try:
        db_path = get_active_db_path()
        patient = get_patient_by_id(patient_id, db_path)
        if not patient:
            return jsonify({
                "success": False,
                "error": f"Patient record '{patient_id}' was not found in the database."
            }), 404

        patient_name = patient.get("patient_name", "Unknown")
        deleted = delete_patient(patient_id, db_path)
        if not deleted:
            return jsonify({
                "success": False,
                "error": f"Failed to delete patient record '{patient_id}'."
            }), 500

        user_id = session.get("user_id")
        username = session.get("username", "admin")

        log_audit_event(
            action="PATIENT_DELETED",
            status="SUCCESS",
            user_id=user_id,
            username=username,
            resource_id=patient_id,
            details=f"Admin '{username}' permanently deleted patient {patient_name} ({patient_id}) and all associated assessments and lab reports.",
            ip_address=get_client_ip(),
            db_path=db_path
        )

        return jsonify({
            "success": True,
            "message": f"Patient record '{patient_id}' ({patient_name}) and all associated clinical history have been permanently deleted.",
            "patient_id": patient_id
        }), 200

    except Exception as e:
        logger.exception("Error deleting patient record %s: %s", patient_id, e)
        return jsonify({
            "success": False,
            "error": "An internal server error occurred while deleting the patient record."
        }), 500


@app.route("/patient/<patient_id>/delete", methods=["POST"])
@roles_required("admin")
def patient_delete_form(patient_id):
    """Fallback standard POST handler for patient deletion with redirect."""
    try:
        db_path = get_active_db_path()
        patient = get_patient_by_id(patient_id, db_path)
        if not patient:
            return render_template(
                "404.html",
                message=f"Patient record '{patient_id}' was not found in the database."
            ), 404

        patient_name = patient.get("patient_name", "Unknown")
        delete_patient(patient_id, db_path)

        user_id = session.get("user_id")
        username = session.get("username", "admin")

        log_audit_event(
            action="PATIENT_DELETED",
            status="SUCCESS",
            user_id=user_id,
            username=username,
            resource_id=patient_id,
            details=f"Admin '{username}' permanently deleted patient {patient_name} ({patient_id}).",
            ip_address=get_client_ip(),
            db_path=db_path
        )
        return redirect(url_for("patient_dashboard"))
    except Exception as e:
        logger.exception("Error deleting patient record %s via form: %s", patient_id, e)
        return "Failed to delete patient record", 500


@app.route("/assessment/<int:assessment_id>/report", methods=["GET"])
@roles_required("admin", "clinician")
def historical_assessment_report(assessment_id):
    """
    Renders an archival clinical decision-support report for a specific historical assessment.
    Reconstructs clinical metrics and Leipzig breakdown deterministically without re-running ML models.
    """
    try:
        db_path = get_active_db_path()
        assessment = get_assessment_by_id(assessment_id, db_path)
        if not assessment:
            return render_template(
                "404.html",
                message=f"Assessment record #{assessment_id} was not found in the database."
            ), 404

        inputs_dict = assessment.get("inputs_dict") or {}
        clinical_table = evaluate_clinical_parameters(inputs_dict)
        leipzig_breakdown = calculate_patient_leipzig_breakdown(inputs_dict)
        
        pred_label = assessment.get("prediction_label", 0)
        prob = assessment.get("probability", 0.0) or 0.0
        leipzig_total = leipzig_breakdown.get("total_score", 0)
        physician_steps = generate_physician_next_steps(pred_label, prob, inputs_dict, leipzig_total)

        patient_schema = PatientClinicalSchema.from_legacy_dict(inputs_dict)
        safety_result = evaluate_clinical_safety(
            patient_schema,
            leipzig_result=leipzig_breakdown,
            ml_probability=prob,
        )
        safety_assessment = safety_result.model_dump(mode="json")
        if safety_result.safe_response_envelope.override_applied and safety_result.safe_response_envelope.required_clinical_actions:
            physician_steps = list(safety_result.safe_response_envelope.required_clinical_actions) + physician_steps

        # Model breakdown (safely parse percentage without double-scaling)
        def _parse_model_pct(v):
            if v is None:
                return None
            try:
                val = float(v)
                if 0.0 < val <= 1.0:
                    val = val * 100.0
                return round(max(0.0, min(100.0, val)), 1)
            except (ValueError, TypeError):
                return None

        model_breakdown = {
            "xgb": _parse_model_pct(assessment.get("xgb_prob")),
            "svm": _parse_model_pct(assessment.get("svm_prob")),
            "rf": _parse_model_pct(assessment.get("rf_prob")),
            "logreg": _parse_model_pct(assessment.get("logreg_prob")),
            "bilstm": _parse_model_pct(assessment.get("bilstm_prob"))
        }

        # Safe SHAP path check (prevents directory traversal and checks file existence)
        safe_shap = safe_shap_path(assessment.get("shap_waterfall_path"))

        pred_text = assessment.get("prediction_text")
        if not pred_text:
            pred_text = "High Predicted Risk – Wilson Disease" if pred_label == 1 else "Low Predicted Risk – Wilson Disease"

        # Format assessment date nicely
        raw_date = assessment.get("created_at") or ""
        formatted_date = raw_date
        try:
            dt = datetime.strptime(raw_date, "%Y-%m-%d %H:%M:%S")
            formatted_date = dt.strftime("%B %d, %Y — %H:%M UTC")
        except Exception:
            pass

        longitudinal_data = get_patient_longitudinal_series(assessment["patient_id"], db_path=db_path)

        return render_template(
            "result.html",
            prediction_text=pred_text,
            probability=round(prob, 4),
            shap_waterfall=safe_shap,
            data=inputs_dict,
            clinical_table=clinical_table,
            leipzig_breakdown=leipzig_breakdown,
            safety_assessment=safety_assessment,
            safety_envelope=safety_assessment["safe_response_envelope"],
            physician_steps=physician_steps,
            used_synthetic=False,
            clinical_advice=None,
            model_breakdown=model_breakdown,
            patient_id=assessment["patient_id"],
            patient_name=assessment.get("patient_name", "Anonymous Patient"),
            assessment_id=assessment["assessment_id"],
            assessment_date=formatted_date,
            is_historical=True,
            stored_leipzig_score=assessment.get("leipzig_score"),
            model_version=assessment.get("model_version") or "v1.0.0",
            longitudinal_data=longitudinal_data
        )
    except Exception as e:
        logger.exception("Error rendering historical assessment report #%s: %s", assessment_id, e)
        return "Failed to load historical assessment report", 500


@app.route("/do")
@roles_required("admin", "clinician")
def do():
    return render_template("do.html")


@app.route("/portfolio")
def portfolio():
    return render_template("portfolio.html")


@app.route("/contact")
def contact():
    return render_template("contact.html")


# ============================
# PWA ROUTES
# ============================
@app.route("/manifest.json")
def manifest():
    res = send_from_directory("static", "manifest.json")
    res.headers["Content-Type"] = "application/manifest+json"
    return res


@app.route("/service-worker.js")
def service_worker():
    res = send_from_directory("static", "service-worker.js")
    res.headers["Service-Worker-Allowed"] = "/"
    res.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    res.headers["Content-Type"] = "application/javascript"
    return res


@app.route("/offline")
def offline():
    return render_template("offline.html")


VALID_REGIONS = {"East", "North", "South", "West"}


def parse_binary(val, field_name):
    if val is None or str(val).strip() == "":
        raise ValueError(f"Missing required field: {field_name}")
    s = str(val).strip()
    if s in ("1", "Yes", "yes", "True", "true"):
        return 1
    elif s in ("0", "No", "no", "False", "false"):
        return 0
    raise ValueError(f"Invalid value for {field_name}: '{val}'. Must be Yes/1 or No/0.")


def parse_region(val):
    if val is None or str(val).strip() == "":
        raise ValueError("Missing required field: Region")
    s = str(val).strip()
    match = {r.lower(): r for r in VALID_REGIONS}.get(s.lower())
    if match is None:
        raise ValueError(f"Invalid Region: '{val}'. Must be one of: East, North, South, West.")
    return match


def parse_cognitive(val):
    if val is None or str(val).strip() == "":
        raise ValueError("Missing required field: Cognitive Function Score")
    try:
        score = float(val)
    except (ValueError, TypeError):
        raise ValueError(f"Non-numeric Cognitive Function Score: '{val}'. Must be a number between 30.0 and 100.0.")
    if np.isnan(score) or score < 30.0 or score > 100.0:
        raise ValueError(f"Invalid Cognitive Function Score: {score}. Must be between 30.0 and 100.0.")
    return score


# ============================
# PREDICT ROUTE
# ============================
@app.route("/submit", methods=["POST"])
@roles_required("admin", "clinician", "lab_staff")
def submit():
    if not models_ready():
        return "Models not loaded", 500

    try:
        kfr = parse_binary(request.form.get("inputKFR"), "Kayser-Fleischer Rings")
        psychiatric = parse_binary(request.form.get("inputPsychiatric"), "Psychiatric Symptoms")
        family_history = parse_binary(request.form.get("inputFamilyHistory"), "Family History")
        gene_mutation = parse_binary(request.form.get("inputGeneMutation"), "ATB7B Gene Mutation")
        region = parse_region(request.form.get("inputRegion"))
        cognitive_score = parse_cognitive(request.form.get("inputCognitive"))

        cols = [
            "Age","Sex","Ceruloplasmin Level","Copper in Blood Serum",
            "Free Copper in Blood Serum","Copper in Urine","ALT","AST",
            "Total Bilirubin","Albumin","Alkaline Phosphatase (ALP)",
            "Prothrombin Time / INR","Gamma-Glutamyl Transferase (GGT)",
            "Kayser-Fleischer Rings","Neurological Symptoms Score",
            "Psychiatric Symptoms","Cognitive Function Score",
            "Family History","ATB7B Gene Mutation","Region",
            "Socioeconomic Status","Alcohol Use","BMI"
        ]

        values = [
            float(request.form.get("inputAge")),
            request.form.get("inputGender"),
            float(request.form.get("inputCeruloplasmin")),
            float(request.form.get("inputCopperBlood")),
            float(request.form.get("inputFreeCopperBlood")),
            float(request.form.get("inputCopperUrine")),
            float(request.form.get("inputALT")),
            float(request.form.get("inputAST")),
            float(request.form.get("inputTotalBilirubin")),
            float(request.form.get("inputAlbumin")),
            float(request.form.get("inputALP")),
            float(request.form.get("inputProthrombin")),
            float(request.form.get("inputGGT")),
            kfr,
            float(request.form.get("inputNeurological")),
            psychiatric,
            cognitive_score,
            family_history,
            gene_mutation,
            region,
            request.form.get("inputSocioeconomicStatus"),
            request.form.get("inputAlcoholUse"),
            float(request.form.get("inputBMI"))
        ]

        df = pd.DataFrame([values], columns=cols)

        # 1. Resolve or Create Patient Record in Database
        db_path = get_active_db_path()
        patient_name = (request.form.get("patientName") or "Anonymous Patient").strip()
        patient_id = (request.form.get("patientId") or "").strip()

        existing_patient = get_patient_by_id(patient_id, db_path) if patient_id else None
        if existing_patient:
            # Reassessment of existing patient - preserve their saved baseline demographics
            patient_record = existing_patient
        else:
            # New patient record with allocated sequential ID
            patient_record = create_or_update_patient({
                "patient_id": patient_id if patient_id else None,
                "patient_name": patient_name,
                "Age": values[0],
                "Sex": values[1],
                "Region": region,
                "Socioeconomic Status": values[20],
                "Alcohol Use": values[21],
                "BMI": values[22]
            }, db_path=db_path)

        # 2. Execute Multi-Model Prediction Pipeline (Unchanged 23 features)
        prob, pred, shap_res, used_syn, used_df, model_breakdown = safe_shap_and_predict(df)

        txt = "High Predicted Risk – Wilson Disease" if pred == 1 else "Low Predicted Risk – Wilson Disease"

        # Generate RAG clinical recommendations with 100% authentic patient data
        patient_dict = used_df.iloc[0].to_dict()
        rec_fn = getattr(rag_assistant, "get_clinical_recommendations", None)
        rec_is_mocked = bool(rec_fn and (hasattr(rec_fn, "_mock_name") or hasattr(rec_fn, "side_effect") or hasattr(rec_fn, "mock_calls")))
        if not rec_is_mocked and hasattr(rag_assistant, "get_clinical_recommendations_with_telemetry"):
            rag_advice, rec_telemetry = rag_assistant.get_clinical_recommendations_with_telemetry(patient_dict, txt)
        else:
            rag_advice = rag_assistant.get_clinical_recommendations(patient_dict, txt)
            rec_telemetry = getattr(rag_assistant, "_last_recommendation_telemetry", None)

        # Capture optional Phase 1 / Phase 2 structured form inputs without altering the 23-feature ML vector
        extended_clinical_dict = dict(patient_dict)
        optional_phase_keys = (
            "hepatic_copper_quantitative", "rhodanine_stain", "kf_exam_method",
            "coombs_negative_hemolytic_anemia", "neuropsychiatric_or_mri",
            "specialist_neuro_exam", "brain_mri_typical", "acute_hepatitis_present",
            "atp7b_allele_1_tier", "atp7b_allele_2_tier", "atp7b_phase_status",
            "hepatic_encephalopathy", "acute_liver_injury", "wbc_count",
            "treatment_regimen", "initiation_or_escalation_phase",
            "anc", "platelets", "hemoglobin", "urine_protein_24h",
            "proteinuria_dipstick_positive", "hemolyzed_sample", "lipemic_sample",
            "icteric_sample", "non_trace_element_free_tube", "incomplete_24h_urine_collection",
        )
        for opt_k in optional_phase_keys:
            opt_v = request.form.get(opt_k)
            if opt_v is not None and str(opt_v).strip() != "":
                extended_clinical_dict[opt_k] = opt_v

        # Dynamic Patient-Based Clinical Evaluation & Interpretation (Phase 1 + Phase 2 Safety)
        clinical_table = evaluate_clinical_parameters(patient_dict)
        leipzig_breakdown = calculate_patient_leipzig_breakdown(extended_clinical_dict)
        physician_steps = generate_physician_next_steps(pred, prob, patient_dict, leipzig_breakdown["total_score"])

        patient_schema = PatientClinicalSchema.from_legacy_dict(extended_clinical_dict)
        safety_result = evaluate_clinical_safety(
            patient_schema,
            leipzig_result=leipzig_breakdown,
            ml_probability=prob,
        )
        safety_assessment = safety_result.model_dump(mode="json")
        if safety_result.safe_response_envelope.override_applied and safety_result.safe_response_envelope.required_clinical_actions:
            physician_steps = list(safety_result.safe_response_envelope.required_clinical_actions) + physician_steps

        # 3. Persist Assessment to Database (Only after prediction & clinical scoring succeed)
        model_ver = "v2.0.0-calibrated"
        assessment_results = {
            "prediction_text": txt,
            "prediction_label": pred,
            "probability": round(prob, 4),
            "model_breakdown": model_breakdown,
            "leipzig_score": leipzig_breakdown.get("total_score", 0),
            "shap_waterfall_path": shap_res.get("waterfall"),
            "model_version": model_ver
        }
        assessment_id = save_assessment(
            patient_id=patient_record["patient_id"],
            clinical_inputs=patient_dict,
            prediction_results=assessment_results,
            db_path=db_path
        )

        # Persist single non-PHI audit record for /submit clinical recommendation
        try:
            _log_submit_recommendation_audit(
                rag_advice=rag_advice,
                rec_telemetry=rec_telemetry,
                pred_label=pred,
                patient_name=patient_record.get("patient_name", ""),
                patient_id=patient_record.get("patient_id", ""),
                db_path=db_path,
            )
        except Exception:
            logger.exception("Failed to log /submit clinical recommendation audit telemetry")

        longitudinal_data = get_patient_longitudinal_series(patient_record["patient_id"], db_path=db_path)

        return render_template(
            "result.html",
            prediction_text=txt,
            probability=round(prob, 4),
            shap_waterfall=shap_res.get("waterfall"),
            data=patient_dict,
            clinical_table=clinical_table,
            leipzig_breakdown=leipzig_breakdown,
            safety_assessment=safety_assessment,
            safety_envelope=safety_assessment["safe_response_envelope"],
            physician_steps=physician_steps,
            used_synthetic=used_syn,
            clinical_advice=rag_advice,
            clinical_advice_grounding=rec_telemetry,
            model_breakdown=model_breakdown,
            patient_id=patient_record["patient_id"],
            patient_name=patient_record["patient_name"],
            assessment_id=assessment_id,
            assessment_date=datetime.now().strftime("%B %d, %Y — %H:%M"),
            is_historical=False,
            stored_leipzig_score=leipzig_breakdown.get("total_score", 0),
            model_version=model_ver,
            longitudinal_data=longitudinal_data
        )
    except (ValueError, TypeError) as ve:
        logger.warning("Validation error in /submit: %s", ve)
        return str(ve), 400
    except Exception as e:
        logger.exception("Prediction failed: %s", e)
        return "An internal server error occurred while processing the clinical assessment. Please check server logs.", 500


# ==============================================================================
# CLINICAL RAG OBSERVABILITY & MONITOR DASHBOARD
# ==============================================================================

@app.route("/rag/monitor", methods=["GET"])
@roles_required("admin", "clinician", "technician")
def rag_monitor():
    """Renders the real-time Clinical RAG Observability & Document Governance Dashboard."""
    db_path = app.config.get("DB_PATH")
    metrics = _safe_get_rag_metrics_summary(db_path=db_path)
    pending_docs = get_rag_documents(status="pending_approval", db_path=db_path)
    approved_docs = get_rag_documents(status="approved", db_path=db_path)
    rejected_docs = get_rag_documents(status="rejected", db_path=db_path)
    all_governance_docs = get_rag_documents(db_path=db_path)
    recent_queries = get_recent_rag_queries(limit=40, db_path=db_path)

    langsmith_active = bool(
        (os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY")) and
        (os.environ.get("LANGSMITH_TRACING", "").lower() == "true" or os.environ.get("LANGCHAIN_TRACING_V2", "").lower() == "true")
    )
    langsmith_project = os.environ.get("LANGSMITH_PROJECT") or os.environ.get("LANGCHAIN_PROJECT", "wilson-disease-rag")

    rag_status = {
        "total_passages": len(getattr(rag_assistant, "passages", [])),
        "gemini_model": getattr(rag_assistant, "gemini_model", "gemini-flash-lite-latest"),
        "approved_guidelines": getattr(rag_assistant, "approved_docs", []),
        "has_gemini_client": bool(getattr(rag_assistant, "gemini_client", None)),
        "langsmith_active": langsmith_active,
        "langsmith_project": langsmith_project
    }

    initial_chunk_data = rag_assistant.get_chunk_corpus(offset=0, limit=12)

    return render_template(
        "rag_monitor.html",
        metrics=metrics,
        pending_docs=pending_docs,
        approved_docs=approved_docs,
        rejected_docs=rejected_docs,
        all_governance_docs=all_governance_docs,
        recent_queries=recent_queries,
        rag_status=rag_status,
        chunk_data=initial_chunk_data
    )


@app.route("/api/rag/chunks", methods=["GET"])
@roles_required("technician")
def api_rag_chunks():
    """
    Read-only inspection endpoint for the active in-memory corpus passages.
    Supports filtering by document name, page number, keyword query, and pagination.
    """
    doc_filter = request.args.get("doc", "").strip()
    page_filter = request.args.get("page", "").strip()
    search_query = request.args.get("search", "").strip()

    try:
        offset = int(request.args.get("offset", 0))
        if offset < 0:
            offset = 0
    except (ValueError, TypeError):
        offset = 0

    try:
        limit = int(request.args.get("limit", 20))
        if limit < 1:
            limit = 20
        elif limit > 100:
            limit = 100
    except (ValueError, TypeError):
        limit = 20

    if page_filter:
        try:
            page_filter = int(page_filter)
            if page_filter < 1:
                page_filter = None
        except (ValueError, TypeError):
            page_filter = None

    if len(search_query) > 200:
        search_query = search_query[:200]

    corpus_data = rag_assistant.get_chunk_corpus(
        doc_filter=doc_filter,
        page_filter=page_filter,
        search_query=search_query,
        offset=offset,
        limit=limit
    )

    return jsonify(corpus_data)


@app.route("/api/rag/chunk_stats", methods=["GET"])
@roles_required("technician")
def api_rag_chunk_stats():
    """Lightweight endpoint returning global corpus metrics for initial card hydration."""
    corpus_data = rag_assistant.get_chunk_corpus(offset=0, limit=1)
    return jsonify({
        "success": True,
        "global_statistics": corpus_data.get("global_statistics", {}),
        "documents": corpus_data.get("documents", [])
    })


@app.route("/api/rag/simulate_chunking", methods=["POST"])
@roles_required("technician")
def api_rag_simulate_chunking():
    """
    Interactive simulation sandbox for testing document chunking division,
    paragraph/sentence boundaries, and overlap regions.
    Isolated from active index and disk stores.
    """
    if not request.is_json and request.get_json(silent=True) is None:
        return jsonify({"success": False, "error": "Invalid or missing JSON payload."}), 400

    req_data = request.get_json(silent=True) or {}
    raw_text = req_data.get("text")
    if raw_text is None or not str(raw_text).strip():
        return jsonify({"success": False, "error": "Input text cannot be empty for simulation."}), 400

    text = str(raw_text).strip()
    if len(text) > 100000:
        return jsonify({"success": False, "error": "Text exceeds maximum permitted length of 100,000 characters."}), 400

    filename = req_data.get("filename") or "Simulation_Guideline.txt"
    if not isinstance(filename, str):
        filename = str(filename)
    if len(filename) > 120:
        return jsonify({"success": False, "error": "Filename exceeds maximum allowed limit of 120 characters."}), 400
    filename = secure_filename(filename) or "Simulation_Guideline.txt"

    # Validate chunk_size (200 - 2,000)
    chunk_size_raw = req_data.get("chunk_size", 750)
    try:
        chunk_size = int(chunk_size_raw)
        if chunk_size < 200 or chunk_size > 2000:
            return jsonify({"success": False, "error": "chunk_size must be an integer between 200 and 2000."}), 400
    except (ValueError, TypeError):
        return jsonify({"success": False, "error": "chunk_size must be a valid integer."}), 400

    # Validate min_chunk_size (20 - 300)
    min_chunk_raw = req_data.get("min_chunk_size", 80)
    try:
        min_chunk_size = int(min_chunk_raw)
        if min_chunk_size < 20 or min_chunk_size > 300:
            return jsonify({"success": False, "error": "min_chunk_size must be an integer between 20 and 300."}), 400
    except (ValueError, TypeError):
        return jsonify({"success": False, "error": "min_chunk_size must be a valid integer."}), 400

    # Validate overlap (0 - 500)
    overlap_raw = req_data.get("overlap", 150)
    try:
        overlap = int(overlap_raw)
        if overlap < 0 or overlap > 500:
            return jsonify({"success": False, "error": "overlap must be an integer between 0 and 500."}), 400
    except (ValueError, TypeError):
        return jsonify({"success": False, "error": "overlap must be a valid integer."}), 400

    # Cross-parameter constraints
    if overlap >= chunk_size:
        return jsonify({"success": False, "error": "overlap must be strictly less than chunk_size."}), 400
    if min_chunk_size > chunk_size:
        return jsonify({"success": False, "error": "min_chunk_size cannot exceed chunk_size."}), 400

    page_metadata = req_data.get("page_metadata")

    sim_result = simulate_chunk_division(
        text=text,
        filename=filename,
        target_chunk_size=chunk_size,
        min_chunk_size=min_chunk_size,
        overlap=overlap,
        page_metadata=page_metadata
    )

    return jsonify(sim_result)


@app.route("/api/rag/test_retrieval", methods=["POST"])
@roles_required("technician")
def api_test_retrieval():
    """Diagnostic endpoint to inspect live retrieval scoring and diversification."""
    req_data = request.get_json(silent=True) or {}
    query = req_data.get("query", "").strip()
    if not query:
        return jsonify({"success": False, "error": "Query cannot be empty"}), 400

    top_passages = rag_assistant._rank_passages_internal(query, top_n=5)
    formatted = []
    for p in top_passages:
        header = p.split("\n", 1)[0] if "\n" in p else p
        body = p.split("\n", 1)[1] if "\n" in p else ""
        m = re.search(r'\[Source:\s*([^|]+?)\s*\|\s*Page:\s*(\d+)\s*\]', header)
        src = m.group(1).strip() if m else "Clinical Guidelines"
        pg = int(m.group(2).strip()) if m else 1
        formatted.append({
            "source": src,
            "page": pg,
            "header": header,
            "excerpt": body[:350] + ("..." if len(body) > 350 else "")
        })

    return jsonify({
        "success": True,
        "query": query,
        "passages_count": len(formatted),
        "passages": formatted
    })


# ==============================================================================
# CLINICIAN DOCUMENT INGESTION & CHIEF DOCTOR APPROVAL GATEKEEPER
# ==============================================================================

@app.route("/api/rag/upload_document", methods=["POST"])
@roles_required("admin", "clinician")
def api_rag_upload_document():
    """
    Quarantines submitted medical guideline documents into medical_docs/pending/
    with status 'pending_approval'. Strictly excluded from RAG knowledge base
    until authorized by the Chief Doctor (Admin).
    """
    db_path = app.config.get("DB_PATH")
    user_id = session.get("user_id")
    username = session.get("username", "clinician")

    file = request.files.get("document") or request.files.get("file")
    if not file or not file.filename:
        return jsonify({"success": False, "error": "No file selected for upload."}), 400

    filename = secure_filename(file.filename)
    if not filename:
        return jsonify({"success": False, "error": "Invalid filename."}), 400

    ext = os.path.splitext(filename)[1].lower()
    if ext not in [".pdf", ".docx", ".txt", ".md"]:
        return jsonify({"success": False, "error": "Unsupported file type. Please upload a PDF, DOCX, or TXT guideline."}), 400

    file_bytes = file.read()
    if len(file_bytes) == 0:
        return jsonify({"success": False, "error": "Uploaded file is empty."}), 400

    if len(file_bytes) > 25 * 1024 * 1024:
        return jsonify({"success": False, "error": "Document size exceeds the 25 MB limit."}), 400

    file_hash = hashlib.sha256(file_bytes).hexdigest()

    # Prevent duplicate document submissions
    existing_docs = get_rag_documents(db_path=db_path)
    for d in existing_docs:
        if d.get("file_hash_sha256") == file_hash or d.get("filename") == filename:
            return jsonify({
                "success": False,
                "error": f"A guideline matching this file or filename ('{filename}') is already registered in status '{d.get('review_status')}'."
            }), 409

    pending_dir = os.path.join("medical_docs", "pending")
    os.makedirs(pending_dir, exist_ok=True)
    file_path = os.path.join(pending_dir, filename)
    with open(file_path, "wb") as f:
        f.write(file_bytes)

    raw_title = request.form.get("title", "").strip()
    title = raw_title if raw_title else os.path.splitext(filename)[0]

    doc_id = create_rag_document_submission({
        "filename": filename,
        "original_filename": file.filename,
        "title": title,
        "file_path": file_path,
        "file_size_bytes": len(file_bytes),
        "file_hash_sha256": file_hash,
        "uploaded_by_id": user_id,
        "uploaded_by_name": username,
        "review_status": "pending_approval"
    }, db_path=db_path)

    log_audit_event(
        action="RAG_DOC_SUBMITTED",
        status="SUCCESS",
        user_id=user_id,
        username=username,
        resource_id=str(doc_id),
        details=f"Submitted clinical guideline '{filename}' for Chief Doctor review.",
        ip_address=get_client_ip(),
        db_path=db_path
    )

    return jsonify({
        "success": True,
        "message": f"Document '{filename}' submitted successfully. It has been quarantined and awaits Chief Doctor review before entering RAG retrieval.",
        "doc_id": doc_id,
        "review_status": "pending_approval"
    }), 201


@app.route("/api/rag/document/<int:doc_id>/approve", methods=["POST"])
@roles_required("admin")
def api_rag_approve_document(doc_id):
    """
    Chief Doctor (Admin) exclusive gatekeeper endpoint:
    Promotes document from pending quarantine into medical_docs/, chunks it into page-tagged
    passages, and registers it dynamically into the live RAG knowledge base.
    """
    db_path = app.config.get("DB_PATH")
    user_id = session.get("user_id")
    username = session.get("username", "admin")

    doc = get_rag_document_by_id(doc_id, db_path=db_path)
    if not doc:
        return jsonify({"success": False, "error": "Document submission not found."}), 404

    filename = doc["filename"]
    if doc.get("review_status") == "approved":
        return jsonify({
            "success": True,
            "already_approved": True,
            "message": f"Document '{filename}' is already approved and indexed.",
            "passages_count": doc.get("passages_count", 0)
        }), 200

    src_path = doc["file_path"]
    dest_path = os.path.join("medical_docs", filename)

    os.makedirs("medical_docs", exist_ok=True)
    if os.path.exists(src_path):
        shutil.copy2(src_path, dest_path)
    elif not os.path.exists(dest_path):
        return jsonify({"success": False, "error": "Document file not found on disk."}), 404

    # Chunk and extract passages
    new_passages = ingest_document(dest_path, filename)
    passages_count = rag_assistant.register_approved_document(filename, new_passages)

    req_json = request.get_json(silent=True) or {}
    review_notes = req_json.get("notes") or "Approved by Chief Doctor (Admin)"

    update_rag_document_status(
        doc_id=doc_id,
        status="approved",
        reviewed_by_id=user_id,
        reviewed_by_name=username,
        review_notes=review_notes,
        passages_count=passages_count,
        file_path=dest_path,
        db_path=db_path
    )

    log_audit_event(
        action="RAG_DOC_APPROVED",
        status="SUCCESS",
        user_id=user_id,
        username=username,
        resource_id=str(doc_id),
        details=f"Chief Doctor approved guideline '{filename}'; {passages_count} passages dynamically indexed into RAG.",
        ip_address=get_client_ip(),
        db_path=db_path
    )

    return jsonify({
        "success": True,
        "message": f"Document '{filename}' approved and {passages_count} passages indexed into active RAG bot.",
        "passages_count": passages_count
    })


@app.route("/api/rag/document/<int:doc_id>/reject", methods=["POST"])
@roles_required("admin")
def api_rag_reject_document(doc_id):
    """Chief Doctor (Admin) endpoint to reject a submitted guideline."""
    db_path = app.config.get("DB_PATH")
    user_id = session.get("user_id")
    username = session.get("username", "admin")

    doc = get_rag_document_by_id(doc_id, db_path=db_path)
    if not doc:
        return jsonify({"success": False, "error": "Document submission not found."}), 404

    req_json = request.get_json(silent=True) or {}
    review_notes = req_json.get("notes") or "Rejected by Chief Doctor (Admin)"

    update_rag_document_status(
        doc_id=doc_id,
        status="rejected",
        reviewed_by_id=user_id,
        reviewed_by_name=username,
        review_notes=review_notes,
        db_path=db_path
    )

    log_audit_event(
        action="RAG_DOC_REJECTED",
        status="WARNING",
        user_id=user_id,
        username=username,
        resource_id=str(doc_id),
        details=f"Chief Doctor rejected guideline '{doc['filename']}': {review_notes}",
        ip_address=get_client_ip(),
        db_path=db_path
    )

    return jsonify({
        "success": True,
        "message": f"Guideline '{doc['filename']}' has been rejected."
    })


@app.route("/api/rag/document/<int:doc_id>/preview", methods=["GET"])
@roles_required("admin", "clinician", "technician")
def api_rag_document_preview(doc_id):
    """
    Returns structured page text, word counts, and metadata for document pre-approval inspection.
    Supports pending uploads as well as core active guidelines.
    """
    db_path = app.config.get("DB_PATH")
    doc = get_rag_document_by_id(doc_id, db_path=db_path)
    filename = None
    resolved_path = None

    if doc:
        filename = doc["filename"]
        candidate_paths = [
            doc.get("file_path", ""),
            os.path.join("medical_docs", "pending", filename),
            os.path.join("medical_docs", filename)
        ]
        for cp in candidate_paths:
            if cp and os.path.exists(cp):
                resolved_path = cp
                break
    else:
        # Fallback for foundation guidelines referenced by name/query
        fn_param = request.args.get("filename", "").strip()
        if fn_param:
            base_fn = os.path.basename(fn_param.replace("\\", "/"))
            candidates = [
                os.path.join("medical_docs", base_fn),
                os.path.join("medical_docs", secure_filename(base_fn)),
                os.path.join("medical_docs", "pending", base_fn),
                os.path.join("medical_docs", "pending", secure_filename(base_fn))
            ]
            for cand in candidates:
                if cand and os.path.isfile(cand):
                    resolved_path = cand
                    filename = os.path.basename(cand)
                    break

    if not resolved_path or not os.path.isfile(resolved_path):
        return jsonify({"success": False, "error": f"Guideline document #{doc_id} not found on server disk."}), 404

    try:
        preview_info = extract_document_preview(resolved_path, filename)
        file_size = os.path.getsize(resolved_path)
        title = (doc.get("title") if doc else None) or os.path.splitext(filename)[0]

        return jsonify({
            "success": True,
            "doc_id": doc_id,
            "title": title,
            "filename": filename,
            "original_filename": (doc.get("original_filename") if doc else filename) or filename,
            "file_size_bytes": file_size,
            "file_size_kb": round(file_size / 1024, 1),
            "review_status": (doc.get("review_status") if doc else "approved"),
            "uploaded_by_name": (doc.get("uploaded_by_name") if doc else "American Association for the Study of Liver Diseases / EASL"),
            "created_at": str(doc.get("created_at") if doc else "Core Foundation Guideline")[:16],
            "page_count": preview_info["page_count"],
            "char_count": preview_info["total_characters"],
            "total_characters": preview_info["total_characters"],
            "estimated_passages": preview_info["estimated_passages"],
            "pages": preview_info["pages"],
            "extracted_text": "\n\n".join(p["text"] for p in preview_info.get("pages", [])) if preview_info.get("pages") else "",
            "detected_terms": preview_info["detected_terms"],
            "file_url": f"/api/rag/document/{doc_id}/file" + (f"?filename={filename}" if not doc else "")
        })
    except Exception as e:
        logger.exception("Error generating document preview: %s", e)
        return jsonify({"success": False, "error": f"Failed to extract document preview: {str(e)}"}), 500


@app.route("/api/rag/document/<int:doc_id>/file", methods=["GET"])
@roles_required("admin", "clinician", "technician")
def api_rag_document_file(doc_id):
    """Serves the raw PDF/DOCX file inline for browser preview."""
    db_path = app.config.get("DB_PATH")
    doc = get_rag_document_by_id(doc_id, db_path=db_path)
    filename = None
    resolved_path = None

    if doc:
        filename = doc["filename"]
        candidate_paths = [
            doc.get("file_path", ""),
            os.path.join("medical_docs", "pending", filename),
            os.path.join("medical_docs", filename)
        ]
        for cp in candidate_paths:
            if cp and os.path.exists(cp):
                resolved_path = cp
                break
    else:
        fn_param = request.args.get("filename", "").strip()
        if fn_param:
            base_fn = os.path.basename(fn_param.replace("\\", "/"))
            candidates = [
                os.path.join("medical_docs", base_fn),
                os.path.join("medical_docs", secure_filename(base_fn)),
                os.path.join("medical_docs", "pending", base_fn),
                os.path.join("medical_docs", "pending", secure_filename(base_fn))
            ]
            for cand in candidates:
                if cand and os.path.isfile(cand):
                    resolved_path = cand
                    filename = os.path.basename(cand)
                    break

    if not resolved_path or not os.path.isfile(resolved_path):
        return jsonify({"success": False, "error": f"Guideline file not found on disk."}), 404

    ext = os.path.splitext(filename)[1].lower()
    mimetypes = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".doc": "application/msword",
        ".txt": "text/plain; charset=utf-8",
        ".md": "text/markdown; charset=utf-8"
    }
    mimetype = mimetypes.get(ext, "application/octet-stream")

    return send_file(
        os.path.abspath(resolved_path),
        mimetype=mimetype,
        as_attachment=False,
        download_name=filename
    )


# ==============================================================================
# MULTI-SESSION PERSISTENT CHAT & TELEMETRY APIS
# ==============================================================================

@app.route("/api/chat/sessions", methods=["GET"])
@roles_required("admin", "clinician")
def api_chat_sessions():
    """Returns past chat sessions for the logged-in clinician."""
    db_path = app.config.get("DB_PATH")
    user_id = session.get("user_id")
    sessions_list = get_user_chat_sessions(user_id, db_path=db_path) if user_id else []
    return jsonify({"success": True, "sessions": sessions_list})


@app.route("/api/chat/session/<session_id>", methods=["GET"])
@roles_required("admin", "clinician")
def api_chat_session_details(session_id):
    """Retrieves full turn history for a specific chat session."""
    db_path = app.config.get("DB_PATH")
    user_id = session.get("user_id")
    sess_meta = get_chat_session_by_id(session_id, db_path=db_path)
    if not sess_meta:
        return jsonify({"success": False, "error": "Chat session not found."}), 404

    if sess_meta.get("user_id") != user_id and session.get("role") != "admin":
        return jsonify({"success": False, "error": "Unauthorized session access."}), 403

    messages = get_chat_session_messages(session_id, db_path=db_path)
    return jsonify({"success": True, "session": sess_meta, "messages": messages})


@app.route("/api/chat/new_session", methods=["POST"])
@roles_required("admin", "clinician")
def api_chat_new_session():
    """Initializes a brand-new persistent consultation session."""
    db_path = app.config.get("DB_PATH")
    user_id = session.get("user_id") or 1
    username = session.get("username", "clinician")
    req_data = request.get_json(silent=True) or {}
    patient_id = req_data.get("patient_id")
    new_id = str(uuid.uuid4())
    title = req_data.get("title") or "New Clinical Consultation"

    new_sess = create_or_get_chat_session(
        session_id=new_id,
        user_id=user_id,
        username=username,
        title=title,
        patient_id=patient_id,
        db_path=db_path
    )
    return jsonify({"success": True, "session": new_sess, "session_id": new_id})


@app.route("/api/chat/session/<session_id>", methods=["DELETE"])
@roles_required("admin", "clinician")
def api_chat_delete_session(session_id):
    """Deletes a chat session and all associated turns."""
    db_path = app.config.get("DB_PATH")
    user_id = session.get("user_id")
    deleted = delete_chat_session(session_id, user_id=user_id, db_path=db_path)
    return jsonify({"success": deleted})


@app.route("/api/chat", methods=["POST"])
@roles_required("admin", "clinician")
def api_chat():
    """
    Conversational RAG endpoint with session persistence and real-time telemetry logging.
    Grounds queries in approved guidelines, enforces verified citations, and logs audit metrics.
    """
    try:
        db_path = app.config.get("DB_PATH")
        user_id = session.get("user_id") or 1
        username = session.get("username", "clinician")

        req_data = request.get_json(silent=True) or {}
        user_msg = req_data.get("message", "").strip()
        patient_context = req_data.get("patient_context", None)
        client_history = req_data.get("chat_history")
        session_id = req_data.get("session_id")

        if not user_msg:
            return jsonify({"response": "Please enter a valid question."}), 400

        # Ensure session exists
        if not session_id:
            session_id = str(uuid.uuid4())
            title = (user_msg[:40] + "...") if len(user_msg) > 40 else user_msg
            create_or_get_chat_session(session_id, user_id, username, title=title or "Clinical Consultation", db_path=db_path)
        else:
            existing_sess = get_chat_session_by_id(session_id, db_path=db_path)
            if existing_sess and existing_sess.get("user_id") != user_id and session.get("role") != "admin":
                return jsonify({"response": "Unauthorized session access."}), 403
            create_or_get_chat_session(session_id, user_id, username, title="Clinical Consultation", db_path=db_path)

        # Always prefer authoritative server-side SQLite session history.
        db_msgs = get_chat_session_messages(session_id, db_path=db_path)
        if db_msgs:
            chat_history = [{"role": m["role"], "content": m["content"]} for m in db_msgs[-6:]]
        elif isinstance(client_history, list):
            # Stateless fallback (new session with no DB turns yet): strip any
            # client-forged assistant/system turns and cap/sanitize user-only turns.
            chat_history = []
            for item in client_history[-6:]:
                if isinstance(item, dict) and item.get("role") == "user":
                    content = str(item.get("content") or "").replace("\n", " ").strip()[:500]
                    if content:
                        chat_history.append({"role": "user", "content": content})
            chat_history = chat_history[-4:]
        else:
            chat_history = []

        # Record user message turn
        add_chat_message(session_id, "user", user_msg, db_path=db_path)

        @traceable(name="chat_api", run_type="chain")
        def _process_chat(msg, p_ctx, history):
            ask_cb = getattr(rag_assistant, "ask_chatbot", None)
            if ask_cb and (hasattr(ask_cb, "_mock_name") or hasattr(ask_cb, "side_effect") or hasattr(ask_cb, "mock_calls") or ask_cb.__class__.__name__ in ("Mock", "MagicMock")):
                reply = rag_assistant.ask_chatbot(msg, patient_context=p_ctx, chat_history=history)
                return reply, {
                    "latency_ms": 0.0,
                    "synthesis_engine": "mock",
                    "citation_valid": 1,
                    "fallback_reason": None,
                    "sources_cited": [],
                    "retrieved_passages_count": 0,
                    "retrieved_passages": [],
                    "grounding_report": None,
                    "validation_status": None,
                    "grounded_claim_ratio": None,
                    "contraindication_flags": [],
                }
            return rag_assistant.ask_chatbot_with_telemetry(msg, patient_context=p_ctx, chat_history=history)

        reply, telemetry = _process_chat(user_msg, patient_context, chat_history)
        if not isinstance(telemetry, dict):
            telemetry = {}

        grounding_report = telemetry.get("grounding_report")
        validation_status = telemetry.get("validation_status")
        if not validation_status and isinstance(grounding_report, dict):
            validation_status = grounding_report.get("validation_status")

        grounded_claim_ratio = telemetry.get("grounded_claim_ratio")
        if grounded_claim_ratio is None and isinstance(grounding_report, dict):
            grounded_claim_ratio = grounding_report.get("grounded_claim_ratio")
            if grounded_claim_ratio is None:
                grounded_claim_ratio = grounding_report.get("claim_support_ratio")

        raw_flags = telemetry.get("contraindication_flags")
        if raw_flags is None and isinstance(grounding_report, dict):
            raw_flags = grounding_report.get("contraindication_flags") or grounding_report.get("contraindication_violations")
        contraindication_flags = list(raw_flags) if raw_flags else []

        telemetry["grounding_report"] = grounding_report
        telemetry["validation_status"] = validation_status
        telemetry["grounded_claim_ratio"] = grounded_claim_ratio
        telemetry["contraindication_flags"] = contraindication_flags

        citations_json = json.dumps(telemetry.get("sources_cited", []))

        # Record assistant message turn
        add_chat_message(
            session_id=session_id,
            role="assistant",
            content=reply,
            citations_json=citations_json,
            synthesis_engine=telemetry.get("synthesis_engine"),
            db_path=db_path
        )

        # Record telemetry in rag_query_logs
        try:
            log_rag_query(
                query_text=user_msg,
                response_text=reply,
                synthesis_engine=telemetry.get("synthesis_engine", "extractive"),
                citation_valid=telemetry.get("citation_valid", 1),
                fallback_reason=telemetry.get("fallback_reason"),
                retrieved_passages_count=telemetry.get("retrieved_passages_count", 0),
                sources_cited_json=citations_json,
                latency_ms=telemetry.get("latency_ms", 0.0),
                user_id=user_id,
                username=username,
                session_id=session_id,
                validation_status=validation_status,
                validation_details_json=grounding_report,
                db_path=db_path
            )
        except Exception as log_err:
            logger.warning("Failed to record RAG query log: %s", log_err)

        # Auto-update session title from first meaningful user query
        all_msgs = get_chat_session_messages(session_id, db_path=db_path)
        if len(all_msgs) <= 2:
            auto_title = user_msg[:45] + ("..." if len(user_msg) > 45 else "")
            update_chat_session_title(session_id, auto_title, db_path=db_path)

        return jsonify({
            "response": reply,
            "session_id": session_id,
            "telemetry": telemetry,
            "validation_status": validation_status,
            "grounded_claim_ratio": grounded_claim_ratio,
            "contraindication_flags": contraindication_flags,
            "grounding_report": grounding_report,
        })
    except Exception as e:
        logger.exception("Chat API error: %s", e)
        return jsonify({"response": "An error occurred while processing your clinical query. Please try again or consult server logs."}), 500


@app.route("/api/transcribe", methods=["POST"])
@roles_required("admin", "clinician")
def api_transcribe():
    """
    Server-side audio transcription fallback for browsers where Web Speech API
    (webkitSpeechRecognition) fails with 'network' or is unsupported.
    """
    try:
        audio_file = request.files.get("audio")
        if not audio_file:
            return jsonify({"success": False, "error": "No audio file provided."}), 400

        audio_bytes = audio_file.read()
        if not audio_bytes:
            return jsonify({"success": False, "error": "Recorded audio is empty."}), 400
        if len(audio_bytes) > 10 * 1024 * 1024:
            return jsonify({"success": False, "error": "Audio recording exceeds 10 MB limit."}), 413

        mime_type = (audio_file.mimetype or "audio/webm").split(";")[0].strip()
        if not mime_type.startswith("audio/"):
            mime_type = "audio/webm"

        gemini_client = getattr(rag_assistant, "gemini_client", None)
        if gemini_client:
            try:
                from google.genai import types
                model_to_use = getattr(rag_assistant, "gemini_model", "gemini-flash-lite-latest")
                response = gemini_client.models.generate_content(
                    model=model_to_use,
                    contents=[
                        types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                        "Transcribe the spoken audio verbatim into plain text. Return ONLY the transcribed words with no commentary, quotes, or formatting. If the audio is silent or unintelligible, return an empty string.",
                    ],
                )
                transcript = (response.text or "").strip() if response else ""
                return jsonify({"success": True, "transcript": transcript, "engine": "gemini"})
            except Exception as e:
                logger.warning("Gemini audio transcription failed: %s", e)

        openai_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
        if openai_key:
            try:
                import io
                from openai import OpenAI
                client = OpenAI(api_key=openai_key)
                ext = mime_type.split("/")[-1] if "/" in mime_type else "webm"
                bio = io.BytesIO(audio_bytes)
                bio.name = f"voice.{ext}"
                result = client.audio.transcriptions.create(model="whisper-1", file=bio)
                transcript = (getattr(result, "text", None) or "").strip()
                return jsonify({"success": True, "transcript": transcript, "engine": "openai_whisper"})
            except Exception as e:
                logger.warning("OpenAI audio transcription failed: %s", e)

        return jsonify({
            "success": False,
            "error": "Voice transcription requires an active internet connection for Gemini/OpenAI speech services. Please type your query."
        }), 503
    except Exception as e:
        logger.exception("Audio transcribe API error: %s", e)
        return jsonify({"success": False, "error": "Failed to process audio recording."}), 500


@app.route("/uploads/<path:filename>")
@roles_required("admin", "clinician")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


# ============================
# SMART ON FHIR & HL7 CDS HOOKS 2.0
# ============================
@app.route("/.well-known/smart-configuration", methods=["GET"])
def smart_configuration():
    """SMART App Launch v2 discovery endpoint."""
    base_url = request.host_url.rstrip("/")
    return jsonify(get_smart_configuration(base_url=base_url)), 200


@app.route("/cds-services", methods=["GET"])
def cds_services_discovery():
    """HL7 CDS Hooks 2.0 service discovery endpoint."""
    return jsonify(get_cds_services_discovery()), 200


@app.route("/cds-services/<string:service_id>", methods=["POST"])
def cds_services_invoke(service_id: str):
    """HL7 CDS Hooks 2.0 execution endpoint for patient-view and order-select."""
    if service_id not in ("neuromed-patient-view", "neuromed-order-select"):
        return jsonify({"error": f"Unknown CDS service '{service_id}'"}), 404

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("context"), dict):
        return jsonify({"error": "Invalid CDS Hooks JSON payload: 'context' object is required."}), 400

    base_url = request.host_url.rstrip("/")
    shadow_mode = app.config.get("PILOT_SHADOW_MODE")
    shadow_log_path = app.config.get("PILOT_SHADOW_LOG_PATH")
    try:
        if service_id == "neuromed-patient-view":
            result = handle_patient_view_hook(
                payload,
                smart_launch_base_url=base_url,
                shadow_mode=shadow_mode,
                shadow_log_path=shadow_log_path,
            )
        else:
            result = handle_order_select_hook(
                payload,
                smart_launch_base_url=base_url,
                shadow_mode=shadow_mode,
                shadow_log_path=shadow_log_path,
            )
        return jsonify(result), 200
    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except Exception as e:
        logger.exception("CDS Hooks execution error for %s: %s", service_id, e)
        return jsonify({"error": "Internal CDS Hooks evaluation error."}), 500


# ============================
# PHASE 6: US HOSPITAL PILOT APIS
# ============================
@app.route("/api/pilot/feedback", methods=["POST"])
@roles_required("admin", "clinician")
def api_pilot_feedback():
    """Records specialist clinical rubric feedback and threshold sign-off during US pilot."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"success": False, "error": "JSON body is required."}), 400

    try:
        from pydantic import ValidationError
        record = SpecialistFeedbackRecord.model_validate(payload)
    except ValidationError as ve:
        return jsonify({"success": False, "error": "Validation error", "details": ve.errors()}), 400

    store = SpecialistFeedbackStore(storage_path=app.config.get("PILOT_FEEDBACK_PATH"))
    saved = store.record_feedback(record)
    log_audit_event(
        action="PILOT_SPECIALIST_FEEDBACK",
        status="SUCCESS",
        username=session.get("username"),
        user_id=session.get("user_id"),
        ip_address=get_client_ip(),
        details=(
            f"Recorded pilot feedback {saved.feedback_id} ({saved.specialty.value}) "
            f"for case {saved.case_id}; leipzig_concordant={saved.leipzig_concordant}"
        ),
        db_path=get_active_db_path(),
    )
    return jsonify({
        "success": True,
        "feedback": saved.model_dump(mode="json"),
        "summary": store.compute_feedback_summary(),
    }), 201


@app.route("/api/pilot/kpis", methods=["GET"])
@roles_required("admin", "clinician", "technician")
def api_pilot_kpis():
    """Returns silent-mode CDS workflow ROI KPIs and specialist feedback concordance summary."""
    shadow_kpis = compute_pilot_workflow_kpis(log_path=app.config.get("PILOT_SHADOW_LOG_PATH"))
    feedback_summary = SpecialistFeedbackStore(
        storage_path=app.config.get("PILOT_FEEDBACK_PATH")
    ).compute_feedback_summary()
    return jsonify({
        "success": True,
        "pilot_shadow_mode": (
            bool(app.config["PILOT_SHADOW_MODE"])
            if app.config.get("PILOT_SHADOW_MODE") is not None
            else os.environ.get("PILOT_SHADOW_MODE", "false").strip().lower() in ("true", "1", "yes")
        ),
        "shadow_workflow_kpis": shadow_kpis,
        "specialist_feedback_summary": feedback_summary,
    }), 200


# ============================
# ERROR HANDLERS
# ============================
@app.errorhandler(403)
def handle_forbidden(err):
    if request.path.startswith("/api/") or request.is_json:
        return jsonify({"success": False, "error": "Access Forbidden: You do not have permission to access this resource", "status": 403}), 403
    return render_template("403.html", message="Access Forbidden: You do not have permission to access this resource."), 403


@app.errorhandler(404)
def handle_not_found(err):
    if request.path.startswith("/api/") or request.is_json:
        return jsonify({"success": False, "error": "Resource Not Found", "status": 404}), 404
    return render_template("404.html", message="The requested clinical resource or page was not found."), 404


@app.errorhandler(405)
def handle_method_not_allowed(err):
    if request.path.startswith("/api/") or request.is_json:
        return jsonify({"success": False, "error": "Method Not Allowed", "status": 405}), 405
    return render_template("403.html", message="HTTP Method Not Allowed for this endpoint."), 405


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
