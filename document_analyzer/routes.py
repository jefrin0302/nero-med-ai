"""
document_analyzer/routes.py

Modular Flask Blueprint for the Document Analyzer feature.
Restricted strictly to Clinician ('clinician') and Chief Doctor ('admin') roles.
"""

import logging
import uuid
from flask import Blueprint, current_app, jsonify, render_template, request, session
from werkzeug.utils import secure_filename

from auth_middleware import get_client_ip, roles_required
from database import log_audit_event
from .rag_service import get_analyzer_service

logger = logging.getLogger("wilson_doc_analyzer")

document_analyzer_bp = Blueprint("document_analyzer", __name__)


def _get_or_create_scope_id() -> str:
    """Ensures every authenticated session has an isolated Document Analyzer scope ID."""
    scope_id = session.get("doc_analyzer_sid")
    if not scope_id:
        scope_id = uuid.uuid4().hex
        session["doc_analyzer_sid"] = scope_id
    return scope_id


@document_analyzer_bp.route("/document-analyzer", methods=["GET"])
@roles_required("admin", "clinician")
def document_analyzer_page():
    """Renders the dedicated Document Analyzer Q&A workspace."""
    _get_or_create_scope_id()
    return render_template("document_analyzer.html")


@document_analyzer_bp.route("/api/document-analyzer/status", methods=["GET"])
@roles_required("admin", "clinician")
def document_analyzer_status():
    """Returns the currently active document and chat history for the caller's session."""
    scope_id = _get_or_create_scope_id()
    user_id = session.get("user_id")
    active_doc_id = session.get("doc_analyzer_active_doc_id")
    service = get_analyzer_service(current_app.config)

    state = service.get_document_state(scope_id, active_doc_id, user_id)
    if not state:
        session.pop("doc_analyzer_active_doc_id", None)
        return jsonify({"success": True, "has_document": False, "document": None, "history": []})

    return jsonify({
        "success": True,
        "has_document": True,
        "document": state["document"],
        "history": state["history"],
    })


@document_analyzer_bp.route("/api/document-analyzer/upload", methods=["POST"])
@roles_required("admin", "clinician")
def document_analyzer_upload():
    """
    Uploads a PDF, DOCX, or TXT document, extracts text, splits into overlapping chunks,
    and indexes embeddings into an isolated per-session vector store.
    """
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file was provided."}), 400

    uploaded_file = request.files["file"]
    raw_name = uploaded_file.filename or ""
    safe_name = secure_filename(raw_name) or raw_name.strip()
    if not safe_name:
        return jsonify({"success": False, "error": "Please select a valid document file."}), 400

    file_bytes = uploaded_file.read()
    scope_id = _get_or_create_scope_id()
    user_id = session.get("user_id")
    username = session.get("username")
    db_path = current_app.config.get("DB_PATH")
    service = get_analyzer_service(current_app.config)

    try:
        meta = service.index_document(
            scope_id=scope_id,
            user_id=user_id,
            filename=safe_name,
            file_bytes=file_bytes,
        )
        session["doc_analyzer_active_doc_id"] = meta["document_id"]

        log_audit_event(
            action="DOCUMENT_ANALYZER_UPLOAD",
            status="SUCCESS",
            username=username,
            user_id=user_id,
            ip_address=get_client_ip(),
            details=f"Indexed '{safe_name}' ({meta['chunk_count']} chunks, {meta['total_pages']} pages) in isolated scope",
            db_path=db_path,
        )

        return jsonify({"success": True, "document": meta})
    except ValueError as val_err:
        return jsonify({"success": False, "error": str(val_err)}), 400
    except Exception as exc:
        logger.exception("Document Analyzer upload failed: %s", exc)
        return jsonify({"success": False, "error": "Failed to process and index the uploaded document."}), 500


@document_analyzer_bp.route("/api/document-analyzer/chat", methods=["POST"])
@roles_required("admin", "clinician")
def document_analyzer_chat():
    """
    Answers a user question strictly from the uploaded document in the current session's isolated store.
    """
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or data.get("message") or "").strip()
    requested_doc_id = (data.get("document_id") or "").strip()
    client_history = data.get("chat_history")
    active_doc_id = session.get("doc_analyzer_active_doc_id")

    if not active_doc_id:
        return jsonify({
            "success": False,
            "error": "No active document in this session. Please upload a PDF, DOCX, or TXT document first.",
        }), 400

    if requested_doc_id and requested_doc_id != active_doc_id:
        return jsonify({
            "success": False,
            "error": "Requested document is not active or does not belong to your current session.",
        }), 403

    scope_id = _get_or_create_scope_id()
    user_id = session.get("user_id")
    username = session.get("username")
    db_path = current_app.config.get("DB_PATH")
    service = get_analyzer_service(current_app.config)

    try:
        result = service.ask_document(
            scope_id=scope_id,
            document_id=active_doc_id,
            user_id=user_id,
            question=question,
            client_history=client_history if isinstance(client_history, list) else None,
        )
        log_audit_event(
            action="DOCUMENT_ANALYZER_QUERY",
            status="SUCCESS",
            username=username,
            user_id=user_id,
            ip_address=get_client_ip(),
            details=f"Answered query against document {active_doc_id} ({result['filename']}) via {result['engine']}",
            db_path=db_path,
        )
        return jsonify({"success": True, **result})
    except ValueError as val_err:
        return jsonify({"success": False, "error": str(val_err)}), 400
    except FileNotFoundError as fnf_err:
        session.pop("doc_analyzer_active_doc_id", None)
        return jsonify({"success": False, "error": str(fnf_err)}), 404
    except PermissionError as perm_err:
        return jsonify({"success": False, "error": str(perm_err)}), 403
    except Exception as exc:
        logger.exception("Document Analyzer chat failed: %s", exc)
        return jsonify({"success": False, "error": "Failed to generate an answer from the document."}), 500


@document_analyzer_bp.route("/api/document-analyzer/clear", methods=["POST"])
@roles_required("admin", "clinician")
def document_analyzer_clear():
    """Clears the active document and its isolated vector store for the current session."""
    scope_id = session.get("doc_analyzer_sid")
    if scope_id:
        service = get_analyzer_service(current_app.config)
        service.clear_scope(scope_id)
    session.pop("doc_analyzer_active_doc_id", None)
    return jsonify({"success": True})
