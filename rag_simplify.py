"""
rag_simplify.py

Isolated LLM simplification helper and Flask Blueprint (/api/rag/simplify)
for both the Report Chatbot and Document Analyzer RAG chatbots.
Does not touch main RAG query endpoints, vector retrieval, or session state.
"""

import logging
import os
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

from flask import Blueprint, jsonify, request

from auth_middleware import roles_required
from document_analyzer.rag_service import normalize_clinical_symbols

logger = logging.getLogger("wilson_rag_simplify")

simplify_bp = Blueprint("rag_simplify", __name__)

SIMPLIFY_SYSTEM_PROMPT = (
    "Rewrite the following answer in shorter, simpler, plain language so it is easy to understand quickly. "
    "Keep the exact same meaning, facts, and numbers. "
    "Do NOT introduce any new information, external medical advice, or assumptions not present in the original text. "
    "Do NOT omit critical clinical caveats, contraindications, or numerical values. "
    "Preserve all inline page or source citations (such as [Page 6] or [filename, p. 6]) on every simplified sentence or bullet derived from that source. "
    "Use plain Unicode symbols (such as ≥, ≤, ±, ≈, ×, μ) and NEVER use LaTeX or $...$ math delimiters. "
    "Use short sentences or bullet points."
)


class ResponseSimplifierService:
    """Stateless, strictly grounded clinical response simplifier."""

    def __init__(self):
        self._lock = threading.Lock()
        self._initialized = False
        self._gemini_client = None
        self._gemini_model = os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest")
        self._openai_llm = None

    def _init_llm(self) -> None:
        with self._lock:
            if self._initialized:
                return
            self._initialized = True
            try:
                from dotenv import load_dotenv

                load_dotenv()
            except ImportError:
                pass

            gemini_key = (
                os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
            ).strip()
            if gemini_key:
                try:
                    from google import genai

                    self._gemini_model = os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest")
                    self._gemini_client = genai.Client(api_key=gemini_key)
                except Exception as exc:
                    logger.warning("Gemini init failed in ResponseSimplifierService: %s", exc)

            openai_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
            if openai_key:
                try:
                    from langchain_openai import ChatOpenAI

                    self._openai_llm = ChatOpenAI(
                        model="gpt-4o-mini", api_key=openai_key, temperature=0.0
                    )
                except Exception as exc:
                    logger.warning("OpenAI init failed in ResponseSimplifierService: %s", exc)

    @staticmethod
    def _deterministic_simplify(original_answer: str) -> str:
        """
        Offline fallback that shortens/formats the original text into concise bullet points
        while preserving clinical numbers, section nesting, and inline page citations.
        """
        text = normalize_clinical_symbols((original_answer or "").strip())
        if not text:
            return ""

        citation_tag_re = re.compile(r"(\[(?:Page\s+\d+|[^\]]*?p\.\s*\d+)[^\]]*\])", re.IGNORECASE)
        lines = [ln.rstrip() for ln in re.split(r"\n+", text) if ln.strip()]
        bullets: List[str] = []
        seen = set()

        for raw_ln in lines:
            leading_spaces = len(raw_ln) - len(raw_ln.lstrip(" "))
            indent_prefix = "  " if leading_spaces >= 2 else ""
            cleaned_ln = re.sub(r"^[-•*]\s*", "", raw_ln.strip())
            if not cleaned_ln:
                continue

            # Keep section headings (e.g. **Diagnosis:**) intact on their own line
            if cleaned_ln.endswith(":") and len(cleaned_ln) <= 80:
                norm = cleaned_ln.lower()
                if norm not in seen:
                    seen.add(norm)
                    bullets.append(f"{indent_prefix}- {cleaned_ln}")
                continue

            # Capture trailing citation on the line so split sentences keep provenance
            trailing_cit_match = re.search(
                r"\s*(\[(?:Page\s+\d+|[^\]]*?p\.\s*\d+)[^\]]*\])\.?\s*$",
                cleaned_ln,
                flags=re.IGNORECASE,
            )
            line_citation = trailing_cit_match.group(1) if trailing_cit_match else ""

            parts = re.split(r"(?<!\d)(?<=[.!?])\s+(?=[A-Z0-9\[(])", cleaned_ln)
            for p in parts:
                p_clean = p.strip()
                if not p_clean:
                    continue
                if line_citation and not citation_tag_re.search(p_clean):
                    if p_clean.endswith("."):
                        p_clean = f"{p_clean[:-1]} {line_citation}."
                    else:
                        p_clean = f"{p_clean} {line_citation}"
                norm = p_clean.lower()
                if norm in seen:
                    continue
                seen.add(norm)
                bullets.append(f"{indent_prefix}- {p_clean}")
                if len(bullets) >= 12:
                    break
            if len(bullets) >= 12:
                break

        return "\n".join(bullets) if bullets else text

    def simplify(
        self,
        original_answer: str,
        context_chunks: Optional[List[Any]] = None,
    ) -> Tuple[str, str]:
        """
        Simplifies `original_answer` strictly using only facts present in `original_answer`
        (and optional retrieved `context_chunks`). Returns (simplified_text, engine).
        """
        clean_answer = (original_answer or "").strip()
        if not clean_answer:
            raise ValueError("Original answer text is required to simplify.")

        # Cap overly large payloads safely
        clean_answer = clean_answer[:8000]

        context_section = ""
        if context_chunks and isinstance(context_chunks, list):
            formatted_chunks: List[str] = []
            for idx, item in enumerate(context_chunks[:5], start=1):
                if isinstance(item, dict):
                    snippet = str(item.get("snippet") or item.get("text") or "").strip()
                else:
                    snippet = str(item or "").strip()
                if snippet:
                    formatted_chunks.append(f"[Excerpt {idx}] {snippet[:600]}")
            if formatted_chunks:
                context_section = (
                    "\n\nRETRIEVED SOURCE EXCERPTS (FOR FACTUAL CONSISTENCY CHECK ONLY):\n"
                    + "\n".join(formatted_chunks)
                )

        user_prompt = (
            f"{SIMPLIFY_SYSTEM_PROMPT}\n\n"
            f"ORIGINAL ANSWER TO SIMPLIFY:\n{clean_answer}"
            f"{context_section}\n\n"
            "SIMPLIFIED VERSION:"
        )

        self._init_llm()

        if self._gemini_client is not None:
            try:
                from google.genai import types

                cfg = types.GenerateContentConfig(
                    system_instruction=SIMPLIFY_SYSTEM_PROMPT,
                    max_output_tokens=900,
                    temperature=0.1,
                )
                resp = self._gemini_client.models.generate_content(
                    model=self._gemini_model,
                    contents=user_prompt,
                    config=cfg,
                )
                simplified = (getattr(resp, "text", None) or "").strip()
                if simplified:
                    return normalize_clinical_symbols(simplified), f"gemini:{self._gemini_model}"
            except Exception as exc:
                logger.warning("Gemini simplification failed: %s", exc)

        if self._openai_llm is not None:
            try:
                from langchain_core.messages import HumanMessage, SystemMessage

                resp = self._openai_llm.invoke([
                    SystemMessage(content=SIMPLIFY_SYSTEM_PROMPT),
                    HumanMessage(content=user_prompt),
                ])
                simplified = (getattr(resp, "content", None) or str(resp) or "").strip()
                if simplified:
                    return normalize_clinical_symbols(simplified), "openai:gpt-4o-mini"
            except Exception as exc:
                logger.warning("OpenAI simplification failed: %s", exc)

        return self._deterministic_simplify(clean_answer), "extractive_simplify"


_simplifier_service = ResponseSimplifierService()


def get_simplifier_service() -> ResponseSimplifierService:
    return _simplifier_service


@simplify_bp.route("/api/rag/simplify", methods=["POST"])
@roles_required("admin", "clinician")
def api_rag_simplify():
    """
    Isolated endpoint to rewrite a retrieved RAG response in shorter, simpler plain language
    without introducing external facts, assumptions, or modifying session state.
    """
    data: Dict[str, Any] = request.get_json(silent=True) or {}
    original_answer = (
        data.get("original_answer")
        or data.get("answer")
        or data.get("text")
        or ""
    ).strip()
    context_chunks = data.get("context_chunks")

    if not original_answer:
        return jsonify({
            "success": False,
            "error": "No response text provided to simplify.",
        }), 400

    try:
        simplified_text, engine = get_simplifier_service().simplify(
            original_answer=original_answer,
            context_chunks=context_chunks if isinstance(context_chunks, list) else None,
        )
        return jsonify({
            "success": True,
            "simplified_text": simplified_text,
            "engine": engine,
        })
    except ValueError as val_err:
        return jsonify({"success": False, "error": str(val_err)}), 400
    except Exception as exc:
        logger.exception("RAG simplify endpoint error: %s", exc)
        return jsonify({
            "success": False,
            "error": "Failed to simplify response.",
        }), 500
