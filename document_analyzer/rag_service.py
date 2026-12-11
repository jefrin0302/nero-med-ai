"""
document_analyzer/rag_service.py

Isolated RAG pipeline for the Document Analyzer feature.
Handles:
1. Text extraction from uploaded PDF, DOCX, and TXT clinical documents.
2. Overlapping sentence/paragraph-aware chunking with page provenance.
3. Dense vector embedding generation and isolated per-session/per-document vector storage.
4. Strict context-only retrieval and LLM question answering (no external knowledge leakage).
"""

import io
import json
import logging
import os
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("wilson_doc_analyzer")

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 160
DEFAULT_TOP_K = 6

DEFAULT_STORE_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "document_analyzer_store",
)

STRICT_SYSTEM_PROMPT = """You are a precise clinical Document Analyzer assistant for physicians.
Your task is to answer questions strictly and exclusively based on the PROVIDED DOCUMENT EXCERPTS below.

CRITICAL RULES:
1. Answer ONLY using facts, numbers, diagnoses, medications, dates, and statements explicitly present in the provided document excerpts.
2. Do NOT use outside medical knowledge, general clinical guidelines, or assumptions to infer or extrapolate information that is not written in the document.
3. If the provided document excerpts do not contain the information needed to answer the question (or only partially mention unrelated details), clearly state:
   "The uploaded document does not contain enough information to answer this question."
   Never guess, fabricate, or fill in gaps.
4. Cite page references (e.g., [Page 1]) when quoting or summarizing findings from the excerpts.
5. Keep the response concise, structured, and clinically clear."""


def _sanitize_id(value: str) -> str:
    """Restricts identifiers to safe filesystem characters."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", str(value or ""))
    if not cleaned:
        raise ValueError("Invalid identifier.")
    return cleaned


def _clean_text(raw: str) -> str:
    """Normalizes ligatures, smart punctuation, and excessive whitespace while preserving clinical values."""
    if not raw:
        return ""
    text = raw.replace("\ufb01", "fi").replace("\ufb02", "fl")
    text = text.replace("\ufb00", "ff").replace("\ufb03", "ffi").replace("\ufb04", "ffl")
    text = text.replace("\u2010", "-").replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_sentences(text: str) -> List[str]:
    """Splits text into sentences while respecting common abbreviations and decimals."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])", text.strip())
    return [p.strip() for p in parts if p and p.strip()]


def extract_document_pages(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
    """
    Extracts page-tagged plain text from PDF, DOCX, or TXT bytes.
    Raises ValueError on unsupported types, empty files, or unreadable/image-only content.
    """
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("File exceeds maximum allowed size of 50 MB.")

    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file format. Please upload a PDF, DOCX, or TXT file.")

    pages: List[Dict[str, Any]] = []

    if ext == ".pdf":
        try:
            import pypdf

            reader = pypdf.PdfReader(io.BytesIO(file_bytes))
            if getattr(reader, "is_encrypted", False):
                try:
                    decrypt_res = reader.decrypt("")
                    if not decrypt_res:
                        raise ValueError("This PDF is password-protected and cannot be read.")
                except ValueError:
                    raise
                except Exception:
                    raise ValueError("This PDF is encrypted and cannot be read.")

            for idx, page in enumerate(reader.pages):
                raw_text = page.extract_text() or ""
                cleaned = _clean_text(raw_text)
                if cleaned:
                    pages.append({"page": idx + 1, "text": cleaned})
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Unable to parse PDF document: {exc}") from exc

        if not pages:
            raise ValueError(
                "No extractable text was found in this PDF. Scanned image-only PDFs are not supported without OCR."
            )
        return pages

    if ext == ".docx":
        try:
            import docx

            doc = docx.Document(io.BytesIO(file_bytes))
            blocks: List[str] = []
            for p in doc.paragraphs:
                t = _clean_text(p.text)
                if t:
                    blocks.append(t)
            for table in doc.tables:
                for row in table.rows:
                    row_cells = [_clean_text(cell.text) for cell in row.cells]
                    row_cells = [c for c in row_cells if c]
                    if row_cells:
                        blocks.append(" | ".join(row_cells))
            full_text = _clean_text("\n\n".join(blocks))
        except Exception as exc:
            raise ValueError(f"Unable to parse DOCX document: {exc}") from exc

        if not full_text:
            raise ValueError("The uploaded DOCX document contains no readable text.")
        return [{"page": 1, "text": full_text}]

    # .txt
    decoded = ""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = file_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if not decoded:
        decoded = file_bytes.decode("utf-8", errors="replace")

    cleaned_txt = _clean_text(decoded)
    if not cleaned_txt:
        raise ValueError("The uploaded TXT file contains no readable text.")
    return [{"page": 1, "text": cleaned_txt}]


def chunk_document_pages(
    pages: List[Dict[str, Any]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """
    Splits extracted pages into overlapping chunks while preserving page provenance.
    """
    chunks: List[Dict[str, Any]] = []
    chunk_idx = 1

    for page_entry in pages:
        page_num = int(page_entry.get("page", 1))
        page_text = (page_entry.get("text") or "").strip()
        if not page_text:
            continue

        paragraphs = [p.strip() for p in page_text.split("\n\n") if p.strip()]
        if not paragraphs:
            paragraphs = [page_text]

        atomic_units: List[str] = []
        for para in paragraphs:
            if len(para) <= chunk_size:
                atomic_units.append(para)
                continue
            for sent in _split_sentences(para):
                if len(sent) <= chunk_size:
                    atomic_units.append(sent)
                else:
                    # Hard wrap long run-on lines on word boundaries
                    words = sent.split()
                    buf: List[str] = []
                    buf_len = 0
                    for w in words:
                        if len(w) > chunk_size:
                            if buf:
                                atomic_units.append(" ".join(buf))
                                buf, buf_len = [], 0
                            for start in range(0, len(w), chunk_size):
                                atomic_units.append(w[start : start + chunk_size])
                        elif buf_len + len(w) + 1 > chunk_size and buf:
                            atomic_units.append(" ".join(buf))
                            buf = [w]
                            buf_len = len(w)
                        else:
                            buf.append(w)
                            buf_len += len(w) + (1 if len(buf) > 1 else 0)
                    if buf:
                        atomic_units.append(" ".join(buf))

        current_units: List[str] = []
        current_len = 0

        for unit in atomic_units:
            unit_len = len(unit)
            if current_units and (current_len + unit_len + 1 > chunk_size):
                chunk_text = " ".join(current_units).strip()
                if chunk_text:
                    chunks.append({
                        "chunk_index": chunk_idx,
                        "page": page_num,
                        "text": chunk_text,
                        "char_count": len(chunk_text),
                    })
                    chunk_idx += 1

                    overlap_text = ""
                    if overlap > 0 and len(chunk_text) > overlap:
                        tail = chunk_text[-overlap:]
                        if " " in tail:
                            tail = tail.split(" ", 1)[1]
                        overlap_text = tail.strip()

                    if overlap_text:
                        current_units = [overlap_text, unit]
                        current_len = len(overlap_text) + 1 + unit_len
                    else:
                        current_units = [unit]
                        current_len = unit_len
                else:
                    current_units = [unit]
                    current_len = unit_len
            else:
                current_units.append(unit)
                current_len += unit_len + (1 if len(current_units) > 1 else 0)

        if current_units:
            trailing_text = " ".join(current_units).strip()
            if trailing_text:
                chunks.append({
                    "chunk_index": chunk_idx,
                    "page": page_num,
                    "text": trailing_text,
                    "char_count": len(trailing_text),
                })
                chunk_idx += 1

    return chunks


class DocumentAnalyzerService:
    """
    Isolated RAG service managing per-session/per-document vector stores and strict Q&A.
    """

    def __init__(self, store_root: Optional[str] = None):
        self.store_root = store_root or DEFAULT_STORE_ROOT
        os.makedirs(self.store_root, exist_ok=True)
        self._embed_lock = threading.Lock()
        self._embed_model = None
        self._llm_lock = threading.Lock()
        self._gemini_client = None
        self._gemini_model = os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest")
        self._openai_llm = None
        self._llm_initialized = False

    def _get_embedding_model(self):
        with self._embed_lock:
            if self._embed_model is None:
                try:
                    from sentence_transformers import SentenceTransformer

                    model_name = os.environ.get(
                        "RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
                    )
                    try:
                        self._embed_model = SentenceTransformer(model_name, local_files_only=True)
                    except Exception:
                        self._embed_model = SentenceTransformer(model_name)
                    logger.info("DocumentAnalyzer embedding model loaded: %s", model_name)
                except Exception as exc:
                    logger.warning("SentenceTransformer unavailable, using hash fallback: %s", exc)
                    self._embed_model = False
        return self._embed_model if self._embed_model is not False else None

    @staticmethod
    def _fallback_embed_texts(texts: List[str], dim: int = 384) -> np.ndarray:
        """Deterministic L2-normalized character/word hash embedding fallback."""
        import hashlib

        mat = np.zeros((len(texts), dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"\b\w+\b", (text or "").lower())
            for tok in tokens:
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "little") % dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                mat[row_idx, bucket] += sign
            norm = float(np.linalg.norm(mat[row_idx]))
            if norm > 0:
                mat[row_idx] /= norm
        return mat

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Generates L2-normalized dense embeddings for a list of strings."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        model = self._get_embedding_model()
        if model is not None:
            embs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(embs, dtype=np.float32)
        return self._fallback_embed_texts(texts)

    def _init_llm(self) -> None:
        with self._llm_lock:
            if self._llm_initialized:
                return
            self._llm_initialized = True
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
                    logger.warning("Gemini client init failed for DocumentAnalyzer: %s", exc)

            openai_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
            if openai_key:
                try:
                    from langchain_openai import ChatOpenAI

                    self._openai_llm = ChatOpenAI(
                        model="gpt-4o-mini", api_key=openai_key, temperature=0.1
                    )
                except Exception as exc:
                    logger.warning("OpenAI client init failed for DocumentAnalyzer: %s", exc)

    def _scope_dir(self, scope_id: str) -> str:
        return os.path.join(self.store_root, _sanitize_id(scope_id))

    def _doc_dir(self, scope_id: str, document_id: str) -> str:
        return os.path.join(self._scope_dir(scope_id), _sanitize_id(document_id))

    def clear_scope(self, scope_id: str) -> None:
        """Deletes all isolated vector collections belonging to the given session scope."""
        scope_path = self._scope_dir(scope_id)
        if os.path.exists(scope_path):
            shutil.rmtree(scope_path, ignore_errors=True)

    def index_document(
        self,
        scope_id: str,
        user_id: int,
        filename: str,
        file_bytes: bytes,
    ) -> Dict[str, Any]:
        """
        Extracts text, chunks with overlap, embeds, and stores in an isolated vector collection.
        Clears any previous document in the same session scope so collections stay strictly scoped.
        """
        pages = extract_document_pages(file_bytes, filename)
        chunks = chunk_document_pages(pages)
        if not chunks:
            raise ValueError("Could not extract any searchable chunks from the uploaded document.")

        texts = [c["text"] for c in chunks]
        embeddings = self.embed_texts(texts)

        # Replace previous document in this session scope
        self.clear_scope(scope_id)

        document_id = uuid.uuid4().hex
        doc_path = self._doc_dir(scope_id, document_id)
        os.makedirs(doc_path, exist_ok=True)

        total_chars = sum(c["char_count"] for c in chunks)
        meta = {
            "document_id": document_id,
            "scope_id": _sanitize_id(scope_id),
            "user_id": int(user_id),
            "filename": filename,
            "file_ext": os.path.splitext(filename)[1].lower(),
            "file_size_bytes": len(file_bytes),
            "total_pages": len(pages),
            "chunk_count": len(chunks),
            "char_count": total_chars,
            "status": "ready",
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
        }

        with open(os.path.join(doc_path, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        with open(os.path.join(doc_path, "chunks.json"), "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False)
        np.save(os.path.join(doc_path, "embeddings.npy"), embeddings)
        with open(os.path.join(doc_path, "chat_history.json"), "w", encoding="utf-8") as f:
            json.dump([], f)

        return meta

    def get_document_state(
        self, scope_id: str, document_id: Optional[str], user_id: int
    ) -> Optional[Dict[str, Any]]:
        """Loads active document metadata and chat history if owned by this user and scope."""
        if not document_id:
            return None
        try:
            doc_path = self._doc_dir(scope_id, document_id)
        except ValueError:
            return None

        meta_path = os.path.join(doc_path, "meta.json")
        if not os.path.exists(meta_path):
            return None

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        if int(meta.get("user_id", -1)) != int(user_id):
            return None

        history_path = os.path.join(doc_path, "chat_history.json")
        history: List[Dict[str, Any]] = []
        if os.path.exists(history_path):
            try:
                with open(history_path, "r", encoding="utf-8") as f:
                    history = json.load(f) or []
            except Exception:
                history = []

        return {"document": meta, "history": history}

    def _load_collection(
        self, scope_id: str, document_id: str, user_id: int
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], np.ndarray]:
        doc_path = self._doc_dir(scope_id, document_id)
        meta_path = os.path.join(doc_path, "meta.json")
        chunks_path = os.path.join(doc_path, "chunks.json")
        emb_path = os.path.join(doc_path, "embeddings.npy")

        if not (os.path.exists(meta_path) and os.path.exists(chunks_path) and os.path.exists(emb_path)):
            raise FileNotFoundError("No active document found for this session. Please upload a document first.")

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        if int(meta.get("user_id", -1)) != int(user_id):
            raise PermissionError("Document does not belong to the authenticated user.")

        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)

        embeddings = np.load(emb_path)
        return meta, chunks, embeddings

    @staticmethod
    def _keyword_overlap_score(query: str, chunk_text: str) -> float:
        stop = {
            "the", "is", "are", "was", "were", "what", "which", "who", "when", "where",
            "why", "how", "this", "that", "these", "those", "with", "from", "into",
            "for", "and", "or", "not", "does", "did", "can", "could", "would", "should",
            "about", "document", "letter", "note", "file", "page", "please", "tell",
            "patient", "patients", "clinical", "medical", "report", "results",
            "mention", "mentioned", "stated", "have", "has", "had",
        }
        q_tokens = {
            t for t in re.findall(r"\b\w+\b", (query or "").lower())
            if len(t) > 2 and t not in stop
        }
        if not q_tokens:
            return 0.0
        c_tokens = set(re.findall(r"\b\w+\b", (chunk_text or "").lower()))
        matches = len(q_tokens.intersection(c_tokens))
        return matches / len(q_tokens)

    def retrieve_relevant_chunks(
        self,
        scope_id: str,
        document_id: str,
        user_id: int,
        query: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Retrieves the top relevant chunks strictly from the isolated document collection."""
        meta, chunks, embeddings = self._load_collection(scope_id, document_id, user_id)
        if not chunks or len(embeddings) == 0:
            return meta, []

        q_emb = self.embed_texts([query])[0]
        # Handle dimension mismatch gracefully if embedding model changed between runs
        if embeddings.shape[1] != q_emb.shape[0]:
            embeddings = self.embed_texts([c["text"] for c in chunks])
            np.save(os.path.join(self._doc_dir(scope_id, document_id), "embeddings.npy"), embeddings)

        cosine_sims = np.dot(embeddings, q_emb)

        scored: List[Tuple[float, float, int]] = []
        for idx, chunk in enumerate(chunks):
            cos_sim = float(cosine_sims[idx])
            kw_score = self._keyword_overlap_score(query, chunk["text"])
            combined = (0.85 * cos_sim) + (0.15 * kw_score)
            scored.append((combined, cos_sim, idx))

        # For summary-like questions on compact documents, give broad coverage
        summary_hints = ("summary", "summarize", "overview", "main points", "key findings", "about")
        effective_k = min(len(chunks), 8 if any(h in query.lower() for h in summary_hints) else top_k)

        scored.sort(key=lambda item: item[0], reverse=True)
        top_items = scored[:effective_k]

        results: List[Dict[str, Any]] = []
        for combined, cos_sim, idx in top_items:
            chunk = chunks[idx]
            results.append({
                "chunk_index": chunk["chunk_index"],
                "page": chunk["page"],
                "text": chunk["text"],
                "similarity": round(cos_sim, 4),
                "score": round(combined, 4),
            })
        return meta, results

    def _generate_answer_with_llm(
        self,
        filename: str,
        question: str,
        retrieved_chunks: List[Dict[str, Any]],
        recent_history: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[str, str]:
        """
        Sends retrieved document excerpts and user question to the LLM with strict grounding rules.
        Returns (answer_text, engine_name).
        """
        if not retrieved_chunks:
            return (
                "The uploaded document does not contain enough information to answer this question.",
                "grounded_guard",
            )

        context_blocks = []
        for item in retrieved_chunks:
            context_blocks.append(
                f"[Excerpt {item['chunk_index']} | Page {item['page']}]\n{item['text']}"
            )
        context_str = "\n\n---\n\n".join(context_blocks)

        history_str = ""
        if recent_history:
            turns = []
            for msg in recent_history[-4:]:
                role_label = "Clinician" if msg.get("role") == "user" else "Assistant"
                turns.append(f"{role_label}: {str(msg.get('content', ''))[:400]}")
            if turns:
                history_str = "RECENT CONVERSATION:\n" + "\n".join(turns) + "\n\n"

        user_prompt = (
            f"UPLOADED DOCUMENT: {filename}\n\n"
            f"PROVIDED DOCUMENT EXCERPTS:\n{context_str}\n\n"
            f"{history_str}"
            f"QUESTION:\n{question}\n\n"
            "Remember: Answer ONLY from the PROVIDED DOCUMENT EXCERPTS above. "
            "If the answer is not in the excerpts, explicitly say so without guessing."
        )

        self._init_llm()

        if self._gemini_client is not None:
            try:
                from google.genai import types

                cfg = types.GenerateContentConfig(
                    system_instruction=STRICT_SYSTEM_PROMPT,
                    max_output_tokens=1024,
                    temperature=0.1,
                )
                resp = self._gemini_client.models.generate_content(
                    model=self._gemini_model,
                    contents=user_prompt,
                    config=cfg,
                )
                text = (getattr(resp, "text", None) or "").strip()
                if text:
                    return text, f"gemini:{self._gemini_model}"
            except Exception as exc:
                logger.warning("Gemini generation failed in DocumentAnalyzer: %s", exc)

        if self._openai_llm is not None:
            try:
                from langchain_core.messages import HumanMessage, SystemMessage

                resp = self._openai_llm.invoke([
                    SystemMessage(content=STRICT_SYSTEM_PROMPT),
                    HumanMessage(content=user_prompt),
                ])
                text = (getattr(resp, "content", None) or str(resp) or "").strip()
                if text:
                    return text, "openai:gpt-4o-mini"
            except Exception as exc:
                logger.warning("OpenAI generation failed in DocumentAnalyzer: %s", exc)

        # Deterministic extractive fallback when external LLM API is unavailable/offline
        best = retrieved_chunks[0]
        kw_score = self._keyword_overlap_score(question, best["text"])
        if best["similarity"] < 0.25 and kw_score == 0.0:
            return (
                "The uploaded document does not appear to contain information matching this question.",
                "extractive_fallback",
            )

        bullets = []
        for item in retrieved_chunks[:3]:
            snippet = item["text"]
            if len(snippet) > 360:
                snippet = snippet[:357].rsplit(" ", 1)[0] + "..."
            bullets.append(f"- **[Page {item['page']}, Chunk #{item['chunk_index']}]** {snippet}")
        fallback_reply = (
            "Live LLM synthesis is currently unavailable; here are the most relevant excerpts "
            "found directly in the uploaded document:\n\n" + "\n\n".join(bullets)
        )
        return fallback_reply, "extractive_fallback"

    def ask_document(
        self,
        scope_id: str,
        document_id: str,
        user_id: int,
        question: str,
    ) -> Dict[str, Any]:
        """
        Executes isolated retrieval + context-only Q&A and saves the turn to session history.
        """
        clean_question = (question or "").strip()
        if not clean_question:
            raise ValueError("Please enter a question.")

        doc_path = self._doc_dir(scope_id, document_id)
        history_path = os.path.join(doc_path, "chat_history.json")
        existing_history: List[Dict[str, Any]] = []
        if os.path.exists(history_path):
            try:
                with open(history_path, "r", encoding="utf-8") as f:
                    existing_history = json.load(f) or []
            except Exception:
                existing_history = []

        meta, retrieved = self.retrieve_relevant_chunks(
            scope_id=scope_id,
            document_id=document_id,
            user_id=user_id,
            query=clean_question,
        )

        answer, engine = self._generate_answer_with_llm(
            filename=meta["filename"],
            question=clean_question,
            retrieved_chunks=retrieved,
            recent_history=existing_history,
        )

        sources = [
            {
                "chunk_index": c["chunk_index"],
                "page": c["page"],
                "similarity": c["similarity"],
                "snippet": (c["text"][:260] + "...") if len(c["text"]) > 260 else c["text"],
            }
            for c in retrieved[:4]
        ]

        now_iso = datetime.now(timezone.utc).isoformat()
        existing_history.append({
            "role": "user",
            "content": clean_question,
            "timestamp": now_iso,
        })
        existing_history.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "engine": engine,
            "timestamp": now_iso,
        })

        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(existing_history, f, ensure_ascii=False, indent=2)

        return {
            "answer": answer,
            "sources": sources,
            "engine": engine,
            "document_id": document_id,
            "filename": meta["filename"],
        }


# Shared service instance used by routes (can be overridden in tests via app.config)
_default_service = DocumentAnalyzerService()


def get_analyzer_service(app_config: Optional[Dict[str, Any]] = None) -> DocumentAnalyzerService:
    """Returns configured DocumentAnalyzerService instance (supports isolated test store paths)."""
    if app_config and app_config.get("DOC_ANALYZER_STORE_ROOT"):
        custom_root = app_config["DOC_ANALYZER_STORE_ROOT"]
        if app_config.get("_DOC_ANALYZER_SERVICE") is None or app_config["_DOC_ANALYZER_SERVICE"].store_root != custom_root:
            app_config["_DOC_ANALYZER_SERVICE"] = DocumentAnalyzerService(store_root=custom_root)
        return app_config["_DOC_ANALYZER_SERVICE"]
    return _default_service
