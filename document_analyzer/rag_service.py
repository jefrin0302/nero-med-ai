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
5. Keep the response concise, structured, and clinically clear.
6. Always use plain Unicode symbols (such as ≥, ≤, ±, ≈, ×, μ, °); never use LaTeX or $...$ math delimiters.
7. For follow-up questions or reformatting requests (e.g., listing, simplifying, or elaborating an earlier bullet), use RECENT CONVERSATION to resolve references while keeping every fact and [Page N] citation grounded strictly in the PROVIDED DOCUMENT EXCERPTS and prior verified assistant response."""


_COMPOUND_HYPHEN_PREFIXES = frozenset({
    "non", "anti", "pre", "post", "sub", "multi", "co", "cross",
    "long", "short", "first", "second", "follow", "dose", "high", "low",
})

_LATEX_SYMBOL_PATTERNS = (
    (re.compile(r"\\geq?(?![a-zA-Z])"), "≥"),
    (re.compile(r"\\leq?(?![a-zA-Z])"), "≤"),
    (re.compile(r"\\pm(?![a-zA-Z])"), "±"),
    (re.compile(r"\\approx(?![a-zA-Z])"), "≈"),
    (re.compile(r"\\times(?![a-zA-Z])"), "×"),
    (re.compile(r"\\mu(?![a-zA-Z])"), "μ"),
    (re.compile(r"\\%"), "%"),
)


def normalize_clinical_symbols(text: str) -> str:
    """Converts inline LaTeX math symbols (e.g. $\\ge 4$) into clean Unicode symbols."""
    if not text:
        return ""
    out = str(text)
    # Convert Greek/comparison commands BEFORE unwrapping \text{...} so \mu\text{g} -> μg cleanly
    for pattern, replacement in _LATEX_SYMBOL_PATTERNS:
        out = pattern.sub(replacement, out)
    out = re.sub(r"\\(?:text|mathrm|mathbf)\{([^{}]+)\}", r"\1", out)
    # Replace LaTeX math spacing commands (\ , \,, \;, \:) cleanly
    out = re.sub(r"\\[,;: ]", " ", out)
    # Unwrap inline $...$ spans that contain comparison/math/unit symbols while keeping currency like $50
    out = re.sub(
        r"\$([^$\n]*[≥≤±≈×μ<>%][^$\n]*)\$",
        lambda m: re.sub(r"[ \t]{2,}", " ", m.group(1).strip()),
        out,
    )
    return out


_normalize_clinical_symbols = normalize_clinical_symbols


def _sanitize_id(value: str) -> str:
    """Restricts identifiers to safe filesystem characters."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", str(value or ""))
    if not cleaned:
        raise ValueError("Invalid identifier.")
    return cleaned


def _rejoin_hyphenated_linewrap(match: re.Match) -> str:
    left, right = match.group(1), match.group(2)
    if left.lower() in _COMPOUND_HYPHEN_PREFIXES:
        return f"{left}-{right}"
    return f"{left}{right}"


def _clean_text(raw: str) -> str:
    """Normalizes ligatures, smart punctuation, hyphenated wraps, and excessive whitespace."""
    if not raw:
        return ""
    text = raw.replace("\ufb01", "fi").replace("\ufb02", "fl")
    text = text.replace("\ufb00", "ff").replace("\ufb03", "ffi").replace("\ufb04", "ffl")
    text = text.replace("\u2010", "-").replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Preserve hyphen for capitalized proper compounds (e.g. Kayser-Fleischer) across line wraps
    text = re.sub(r"([A-Za-z]{2,})[ \t]*-[ \t]*\n[ \t]*([A-Z][a-z]+)", r"\1-\2", text)
    # Rejoin broken line-wrap words while preserving hyphen on compound prefixes (follow-up, anti-copper)
    text = re.sub(r"([A-Za-z]{2,})[ \t]*-[ \t]*\n[ \t]*([a-z]{2,})", _rejoin_hyphenated_linewrap, text)
    # Unwrap soft single newlines inside paragraphs while preserving double-newline breaks and list items
    text = re.sub(r"(?<!\n)\n(?![\n•\-*]|\d+[.)]\s)", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _strip_recurring_headers_footers(raw_pages: List[Tuple[int, str]]) -> List[Tuple[int, str]]:
    """Removes repeating top/bottom journal headers and footers across multi-page PDFs."""
    non_empty_pages = []
    for p_num, p_text in raw_pages:
        lines = [ln.strip() for ln in (p_text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")]
        non_blank = [ln for ln in lines if ln]
        if len(non_blank) >= 3:
            non_empty_pages.append((p_num, lines, non_blank))

    if len(non_empty_pages) < 3:
        return raw_pages

    def _norm_line(ln: str) -> str:
        return re.sub(r"\d+", "#", re.sub(r"\s+", " ", ln.strip())).lower()

    edge_counts: Dict[str, int] = {}
    for _, _, non_blank in non_empty_pages:
        edge_lines = [non_blank[0], non_blank[-1]]
        seen_on_page = set()
        for ln in edge_lines:
            if len(ln) <= 120:
                norm = _norm_line(ln)
                if norm and norm not in seen_on_page:
                    seen_on_page.add(norm)
                    edge_counts[norm] = edge_counts.get(norm, 0) + 1

    threshold = max(3, int(len(non_empty_pages) * 0.5))
    recurring = {norm for norm, cnt in edge_counts.items() if cnt >= threshold}
    if not recurring:
        return raw_pages

    cleaned_pages: List[Tuple[int, str]] = []
    for p_num, p_text in raw_pages:
        lines = (p_text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
        non_blank_indices = [idx for idx, ln in enumerate(lines) if ln.strip()]
        if len(non_blank_indices) < 3:
            cleaned_pages.append((p_num, p_text))
            continue
        edge_indices = {non_blank_indices[0], non_blank_indices[-1]}
        kept_lines = [
            ln for idx, ln in enumerate(lines)
            if not (idx in edge_indices and len(ln.strip()) <= 120 and _norm_line(ln) in recurring)
        ]
        cleaned_pages.append((p_num, "\n".join(kept_lines)))
    return cleaned_pages


_PROTECTED_ABBREV_PATTERN = re.compile(
    r"(?<!\bet al\.)(?<!\bFig\.)(?<!\bTab\.)(?<!\bTable\.)(?<!\bDr\.)(?<!\bProf\.)"
    r"(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)(?<!\bNo\.)(?<!\bvs\.)(?<!\be\.g\.)(?<!\bi\.e\.)"
    r"(?<!\bca\.)(?<!\bapprox\.)(?<!\b[A-Z]\.)(?<=[.!?])\s+(?=[A-Z0-9\[(])"
)


def _split_sentences(text: str) -> List[str]:
    """Splits text into sentences while respecting common clinical abbreviations and decimals."""
    parts = _PROTECTED_ABBREV_PATTERN.split(text.strip())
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

            raw_pages = [
                (idx + 1, page.extract_text() or "")
                for idx, page in enumerate(reader.pages)
            ]
            raw_pages = _strip_recurring_headers_footers(raw_pages)
            for page_num, raw_text in raw_pages:
                cleaned = _clean_text(raw_text)
                if cleaned:
                    pages.append({"page": page_num, "text": cleaned})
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

        q_lower = (query or "").lower()
        meta_query = any(t in q_lower for t in ("author", "acknowledg", "conflict of interest", "funding", "reference", "search strategy"))
        boilerplate_re = re.compile(
            r"\b(?:author contributions|acknowledg(?:e)?ments?|conflict of interest|competing interests|clinicaltrials\.gov)\b",
            re.IGNORECASE,
        )

        scored: List[Tuple[float, float, int]] = []
        for idx, chunk in enumerate(chunks):
            cos_sim = float(cosine_sims[idx])
            kw_score = self._keyword_overlap_score(query, chunk["text"])
            combined = (0.85 * cos_sim) + (0.15 * kw_score)
            if not meta_query and boilerplate_re.search(chunk["text"]):
                combined *= 0.55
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

    def _format_history_window(
        self,
        recent_history: Optional[List[Dict[str, Any]]],
        max_turns: int = 6,
        max_total_chars: int = 4500,
    ) -> str:
        """Builds a bounded sliding-window conversation string preserving full recent assistant output."""
        if not recent_history:
            return ""
        valid = [
            m for m in recent_history
            if isinstance(m, dict)
            and m.get("role") in ("user", "assistant")
            and str(m.get("content") or "").strip()
        ]
        if not valid:
            return ""
        window = valid[-max_turns:]
        last_assistant_idx = max(
            (i for i, m in enumerate(window) if m.get("role") == "assistant"),
            default=-1,
        )
        selected_reversed: List[str] = []
        used_chars = 0
        for idx in range(len(window) - 1, -1, -1):
            msg = window[idx]
            role_label = "Clinician" if msg.get("role") == "user" else "Assistant"
            turn_cap = 2200 if idx == last_assistant_idx else 600
            content = str(msg.get("content") or "").strip()[:turn_cap]
            entry = f"{role_label}: {content}"
            if selected_reversed and (used_chars + len(entry) + 1 > max_total_chars):
                break
            if len(entry) > max_total_chars:
                entry = entry[:max_total_chars]
            selected_reversed.append(entry)
            used_chars += len(entry) + 1
        if not selected_reversed:
            return ""
        return "RECENT CONVERSATION:\n" + "\n".join(reversed(selected_reversed)) + "\n\n"

    @staticmethod
    def _sanitize_client_history(client_history: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """Extracts only sanitized user turns from client fallback payloads (never trusting forged assistant turns)."""
        if not isinstance(client_history, list):
            return []
        sanitized: List[Dict[str, Any]] = []
        for item in client_history[-6:]:
            if isinstance(item, dict) and item.get("role") == "user":
                content = str(item.get("content") or "").replace("\n", " ").strip()[:500]
                if content:
                    sanitized.append({"role": "user", "content": content})
        return sanitized[-4:]

    @staticmethod
    def _is_refusal_response(text: str) -> bool:
        """Detects standardized document-missing refusal messages so follow-ups skip past them."""
        t = (text or "").strip().lower()
        if not t:
            return True
        refusal_markers = (
            "the uploaded document does not contain enough information",
            "the uploaded document does not appear to contain information",
            "no active document found",
            "unable to answer your question",
        )
        return any(marker in t for marker in refusal_markers)

    @classmethod
    def _get_last_substantive_assistant(
        cls,
        history: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Returns the most recent non-refusal assistant turn from conversation history."""
        for msg in reversed(history):
            if (
                isinstance(msg, dict)
                and msg.get("role") == "assistant"
                and str(msg.get("content") or "").strip()
                and not cls._is_refusal_response(str(msg.get("content") or ""))
            ):
                return msg
        return None

    @classmethod
    def _classify_followup_intent(
        cls,
        question: str,
        existing_history: List[Dict[str, Any]],
    ) -> Tuple[str, bool]:
        """
        Classifies a turn as ('standalone' | 'transform_prior' | 'referential_followup', is_simplify).
        transform_prior takes priority whenever an action verb targets prior output or style/format
        without introducing a new document/medical topic.
        """
        last_assistant = cls._get_last_substantive_assistant(existing_history)
        if not last_assistant:
            return "standalone", False

        q_clean = re.sub(r"\s+", " ", (question or "").strip())
        q_lower = q_clean.lower()
        words = re.findall(r"\b\w+\b", q_lower)

        # Explicit requests targeting the whole uploaded document remain standalone/retrieval queries
        if re.search(
            r"\b(?:this|the|uploaded)\s+(?:document|pdf|file|paper|article|guideline|report)\b",
            q_lower,
        ):
            return "standalone", False

        is_simplify = bool(
            re.search(
                r"\b(?:simplify|simpler|simple\s+way|in\s+(?:a\s+)?simple(?:\s+way|\s+terms|\s+words)?|"
                r"plain\s+(?:language|english|terms|way)|easy\s+(?:way|terms|to\s+understand)|easier\s+to\s+understand)\b",
                q_lower,
            )
        )
        action_verb = bool(
            re.search(
                r"\b(?:simplify|explain|summarize|summarise|list(?:\s+(?:out|down))?|format|reformat|rewrite|"
                r"condense|extract|give|convert|turn|break\s+down|outline|shorten|make|put)\b",
                q_lower,
            )
        )
        prior_ref = bool(
            re.search(
                r"\b(?:above|previous|prior|last|that|this|it|same|content|answer|response|summary|points|"
                r"what you (?:just )?said|earlier)\b",
                q_lower,
            )
        )
        style_target = bool(
            re.search(
                r"\b(?:simple\s+way|simpler|plain\s+(?:language|english|terms|way)|"
                r"easy\s+(?:way|terms|to\s+understand)|key\s+points?|main\s+points?|"
                r"bullet(?:\s+points?)?|bullets|numbered(?:\s+list)?|short(?:er)?|brief(?:ly)?|"
                r"table|\d+\s+(?:key\s+|main\s+)?points?)\b",
                q_lower,
            )
        )

        # Detect whether the query introduces a new topic/medical entity beyond generic meta/format words
        meta_vocab = {
            "the", "a", "an", "in", "on", "of", "to", "for", "as", "by", "with", "into", "from", "and", "or",
            "me", "my", "you", "your", "please", "can", "could", "would", "just", "said", "only", "using",
            "simplify", "explain", "summarize", "summarise", "list", "out", "down", "format", "reformat",
            "rewrite", "condense", "extract", "give", "convert", "turn", "break", "outline", "shorten", "make", "put",
            "above", "previous", "prior", "last", "that", "this", "it", "same", "content", "answer", "response",
            "summary", "point", "points", "earlier", "what",
            "simple", "simpler", "way", "plain", "language", "english", "terms", "words", "easy", "understand",
            "key", "main", "bullet", "bullets", "numbered", "short", "shorter", "brief", "briefly", "table", "form",
        }
        topic_tokens = [w for w in words if len(w) >= 3 and not w.isdigit() and w not in meta_vocab]

        if action_verb and (prior_ref or (style_target and not topic_tokens)):
            return "transform_prior", is_simplify

        ordinal_ref = bool(
            re.search(
                r"\b(?:first|second|third|fourth|fifth|last|1st|2nd|3rd|4th|5th)\s+(?:point|item|bullet|finding|section|part|one|line)\b",
                q_lower,
            )
        )
        pronoun_ref = bool(
            re.search(r"\b(?:it|its|that|this|those|they|them|above|previous|former|latter)\b", q_lower)
        )
        elaborate_ref = bool(
            re.search(
                r"\b(?:tell me more|explain\s+(?:more|further|that|this|it|in detail)|elaborate|expand on|what about|how about)\b",
                q_lower,
            )
        )
        if ordinal_ref or pronoun_ref or elaborate_ref or len(words) <= 5:
            return "referential_followup", False

        return "standalone", False

    @staticmethod
    def _extract_ordinal_section(assistant_text: str, question: str) -> str:
        """Extracts the Nth top-level section/bullet from a prior assistant response when an ordinal is asked."""
        ordinal_map = {
            "first": 0, "1st": 0,
            "second": 1, "2nd": 1,
            "third": 2, "3rd": 2,
            "fourth": 3, "4th": 3,
            "fifth": 4, "5th": 4,
            "last": -1,
        }
        m = re.search(
            r"\b(first|second|third|fourth|fifth|last|1st|2nd|3rd|4th|5th)\s+(?:point|item|bullet|finding|section|part|one|line)\b",
            (question or "").lower(),
        )
        if not m:
            return ""
        target_idx = ordinal_map.get(m.group(1), 0)

        # Group top-level markdown bullets together with their indented child lines
        sections: List[str] = []
        current: List[str] = []
        for raw_ln in (assistant_text or "").splitlines():
            stripped = raw_ln.strip()
            if not stripped:
                continue
            is_top_bullet = bool(re.match(r"^(?:[-•*]|\d+[.)])\s+", raw_ln))
            if is_top_bullet:
                if current:
                    sections.append(" ".join(current))
                current = [re.sub(r"^(?:[-•*]|\d+[.)])\s+", "", stripped)]
            elif current:
                current.append(re.sub(r"^(?:[-•*]|\d+[.)])\s+", "", stripped))
        if current:
            sections.append(" ".join(current))

        if not sections:
            return ""
        if target_idx == -1:
            return sections[-1][:400]
        if 0 <= target_idx < len(sections):
            return sections[target_idx][:400]
        return sections[-1][:400]

    def _contextualize_query(
        self,
        question: str,
        existing_history: List[Dict[str, Any]],
    ) -> str:
        """Rewrites a referential follow-up question into a standalone search query using recent turns."""
        last_sub = self._get_last_substantive_assistant(existing_history)
        last_assistant = str(last_sub.get("content") or "").strip() if last_sub else ""
        last_user = ""
        for msg in reversed(existing_history):
            if msg.get("role") == "user" and str(msg.get("content") or "").strip():
                last_user = str(msg.get("content") or "").strip()
                break

        ordinal_focus = self._extract_ordinal_section(last_assistant, question)
        if ordinal_focus:
            deterministic_query = f"{question} — {ordinal_focus}"
        else:
            snippet_ctx = re.sub(r"\s+", " ", last_assistant[:350]).strip()
            deterministic_query = " ".join(part for part in (question, last_user[:160], snippet_ctx) if part).strip()

        self._init_llm()
        if self._gemini_client is None and self._openai_llm is None:
            return deterministic_query[:450]

        history_block = self._format_history_window(existing_history[-4:], max_turns=4, max_total_chars=2400)
        rewrite_instruction = (
            "Rewrite the follow-up question into a concise standalone search query for retrieving clinical "
            "document passages. Resolve pronouns (it, that, those) and ordinal references (e.g., second point) "
            "using the recent conversation. Output ONLY the standalone search query."
        )
        rewrite_prompt = f"{history_block}FOLLOW-UP QUESTION: {question}\n\nSTANDALONE SEARCH QUERY:"

        if self._gemini_client is not None:
            try:
                from google.genai import types

                cfg = types.GenerateContentConfig(
                    system_instruction=rewrite_instruction,
                    max_output_tokens=96,
                    temperature=0.0,
                )
                resp = self._gemini_client.models.generate_content(
                    model=self._gemini_model,
                    contents=rewrite_prompt,
                    config=cfg,
                )
                rewritten = (getattr(resp, "text", None) or "").strip().strip('"\'')
                if rewritten and len(rewritten) <= 280:
                    return rewritten
            except Exception as exc:
                logger.warning("DocumentAnalyzer query rewrite (Gemini) failed: %s", exc)

        if self._openai_llm is not None:
            try:
                from langchain_core.messages import HumanMessage, SystemMessage

                resp = self._openai_llm.invoke([
                    SystemMessage(content=rewrite_instruction),
                    HumanMessage(content=rewrite_prompt),
                ])
                rewritten = (getattr(resp, "content", None) or str(resp) or "").strip().strip('"\'')
                if rewritten and len(rewritten) <= 280:
                    return rewritten
            except Exception as exc:
                logger.warning("DocumentAnalyzer query rewrite (OpenAI) failed: %s", exc)

        return deterministic_query[:450]

    def _hydrate_chunks_by_sources(
        self,
        scope_id: str,
        document_id: str,
        user_id: int,
        prior_sources: Optional[List[Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        """Loads full chunk records from chunks.json matching a prior assistant turn's sources."""
        if not prior_sources:
            return []
        try:
            _, chunks, _ = self._load_collection(scope_id, document_id, user_id)
            by_idx = {int(c["chunk_index"]): c for c in chunks}
        except Exception:
            by_idx = {}

        hydrated: List[Dict[str, Any]] = []
        seen = set()
        for src in prior_sources:
            if not isinstance(src, dict):
                continue
            c_idx = src.get("chunk_index")
            page = src.get("page", 1)
            sim = float(src.get("similarity", 0.85) or 0.85)
            key = (page, c_idx)
            if key in seen:
                continue
            seen.add(key)
            full_chunk = by_idx.get(int(c_idx)) if c_idx is not None else None
            if full_chunk:
                hydrated.append({
                    "chunk_index": full_chunk["chunk_index"],
                    "page": full_chunk["page"],
                    "text": full_chunk["text"],
                    "similarity": round(sim, 4),
                    "score": round(sim, 4),
                })
            elif src.get("snippet") or src.get("text"):
                hydrated.append({
                    "chunk_index": c_idx if c_idx is not None else len(hydrated) + 1,
                    "page": page,
                    "text": str(src.get("text") or src.get("snippet") or ""),
                    "similarity": round(sim, 4),
                    "score": round(sim, 4),
                })
        return hydrated

    @staticmethod
    def _format_prior_as_list(prior_answer: str) -> str:
        """Deterministic fallback that reformats a prior assistant answer into clean cited bullets."""
        cleaned = normalize_clinical_symbols((prior_answer or "").strip())
        if not cleaned:
            return "The uploaded document does not contain enough information to answer this question."
        lines = [ln.rstrip() for ln in cleaned.splitlines() if ln.strip()]
        out_lines: List[str] = []
        for raw_ln in lines:
            stripped = raw_ln.strip()
            # Skip generic preamble like "Based on the provided document excerpts..."
            if stripped.lower().startswith("based on the provided document excerpts") and stripped.endswith(":"):
                continue
            leading = len(raw_ln) - len(raw_ln.lstrip(" "))
            prefix = "  - " if leading >= 2 else "- "
            body = re.sub(r"^(?:[-•*]|\d+[.)])\s+", "", stripped)
            if body:
                out_lines.append(f"{prefix}{body}")
        return normalize_clinical_symbols("\n".join(out_lines) if out_lines else cleaned)

    def _generate_answer_with_llm(
        self,
        filename: str,
        question: str,
        retrieved_chunks: List[Dict[str, Any]],
        recent_history: Optional[List[Dict[str, Any]]] = None,
        retrieval_query: Optional[str] = None,
        transformation_target: Optional[str] = None,
    ) -> Tuple[str, str]:
        """
        Sends retrieved document excerpts and user question to the LLM with strict grounding rules.
        Returns (answer_text, engine_name).
        """
        if not retrieved_chunks and not transformation_target:
            return (
                "The uploaded document does not contain enough information to answer this question.",
                "grounded_guard",
            )

        context_blocks = [
            f"[Excerpt {item['chunk_index']} | Page {item['page']}]\n{item['text']}"
            for item in retrieved_chunks
        ]
        context_str = "\n\n---\n\n".join(context_blocks)
        history_str = self._format_history_window(recent_history)

        if transformation_target:
            user_prompt = (
                f"UPLOADED DOCUMENT: {filename}\n\n"
                f"PROVIDED DOCUMENT EXCERPTS:\n{context_str or '(Using verified excerpts from prior answer)'}\n\n"
                f"PRIOR VERIFIED ASSISTANT RESPONSE:\n{transformation_target}\n\n"
                f"USER FORMATTING REQUEST:\n{question}\n\n"
                "Reformat or list the PRIOR VERIFIED ASSISTANT RESPONSE strictly preserving all clinical facts, "
                "numerical values, and inline [Page N] citations. Use clean Markdown bullets and plain Unicode symbols."
            )
        else:
            user_prompt = (
                f"UPLOADED DOCUMENT: {filename}\n\n"
                f"PROVIDED DOCUMENT EXCERPTS:\n{context_str}\n\n"
                f"{history_str}"
                f"QUESTION:\n{question}\n\n"
                "Remember: Answer ONLY from the PROVIDED DOCUMENT EXCERPTS above (using RECENT CONVERSATION only to "
                "resolve references). If the answer is not in the excerpts, explicitly say so without guessing."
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
                    return normalize_clinical_symbols(text), f"gemini:{self._gemini_model}"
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
                    return normalize_clinical_symbols(text), "openai:gpt-4o-mini"
            except Exception as exc:
                logger.warning("OpenAI generation failed in DocumentAnalyzer: %s", exc)

        if transformation_target:
            return self._format_prior_as_list(transformation_target), "extractive_reformat"

        # Deterministic extractive fallback when external LLM API is unavailable/offline
        effective_query = retrieval_query or question
        best = retrieved_chunks[0]
        kw_score = self._keyword_overlap_score(effective_query, best["text"])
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
        return normalize_clinical_symbols(fallback_reply), "extractive_fallback"

    def ask_document(
        self,
        scope_id: str,
        document_id: str,
        user_id: int,
        question: str,
        client_history: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Executes isolated retrieval + context-only Q&A with conversational follow-up memory
        and saves the turn to session history.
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

        # Server-side chat_history.json is authoritative; client_history is only used as a sanitized user-turn fallback
        effective_history = (
            existing_history
            if existing_history
            else self._sanitize_client_history(client_history)
        )

        intent, is_simplify = self._classify_followup_intent(clean_question, effective_history)

        last_assistant = self._get_last_substantive_assistant(effective_history)
        prior_sources = (last_assistant.get("sources") or []) if last_assistant else []

        if intent == "transform_prior" and last_assistant:
            meta, _, _ = self._load_collection(scope_id, document_id, user_id)
            hydrated_chunks = self._hydrate_chunks_by_sources(scope_id, document_id, user_id, prior_sources)
            prior_text = str(last_assistant.get("content") or "")

            if is_simplify:
                from rag_simplify import get_simplifier_service

                simplified, engine = get_simplifier_service().simplify(
                    original_answer=prior_text,
                    context_chunks=hydrated_chunks or prior_sources,
                )
                answer = normalize_clinical_symbols(simplified)
            else:
                answer, engine = self._generate_answer_with_llm(
                    filename=meta["filename"],
                    question=clean_question,
                    retrieved_chunks=hydrated_chunks,
                    recent_history=effective_history,
                    transformation_target=prior_text,
                )

            if self._is_refusal_response(answer):
                answer = self._format_prior_as_list(prior_text)
                engine = "extractive_reformat"

            sources = list(prior_sources) if prior_sources else [
                {
                    "chunk_index": c["chunk_index"],
                    "page": c["page"],
                    "similarity": c["similarity"],
                    "snippet": (c["text"][:260] + "...") if len(c["text"]) > 260 else c["text"],
                }
                for c in hydrated_chunks
            ]
        else:
            retrieval_query = (
                self._contextualize_query(clean_question, effective_history)
                if intent == "referential_followup"
                else clean_question
            )

            meta, retrieved = self.retrieve_relevant_chunks(
                scope_id=scope_id,
                document_id=document_id,
                user_id=user_id,
                query=retrieval_query,
            )

            if intent == "referential_followup" and prior_sources:
                hydrated_prior = self._hydrate_chunks_by_sources(scope_id, document_id, user_id, prior_sources)
                existing_keys = {(c["page"], c["chunk_index"]) for c in retrieved}
                for hc in hydrated_prior:
                    if (hc["page"], hc["chunk_index"]) not in existing_keys:
                        retrieved.append(hc)
                        existing_keys.add((hc["page"], hc["chunk_index"]))

            answer, engine = self._generate_answer_with_llm(
                filename=meta["filename"],
                question=clean_question,
                retrieved_chunks=retrieved,
                recent_history=effective_history,
                retrieval_query=retrieval_query,
            )

            cited_pages = {int(p) for p in re.findall(r"\bPage\s+(\d+)\b", answer, flags=re.IGNORECASE)}
            prioritized = [c for c in retrieved if int(c["page"]) in cited_pages]
            remainder = [c for c in retrieved if int(c["page"]) not in cited_pages]
            ordered = prioritized + remainder

            seen_keys = set()
            selected_chunks: List[Dict[str, Any]] = []
            max_sources = max(4, len(prioritized))
            for c in ordered:
                key = (c["page"], c["chunk_index"])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                selected_chunks.append(c)
                if len(selected_chunks) >= max_sources:
                    break

            sources = [
                {
                    "chunk_index": c["chunk_index"],
                    "page": c["page"],
                    "similarity": c["similarity"],
                    "snippet": (c["text"][:260] + "...") if len(c["text"]) > 260 else c["text"],
                }
                for c in selected_chunks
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
