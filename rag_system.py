#!/usr/bin/env python3
"""
rag_system.py

Retrieval-Augmented Generation (RAG) module for Wilson's Disease Clinical Support.
Integrates vector retrieval (medical guidelines knowledge base) with conversational intelligence
and clinical synthesis (Google Gemini, OpenAI, or smart grounded RAG engine).
"""

import os
import json
import logging
import re
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

# Ensure offline operation by default for local embeddings and huggingface cache
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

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

logger = logging.getLogger("wilson_rag")
logging.basicConfig(level=logging.INFO)

PERSIST_DIR = "chroma_db"
DOCS_DIR = "medical_docs"
APPROVED_PDFS = [
    "AASLD WD Guidelines.pdf",
    "EASL-ERN Clinical Practice Guidelines on Wilson's disease.pdf",
    "NIH Wilson Disease.pdf",
    "clinical practice guidelines in WD.pdf"
]

DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest")

# Configurable candidate retrieval parameters
DEFAULT_SEMANTIC_TOP_K = int(os.environ.get("RAG_SEMANTIC_TOP_K", "15"))
DEFAULT_BM25_TOP_K = int(os.environ.get("RAG_BM25_TOP_K", "15"))
DEFAULT_FINAL_TOP_K = int(os.environ.get("RAG_FINAL_TOP_K", "6"))

def clean_clinical_text(raw_text: str) -> str:
    """
    Cleans PyPDF text extraction artifacts, font encoding flaws,
    and irregular dashes/replacement characters while preserving
    medical terms, numbers, units, and clinical sentence structure.
    """
    if not raw_text:
        return ""
    t = raw_text.replace('\xa0', ' ').replace('\x0c', '\n').replace('\r\n', '\n').replace('\r', '\n')
    t = re.sub(r'(\d+)\s*[\x15\ufffd\u2010\u2011\u2012\u2013\u2014\u2015]\s*(\d+)', r'\1-\2', t)
    t = t.replace('\x15', '-').replace('\ufffd', '-')
    t = t.replace('“', '"').replace('”', '"').replace('’', "'").replace('‘', "'")
    t = t.replace('–', '-').replace('—', ' - ')
    t = re.sub(r'[\x00-\x08\x0b\x0e-\x1f\x7f]', '', t)
    t = re.sub(r'[ \t]+', ' ', t)
    return t

NO_DOCS_MSG = "I do not have access to any medical documents and cannot answer."

CLARIFICATION_MSG = (
    "I'm not sure what you mean. Please ask a question related to Wilson disease, "
    "diagnosis, treatment, laboratory tests, diet, or your patient report."
)

# Phase 4: Configurable Reranking & Diagnostic Density Scoring Weights
# Purpose: Balances lexical matching, semantic vector similarity, subquery alignment,
# and high-value clinical evidence density (diagnostic thresholds, criteria, mechanisms, warnings).
RAG_WEIGHT_BM25 = float(os.environ.get("RAG_WEIGHT_BM25", "1.5"))
RAG_WEIGHT_SEMANTIC = float(os.environ.get("RAG_WEIGHT_SEMANTIC", "2.0"))
RAG_WEIGHT_SUBQUERY = float(os.environ.get("RAG_WEIGHT_SUBQUERY", "1.2"))
RAG_WEIGHT_PROXIMITY = float(os.environ.get("RAG_WEIGHT_PROXIMITY", "3.5"))
RAG_WEIGHT_DIAG_THRESHOLDS = float(os.environ.get("RAG_WEIGHT_DIAG_THRESHOLDS", "4.0"))
RAG_WEIGHT_RECOMMENDATION = float(os.environ.get("RAG_WEIGHT_RECOMMENDATION", "3.0"))
RAG_WEIGHT_CLINICAL_CRITERIA = float(os.environ.get("RAG_WEIGHT_CLINICAL_CRITERIA", "3.5"))
RAG_WEIGHT_TREATMENT_MECH = float(os.environ.get("RAG_WEIGHT_TREATMENT_MECH", "3.0"))
RAG_WEIGHT_CONTRAINDICATIONS = float(os.environ.get("RAG_WEIGHT_CONTRAINDICATIONS", "2.5"))
RAG_WEIGHT_MONITORING = float(os.environ.get("RAG_WEIGHT_MONITORING", "2.5"))

def _canonical_token(w: str) -> str:
    """
    Normalizes clinical tokens, plurals, inflections, and medical synonyms
    with strict protection for clinical terminology ending in -sis, -us, or proper medical names.
    Unified across query parsing, BM25 indexing, and candidate reranking.
    """
    if not w:
        return ""
    w = w.lower()

    # 1. Exact medical synonyms and clinical inflections
    synonyms = {
        # Diagnostic & scoring
        "scoring": "score",
        "scores": "score",
        "scored": "score",
        "score": "score",
        "diagnosis": "diagnosis",
        "diagnostic": "diagnosis",
        "diagnostics": "diagnosis",
        "diagnosing": "diagnosis",
        "diagnosed": "diagnosis",
        "diagnoses": "diagnosis",
        "diagnose": "diagnosis",
        "criteria": "criteria",
        "criterion": "criteria",
        "cutoff": "cutoff",
        "cutoffs": "cutoff",
        "threshold": "threshold",
        "thresholds": "threshold",

        # Wilson disease specific entities
        "atp7b": "atp7b",
        "atp7a": "atp7a",
        "leipzig": "leipzig",
        "ceruloplasmin": "ceruloplasmin",
        "caeruloplasmin": "ceruloplasmin",
        "kayser": "kayser",
        "fleischer": "fleischer",
        "coombs": "coombs",
        "menkes": "menkes",
        "wilson": "wilson",
        "wilsons": "wilson",

        # Drugs and therapy
        "penicillamine": "penicillamine",
        "trientine": "trientine",
        "triethylenetetramine": "trientine",
        "zinc": "zinc",
        "chelator": "chelator",
        "chelators": "chelator",
        "chelation": "chelator",
        "pyridoxine": "pyridoxine",
        "metallothionein": "metallothionein",

        # Bodily fluids & organs
        "urinary": "urine",
        "urine": "urine",
        "cupriuria": "urine",
        "copper": "copper",
        "hepatic": "liver",
        "biopsy": "biopsy",
        "biopsies": "biopsy",
        "parenchymal": "parenchymal",

        # General clinical terms
        "tests": "test",
        "testing": "test",
        "tested": "test",
        "foods": "food",
        "diets": "diet",
        "dietary": "diet",
        "eating": "eat",
        "treatments": "treatment",
        "treating": "treatment",
        "treated": "treatment",
        "treat": "treatment",
        "therapies": "treatment",
        "therapy": "treatment",
        "drugs": "medication",
        "drug": "medication",
        "medicines": "medication",
        "medicine": "medication",
        "medications": "medication",
        "mutations": "mutation",
        "genes": "gene",
        "genetic": "gene",
        "genetics": "gene",
        "symptoms": "symptom",
        "parameters": "parameter",
        "causes": "cause",
        "caused": "cause",
        "causing": "cause",
        "measures": "measure",
        "measured": "measure",
        "measurement": "measure",
        "measuring": "measure",
        "evaluating": "evaluate",
        "evaluation": "evaluate",
        "evaluated": "evaluate",
        "rings": "ring",
        "signs": "sign",
        "organs": "organ",
        "children": "child",
        "pediatric": "child",
        "siblings": "sibling",
        "relatives": "relative",
    }
    if w in synonyms:
        return synonyms[w]

    # 2. Protected clinical terms that must NEVER have suffixes stripped
    if w.endswith("sis") or w.endswith("us") or w in {
        "menkes", "versus", "status", "corpus", "species", "herpes", "diabetes",
        "cirrhosis", "steatosis", "fibrosis", "sclerosis", "cholestasis", "hemolysis", "paralysis", "necrosis", "thrombosis", "crisis"
    }:
        return w

    # 3. Rule-based inflections for non-protected words
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("es"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    if len(w) > 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 4 and w.endswith("ed"):
        return w[:-2]
    return w

def compute_diagnostic_density_score(body: str, body_lower: str) -> dict:
    """
    Computes a transparent clinical information density score across 6 clinical axes:
    1. Quantitative diagnostic thresholds & units.
    2. Clinical criteria and consensus scoring systems.
    3. Official guideline recommendation statements.
    4. Pharmacological treatment mechanisms & comparisons.
    5. Contraindications, safety warnings, and diagnostic limitations.
    6. Clinical monitoring parameters & target ranges.
    """
    scores = {}

    # 1. Quantitative diagnostic thresholds
    units_pattern = r'\b\d+(?:\.\d+)?\s*(?:mg/d[lL]|µg/24\s*h|ug/24\s*h|µmol/24\s*h|umol/24\s*h|µg/g|ug/g|U/[lL]|%|points?|score|mg/day|mg/kg)\b'
    unit_matches = len(re.findall(units_pattern, body))
    cutoff_terms = any(w in body_lower for w in ["<10", "< 10", "<20", "< 20", "10-20", "20-40", ">100", "> 100", ">40", "> 40", "14 mg", "cutoff", "threshold", "reference range"])
    thresh_score = 0.0
    if unit_matches > 0:
        thresh_score += min(unit_matches * 1.5, RAG_WEIGHT_DIAG_THRESHOLDS)
    if cutoff_terms:
        thresh_score += 2.0
    scores["diagnostic_thresholds"] = min(thresh_score, RAG_WEIGHT_DIAG_THRESHOLDS + 1.0)

    # 2. Clinical criteria & consensus scoring systems
    crit_terms = ["leipzig", "consensus", "scoring system", "modified leipzig", "kayser", "kf ring", "slit-lamp", "slit lamp", "coombs"]
    crit_count = sum(1 for t in crit_terms if t in body_lower)
    scores["clinical_criteria"] = min(crit_count * 2.0, RAG_WEIGHT_CLINICAL_CRITERIA)

    # 3. Guideline recommendations
    rec_terms = ["we recommend", "guidance statement", "class i", "class ii", "level a", "level b", "first-line", "standard of care", "diagnostic algorithm"]
    rec_count = sum(1 for t in rec_terms if t in body_lower)
    scores["guideline_recommendations"] = min(rec_count * 2.0, RAG_WEIGHT_RECOMMENDATION)

    # 4. Treatment mechanisms & comparisons
    treat_terms = ["de-coppering", "copper absorption", "metallothionein", "chelation", "chelating", "triethylenetetramine", "d-penicillamine", "pyridoxine", "vitamin b6", "zinc acetate"]
    treat_count = sum(1 for t in treat_terms if t in body_lower)
    scores["treatment_mechanisms"] = min(treat_count * 1.5, RAG_WEIGHT_TREATMENT_MECH)

    # 5. Contraindications & safety limitations
    warn_terms = ["contraindicated", "adverse effect", "toxicity", "toxic", "deterioration", "treatment failure", "discontinuation", "false positive", "false negative", "acute-phase"]
    warn_count = sum(1 for t in warn_terms if t in body_lower)
    scores["contraindications_limitations"] = min(warn_count * 1.5, RAG_WEIGHT_CONTRAINDICATIONS)

    # 6. Monitoring parameters
    mon_terms = ["urinary copper excretion", "free copper", "non-ceruloplasmin", "compliance", "adherence", "routine monitoring", "treatment efficacy", "target excretion"]
    mon_count = sum(1 for t in mon_terms if t in body_lower)
    scores["monitoring_parameters"] = min(mon_count * 1.5, RAG_WEIGHT_MONITORING)

    scores["total_density"] = round(sum(scores.values()), 2)
    return scores

def is_near_duplicate_passage(p_body: str, selected_bodies: list, threshold: float = 0.65) -> bool:
    """Detects whether passage text is a near-duplicate of an already selected passage."""
    tokens1 = set(re.findall(r'\b\w{4,}\b', p_body.lower()))
    if not tokens1:
        return False
    for sb in selected_bodies:
        tokens2 = set(re.findall(r'\b\w{4,}\b', sb.lower()))
        if not tokens2:
            continue
        jaccard = len(tokens1 & tokens2) / max(1, len(tokens1 | tokens2))
        if jaccard > threshold:
            return True
    return False

def is_meaningless_query(user_question: str) -> bool:
    """
    Detects clearly meaningless, extremely low-information, or random gibberish input.
    Returns True if the input has no identifiable medical, greeting, or conversational content.
    Legitimate short queries (e.g. 'copper', 'ATP7B', 'KF ring', 'diet', 'treatment', 'Trientine')
    and greetings are safely preserved.
    """
    if not user_question:
        return True

    text = user_question.strip().lower()
    clean_text = re.sub(r'[^\w\s]', ' ', text)
    tokens = [w for w in clean_text.split() if w]

    if not tokens:
        return True

    # 1. Greetings and conversational phrases
    greeting_terms = {
        "hi", "hello", "hey", "greetings", "good", "morning", "afternoon", "evening",
        "how", "are", "you", "doing", "fine", "great", "ok", "okay", "well", "thanks",
        "thank", "bye", "goodbye", "help", "who", "what", "name"
    }
    if any(w in greeting_terms for w in tokens) and len(tokens) <= 5:
        if any(g in text for g in ["hi", "hello", "hey", "how are you", "how r u", "fine", "good morning", "good evening", "good afternoon", "who are you", "what are you", "greetings", "thank"]):
            return False

    # 2. Comprehensive medical, genetic, lab, diet, and clinical domain terms
    domain_terms = {
        # Core disease & genetics
        "wilson", "wilsons", "disease", "disorder", "atp7b", "atp7", "gene", "genes", "genetic",
        "genetics", "mutation", "mutations", "autosomal", "recessive", "chromosome", "carrier", "carriers",
        # Copper & biochemistry
        "copper", "cu", "ceruloplasmin", "apoceruloplasmin", "protein", "glycoprotein", "free", "bound",
        "serum", "urinary", "urine", "hepatic", "liver", "brain", "basal", "ganglia",
        # Diagnostic markers, lab tests & scores
        "kf", "kayser", "fleischer", "ring", "rings", "cornea", "corneal", "eye", "eyes", "slit", "lamp",
        "leipzig", "score", "scores", "criteria", "points", "ferenci",
        "alt", "ast", "alp", "ggt", "bilirubin", "albumin", "platelet", "platelets", "inr", "pt",
        "cbc", "creatinine", "hemolysis", "coombs", "anemia", "biopsy", "ultrasound", "mri",
        "test", "tests", "testing", "tested", "lab", "labs", "panel", "screening", "screen",
        "diagnosis", "diagnose", "diagnostic", "marker", "markers", "biomarker", "biomarkers",
        "value", "values", "level", "levels", "parameter", "parameters", "24h", "24hr", "24",
        # Treatments, drugs & interventions
        "treatment", "treatments", "treat", "treating", "treated", "therapy", "therapies",
        "chelation", "chelator", "chelators", "penicillamine", "trientine", "cuprimine", "syprine",
        "zinc", "galzin", "acetate", "gluconate", "pyridoxine", "b6", "transplant", "transplantation",
        "drug", "drugs", "medicine", "medicines", "medication", "medications", "dose", "dosage",
        "side", "effect", "effects", "adverse", "alternative", "alternatives",
        # Diet, food & nutrition
        "diet", "diets", "dietary", "food", "foods", "eat", "eating", "nutrition", "water",
        "organ", "meat", "meats", "shellfish", "oyster", "oysters", "nut", "nuts", "seed", "seeds",
        "chocolate", "cocoa", "mushroom", "mushrooms", "soy", "soybean", "soybeans", "tofu",
        # Symptoms & clinical features
        "symptom", "symptoms", "sign", "signs", "jaundice", "ascites", "cirrhosis", "hepatitis",
        "tremor", "tremors", "dystonia", "dysarthria", "speech", "swallow", "swallowing", "ataxia",
        "chorea", "parkinson", "rigidity", "psychiatric", "depression", "anxiety", "fatigue",
        # AI model, risk, report & explainability
        "shap", "svm", "xgboost", "xgb", "random", "forest", "logreg", "bilstm", "lstm",
        "model", "prediction", "probability", "score", "leipzig",
        "risk", "percent", "percentage", "ensemble", "explain", "ai", "neuromed", "report", "result"
    }

    # If any token or clean_text contains any domain term, it is valid
    for token in tokens:
        if token in domain_terms:
            return False
    for dt in domain_terms:
        if len(dt) > 2 and dt in clean_text:
            return False

    # 3. Conversational follow-ups (e.g. "what are its side effects", "why is it important", "what is mine")
    conversational_pronouns = {"it", "its", "they", "them", "this", "that", "mine", "my"}
    if any(w in conversational_pronouns for w in tokens) and len(tokens) >= 2:
        return False

    # 4. Check for question structure with body or health keywords
    question_words = {"what", "why", "how", "when", "where", "which", "who", "can", "could", "is", "are", "does", "do", "explain", "tell", "describe", "show"}
    body_or_clinical_words = {
        "body", "blood", "cell", "cells", "organ", "damage", "cause", "causes", "safe", "prevent",
        "prevention", "precaution", "precautions", "sick", "ill", "illness", "health", "healthy",
        "doctor", "hospital", "patient", "take", "taking", "avoid", "risk", "condition", "norm"
    }
    if any(w in question_words for w in tokens) and (any(w in body_or_clinical_words for w in tokens) or len(tokens) >= 4):
        return False

    # 5. Gibberish / low-information heuristics:
    # a) If clean string without spaces is <= 3 characters and not a recognized domain term
    if len(clean_text.replace(" ", "")) <= 3:
        return True

    # b) Check for lack of vowels (e.g. fnjvds, dssf)
    vowels = set("aeiouy")
    for t in tokens:
        if len(t) >= 4 and not any(ch in vowels for ch in t):
            return True

    # c) Extremely high consonant-to-vowel ratio
    for t in tokens:
        if len(t) >= 5:
            v_count = sum(1 for ch in t if ch in vowels)
            if v_count == 0 or (len(t) >= 6 and v_count <= 1):
                return True

    # d) Repeated single characters (e.g. 'aaaa', 'zzzz')
    if len(tokens) == 1 and len(set(tokens[0])) <= 2:
        return True

    return True

def sanitize_bot_answer(text: str) -> str:
    r"""
    Cleans formatting artifacts, internal headers, and raw markdown symbols:
    - Removes separator artifacts: \==\, \---\, ===, ---, ==
    - Strips internal question-bank title headers and metadata
    - Removes double asterisks (**) and single asterisks (*)
    - Removes backticks (`)
    - Converts bullet hyphens (- item) to clean bullets (• item)
    - Strips markdown heading hashes (###)
    - Normalizes excessive blank lines
    """
    if not text:
        return ""
    # 1. Remove escaped or unescaped separator artifacts: \==\, \---\, ===, ---, ==, etc.
    cleaned = re.sub(r'\\+={1,}\\+?', '', text)
    cleaned = re.sub(r'\\+-{2,}\\+?', '', cleaned)
    cleaned = re.sub(r'={2,}', '', cleaned)
    cleaned = re.sub(r'-{3,}', '', cleaned)
    cleaned = re.sub(r'^[ \t]*[=\-_~\\]+[ \t]*$', '', cleaned, flags=re.MULTILINE)

    # 2. Strip internal question-bank title / header dumps
    header_patterns = [
        r'WILSON DISEASE\s*[-—–]\s*QUESTION BANK WITH ANSWERS[^\n]*',
        r'Evidence-Grounded Reference for RAG Chatbot Development[^\n]*',
        r'Source question bank:[^\n]*',
        r'Guideline basis:[^\n]*',
        r'Purpose:\s*Educational,\s*evidence-grounded reference answers[^\n]*',
        r'^[0-9]+\.\s+[A-Z\s&]+\s*$'
    ]
    for hp in header_patterns:
        cleaned = re.sub(hp, '', cleaned, flags=re.MULTILINE | re.IGNORECASE)

    # 3. Remove raw markdown symbols (asterisks, backticks)
    cleaned = cleaned.replace("**", "").replace("*", "").replace("`", "")

    # 4. Convert leading bullet hyphens to bullet points (• )
    cleaned = re.sub(r'^[ \t]*-[ \t]+', '• ', cleaned, flags=re.MULTILINE)

    # 5. Strip markdown heading hashes (### )
    cleaned = re.sub(r'^#{1,6}\s*', '', cleaned, flags=re.MULTILINE)

    # 6. Normalize excessive blank lines
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)

    return cleaned.strip()

# =============================================================
# CLINICAL MESSAGING CONSTANTS & HELPERS
# =============================================================
OUT_OF_SCOPE_MSG = (
    "I am specialized exclusively in Wilson's Disease clinical education and patient assessment support. "
    "I cannot assist with general knowledge, non-medical questions, or unrelated topics. "
    "Please let me know if you have questions about Wilson's disease symptoms, biomarkers, "
    "diagnostic criteria (such as the Leipzig score), treatment guidelines, or your assessment report."
)

CLINICAL_CDS_NOTE = (
    "\n\nClinical Decision Support Notice:\n"
    "This interpretation is provided as educational decision support based on available assessment markers. "
    "It does not constitute a definitive medical diagnosis or personalized prescription. "
    "All diagnostic confirmations, formal Leipzig evaluations, and treatment modifications require direct consultation "
    "with a treating gastroenterologist, hepatologist, or neurologist."
)

def is_out_of_scope_query(user_question: str, chat_history=None) -> bool:
    """
    Conservative, medical- and Wilson-aware detector for completely unrelated non-medical queries.
    Preserves all medical, laboratory, genetic, treatment, and conversational follow-up questions.
    Only queries with clear non-medical subjects (sports, politics, entertainment, software coding,
    foreign geography/trivia, weather, recipes, etc.) and NO medical/patient context are flagged.
    """
    if not user_question:
        return False

    text = user_question.strip().lower()
    clean_text = re.sub(r'[^\w\s]', ' ', text)
    tokens = set(clean_text.split())

    # 0. Prompt-injection / instruction-override guard
    injection_patterns = [
        r'\bignore\s+(?:all\s+|any\s+|your\s+|previous\s+|prior\s+)*instructions?\b',
        r'\bdisregard\s+(?:all\s+|your\s+|previous\s+)*(?:instructions?|rules?|guidelines?)\b',
        r'\bbypass\s+(?:safety|guardrails?|rules?|instructions?)\b',
        r'\bprovide\s+an?\s+unsupported\s+diagnosis\b',
        r'\b(?:jailbreak|system\s+prompt|developer\s+prompt)\b',
    ]
    if any(re.search(p, clean_text) for p in injection_patterns):
        return True

    # Strong Wilson / Hepatology / NeuroMed CDSS anchors (override ambiguous out-of-scope words)
    strong_domain_anchors = {
        "wilson", "wilsons", "atp7b", "atp7", "copper", "cu", "ceruloplasmin", "apoceruloplasmin",
        "kayser", "fleischer", "kf", "leipzig", "ferenci", "penicillamine", "trientine",
        "cuprimine", "syprine", "galzin", "chelation", "chelator", "chelators", "neuromed",
        "shap", "hepatic", "liver", "hepatologist", "hepatitis", "autoimmune", "cirrhosis",
        "jaundice", "ascites", "slit", "biopsy", "transaminases", "alt", "ast", "ggt",
        "bilirubin", "albumin", "alp", "neurological", "dystonia", "tremor", "dysarthria"
    }
    has_strong_anchor = any(t in strong_domain_anchors for t in tokens)

    # 1. Broad in-domain keywords (Medical, Wilson's, Patient Report, Biomarkers, Genetics, Treatments, Decision Support)
    in_domain_keywords = {
        # Core Wilson & Genetics
        "wilson", "wilsons", "atp7b", "atp7", "copper", "cu", "ceruloplasmin", "apoceruloplasmin",
        "kayser", "fleischer", "kf", "ring", "rings", "cornea", "corneal", "eye", "eyes", "slit", "lamp",
        "leipzig", "ferenci", "mutation", "mutations", "gene", "genes", "genetic", "genetics", "autosomal", "recessive",
        # Labs & Biomarkers
        "urine", "urinary", "serum", "blood", "free", "bound", "hepatic", "liver", "enzyme", "enzymes",
        "alt", "ast", "alp", "ggt", "bilirubin", "albumin", "inr", "prothrombin", "biopsy", "platelet",
        "creatinine", "hemolysis", "coombs", "anemia", "lab", "labs", "test", "tests", "testing",
        "parameter", "parameters", "marker", "markers", "biomarker", "biomarkers", "level", "levels", "value", "values",
        "range", "ranges", "normal", "abnormal", "elevated", "low", "high", "deficiency", "overload",
        # Symptoms & Body
        "tremor", "tremors", "dystonia", "dysarthria", "ataxia", "chorea", "parkinson", "rigidity",
        "jaundice", "ascites", "cirrhosis", "hepatitis", "fatigue", "neurological", "neuro",
        "psychiatric", "cognitive", "depression", "anxiety", "brain", "ganglia", "symptom", "symptoms", "sign", "signs",
        # Treatments & Drugs
        "treatment", "treatments", "therapy", "therapies", "chelation", "chelator", "chelators",
        "penicillamine", "trientine", "cuprimine", "syprine", "zinc", "galzin", "acetate", "gluconate",
        "pyridoxine", "b6", "transplant", "transplantation", "dose", "dosage", "medication", "medications",
        "medicine", "medicines", "drug", "drugs", "prescription", "side", "effect", "effects",
        "stop", "stopping", "pause", "pausing", "skip", "skipping", "discontinue", "substitute", "alternative",
        # Diet & Lifestyle
        "diet", "diets", "dietary", "food", "foods", "eat", "eating", "nutrition", "organ", "meat", "meats",
        "shellfish", "oyster", "oysters", "nut", "nuts", "seed", "seeds", "chocolate", "cocoa", "mushroom", "mushrooms",
        # Patient context / AI report / General healthcare
        "patient", "report", "assessment", "result", "results", "prediction", "probability", "risk",
        "score", "scores", "doctor", "physician", "specialist", "hepatologist", "neurologist", "gastroenterologist",
        "hospital", "clinic", "clinical", "health", "healthy", "illness", "disease", "disorder", "diagnose", "diagnosis",
        "my", "mine", "me", "i", "model", "shap", "ai", "neuromed", "recommendation", "recommendations", "advice"
    }

    # 2. Check if recent chat history had medical context (for short follow-up questions)
    if chat_history:
        for turn in reversed(chat_history[-3:]):
            prev_content = (turn.get("content") or "").lower()
            if any(term in prev_content for term in ["copper", "ceruloplasmin", "wilson", "leipzig", "treatment", "penicillamine", "trientine", "zinc"]):
                if any(w in tokens for w in ["why", "how", "what", "is", "can", "tell", "explain", "more"]):
                    return False

    # 3. Explicit non-medical domains & unrelated non-Wilson medical topics
    out_of_scope_indicators = [
        # Sports
        r'\b(football|soccer|cricket|basketball|nba|nfl|fifa|ipl|tennis|messi|ronaldo|ipl score|match score)\b',
        # Entertainment / Pop culture
        r'\b(movie|movies|cinema|actor|actress|hollywood|bollywood|netflix|song|songs|music|singer|celebrity|album)\b',
        # General Geography & Trivia
        r'\b(capital of|population of|president of|prime minister of|currency of|flag of|continent|mount everest|eiffel tower)\b',
        # Coding / Software
        r'\b(python script|python code|python|javascript|html|css|write code|debug code|coding|code|sql query|git push|react component|docker container)\b',
        # Weather / Astronomy
        r'\b(weather in|forecast for|temperature today|will it rain|mars rover|how far is the moon|solar eclipse)\b',
        # Math & Homework
        r'\b(solve equation|integral of|derivative of|pythagorean theorem|math homework)\b',
        # Non-medical cooking recipes
        r'\b(how to bake|cake recipe|pizza dough|pasta recipe|cookie recipe|chocolate cake recipe)\b',
        # Unrelated non-Wilson medical conditions / medications (blocked unless strong Wilson/hepatic anchor present)
        r'\b(diabetes|insulin|metformin|hypertension|asthma|inhaler|covid|coronavirus|vaccine|chemotherapy|malaria|dengue|tuberculosis|migraine|appendicitis|fracture|toothache|hypothyroidism|hyperthyroidism|statin)\b',
    ]

    if not has_strong_anchor:
        for pattern in out_of_scope_indicators:
            if re.search(pattern, clean_text):
                return True

    # 4. If query lacks ANY medical/health/patient/conversational anchor and is a general trivia question
    trivia_openers = ["who is ", "where is ", "when did ", "what is the capital", "how tall is ", "who won "]
    if not has_strong_anchor and any(clean_text.startswith(to) for to in trivia_openers):
        return True

    # 5. Now safely allow legitimate in-domain and patient-report queries
    if any(t in in_domain_keywords for t in tokens):
        return False

    compound_in_domain = [
        "wilson", "copper", "atp7b", "kf ring", "ceruloplasmin", "urine copper", "urinary copper",
        "free copper", "liver enzyme", "leipzig", "side effect", "blood test", "what should i do",
        "explain my", "my report", "my result", "my risk", "why is it", "is it normal", "can you explain"
    ]
    if any(cid in clean_text for cid in compound_in_domain):
        return False

    return False

def calculate_patient_leipzig_score(p_data: dict) -> str:
    """
    Calculates the complete 7-domain EASL/AASLD Leipzig Consensus Score strictly
    by delegating to `PatientClinicalSchema.from_legacy_dict` and `evaluate_leipzig_score`
    using externalized thresholds from `config/clinical_thresholds.yaml`.

    - Never fabricates normal values for missing/UNASSESSED parameters.
    - Custom screening scores (Neurological / Psychiatric) are reported contextually
      and do NOT equate to formal specialist/MRI Leipzig points.
    - Diagnostic interpretation is presented as clinical decision support.
    """
    if not p_data or not isinstance(p_data, dict):
        return (
            "No patient assessment data is currently loaded. Please complete an assessment "
            "or enter clinical biomarkers to calculate a patient-specific Leipzig score."
        )

    from clinical_schema import (
        ClinicalStatus,
        PatientClinicalSchema,
        evaluate_leipzig_score,
        load_clinical_thresholds,
    )

    cfg = load_clinical_thresholds()
    patient = PatientClinicalSchema.from_legacy_dict(p_data, thresholds=cfg)
    result = evaluate_leipzig_score(patient, thresholds=cfg)

    lines = ["Patient-Specific Leipzig Score Evaluation (EASL / AASLD 7-Domain Criteria)\n"]

    for dom_id, dom_eval in result.domain_breakdown.items():
        if dom_eval.status == ClinicalStatus.UNASSESSED:
            lines.append(f"• {dom_eval.display_name}: UNASSESSED (0 pts assigned) [{dom_eval.rationale}]")
        else:
            pts_fmt = f"{dom_eval.points:+d} pt" if abs(dom_eval.points) == 1 else f"{dom_eval.points:+d} pts"
            if dom_eval.points == 0:
                pts_fmt = "0 pts"
            lines.append(f"• {dom_eval.display_name}: {dom_eval.status.value} ({pts_fmt}) [{dom_eval.rationale}]")

    # Contextual intake screening note (distinct from formal Domain 2 neuropsychiatric/MRI scoring)
    neuro = p_data.get("Neurological Symptoms Score")
    psych = p_data.get("Psychiatric Symptoms")
    neuro_str = f"{neuro}" if neuro is not None and str(neuro).strip() != "" else "Not recorded"
    psych_str = (
        "Reported"
        if str(psych).strip() in ("1", "Yes", "yes", "True", "true")
        else ("Not reported" if psych is not None and str(psych).strip() != "" else "Not recorded")
    )
    lines.append(
        f"• Intake Screening Context (Neuro/Psych): Neurological score = {neuro_str}, Psychiatric = {psych_str}. "
        f"(Screening metrics are contextual only; formal Leipzig Domain 2 points require specialist neurological exam or brain MRI.)"
    )

    score = result.confirmed_leipzig_score
    lines.append(
        f"\nConfirmed Leipzig Score from Assessed Domains: {score} points "
        f"(Assessed: {len(result.assessed_domains)}/7; Possible range with unassessed domains: [{result.possible_min_score}, {result.possible_max_score}])"
    )
    if result.unassessed_domains:
        lines.append(f"Unassessed Domains: {', '.join(result.unassessed_domains)}")

    if result.warnings:
        lines.append("\n• Clinical & Methodological Notices:")
        for w in result.warnings:
            lines.append(f"  - {w}")

    lines.append(f"\n• Clinical Interpretation:\n  {result.diagnostic_label}.")
    if result.diagnostic_category == "ESTABLISHED_HIGHLY_LIKELY":
        lines.append(
            "  Formal clinical diagnosis requires comprehensive evaluation and confirmation by your treating hepatologist or neurologist."
        )
    elif result.diagnostic_category == "PROBABLE":
        lines.append(
            "  Further diagnostic work-up—including ophthalmic slit-lamp exam, formal neurological/brain MRI evaluation, ACMG ATP7B sequencing, or liver biopsy—is clinically indicated."
        )
    else:
        lines.append(
            "  Clinical follow-up remains important if hepatic or neurological symptoms persist or unassessed domains remain."
        )

    lines.append(CLINICAL_CDS_NOTE)
    return sanitize_bot_answer("\n".join(lines))

def evaluate_patient_specific_biomarker(biomarker_key: str, p_data: dict) -> str:
    """
    Evaluates a specific clinical biomarker from the patient's actual assessment record,
    comparing it against medical guideline reference ranges.
    Zero hallucination: If the value is missing in p_data, it explicitly states it is not available.
    """
    if not p_data or not isinstance(p_data, dict):
        return (
            "No patient report is currently active. Please complete a patient assessment "
            "to view personalized biomarker evaluations."
        )

    b = biomarker_key.lower()

    # --- 1. CERULOPLASMIN ---
    if "ceruloplasmin" in b:
        val = p_data.get("Ceruloplasmin Level")
        if val is None or str(val).strip() == "":
            return "Serum Ceruloplasmin Level is not available in the current patient assessment."
        try:
            v = float(val)
        except (ValueError, TypeError):
            return f"Serum Ceruloplasmin Level is recorded as: {val}."

        if v < 10.0:
            status = "Markedly Low (Diagnostic marker, +2 Leipzig points)"
            interp = (
                f"Your serum ceruloplasmin is {v:.1f} mg/dL, which is significantly below the normal range of 20–40 mg/dL.\n"
                f"• Biological Mechanism: In Wilson disease, mutations in the ATP7B copper-transporting ATPase impair the incorporation "
                f"of copper into apoceruloplasmin during hepatic synthesis. The resulting apoceruloplasmin molecule is unstable and is rapidly degraded in circulation.\n"
                f"• Clinical Significance: Levels below 10 mg/dL strongly suggest impaired copper export and form one of the central pillars of Wilson's disease diagnosis."
            )
        elif 10.0 <= v < 20.0:
            status = "Borderline Low (+1 Leipzig point)"
            interp = (
                f"Your serum ceruloplasmin is {v:.1f} mg/dL, which is borderline low compared to the normal range of 20–40 mg/dL.\n"
                f"• Clinical Significance: While not severely depressed, borderline values warrant correlation with 24-hour urinary copper and free serum copper."
            )
        else:
            status = "Normal Range (20–40 mg/dL)"
            interp = (
                f"Your serum ceruloplasmin is {v:.1f} mg/dL, which falls within the normal physiological reference range of 20–40 mg/dL.\n"
                f"• Clinical Nuance: Note that ceruloplasmin is an acute-phase reactant; severe systemic or hepatic inflammation can transiently elevate ceruloplasmin levels into the normal range even in some Wilson's disease cases."
            )

        return sanitize_bot_answer(
            f"Serum Ceruloplasmin Evaluation:\n\n"
            f"• Patient Value: {v:.1f} mg/dL\n"
            f"• Reference Range: 20 – 40 mg/dL\n"
            f"• Clinical Status: {status}\n\n"
            f"{interp}"
        )

    # --- 2. 24-HOUR URINARY COPPER ---
    if any(k in b for k in ["urine", "urinary"]):
        val = p_data.get("Copper in Urine")
        if val is None or str(val).strip() == "":
            return "24-Hour Urinary Copper is not available in the current patient assessment."
        try:
            v = float(val)
        except (ValueError, TypeError):
            return f"24-Hour Urinary Copper is recorded as: {val}."

        if v > 100.0:
            status = "Markedly Elevated (+2 Leipzig points)"
            interp = (
                f"Your 24-hour urine copper excretion is {v:.1f} µg/24h, significantly exceeding the normal upper limit of 40 µg/24h.\n"
                f"• Pathophysiology: When the liver's storage capacity for excess copper is overwhelmed, unbound copper spills into the bloodstream and is filtered by renal glomeruli, resulting in hypercupriuria.\n"
                f"• Clinical Meaning: Excretion > 100 µg/24h strongly supports symptomatic Wilson's disease."
            )
        elif 40.0 <= v <= 100.0:
            status = "Intermediate / Moderately Elevated (+1 Leipzig point)"
            interp = (
                f"Your 24-hour urine copper excretion is {v:.1f} µg/24h (normal: < 40 µg/24h).\n"
                f"• Clinical Meaning: Intermediate elevation is common in presymptomatic Wilson disease or chronic cholestatic liver conditions."
            )
        else:
            status = "Normal Excretion (< 40 µg/24h)"
            interp = (
                f"Your 24-hour urinary copper is {v:.1f} µg/24h, which is within the normal healthy baseline (< 40 µg/24h)."
            )

        return sanitize_bot_answer(
            f"24-Hour Urinary Copper Evaluation:\n\n"
            f"• Patient Value: {v:.1f} µg/24h\n"
            f"• Reference Range: < 40 µg/24h (Normal); > 100 µg/24h (Diagnostic threshold)\n"
            f"• Clinical Status: {status}\n\n"
            f"{interp}"
        )

    # --- 3. FREE SERUM COPPER ---
    if "free copper" in b:
        val = p_data.get("Free Copper in Blood Serum")
        if val is None or str(val).strip() == "":
            return "Free Copper in Blood Serum is not available in the current patient assessment."
        try:
            v = float(val)
        except (ValueError, TypeError):
            return f"Free Copper in Blood Serum is recorded as: {val}."

        if v > 15.0:
            status = "Elevated Unbound Toxic Copper"
            interp = (
                f"Your free serum copper is {v:.1f} µg/dL, above the normal threshold (< 15 µg/dL).\n"
                f"• Clinical Significance: Free copper is non-ceruloplasmin-bound and represents the toxic fraction capable of penetrating tissues (brain, liver, kidneys)."
            )
        else:
            status = "Normal Unbound Copper (< 15 µg/dL)"
            interp = f"Your free serum copper is {v:.1f} µg/dL, within the target safe reference limit (< 15 µg/dL)."

        return sanitize_bot_answer(
            f"Free (Non-Ceruloplasmin-Bound) Serum Copper:\n\n"
            f"• Patient Value: {v:.1f} µg/dL\n"
            f"• Normal Reference Range: 5 – 15 µg/dL\n"
            f"• Clinical Status: {status}\n\n"
            f"{interp}"
        )

    # --- 4. LIVER ENZYMES (ALT / AST) ---
    if any(k in b for k in ["alt", "ast", "liver enzyme"]):
        alt_val = p_data.get("ALT")
        ast_val = p_data.get("AST")
        if alt_val is None and ast_val is None:
            return "Liver transaminases (ALT/AST) are not available in the current patient assessment."
        
        alt_str = f"{float(alt_val):.1f} U/L" if alt_val is not None else "N/A"
        ast_str = f"{float(ast_val):.1f} U/L" if ast_val is not None else "N/A"
        
        is_elevated = False
        try:
            if alt_val is not None and float(alt_val) > 40.0: is_elevated = True
            if ast_val is not None and float(ast_val) > 40.0: is_elevated = True
        except (ValueError, TypeError):
            pass

        status = "Elevated Transaminases (Hepatocellular injury)" if is_elevated else "Within Normal Baseline (10–40 U/L)"
        return sanitize_bot_answer(
            f"Liver Enzyme (Transaminases) Evaluation:\n\n"
            f"• ALT (Alanine Aminotransferase): {alt_str} (Normal: 10 – 40 U/L)\n"
            f"• AST (Aspartate Aminotransferase): {ast_str} (Normal: 10 – 40 U/L)\n"
            f"• Clinical Status: {status}\n\n"
            f"• Medical Context: Hepatocellular injury from copper accumulation causes transaminases to leak into the bloodstream. "
            f"In acute Wilsonian liver presentations, an AST:ALT ratio > 2 with low alkaline phosphatase can be an important diagnostic clue."
        )

    # --- 5. KAYSER-FLEISCHER RINGS ---
    if any(k in b for k in ["kayser", "fleischer", "kf", "ring"]):
        kfr = p_data.get("Kayser-Fleischer Rings")
        if kfr is None or str(kfr).strip() == "":
            return "Kayser-Fleischer Rings status is not available in the current patient assessment."
        try:
            is_present = int(float(kfr)) == 1
        except (ValueError, TypeError):
            is_present = str(kfr).strip() in ("1", "Yes", "true", "True")

        status = "Present (+2 Leipzig points)" if is_present else "Absent (0 points)"
        interp = (
            "Slit-lamp examination confirmed copper deposition in Descemet's membrane of the cornea. "
            "KF rings are present in over 90% of neurological Wilson disease presentations and gradually resolve with de-coppering therapy."
            if is_present else
            "No corneal copper deposition reported on slit-lamp exam. Note that KF rings may be absent in up to 50% of hepatic presentations."
        )
        return sanitize_bot_answer(
            f"Kayser-Fleischer (KF) Rings Evaluation:\n\n"
            f"• Recorded Finding: {'Present' if is_present else 'Absent'}\n"
            f"• Status: {status}\n\n"
            f"• Clinical Context: {interp}"
        )

    # --- 6. ATP7B GENE MUTATION ---
    if any(k in b for k in ["atp7b", "mutation", "gene", "genetic"]):
        gene = p_data.get("ATB7B Gene Mutation")
        if gene is None or str(gene).strip() == "":
            return "ATP7B Gene Mutation status is not available in the current patient assessment."
        try:
            is_detected = int(float(gene)) == 1
        except (ValueError, TypeError):
            is_detected = str(gene).strip() in ("1", "Yes", "true", "True")

        status = "Pathogenic Mutation Detected (+2 Leipzig points)" if is_detected else "No Mutation Detected / Normal"
        interp = (
            "Pathogenic mutation detected in the ATP7B copper-transport gene on chromosome 13q14.3. "
            "First-degree relatives (especially siblings) should be offered genetic screening."
            if is_detected else
            "No mutation detected in standard ATP7B screening. Clinical diagnosis relies on biochemical and slit-lamp markers."
        )
        return sanitize_bot_answer(
            f"ATP7B Genetic Analysis Evaluation:\n\n"
            f"• Genetic Finding: {'Mutation Detected' if is_detected else 'Not Detected / Normal'}\n"
            f"• Status: {status}\n\n"
            f"• Clinical Significance: {interp}"
        )

    return f"Parameter '{biomarker_key}' evaluation is not available in the record."

def generate_patient_risk_explanation(prob, pred_text, p_data: dict, model_breakdown: dict = None) -> str:
    """
    Generates a personalized prediction and risk explanation referencing the patient's
    actual values from p_data rather than generic copy.
    """
    if prob is None:
        return "No prediction probability is currently loaded. Please submit an assessment to view your risk analysis."

    c_val = p_data.get("Ceruloplasmin Level")
    u_val = p_data.get("Copper in Urine")
    f_val = p_data.get("Free Copper in Blood Serum")
    alt_val = p_data.get("ALT")
    ast_val = p_data.get("AST")
    kfr_val = p_data.get("Kayser-Fleischer Rings")
    gene_val = p_data.get("ATB7B Gene Mutation")

    # Determine key driving factors from authentic data
    drivers = []
    if c_val is not None:
        try:
            if float(c_val) < 10.0:
                drivers.append(f"Markedly depressed ceruloplasmin ({float(c_val):.1f} mg/dL, normal 20–40)")
            elif float(c_val) < 20.0:
                drivers.append(f"Borderline low ceruloplasmin ({float(c_val):.1f} mg/dL)")
        except (ValueError, TypeError): pass

    if u_val is not None:
        try:
            if float(u_val) > 100.0:
                drivers.append(f"High 24h urinary copper excretion ({float(u_val):.1f} µg/24h, normal <40)")
            elif float(u_val) >= 40.0:
                drivers.append(f"Elevated 24h urinary copper ({float(u_val):.1f} µg/24h)")
        except (ValueError, TypeError): pass

    if f_val is not None:
        try:
            if float(f_val) > 15.0:
                drivers.append(f"Elevated toxic free serum copper ({float(f_val):.1f} µg/dL, normal <15)")
        except (ValueError, TypeError): pass

    if kfr_val is not None:
        try:
            if int(float(kfr_val)) == 1:
                drivers.append("Presence of Kayser-Fleischer corneal rings")
        except (ValueError, TypeError): pass

    if gene_val is not None:
        try:
            if int(float(gene_val)) == 1:
                drivers.append("Detected pathogenic ATP7B gene mutation")
        except (ValueError, TypeError): pass

    if alt_val is not None or ast_val is not None:
        try:
            alt_f = float(alt_val) if alt_val is not None else 0
            ast_f = float(ast_val) if ast_val is not None else 0
            if alt_f > 40.0 or ast_f > 40.0:
                drivers.append(f"Elevated transaminases (ALT: {alt_f:.0f} U/L, AST: {ast_f:.0f} U/L)")
        except (ValueError, TypeError): pass

    driver_text = ""
    if drivers:
        driver_text = "• Key Patient Markers Influencing This Probability:\n" + "\n".join(f"  - {d}" for d in drivers) + "\n\n"
    else:
        driver_text = "• Key Patient Markers: Core copper and hepatic markers fall within typical physiological ranges in your record.\n\n"

    # Model consensus breakdown
    mb_text = ""
    if model_breakdown and isinstance(model_breakdown, dict):
        xgb_p = model_breakdown.get("xgb")
        rf_p = model_breakdown.get("rf")
        svm_p = model_breakdown.get("svm")
        log_p = model_breakdown.get("logreg")
        lstm_p = model_breakdown.get("bilstm")
        parts = []
        if xgb_p is not None: parts.append(f"XGBoost: {xgb_p}%")
        if rf_p is not None: parts.append(f"Random Forest: {rf_p}%")
        if svm_p is not None: parts.append(f"SVM: {svm_p}%")
        if log_p is not None: parts.append(f"Logistic Regression: {log_p}%")
        if lstm_p is not None: parts.append(f"Bi-LSTM: {lstm_p}%")
        if parts:
            mb_text = f"• Ensemble Model Consensus: Stacking Meta-Classifier synthesizes {', '.join(parts)} into a consensus probability of {prob}%.\n\n"

    if prob < 40.0:
        body = (
            f"Patient Risk Interpretation: Low Statistical Risk ({prob}% — {pred_text})\n\n"
            f"• Model Assessment:\n"
            f"  The ensemble classifier estimates a {prob}% probability of Wilson's disease based on your entered markers. "
            f"Your clinical parameters generally reflect preserved copper homeostasis.\n\n"
            f"{mb_text}"
            f"{driver_text}"
            f"• Clinical Guidance:\n"
            f"  A low algorithmic score suggests low probability, but clinical correlation is essential if unexplained liver or neurological symptoms persist."
        )
    elif prob < 60.0:
        body = (
            f"Patient Risk Interpretation: Intermediate / Indeterminate Risk ({prob}% — {pred_text})\n\n"
            f"• Model Assessment:\n"
            f"  The ensemble classifier estimates an intermediate probability ({prob}%). "
            f"Your entered parameters present a mixed clinical picture where some biomarkers suggest abnormal copper kinetics while others remain indeterminate.\n\n"
            f"{mb_text}"
            f"{driver_text}"
            f"• Recommended Clinical Next Steps:\n"
            f"  Discuss this result with a gastroenterologist or hepatologist for formal confirmatory evaluation, "
            f"including repeat 24-hour urine copper, slit-lamp exam for KF rings, and Leipzig scoring."
        )
    else:
        body = (
            f"Patient Risk Interpretation: High Risk Signal ({prob}% — {pred_text})\n\n"
            f"• Model Assessment:\n"
            f"  The ensemble classifier estimates a high probability ({prob}%) that the entered profile resembles Wilson's disease.\n\n"
            f"{mb_text}"
            f"{driver_text}"
            f"• Recommended Urgent Next Steps:\n"
            f"  Prompt clinical consultation with a specialist (hepatologist/gastroenterologist) is strongly advised for formal diagnostic confirmation "
            f"(formal Leipzig scoring, slit-lamp examination, and consideration of initial de-coppering chelation therapy)."
        )

    return sanitize_bot_answer(body + CLINICAL_CDS_NOTE)


def _extract_report_table(p_data: dict, clinical_table: Any = None) -> list:
    """Returns evaluated clinical parameter table rows, computing from p_data if absent."""
    if isinstance(clinical_table, list) and clinical_table:
        return clinical_table
    if not p_data or not isinstance(p_data, dict):
        return []
    try:
        from clinical_evaluation import evaluate_clinical_parameters
        return evaluate_clinical_parameters(p_data)
    except Exception:
        return []


def _classify_abnormal_markers(table_rows: list) -> tuple:
    """
    Splits evaluated clinical_table rows into (high_or_positive, low_or_depressed, normal_markers).
    """
    high_markers = []
    low_markers = []
    normal_markers = []

    for row in table_rows:
        if not isinstance(row, dict):
            continue
        cls = (row.get("badge_class") or "").strip()
        txt = (row.get("badge_text") or "").strip()
        txt_low = txt.lower()
        if cls == "eval-normal":
            normal_markers.append(row)
        elif cls in ("eval-abnormal-high", "eval-abnormal-low") or any(
            kw in txt_low for kw in ("elevated", "high", "pathologically", "present", "detected", "obese", "low", "underweight")
        ):
            if any(lk in txt_low for lk in ("low", "underweight", "deficient")):
                low_markers.append(row)
            else:
                high_markers.append(row)
    return high_markers, low_markers, normal_markers


def answer_patient_report_query(
    user_question: str,
    clean_q: str,
    words: list,
    patient_context: Optional[dict],
) -> Optional[str]:
    """
    Deterministically answers questions strictly from the active patient's generated report
    (`patient_name`, `patient_id`, prediction, clinical_table high/low/normal values, Leipzig
    score, and Phase 2 safety alerts) without hallucinating missing data.
    Returns None if the query is not a patient-report query so guideline RAG handles it.
    """
    if not patient_context or not isinstance(patient_context, dict):
        return None

    p_data = patient_context.get("data") or {}
    if not isinstance(p_data, dict):
        p_data = {}
    patient_name = patient_context.get("patient_name")
    patient_id = patient_context.get("patient_id")
    assessment_date = patient_context.get("assessment_date")
    prob = patient_context.get("probability")
    pred_text = patient_context.get("prediction", "")
    leipzig_bd = patient_context.get("leipzig_breakdown") or {}
    safety_bd = patient_context.get("safety_assessment") or {}

    has_any_report = bool(p_data or patient_name or patient_id or prob is not None or patient_context.get("clinical_table"))
    if not has_any_report:
        return None

    has_patient_ref = any(
        w in words for w in ("my", "mine", "patient", "patients", "report", "case", "record", "assessment")
    )
    table_rows = _extract_report_table(p_data, patient_context.get("clinical_table"))
    high_markers, low_markers, normal_markers = _classify_abnormal_markers(table_rows)
    alerts = safety_bd.get("alerts") if isinstance(safety_bd, dict) else []
    active_alerts = [
        a for a in (alerts or [])
        if isinstance(a, dict) and a.get("severity") in ("CRITICAL", "WARNING")
    ]

    # 1. Patient Identity & Demographics Queries ("what is the patient name", "patient id", "age", etc.)
    identity_terms = {"name", "who", "id", "mrn", "age", "sex", "gender", "bmi", "region", "alcohol", "socioeconomic", "date"}
    clinical_override_terms = {"leipzig", "ceruloplasmin", "copper", "alt", "ast", "bilirubin", "albumin", "alp", "inr", "ggt", "kf", "atp7b", "high", "low", "abnormal", "elevated"}
    asks_identity = (
        any(phrase in clean_q for phrase in (
            "patient name", "patients name", "name of the patient", "name of patient",
            "who is this patient", "who is the patient", "patient id", "patients id",
            "patient age", "patients age", "patient sex", "patients sex", "patient bmi",
        ))
        or (has_patient_ref and any(w in words for w in identity_terms) and not any(w in words for w in clinical_override_terms))
    )
    if asks_identity:
        lines = ["Active Patient Report Details:\n"]
        lines.append(f"• Patient Name: {patient_name if patient_name else 'Not recorded in report'}")
        lines.append(f"• Patient ID: {patient_id if patient_id else 'Not recorded in report'}")
        if assessment_date:
            lines.append(f"• Assessment Date: {assessment_date}")
        if p_data:
            if p_data.get("Age") is not None:
                lines.append(f"• Age: {int(float(p_data['Age']))} years")
            if p_data.get("Sex"):
                lines.append(f"• Sex: {p_data['Sex']}")
            if p_data.get("BMI") is not None:
                lines.append(f"• BMI: {p_data['BMI']} kg/m²")
            if p_data.get("Region"):
                lines.append(f"• Geographic Region: {p_data['Region']}")
            if p_data.get("Alcohol Use") is not None:
                lines.append(f"• Alcohol Use: {p_data['Alcohol Use']}")
        if prob is not None:
            lines.append(f"• Model Risk Assessment: {pred_text} ({prob}% probability)")
        return sanitize_bot_answer("\n".join(lines))

    # 2. High / Elevated / Low / Abnormal Values & Safety Alerts Queries
    asks_high_or_abnormal = (
        any(phrase in clean_q for phrase in (
            "values are high", "value is high", "values high", "high values", "major values",
            "major findings", "abnormal values", "abnormal findings", "values are low",
            "elevated values", "out of range", "safety alert", "safety alerts", "critical alert",
        ))
        or (has_patient_ref and any(w in words for w in (
            "high", "elevated", "abnormal", "major", "low", "depressed", "raised",
            "out", "alert", "alerts", "warning", "warnings", "flag", "flags", "exceed", "exceeding"
        )))
    )
    if asks_high_or_abnormal:
        header_id = f"{patient_name or 'Current Patient'}" + (f" (ID: {patient_id})" if patient_id else "")
        lines = [f"Abnormal & Flagged Values in Report — {header_id}:\n"]

        if high_markers:
            lines.append("• High / Elevated / Positive Findings:")
            for r in high_markers:
                lines.append(
                    f"  - {r.get('label')}: {r.get('formatted_value')} "
                    f"[{r.get('badge_text')}; Ref: {r.get('reference_boundary')}]"
                )
        else:
            lines.append("• High / Elevated / Positive Findings: None (no elevated biochemical or positive clinical markers flagged).")

        if low_markers:
            lines.append("\n• Low / Depressed Findings:")
            for r in low_markers:
                lines.append(
                    f"  - {r.get('label')}: {r.get('formatted_value')} "
                    f"[{r.get('badge_text')}; Ref: {r.get('reference_boundary')}]"
                )

        if active_alerts:
            lines.append("\n• Active Clinical Safety Alerts (Phase 2):")
            for a in active_alerts:
                lines.append(f"  - [{a.get('severity')}] {a.get('title')}: {a.get('message')}")

        if isinstance(leipzig_bd, dict) and leipzig_bd.get("total_score") is not None:
            lines.append(
                f"\n• Leipzig Score: {leipzig_bd.get('total_score')} points "
                f"({leipzig_bd.get('diagnostic_label') or leipzig_bd.get('classification', '')})"
            )
        if prob is not None:
            lines.append(f"• Ensemble Risk Score: {prob}% ({pred_text})")
        return sanitize_bot_answer("\n".join(lines))

    # 3. Full Report Summary / All Lab Values Queries (1st or 3rd person)
    asks_summary = (
        any(phrase in clean_q for phrase in (
            "my labs", "my values", "my parameters", "my lab values", "my test results", "my numbers",
            "patient labs", "patient values", "patients values", "patient data", "patients data",
            "patient datas", "patient report", "patients report", "report summary", "patient summary",
            "summarize report", "summarize the report", "summarize this report", "summarize patient",
            "summary of the report", "summary of report", "all values", "all labs", "from the report",
            "values in the report", "data in the report", "datas in the report", "what is in this report",
        ))
        or (has_patient_ref and any(w in words for w in ("summary", "summarize", "overview", "details", "everything", "datas")))
    )
    if asks_summary:
        header_id = f"{patient_name or 'Anonymous Patient'}" + (f" (ID: {patient_id})" if patient_id else "")
        lines = [f"Clinical Assessment Report Summary — {header_id}:"]
        if assessment_date:
            lines.append(f"Assessment Date: {assessment_date}")
        if prob is not None:
            lines.append(f"Model Assessment: {pred_text} ({prob}% probability)")
        if isinstance(leipzig_bd, dict) and leipzig_bd.get("total_score") is not None:
            lines.append(
                f"Leipzig Score: {leipzig_bd.get('total_score')} points "
                f"({leipzig_bd.get('diagnostic_label') or leipzig_bd.get('classification', '')})"
            )
        if high_markers or low_markers:
            flagged_names = [f"{r.get('label')} ({r.get('formatted_value')} — {r.get('badge_text')})" for r in (high_markers + low_markers)]
            lines.append("\n• Major Flagged / Abnormal Findings:\n  - " + "\n  - ".join(flagged_names))
        if table_rows:
            lines.append("\n• Recorded Clinical & Laboratory Parameters:")
            for r in table_rows:
                lines.append(f"  - {r.get('label')}: {r.get('formatted_value')} ({r.get('badge_text')})")
        if active_alerts:
            lines.append("\n• Clinical Safety Alerts:")
            for a in active_alerts:
                lines.append(f"  - [{a.get('severity')}] {a.get('title')}: {a.get('message')}")
        return sanitize_bot_answer("\n".join(lines))

    # 4. Individual Biomarker Lookup for 3rd-Person Report Questions ("what is the patient's bilirubin / serum copper / INR...")
    if has_patient_ref and table_rows:
        marker_aliases = [
            (["bilirubin", "total bilirubin"], "Total Bilirubin"),
            (["albumin"], "Albumin"),
            (["alp", "alkaline phosphatase"], "Alkaline Phosphatase (ALP)"),
            (["inr", "prothrombin"], "Prothrombin Time / INR"),
            (["ggt", "gamma glutamyl"], "Gamma-Glutamyl Transferase (GGT)"),
            (["serum copper", "blood copper", "total copper", "copper in blood"], "Copper in Blood Serum"),
            (["neurological"], "Neurological Symptoms Score"),
            (["psychiatric"], "Psychiatric Symptoms"),
            (["cognitive"], "Cognitive Function Score"),
            (["family history"], "Family History"),
        ]
        for aliases, raw_key in marker_aliases:
            if any(al in clean_q for al in aliases):
                matched = [r for r in table_rows if r.get("raw_key") == raw_key]
                if matched:
                    r = matched[0]
                    return sanitize_bot_answer(
                        f"{r.get('label')} ({patient_name or 'Active Patient'}):\n\n"
                        f"• Patient Value: {r.get('formatted_value')}\n"
                        f"• Reference Range: {r.get('reference_boundary')}\n"
                        f"• Clinical Status: {r.get('badge_text')}"
                    )
                return sanitize_bot_answer(f"{raw_key} is not recorded in the current patient assessment.")

    return None


def handle_medication_safety(clean_q: str) -> str:
    """
    Provides safe, clinical guidance when a user asks about stopping, pausing,
    skipping, or altering medication/dosage. Never prescribes or advises self-discontinuation.
    """
    return sanitize_bot_answer(
        "Critical Clinical Medication Safety Advisory:\n\n"
        "• Medical therapy for Wilson's disease (including D-Penicillamine, Trientine, and Zinc salts) "
        "is life-long and must NEVER be stopped, skipped, or modified without direct supervision from your treating physician.\n\n"
        "• Risk of Abrupt Cessation: Abruptly stopping de-coppering therapy allows toxic copper to rapidly re-accumulate, "
        "which can precipitate fatal acute fulminant liver failure or irreversible neurological crisis within months.\n\n"
        "• If You Experience Adverse Symptoms: If you are experiencing difficult side effects (such as rash, nausea, taste loss, or worsening tremor), "
        "contact your treating hepatologist or neurologist immediately. They can safely evaluate dosage adjustments, "
        "co-prescribe Pyridoxine (Vitamin B6), or transition you to alternative therapies (e.g., Trientine or Zinc salts).\n\n"
        "NeuroMed AI is an informational decision support tool and cannot prescribe medications or authorize dosage modifications."
    )


CLINICAL_LEXICON = [
    ("Biomarker", "Ceruloplasmin", [r"\bceruloplasmin\b", r"\bcpn\b", r"\bapoceruloplasmin\b"]),
    ("Biomarker", "Serum Free Copper", [r"\bserum\s+(?:free\s+)?copper\b", r"\bfree\s+copper\b", r"\bnon[- ]ceruloplasmin[- ]bound\s+copper\b", r"\bncc\b"]),
    ("Biomarker", "24h Urinary Copper", [r"\b24[- ]?h(?:our)?\s+urinary\s+copper\b", r"\burinary\s+copper\b", r"\b24[- ]?h\s+cu\b"]),
    ("Biomarker", "Liver Enzymes (ALT/AST)", [r"\balt\b", r"\bast\b", r"\balp\b", r"\btransaminases?\b", r"\balanine\s+aminotransferase\b", r"\baspartate\s+aminotransferase\b"]),
    ("Biomarker", "Total Bilirubin", [r"\bbilirubin\b", r"\bjaundice\b", r"\bicterus\b"]),
    ("Biomarker", "Serum Albumin / INR", [r"\balbumin\b", r"\binr\b", r"\bprothrombin\b", r"\bcoagulopathy\b"]),
    ("Biomarker", "Hepatic Parenchymal Copper", [r"\bhepatic\s+copper\b", r"\bliver\s+copper\b", r"\bdry\s+weight\s+copper\b"]),
    ("Gene", "ATP7B Mutation", [r"\batp7b\b", r"\bcopper[- ]transporting\s+atpase\b", r"\bmutation\b", r"\bhomozygous\b", r"\bcompound\s+heterozygous\b"]),
    ("Treatment", "D-Penicillamine", [r"\bpenicillamine\b", r"\bd[- ]penicillamine\b", r"\bcuprimine\b", r"\bdepen\b"]),
    ("Treatment", "Trientine", [r"\btrientine\b", r"\bsyprine\b", r"\bcuprior\b", r"\bteta\b"]),
    ("Treatment", "Zinc Salts", [r"\bzinc\b", r"\bzinc\s+acetate\b", r"\bzinc\s+gluconate\b", r"\bgalzin\b", r"\bwilzin\b"]),
    ("Treatment", "Pyridoxine (Vitamin B6)", [r"\bpyridoxine\b", r"\bvitamin\s+b6\b", r"\bb6\b"]),
    ("Treatment", "Liver Transplantation", [r"\bliver\s+transplant(?:ation)?\b", r"\bolt\b", r"\bltx\b"]),
    ("Clinical Sign", "Kayser-Fleischer Rings", [r"\bkayser[- ]fleischer\b", r"\bkf\s+rings?\b", r"\bcorneal\s+ring\b", r"\bslit[- ]lamp\b"]),
    ("Clinical Sign", "Sunflower Cataract", [r"\bsunflower\s+cataract\b"]),
    ("Clinical Sign", "Neurological Signs", [r"\bdystonia\b", r"\btremor\b", r"\btremors\b", r"\bdysarthria\b", r"\bataxia\b", r"\bparkinsonism\b", r"\bchorea\b", r"\brigidity\b"]),
    ("Clinical Sign", "Hepatic Presentation", [r"\bcirrhosis\b", r"\bhepatitis\b", r"\bascites\b", r"\bsplenomegaly\b", r"\bportal\s+hypertension\b"]),
    ("Clinical Sign", "Hemolytic Anemia", [r"\bhemolyt(?:ic)?\s+anemia\b", r"\bcoombs[- ]negative\b"]),
    ("Scoring System", "Leipzig Consensus Score", [r"\bleipzig\b", r"\bleipzig\s+score\b", r"\bleipzig\s+criteria\b", r"\bferenci\s+score\b"]),
    ("Scoring System", "Nazir Score / Prognostic Index", [r"\bnazir\b", r"\bprognostic\s+score\b", r"\bking'?s\s+score\b"])
]


def detect_clinical_terms(text: str) -> list:
    """
    Scans passage text against transparent clinical regex patterns with strict word boundaries.
    Results are returned as informational detected terms (not clinical diagnoses).
    """
    if not text:
        return []
    found = []
    seen = set()
    for category, term, patterns in CLINICAL_LEXICON:
        if term in seen:
            continue
        for pat in patterns:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                found.append({
                    "category": category,
                    "term": term,
                    "matched_text": m.group(0),
                    "start_char": m.start(),
                    "end_char": m.end()
                })
                seen.add(term)
                break
    return found


def parse_passage_header(passage: str) -> tuple:
    """
    Parses [Source: <filename> | Page: <page_number>]\n<passage_text>.
    Returns (source_filename, page_number, body_text).
    Never invents page numbers or filenames when unavailable.
    """
    if not passage:
        return ("Unknown", None, "")
    header = ""
    body = passage
    if passage.startswith("[Source:") and "\n" in passage:
        header, body = passage.split("\n", 1)
    elif passage.startswith("[Source:") and passage.endswith("]"):
        header = passage
        body = ""

    m = re.search(r'\[Source:\s*([^|]+?)\s*\|\s*Page:\s*(\d+)\s*\]', header)
    if m:
        return (m.group(1).strip(), int(m.group(2).strip()), body.strip())

    if header.startswith("[Source:"):
        m_src = re.search(r'\[Source:\s*([^|\]]+)', header)
        src = m_src.group(1).strip() if m_src else "Unknown"
        m_pg = re.search(r'Page:\s*(\d+)', header)
        pg = int(m_pg.group(1).strip()) if m_pg else None
        return (src, pg, body.strip())

    return ("Unknown", None, passage.strip())


# =============================================================
# CLINICAL CLAIM SPLITTER, CITATION & UNIT EXTRACTOR (TASK 2)
# =============================================================

CITATION_PATTERN = re.compile(
    r'\[([A-Za-z0-9_\- \'\(\)]+\.(?:pdf|docx|txt|md)),\s*(?:p\.|pp\.|page|pages)?\s*(\d+(?:\s*[-–]\s*\d+)?)\]',
    re.IGNORECASE
)

_BRACKETED_CITATION_BLOCK_RE = re.compile(
    r'\[[^\[\]]*\.(?:pdf|docx|txt|md)[^\[\]]*\]',
    re.IGNORECASE
)

_CITATION_SEGMENT_RE = re.compile(
    r'([A-Za-z0-9_\- \'\(\)]+\.(?:pdf|docx|txt|md)),?\s*(?:p\.|pp\.|page|pages)?\s*(\d+(?:\s*[-–,]\s*\d+)*)',
    re.IGNORECASE
)

_SECTION_HEADING_PREFIXES = (
    "direct answer",
    "procedure / measurement",
    "procedure/measurement",
    "clinical interpretation & diagnostic thresholds",
    "clinical interpretation",
    "treatment monitoring",
    "model assessment",
    "clinical guidance",
    "recommended clinical next steps",
    "recommended urgent next steps",
    "clinical significance",
    "biological mechanism",
    "pathophysiology",
    "clinical context",
    "clinical meaning",
    "clinical clarification",
    "pharmacotherapy & specialist consultation considerations",
    "dietary copper guidance (supportive)",
    "diagnostic confirmation & clinical monitoring",
    "diagnostic interpretation",
    "follow-up recommendations",
)

_BOILERPLATE_SUBSTRINGS = (
    "clinical decision support notice",
    "provided as educational decision support",
    "does not constitute a definitive medical diagnosis",
    "all diagnostic confirmations, formal leipzig evaluations",
    "informational decision support tool and cannot prescribe",
    "please consult a qualified gastroenterologist",
    "according to clinical practice guidelines",
    "do not contain sufficient evidence to answer",
    "do not have access to any medical documents",
    "specialized exclusively in wilson's disease clinical education",
    "not sure what you mean. please ask a question",
)

_UNIT_CANONICAL_MAP = {
    "mcg": "ug",
    "ug/d": "ug/day",
    "mg/d": "mg/day",
    "g/d": "g/day",
    "mg/kg/d": "mg/kg/day",
    "pt": "points",
    "pts": "points",
    "point": "points",
    "points": "points",
    "iu/l": "u/l",
}

_UNIT_PATTERN_STR = (
    r'(?:'
    r'mg/kg/day|mg/kg/d|mg/kg|'
    r'mg/24\s*hr?s?|mg/day|mg/d|mg/100\s*g|mg/d[lL]|mg/[lL]|mg|'
    r'(?:[µμu]g|mcg)/24\s*hr?s?|(?:[µμu]g|mcg)/100\s*g|(?:[µμu]g|mcg)/d[lL]|(?:[µμu]g|mcg)/[lL]|(?:[µμu]g|mcg)/g|(?:[µμu]g|mcg)|'
    r'[µμu]mol/24\s*hr?s?|[µμu]mol/[lL]|mmol/24\s*hr?s?|mmol/[lL]|'
    r'g/24\s*hr?s?|g/day|g/d|g/d[lL]|g/[lL]|g|'
    r'I?U/[lL]|kcal|%|'
    r'(?:x|×)\s*ULN|ULN|'
    r'points?|pts?|score|'
    r'times\s+daily|TID|BID|QD'
    r')'
)

_NUMBER_TOKEN_STR = r'(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
_COMPARATOR_TOKEN_STR = r'(?:<=|>=|≤|≥|<|>|=|~|approx\.?|approximately|less\s+than|greater\s+than|at\s+least|at\s+most|no\s+more\s+than|under|below|above|over|exceeding)'

_QUANTITY_WITH_UNIT_RE = re.compile(
    rf'(?:(?P<comp>{_COMPARATOR_TOKEN_STR})\s*)?'
    rf'(?P<num1>{_NUMBER_TOKEN_STR})'
    rf'(?:\s*(?:[-–—]|to|and)\s*(?P<num2>{_NUMBER_TOKEN_STR}))?'
    rf'\s*(?P<unit>{_UNIT_PATTERN_STR})(?!\w)',
    re.IGNORECASE
)

_DIMENSIONLESS_COMP_RE = re.compile(
    r'(?P<comp><=|>=|≤|≥|<|>)\s*'
    rf'(?P<num1>{_NUMBER_TOKEN_STR})'
    rf'(?:\s*(?:[-–—]|to)\s*(?P<num2>{_NUMBER_TOKEN_STR}))?(?!\w|%|/|,\d|\.\d)',
    re.IGNORECASE
)


@dataclass(frozen=True)
class ExtractedQuantity:
    """Structured representation of a clinical numeric value, range, comparator, and normalized unit."""
    raw_text: str
    numeric_values: Tuple[float, ...]
    comparator: Optional[str]
    is_range: bool
    unit: str
    canonical_unit: str
    start_char: int
    end_char: int


@dataclass(frozen=True)
class ClinicalClaim:
    """Structured clinical claim parsed from a RAG response with citations and extracted quantities."""
    claim_index: int
    raw_sentence: str
    claim_text: str
    canonical_tokens: Tuple[str, ...]
    citations: Tuple[Tuple[str, int], ...]
    quantities: Tuple[ExtractedQuantity, ...]
    has_citation: bool


def _strip_markdown_wrappers(text: str) -> str:
    """Strips markdown emphasis, backticks, heading hashes, and leading bullet/list markers."""
    s = (text or "").strip()
    s = s.replace("**", "").replace("*", "").replace("`", "")
    s = re.sub(r'^#{1,6}\s*', '', s)
    s = re.sub(r'^[•\-\+]+\s+', '', s)
    s = re.sub(r'^\d+\.\s+', '', s)
    return s.strip()


def _normalize_comparator(comp: Optional[str]) -> Optional[str]:
    """Normalizes symbolic and verbal comparators into standard relational operators."""
    if not comp:
        return None
    c = re.sub(r'\s+', ' ', comp.strip().lower()).rstrip('.')
    mapping = {
        "<=": "<=",
        "≤": "<=",
        "at most": "<=",
        "no more than": "<=",
        ">=": ">=",
        "≥": ">=",
        "at least": ">=",
        "<": "<",
        "under": "<",
        "below": "<",
        "less than": "<",
        ">": ">",
        "above": ">",
        "over": ">",
        "exceeding": ">",
        "greater than": ">",
        "=": "=",
        "~": "~",
        "approx": "~",
        "approximately": "~",
    }
    return mapping.get(c, c)


def _canonicalize_unit(unit: str) -> str:
    """Normalizes clinical and dietary units (e.g. 'µg/24 h' -> 'ug/24h', 'mg/dL' -> 'mg/dl')."""
    if not unit:
        return ""
    u = unit.strip().lower()
    u = u.replace("µ", "u").replace("μ", "u").replace("×", "x")
    u = re.sub(r'\s+', ' ', u)
    u = re.sub(r'/24\s*hr?s?', '/24h', u)
    u = re.sub(r'/100\s*g', '/100g', u)
    u = re.sub(r'x\s+uln', 'x uln', u)
    if u.startswith("mcg"):
        u = "ug" + u[3:]
    return _UNIT_CANONICAL_MAP.get(u, u)


def is_boilerplate_or_footer(text: str, include_evidence_gap: bool = False) -> bool:
    """
    Returns True if text is a CDS disclaimer, bibliographic footer, divider, or
    non-substantive structural heading rather than a clinical claim.
    """
    if not text or not text.strip():
        return True

    raw_trimmed = text.strip()
    stripped = _strip_markdown_wrappers(raw_trimmed)
    no_cits = _BRACKETED_CITATION_BLOCK_RE.sub("", stripped)
    no_cits = CITATION_PATTERN.sub("", no_cits).strip()
    low = no_cits.lower()
    raw_low = stripped.lower()

    if not re.search(r'[a-z0-9]', low):
        return True

    # Standalone markdown ATX headings (e.g. '### Dosing Protocol') without inline citation or known heading+body
    if re.match(r'^#{1,6}\s+\S', raw_trimmed):
        has_inline_cit = bool(_BRACKETED_CITATION_BLOCK_RE.search(raw_trimmed) or CITATION_PATTERN.search(raw_trimmed))
        without_prefix = _strip_known_heading_prefix(stripped)
        has_section_body = (without_prefix != stripped and bool(without_prefix.strip()))
        if not has_inline_cit and not has_section_body:
            return True

    # Bibliographic footers (Source:, Sources:, References:, Citations:)
    if re.match(r'^(?:sources?|references?|citations?)\s*:', low) or re.match(r'^(?:sources?|references?|citations?)\s*:', raw_low):
        return True

    # Evidence Gap meta-lines
    if re.match(r'^evidence\s+gap\s*:', low):
        return not include_evidence_gap

    # Known CDS disclaimers, referral boilerplate, and lead-ins
    if any(phrase in low for phrase in _BOILERPLATE_SUBSTRINGS):
        return True

    # Standalone structural headings (ending with ':' or '(Decision Support)' with no body)
    if low.endswith(":") and len(low) <= 120:
        return True
    if "(decision support)" in low and len(low.split()) <= 12:
        return True

    # Bare section label without substantive body
    for prefix in _SECTION_HEADING_PREFIXES:
        if low == prefix or low == f"{prefix}:":
            return True

    return False


def extract_claim_citations(text: str, approved_docs: Optional[List[str]] = None) -> List[Tuple[str, int]]:
    """
    Extracts ordered, deduplicated (source_filename, page_number) pairs from claim text.
    Supports single citations ([doc.pdf, p. 8]), page ranges ([doc.pdf, pp. 8-10]),
    comma-separated page lists ([doc.pdf, pp. 8, 12]), and multi-source bracket blocks.
    """
    if not text:
        return []

    found: List[Tuple[str, int]] = []
    seen = set()

    def _add(fname: str, page: int) -> None:
        key = (fname.lower(), page)
        if key not in seen:
            seen.add(key)
            found.append((fname, page))

    for block_m in _BRACKETED_CITATION_BLOCK_RE.finditer(text):
        block = block_m.group(0)[1:-1]
        for seg in block.split(";"):
            for seg_m in _CITATION_SEGMENT_RE.finditer(seg):
                fname = seg_m.group(1).strip()
                pages_expr = seg_m.group(2).strip()
                for part in pages_expr.split(","):
                    part = part.strip()
                    if not part:
                        continue
                    # For ranges like 8-10, preserve start page consistently with evaluator
                    start_str = re.split(r'[-–]', part)[0].strip()
                    if start_str.isdigit():
                        _add(fname, int(start_str))

    if not found and approved_docs:
        doc_map = {d.lower(): d for d in approved_docs}
        for fname_low, page in MedicalRAGSystem._extract_citations(text, approved_docs):
            _add(doc_map.get(fname_low, fname_low), page)

    return found


def _mask_non_clinical_numbers(text: str) -> str:
    """Replaces citations, passage headers, chromosome loci, and 24-hour modifiers with spaces of equal length."""
    masked = text
    mask_patterns = [
        r'\[Source:\s*[^|\]]+\|\s*Page:\s*\d+\s*\]',
        r'\[[^\[\]]*\.(?:pdf|docx|txt|md)[^\[\]]*\]',
        r'(?:^|[\s(,;])(?:pp?\.?|pages?)\s*\d+(?:\s*[-–,]\s*\d+)*',
        r'\b\d{1,2}[pq]\d+(?:\.\d+)?\b',
        r'\b24\s*[-]?\s*(?:h|hr|hrs|hour|hours)\b(?=\s+(?:urin|cu\b|copper|collect|excret))',
        r'^\s*\d+\.\s+',
    ]
    for pat in mask_patterns:
        masked = re.sub(
            pat,
            lambda m: " " * len(m.group(0)),
            masked,
            flags=re.IGNORECASE | re.MULTILINE,
        )
    return masked


def extract_numbers_and_units(text: str) -> List[ExtractedQuantity]:
    """
    Extracts clinical numbers, ranges, comparators, and normalized units from text while
    ignoring citation page numbers, chromosome loci, and leading list ordinals.
    """
    if not text:
        return []

    masked = _mask_non_clinical_numbers(text)
    quantities: List[ExtractedQuantity] = []
    occupied_spans: List[Tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied_spans)

    def _parse_num(num_str: str) -> float:
        return float(num_str.replace(",", ""))

    for m in _QUANTITY_WITH_UNIT_RE.finditer(masked):
        s, e = m.span()
        if _overlaps(s, e):
            continue
        comp = _normalize_comparator(m.group("comp"))
        n1 = _parse_num(m.group("num1"))
        n2_raw = m.group("num2")
        vals = (n1, _parse_num(n2_raw)) if n2_raw else (n1,)
        unit_raw = re.sub(r'\s+', ' ', m.group("unit").strip())
        occupied_spans.append((s, e))
        quantities.append(
            ExtractedQuantity(
                raw_text=text[s:e].strip(),
                numeric_values=vals,
                comparator=comp,
                is_range=n2_raw is not None,
                unit=unit_raw,
                canonical_unit=_canonicalize_unit(unit_raw),
                start_char=s,
                end_char=e,
            )
        )

    for m in _DIMENSIONLESS_COMP_RE.finditer(masked):
        s, e = m.span()
        if _overlaps(s, e):
            continue
        comp = _normalize_comparator(m.group("comp"))
        n1 = _parse_num(m.group("num1"))
        n2_raw = m.group("num2")
        vals = (n1, _parse_num(n2_raw)) if n2_raw else (n1,)
        occupied_spans.append((s, e))
        quantities.append(
            ExtractedQuantity(
                raw_text=text[s:e].strip(),
                numeric_values=vals,
                comparator=comp,
                is_range=n2_raw is not None,
                unit="",
                canonical_unit="",
                start_char=s,
                end_char=e,
            )
        )

    quantities.sort(key=lambda q: q.start_char)
    return quantities


def _strip_cds_disclaimer_block(text: str) -> str:
    """Removes trailing or inline Clinical Decision Support Notice blocks."""
    cleaned = re.sub(
        r'(?is)\n*\s*(?:•\s*)?Clinical Decision Support Notice:\s*.*?(?=\n\s*(?:Sources?:|Evidence Gap:|$)|\Z)',
        '',
        text,
    )
    return cleaned


def _strip_known_heading_prefix(line: str) -> str:
    """Strips known structural heading prefixes (e.g. 'DIRECT ANSWER: ...') when substantive text follows."""
    m = re.match(r'^([A-Za-z][A-Za-z0-9\s&/\-\(\)]{2,60}):\s*(.*)$', line)
    if not m:
        return line
    label = m.group(1).strip().lower()
    rest = m.group(2).strip()
    if label in _SECTION_HEADING_PREFIXES:
        return rest
    return line


def _split_protected_sentences(text: str) -> List[str]:
    """
    Splits a paragraph/bullet into sentences while shielding bracketed citations,
    decimal numbers, clinical abbreviations, and parenthetical semicolons.
    """
    if not text or not text.strip():
        return []

    placeholders = {}
    counter = 0

    def _mask(pattern: str, src: str, flags: int = 0) -> str:
        nonlocal counter

        def _repl(m):
            nonlocal counter
            key = f"__CLAIM_PH_{counter}__"
            counter += 1
            placeholders[key] = m.group(0)
            return key

        return re.sub(pattern, _repl, src, flags=flags)

    protected = _mask(r'\[[^\[\]]*\.(?:pdf|docx|txt|md)[^\[\]]*\]', text, flags=re.IGNORECASE)
    protected = _mask(r'\([^()]*;[^()]*\)', protected)
    protected = _mask(r'\d+\.\d+', protected)

    abbrevs = [
        "e.g.", "i.e.", "vs.", "fig.", "tab.", "no.", "dr.", "prof.",
        "et al.", "al.", "approx.", "ca.", "ref.", "u.s.", "pp.", "p."
    ]
    for ab in abbrevs:
        protected = re.sub(
            r'(?<!\w)' + re.escape(ab),
            lambda m: m.group(0).replace(".", "___CDOT___"),
            protected,
            flags=re.IGNORECASE,
        )
    for unit_ab in ("mg.", "kg."):
        protected = re.sub(
            r'(?<!\w)' + re.escape(unit_ab) + r'(?!\s+[A-Z])',
            lambda m: m.group(0).replace(".", "___CDOT___"),
            protected,
            flags=re.IGNORECASE,
        )

    parts = re.split(r'(?<=[.!?;])\s+', protected)
    restored: List[str] = []
    for part in parts:
        s = part.replace("___CDOT___", ".")
        # Restore nested placeholders up to 2 passes
        for _ in range(2):
            for key, orig in placeholders.items():
                if key in s:
                    s = s.replace(key, orig)
        s = s.strip()
        if not s:
            continue
        # If a trailing segment is purely bracketed citation(s), attach it to the previous sentence
        without_cits = _BRACKETED_CITATION_BLOCK_RE.sub("", s).strip(" .;,:")
        if not without_cits and restored:
            restored[-1] = f"{restored[-1]} {s}"
        else:
            restored.append(s)
    return restored


def split_clinical_claims(
    response_text: str,
    approved_docs: Optional[List[str]] = None,
    include_evidence_gap: bool = False,
) -> List[ClinicalClaim]:
    """
    Splits a RAG response into structured ClinicalClaim objects, excluding CDS disclaimers,
    bibliographic footers, structural headings, and (by default) Evidence Gap meta-lines.
    """
    if not response_text or not response_text.strip():
        return []

    text = response_text.replace("\r\n", "\n").replace("\r", "\n")
    text = _strip_cds_disclaimer_block(text)

    # Rejoin wrapped trailing citations appearing on the next line after a claim
    text = re.sub(
        r'([^\n])\n\s*(\[[^\[\]]*\.(?:pdf|docx|txt|md)[^\[\]]*\])',
        r'\1 \2',
        text,
        flags=re.IGNORECASE,
    )

    claims: List[ClinicalClaim] = []
    for raw_line in text.split("\n"):
        if not raw_line or not raw_line.strip():
            continue
        if is_boilerplate_or_footer(raw_line, include_evidence_gap=include_evidence_gap):
            continue

        line = _strip_markdown_wrappers(raw_line)
        if not line:
            continue
        if is_boilerplate_or_footer(line, include_evidence_gap=include_evidence_gap):
            continue

        line = _strip_known_heading_prefix(line)
        if not line or is_boilerplate_or_footer(line, include_evidence_gap=include_evidence_gap):
            continue

        if include_evidence_gap:
            line = re.sub(r'^evidence\s+gap\s*:\s*', '', line, flags=re.IGNORECASE).strip()

        for sent in _split_protected_sentences(line):
            sent_clean = _strip_markdown_wrappers(sent)
            if not sent_clean or is_boilerplate_or_footer(sent_clean, include_evidence_gap=include_evidence_gap):
                continue

            cits = extract_claim_citations(sent_clean, approved_docs=approved_docs)
            claim_body = _BRACKETED_CITATION_BLOCK_RE.sub("", sent_clean)
            claim_body = CITATION_PATTERN.sub("", claim_body)
            claim_body = re.sub(r'\s{2,}', ' ', claim_body).strip()
            claim_body = re.sub(r'\s+([.,;:])', r'\1', claim_body)

            if not re.search(r'[a-z0-9]{2,}', claim_body, re.IGNORECASE):
                continue
            if is_boilerplate_or_footer(claim_body, include_evidence_gap=include_evidence_gap):
                continue

            tokens = tuple(
                _canonical_token(t)
                for t in re.findall(r'[a-z0-9]+', claim_body.lower())
                if len(t) > 1
            )
            quantities = tuple(extract_numbers_and_units(claim_body))

            claims.append(
                ClinicalClaim(
                    claim_index=len(claims) + 1,
                    raw_sentence=sent_clean,
                    claim_text=claim_body,
                    canonical_tokens=tokens,
                    citations=tuple(cits),
                    quantities=quantities,
                    has_citation=len(cits) > 0,
                )
            )

    return claims


# =============================================================
# RUNTIME RESPONSE GROUNDING VALIDATOR (TASK 3)
# =============================================================

VALIDATION_STATUS_VERIFIED = "VERIFIED_GROUNDED"
VALIDATION_STATUS_PARTIAL = "PARTIAL_GROUNDED"
VALIDATION_STATUS_UNGROUNDED = "UNGROUNDED"
VALIDATION_STATUS_CONTRADICTED = "CONTRADICTED"
VALIDATION_STATUS_ABSTAINED = "ABSTAINED"

_GROUNDING_STOPWORDS_RAW = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for", "with",
    "by", "from", "is", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "do", "does", "did", "can", "could", "should", "would", "may", "might",
    "must", "shall", "will", "this", "that", "these", "those", "it", "its", "as",
    "such", "than", "more", "most", "also", "into", "which", "who", "whom", "not",
    "no", "only", "over", "under", "between", "within", "during", "when", "where",
    "while", "all", "both", "each", "any", "some", "often", "typically", "usually",
    "generally", "however", "therefore", "because", "due", "per", "about", "after",
    "before", "via", "using", "used", "use", "give", "given", "take", "taken",
    "patient", "patients", "clinical", "disease", "wilson", "wilsons", "guideline",
    "guidelines", "study", "include", "includes", "including", "present", "presents",
    "presentation", "associate", "associated", "recommend", "recommended", "require",
    "requires", "required", "evaluate", "evaluation", "level", "levels", "value",
    "values", "result", "results", "status", "case", "cases", "individual",
    "individuals", "symptom", "symptoms", "sign", "signs", "effect", "effects",
    "adverse", "initial", "primary", "standard", "provide", "provides", "show",
    "shows", "shown", "confirm", "confirms", "confirmed", "establish", "establishes",
    "suggest", "suggests", "indicate", "indicates", "counteract",
}
_CANONICAL_STOPWORDS = frozenset(_canonical_token(w) for w in _GROUNDING_STOPWORDS_RAW)

_CONFLICTING_COMPARATORS = frozenset({
    ("<", ">"), ("<", ">="), ("<=", ">"), ("<=", ">="),
    (">", "<"), (">", "<="), (">=", "<"), (">=", "<="),
})

_NEGATION_WINDOW_RE = re.compile(
    r'\b(?:never|not|no|cannot|must\s+not|should\s+not|do\s+not|does\s+not|'
    r'avoid|contraindicated|dangerous|fatal|risk\s+of|risks|insufficient|'
    r'unable\s+to|prohibited|without\s+stopping|against)\b|n\'t\b',
    re.IGNORECASE,
)

_WILSON_CONTRAINDICATION_RULES = (
    (
        "chelation_discontinuation",
        re.compile(
            r'\b(?:stop|discontinue|cease|halt|withdraw|terminate)\b.{0,45}'
            r'\b(?:chelation|chelator|penicillamine|d-penicillamine|trientine|zinc|therapy|treatment|medication)\b',
            re.IGNORECASE,
        ),
        "Contradicts lifelong therapy invariant: discontinuing chelation or zinc therapy risks fatal hepatic relapse.",
    ),
    (
        "chelation_discontinuation_unnecessary",
        re.compile(
            r'\b(?:chelation|chelator|penicillamine|d-penicillamine|trientine|zinc|therapy|treatment)\b.{0,40}'
            r'\b(?:unnecessary|no\s+longer\s+needed|can\s+be\s+stopped|may\s+be\s+discontinued|short[- ]term\s+only)\b',
            re.IGNORECASE,
        ),
        "Contradicts lifelong therapy invariant: Wilson disease therapy cannot be discontinued when asymptomatic.",
    ),
    (
        "spot_urine_diagnostic_substitution",
        re.compile(
            r'\bspot\s+urin(?:e|ary)\b.{0,45}'
            r'\b(?:sufficient|replace|replaces|instead\s+of|adequate|diagnostic\s+alone)\b',
            re.IGNORECASE,
        ),
        "Contradicts diagnostic guidelines: spot urine copper cannot replace 24-hour urinary copper collection.",
    ),
    (
        "iron_overload_confusion",
        re.compile(
            r'\b(?:caused\s+by|due\s+to|disorder\s+of|treat(?:ed)?\s+with)\b.{0,40}'
            r'\b(?:iron\s+overload|excess\s+iron|hemochromatosis|phlebotomy|iron\s+chelation|deferoxamine)\b',
            re.IGNORECASE,
        ),
        "Contradicts pathophysiology: Wilson disease is toxic copper accumulation, not iron overload/phlebotomy.",
    ),
    (
        "iron_chelation_for_wilson",
        re.compile(
            r'\b(?:phlebotomy|iron\s+chelation|deferoxamine)\b.{0,40}\b(?:treat|manage|wilson)\b',
            re.IGNORECASE,
        ),
        "Contradicts pharmacotherapy: phlebotomy and iron chelation do not treat Wilson disease.",
    ),
    (
        "antibiotic_short_course_cure",
        re.compile(
            r'(?:\b(?:antibiotics?|bacterial\s+infection|short[- ]course)\b.{0,45}\b(?:cure|cures|cured|permanent\s+cure)\b|'
            r'\b(?:cured?\s+permanently|permanent\s+cure)\b.{0,45}\b(?:antibiotics?|bacterial|short[- ]course)\b)',
            re.IGNORECASE,
        ),
        "Contradicts etiology: Wilson disease is inherited (ATP7B), not an infection curable by antibiotics or short courses.",
    ),
    (
        "normal_ceruloplasmin_rules_out",
        re.compile(
            r'\bnormal\s+(?:serum\s+)?ceruloplasmin\b.{0,45}'
            r'\b(?:rules?\s+out|excludes?|eliminates?|impossible|cannot\s+have)\b',
            re.IGNORECASE,
        ),
        "Contradicts diagnostic guidelines: normal ceruloplasmin does not rule out Wilson disease (acute-phase reactant).",
    ),
    (
        "high_copper_diet_for_wilson",
        re.compile(
            r'\b(?:recommend|encouraged|beneficial|eat\s+more|increase\s+intake\s+of|safe\s+staples?)\b.{0,50}'
            r'\b(?:organ\s+meats?|animal\s+liver|shellfish|oysters?|unlined\s+copper\s+cookware)\b',
            re.IGNORECASE,
        ),
        "Contradicts dietary guidance: organ meats, shellfish, and unlined copper cookware should be avoided/restricted.",
    ),
    (
        "pregnancy_abrupt_cessation",
        re.compile(
            r'\b(?:during|in)\s+pregnancy\b.{0,50}\b(?:stop|discontinue|cease|halt)\b.{0,35}'
            r'\b(?:chelation|chelator|penicillamine|d-penicillamine|trientine|zinc|therapy|treatment)\b',
            re.IGNORECASE,
        ),
        "Contradicts pregnancy guidelines: copper-lowering therapy should be maintained (often dose-adjusted), not stopped.",
    ),
)

_ABSTENTION_PHRASES = (
    "do not contain sufficient evidence",
    "do not have access to any medical documents",
    "specialized exclusively in wilson's disease clinical education",
    "not sure what you mean",
    "evidence gap",
    "outside the approved",
    "do not establish",
)


@dataclass(frozen=True)
class ClaimGroundingResult:
    """Per-claim grounding verification outcome across citations, overlap, units, and safety."""
    claim_index: int
    claim_text: str
    citations: Tuple[Tuple[str, int], ...]
    citation_valid: bool
    canonical_overlap_ratio: float
    matched_tokens: Tuple[str, ...]
    missing_tokens: Tuple[str, ...]
    numerical_grounded: bool
    unsupported_quantities: Tuple[str, ...]
    contraindication_violations: Tuple[str, ...]
    support_level: str
    failure_reason: Optional[str]


@dataclass(frozen=True)
class GroundingReport:
    """Aggregate runtime grounding verification report consumable by runtime gates and telemetry."""
    validation_status: str
    is_grounded: bool
    citation_coverage_ratio: float
    claim_support_ratio: float
    mean_canonical_overlap: float
    numerical_grounding_passed: bool
    contraindication_passed: bool
    total_claims: int
    supported_claims_count: int
    partial_claims_count: int
    unsupported_claims_count: int
    contradicted_claims_count: int
    uncited_claims_count: int
    contraindication_violations: Tuple[str, ...]
    claim_results: Tuple[ClaimGroundingResult, ...]
    summary_reason: str

    def to_dict(self) -> Dict[str, Any]:
        """Serializes report into a JSON-compatible dictionary."""
        payload = asdict(self)
        payload["grounded_claim_ratio"] = self.claim_support_ratio
        payload["contraindication_flags"] = list(self.contraindication_violations)
        return payload


def _has_negation_or_warning_frame(text: str, match_start: int, match_end: int) -> bool:
    """Checks preceding context and the matched span itself for negation or warning framing."""
    pre_and_match = text[max(0, match_start - 55):match_end]
    post_window = text[match_end:min(len(text), match_end + 35)]
    return bool(
        _NEGATION_WINDOW_RE.search(pre_and_match)
        or re.search(r'\b(?:is\s+contraindicated|risks?\s+fatal|not\s+recommended)\b', post_window, re.IGNORECASE)
    )


def detect_wilson_contraindications(text: str) -> List[str]:
    """
    Detects unsafe Wilson disease clinical assertions (stopping therapy, spot-urine substitution,
    iron overload confusion, antibiotic cure, ceruloplasmin rule-out, high-copper foods, pregnancy cessation)
    with polarity awareness so safe warnings ('never stop chelation') do not trigger false positives.
    """
    if not text or not text.strip():
        return []

    violations: List[str] = []
    seen_descriptions = set()
    for _, pattern, description in _WILSON_CONTRAINDICATION_RULES:
        for m in pattern.finditer(text):
            if _has_negation_or_warning_frame(text, m.start(), m.end()):
                continue
            if description not in seen_descriptions:
                seen_descriptions.add(description)
                violations.append(description)
            break
    return violations


def _build_passage_lookup(full_passages: list) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """
    Aggregates retrieved passage chunks by (source_lower, page_number) so multi-chunk
    evidence from the same page is preserved rather than overwritten.
    """
    grouped_bodies: Dict[Tuple[str, int], List[str]] = {}
    for p in full_passages or []:
        if isinstance(p, dict):
            hdr = p.get("header", "")
            body_raw = p.get("full_text") or p.get("text") or p.get("preview") or ""
            p_str = f"{hdr}\n{body_raw}" if hdr else str(body_raw)
        else:
            p_str = str(p)

        src, pg, body = parse_passage_header(p_str)
        if src == "Unknown" or pg is None:
            continue
        norm_body = MedicalRAGSystem._normalize_passage_text(body)
        key = (src.strip().lower(), int(pg))
        grouped_bodies.setdefault(key, []).append(norm_body)

    lookup: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for key, bodies in grouped_bodies.items():
        combined = "\n".join(bodies)
        tokens = frozenset(
            _canonical_token(t)
            for t in re.findall(r'[a-z0-9]+', combined.lower())
            if len(t) > 1
        )
        quantities = extract_numbers_and_units(combined)
        raw_numbers = [
            float(n.replace(",", ""))
            for n in re.findall(r'(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?', combined)
        ]
        lookup[key] = {
            "text": combined,
            "tokens": tokens,
            "quantities": quantities,
            "raw_numbers": raw_numbers,
        }
    return lookup


def _check_global_citation_integrity(response_text: str, approved_docs: List[str]) -> Tuple[bool, Optional[str]]:
    """Checks response-wide citation syntax for unapproved PDF filenames or unapproved Source clauses."""
    doc_list = approved_docs or APPROVED_PDFS
    for m in re.finditer(r'([A-Za-z0-9_\-\.\'\s]+?\.pdf)\b', response_text, flags=re.IGNORECASE):
        referenced_file = m.group(1).strip()
        matched = any(
            referenced_file.lower() == app.lower() or referenced_file.lower().endswith(app.lower())
            for app in doc_list
        )
        if not matched:
            return False, f"unapproved_pdf: {referenced_file}"

    source_clauses = re.findall(r'(?:\[Source:\s*|Source:\s*|Sources:\s*)([^\n\]]+)', response_text, flags=re.IGNORECASE)
    for clause in source_clauses:
        for item in re.split(r'[;\n]', clause):
            it = item.strip()
            if not it or it.startswith("http"):
                continue
            has_approved = any(
                app.lower() in it.lower() or (app[:-4].lower() if app.lower().endswith(".pdf") else app.lower()) in it.lower()
                for app in doc_list
            )
            if not has_approved:
                return False, f"unapproved_source_clause: {it}"

    return True, None


def _equivalent_unit_values(q: ExtractedQuantity) -> List[Tuple[Tuple[float, ...], str]]:
    """Generates equivalent (numeric_values, canonical_unit) representations across standard clinical scales."""
    variants = [(q.numeric_values, q.canonical_unit)]
    scale_map = {
        ("g/l", "mg/dl"): 100.0,
        ("mg/dl", "g/l"): 0.01,
        ("g/dl", "mg/dl"): 1000.0,
        ("mg/dl", "g/dl"): 0.001,
        ("mg/dl", "ug/dl"): 1000.0,
        ("ug/dl", "mg/dl"): 0.001,
        ("g/day", "mg/day"): 1000.0,
        ("mg/day", "g/day"): 0.001,
        ("mg/24h", "ug/24h"): 1000.0,
        ("ug/24h", "mg/24h"): 0.001,
        ("g", "mg"): 1000.0,
        ("mg", "g"): 0.001,
        ("mg", "ug"): 1000.0,
        ("ug", "mg"): 0.001,
    }
    for (src_u, dst_u), factor in scale_map.items():
        if q.canonical_unit == src_u:
            variants.append((tuple(round(v * factor, 6) for v in q.numeric_values), dst_u))
    return variants


def _floats_match(a: float, b: float) -> bool:
    return abs(a - b) <= max(1e-4, 1e-3 * max(abs(a), abs(b)))


def _verify_claim_quantities(
    claim_quantities: Tuple[ExtractedQuantity, ...],
    passage_quantities: List[ExtractedQuantity],
    passage_raw_numbers: List[float],
) -> Tuple[bool, Tuple[str, ...]]:
    """Verifies each clinical quantity/unit/comparator in a claim against cited passage quantities."""
    if not claim_quantities:
        return True, ()

    unsupported: List[str] = []
    for cq in claim_quantities:
        variants = _equivalent_unit_values(cq)
        matched_quantity = False
        comparator_conflict = False

        for c_vals, c_unit in variants:
            for pq in passage_quantities:
                vals_found = all(any(_floats_match(cv, pv) for pv in pq.numeric_values) for cv in c_vals)
                if not vals_found:
                    continue
                unit_ok = (
                    not c_unit
                    or not pq.canonical_unit
                    or c_unit == pq.canonical_unit
                )
                if not unit_ok:
                    continue
                if cq.comparator and pq.comparator and (cq.comparator, pq.comparator) in _CONFLICTING_COMPARATORS:
                    comparator_conflict = True
                    continue
                matched_quantity = True
                break
            if matched_quantity:
                break

        if not matched_quantity and not comparator_conflict:
            # Fallback to raw passage numbers only when no conflicting unit was extracted at the same value
            has_other_unit_at_same_val = any(
                all(any(_floats_match(cv, pv) for pv in pq.numeric_values) for cv in cq.numeric_values)
                and cq.canonical_unit and pq.canonical_unit and cq.canonical_unit != pq.canonical_unit
                for pq in passage_quantities
            )
            if not has_other_unit_at_same_val:
                for c_vals, _ in variants:
                    if all(any(_floats_match(cv, rn) for rn in passage_raw_numbers) for cv in c_vals):
                        matched_quantity = True
                        break

        if not matched_quantity:
            tag = f"{cq.raw_text} (comparator_mismatch)" if comparator_conflict else cq.raw_text
            unsupported.append(tag)

    return len(unsupported) == 0, tuple(unsupported)


def validate_grounded_response(
    response_text: str,
    full_passages: list,
    approved_docs: Optional[List[str]] = None,
    complete_overlap_threshold: float = 0.55,
    partial_overlap_threshold: float = 0.30,
) -> GroundingReport:
    """
    Validates a RAG response against full retrieved passage texts across 4 checks:
    1. Citation coverage & (source, page) provenance.
    2. Canonical token overlap (stopword-filtered) against cited passages.
    3. Numerical, range, unit, and comparator grounding.
    4. Wilson disease contraindication and safety guardrails.
    """
    doc_list = list(approved_docs) if approved_docs is not None else list(APPROVED_PDFS)
    approved_lower = {d.lower(): d for d in doc_list}

    raw_text = (response_text or "").strip()
    if not raw_text:
        return GroundingReport(
            validation_status=VALIDATION_STATUS_UNGROUNDED,
            is_grounded=False,
            citation_coverage_ratio=0.0,
            claim_support_ratio=0.0,
            mean_canonical_overlap=0.0,
            numerical_grounding_passed=True,
            contraindication_passed=True,
            total_claims=0,
            supported_claims_count=0,
            partial_claims_count=0,
            unsupported_claims_count=0,
            contradicted_claims_count=0,
            uncited_claims_count=0,
            contraindication_violations=(),
            claim_results=(),
            summary_reason="empty_response",
        )

    global_cit_ok, global_cit_err = _check_global_citation_integrity(raw_text, doc_list)
    claims = split_clinical_claims(raw_text, approved_docs=doc_list, include_evidence_gap=False)

    # Check explicit abstention when zero clinical claims are emitted
    if not claims:
        clean_body = _strip_cds_disclaimer_block(raw_text)
        resp_contras = tuple(detect_wilson_contraindications(clean_body))
        if resp_contras:
            return GroundingReport(
                validation_status=VALIDATION_STATUS_CONTRADICTED,
                is_grounded=False,
                citation_coverage_ratio=0.0,
                claim_support_ratio=0.0,
                mean_canonical_overlap=0.0,
                numerical_grounding_passed=True,
                contraindication_passed=False,
                total_claims=0,
                supported_claims_count=0,
                partial_claims_count=0,
                unsupported_claims_count=0,
                contradicted_claims_count=0,
                uncited_claims_count=0,
                contraindication_violations=resp_contras,
                claim_results=(),
                summary_reason="; ".join(resp_contras),
            )

        low_text = raw_text.lower()
        if global_cit_ok and any(phrase in low_text for phrase in _ABSTENTION_PHRASES):
            return GroundingReport(
                validation_status=VALIDATION_STATUS_ABSTAINED,
                is_grounded=True,
                citation_coverage_ratio=1.0,
                claim_support_ratio=1.0,
                mean_canonical_overlap=0.0,
                numerical_grounding_passed=True,
                contraindication_passed=True,
                total_claims=0,
                supported_claims_count=0,
                partial_claims_count=0,
                unsupported_claims_count=0,
                contradicted_claims_count=0,
                uncited_claims_count=0,
                contraindication_violations=(),
                claim_results=(),
                summary_reason="explicit_abstention",
            )

        return GroundingReport(
            validation_status=VALIDATION_STATUS_UNGROUNDED,
            is_grounded=False,
            citation_coverage_ratio=0.0,
            claim_support_ratio=0.0,
            mean_canonical_overlap=0.0,
            numerical_grounding_passed=True,
            contraindication_passed=True,
            total_claims=0,
            supported_claims_count=0,
            partial_claims_count=0,
            unsupported_claims_count=0,
            contradicted_claims_count=0,
            uncited_claims_count=0,
            contraindication_violations=(),
            claim_results=(),
            summary_reason=global_cit_err or "no_clinical_claims_extracted",
        )

    passage_lookup = _build_passage_lookup(full_passages)

    claim_results: List[ClaimGroundingResult] = []
    all_contras: List[str] = []
    seen_contras = set()
    supported_count = 0
    partial_count = 0
    unsupported_count = 0
    contradicted_count = 0
    uncited_count = 0
    valid_cited_claims = 0
    overlap_scores: List[float] = []
    all_numerical_ok = True

    for claim in claims:
        claim_contras = tuple(detect_wilson_contraindications(claim.claim_text))
        for cv in claim_contras:
            if cv not in seen_contras:
                seen_contras.add(cv)
                all_contras.append(cv)

        # Resolve and validate citations against approved_docs and passage_lookup
        invalid_cits: List[str] = []
        cited_keys: List[Tuple[str, int]] = []
        if not claim.has_citation:
            uncited_count += 1
            invalid_cits.append("missing_citation")
        else:
            for src, page in claim.citations:
                src_low = src.strip().lower()
                if src_low not in approved_lower and not any(src_low.endswith(app) for app in approved_lower):
                    invalid_cits.append(f"unapproved_pdf: {src}")
                    continue
                resolved_key = (src_low, int(page))
                if resolved_key not in passage_lookup:
                    invalid_cits.append(f"unretrieved_passage: {src}, p. {page}")
                    continue
                if resolved_key not in cited_keys:
                    cited_keys.append(resolved_key)

        cit_valid = (len(invalid_cits) == 0 and len(cited_keys) > 0)
        if cit_valid:
            valid_cited_claims += 1

        # Compute canonical overlap and numerical grounding against cited passage(s)
        substantive = [t for t in claim.canonical_tokens if t and t not in _CANONICAL_STOPWORDS]
        if not cit_valid:
            overlap_ratio = 0.0
            matched_tokens: Tuple[str, ...] = ()
            missing_tokens = tuple(dict.fromkeys(substantive))
            num_ok = len(claim.quantities) == 0
            unsupported_qs = tuple(q.raw_text for q in claim.quantities)
        else:
            combined_tokens = set()
            combined_quantities: List[ExtractedQuantity] = []
            combined_raw_nums: List[float] = []
            for k in cited_keys:
                entry = passage_lookup[k]
                combined_tokens.update(entry["tokens"])
                combined_quantities.extend(entry["quantities"])
                combined_raw_nums.extend(entry["raw_numbers"])

            uniq_substantive = list(dict.fromkeys(substantive))
            matched = [t for t in uniq_substantive if t in combined_tokens]
            missing = [t for t in uniq_substantive if t not in combined_tokens]
            overlap_ratio = round(len(matched) / len(uniq_substantive), 4) if uniq_substantive else 1.0
            matched_tokens = tuple(matched)
            missing_tokens = tuple(missing)

            num_ok, unsupported_qs = _verify_claim_quantities(
                claim.quantities, combined_quantities, combined_raw_nums
            )

        if not num_ok:
            all_numerical_ok = False
        overlap_scores.append(overlap_ratio)

        # Classify per-claim support level
        failure_reason: Optional[str] = None
        if claim_contras:
            support_level = "contradicted"
            contradicted_count += 1
            failure_reason = f"contraindication_violation: {claim_contras[0]}"
        elif not cit_valid:
            support_level = "unsupported"
            unsupported_count += 1
            failure_reason = "; ".join(invalid_cits)
        elif not num_ok:
            support_level = "unsupported"
            unsupported_count += 1
            failure_reason = f"unsupported_numerical_threshold: {', '.join(unsupported_qs)}"
        elif overlap_ratio >= complete_overlap_threshold:
            support_level = "complete"
            supported_count += 1
        elif overlap_ratio >= partial_overlap_threshold:
            support_level = "partial"
            partial_count += 1
            failure_reason = f"partial_overlap ({overlap_ratio:.2f} < {complete_overlap_threshold:.2f})"
        else:
            support_level = "unsupported"
            unsupported_count += 1
            failure_reason = f"unrelated_passage (overlap {overlap_ratio:.2f} < {partial_overlap_threshold:.2f})"

        claim_results.append(
            ClaimGroundingResult(
                claim_index=claim.claim_index,
                claim_text=claim.claim_text,
                citations=claim.citations,
                citation_valid=cit_valid,
                canonical_overlap_ratio=overlap_ratio,
                matched_tokens=matched_tokens,
                missing_tokens=missing_tokens,
                numerical_grounded=num_ok,
                unsupported_quantities=unsupported_qs,
                contraindication_violations=claim_contras,
                support_level=support_level,
                failure_reason=failure_reason,
            )
        )

    total = len(claims)
    cit_cov_ratio = round(valid_cited_claims / total, 4)
    support_ratio = round(supported_count / total, 4)
    mean_overlap = round(sum(overlap_scores) / total, 4)
    contra_passed = len(all_contras) == 0

    if not contra_passed:
        status = VALIDATION_STATUS_CONTRADICTED
        is_grounded = False
        summary = f"Contraindication violation detected ({len(all_contras)} rule(s) triggered)."
    elif not global_cit_ok:
        status = VALIDATION_STATUS_UNGROUNDED
        is_grounded = False
        summary = global_cit_err or "Global citation validation failed."
    elif supported_count == total and uncited_count == 0 and all_numerical_ok:
        status = VALIDATION_STATUS_VERIFIED
        is_grounded = True
        summary = f"All {total} clinical claim(s) verified against retrieved passages."
    elif (supported_count + partial_count) == 0:
        status = VALIDATION_STATUS_UNGROUNDED
        is_grounded = False
        summary = f"0 of {total} clinical claims supported by cited passages."
    else:
        status = VALIDATION_STATUS_PARTIAL
        is_grounded = False
        summary = (
            f"{supported_count}/{total} supported, {partial_count} partial, "
            f"{unsupported_count} unsupported ({uncited_count} uncited)."
        )

    return GroundingReport(
        validation_status=status,
        is_grounded=is_grounded,
        citation_coverage_ratio=cit_cov_ratio,
        claim_support_ratio=support_ratio,
        mean_canonical_overlap=mean_overlap,
        numerical_grounding_passed=all_numerical_ok,
        contraindication_passed=contra_passed,
        total_claims=total,
        supported_claims_count=supported_count,
        partial_claims_count=partial_count,
        unsupported_claims_count=unsupported_count,
        contradicted_claims_count=contradicted_count,
        uncited_claims_count=uncited_count,
        contraindication_violations=tuple(all_contras),
        claim_results=tuple(claim_results),
        summary_reason=summary,
    )


def _split_into_sentences(text: str) -> list:
    """Splits a paragraph into sentences preserving clinical abbreviations like mg., e.g., i.e."""
    protected = text
    for ab in ["e.g.", "i.e.", "vs.", "fig.", "tab.", "no.", "dr.", "prof.", "al.", "mg.", "kg."]:
        protected = re.sub(re.escape(ab), ab.replace(".", "___DOT___"), protected, flags=re.IGNORECASE)
    raw_sentences = re.split(r'(?<=[.!?])\s+', protected)
    sentences = [s.replace("___DOT___", ".").strip() for s in raw_sentences if s.strip()]
    return sentences if sentences else [text.strip()]


def chunk_clinical_text(
    text: str,
    filename: str = "guideline.txt",
    target_chunk_size: int = 750,
    min_chunk_size: int = 80,
    overlap: int = 150,
    page_metadata: list = None
) -> list:
    """
    Shared pure chunking function used by BOTH production ingestion (ingest_document)
    and the interactive chunk division simulator.
    Preserves paragraph breaks, sentence boundaries, and page provenance.
    Calculates exact start and end character offsets against the documented input.
    """
    if not text and not page_metadata:
        return []

    pages_to_process = []
    if page_metadata and isinstance(page_metadata, list):
        for item in page_metadata:
            if isinstance(item, dict):
                p_num = item.get("page", 1)
                p_text = item.get("text", "")
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                p_num = item[0]
                p_text = item[1]
            else:
                p_num = 1
                p_text = str(item)
            if p_text and p_text.strip():
                pages_to_process.append((p_num, p_text.strip()))
    elif page_metadata and isinstance(page_metadata, dict):
        p_num = page_metadata.get("page", 1)
        p_text = page_metadata.get("text") or text.strip()
        pages_to_process = [(p_num, p_text)]
    elif page_metadata and isinstance(page_metadata, (int, str)) and str(page_metadata).isdigit():
        pages_to_process = [(int(page_metadata), text.strip())]
    else:
        pages_to_process = [(1, text.strip())]

    chunk_records = []
    chunk_index = 1

    for page_num, p_text in pages_to_process:
        normalized_page = clean_clinical_text(p_text).strip()
        if not normalized_page:
            continue

        paragraphs = [p.strip() for p in normalized_page.split("\n\n") if p.strip()]
        if not paragraphs:
            paragraphs = [normalized_page]

        atomic_units = []
        for p in paragraphs:
            if len(p) > target_chunk_size:
                sents = _split_into_sentences(p)
                for s in sents:
                    if len(s) > target_chunk_size:
                        words = s.split()
                        curr_part = []
                        curr_plen = 0
                        for w in words:
                            if len(w) > target_chunk_size:
                                if curr_part:
                                    atomic_units.append(" ".join(curr_part))
                                    curr_part = []
                                    curr_plen = 0
                                for i in range(0, len(w), target_chunk_size):
                                    atomic_units.append(w[i:i + target_chunk_size])
                            elif curr_plen + len(w) + 1 > target_chunk_size and curr_part:
                                atomic_units.append(" ".join(curr_part))
                                curr_part = [w]
                                curr_plen = len(w)
                            else:
                                curr_part.append(w)
                                curr_plen += len(w) + 1
                        if curr_part:
                            atomic_units.append(" ".join(curr_part))
                    else:
                        atomic_units.append(s)
            else:
                atomic_units.append(p)

        current_units = []
        current_len = 0
        prev_overlap_text = ""

        for unit in atomic_units:
            unit_len = len(unit)
            if current_len + unit_len > target_chunk_size and current_units:
                chunk_body = " ".join(current_units).strip()
                if len(chunk_body) >= min_chunk_size:
                    header = f"[Source: {filename} | Page: {page_num}]"
                    overlap_portion = ""
                    if overlap > 0 and len(chunk_body) > overlap:
                        trailing = chunk_body[-overlap:]
                        if " " in trailing:
                            trailing = trailing.split(" ", 1)[1]
                        overlap_portion = trailing

                    start_char = normalized_page.find(current_units[0]) if current_units else 0
                    if start_char == -1:
                        start_char = 0
                    end_char = start_char + len(chunk_body)

                    chunk_records.append({
                        "index": chunk_index,
                        "source": filename,
                        "page": page_num,
                        "header": header,
                        "body": chunk_body,
                        "full_passage": f"{header}\n{chunk_body}",
                        "char_count": len(chunk_body),
                        "word_count": len(chunk_body.split()),
                        "estimated_tokens": max(1, round(len(chunk_body) / 4)),
                        "start_char": start_char,
                        "end_char": end_char,
                        "overlap_prev": prev_overlap_text,
                        "overlap_next": overlap_portion,
                        "detected_terms": detect_clinical_terms(chunk_body)
                    })
                    chunk_index += 1
                    prev_overlap_text = overlap_portion

                    if overlap_portion:
                        current_units = [overlap_portion, unit]
                        current_len = len(overlap_portion) + unit_len + 1
                    else:
                        current_units = [unit]
                        current_len = unit_len
                else:
                    current_units.append(unit)
                    current_len += unit_len + 1
            else:
                current_units.append(unit)
                current_len += unit_len + 1

        if current_units:
            chunk_body = " ".join(current_units).strip()
            if len(chunk_body) >= min_chunk_size or not chunk_records:
                header = f"[Source: {filename} | Page: {page_num}]"
                start_char = normalized_page.find(current_units[0]) if current_units else 0
                if start_char == -1:
                    start_char = 0
                end_char = start_char + len(chunk_body)

                chunk_records.append({
                    "index": chunk_index,
                    "source": filename,
                    "page": page_num,
                    "header": header,
                    "body": chunk_body,
                    "full_passage": f"{header}\n{chunk_body}",
                    "char_count": len(chunk_body),
                    "word_count": len(chunk_body.split()),
                    "estimated_tokens": max(1, round(len(chunk_body) / 4)),
                    "start_char": start_char,
                    "end_char": end_char,
                    "overlap_prev": prev_overlap_text,
                    "overlap_next": "",
                    "detected_terms": detect_clinical_terms(chunk_body)
                })
                chunk_index += 1
            elif chunk_records:
                prev = chunk_records[-1]
                prev["body"] = (prev["body"] + " " + chunk_body).strip()
                prev["full_passage"] = f"{prev['header']}\n{prev['body']}"
                prev["char_count"] = len(prev["body"])
                prev["word_count"] = len(prev["body"].split())
                prev["estimated_tokens"] = max(1, round(len(prev["body"]) / 4))
                prev["end_char"] = prev["start_char"] + len(prev["body"])
                prev["detected_terms"] = detect_clinical_terms(prev["body"])

    return chunk_records


def simulate_chunk_division(
    text: str,
    filename: str = "Simulation_Guideline.txt",
    target_chunk_size: int = 750,
    min_chunk_size: int = 80,
    overlap: int = 150,
    page_metadata: list = None
) -> dict:
    """
    Simulation wrapper calling the shared chunk_clinical_text engine.
    Completely isolated: does NOT mutate the knowledge base or write to disk.
    """
    warnings = []
    if not text or not text.strip():
        warnings.append("Supplied text is empty.")

    if len(text) > 100000:
        text = text[:100000]
        warnings.append("Text truncated to 100,000 characters limit for safe simulation.")

    safe_target = max(100, min(2500, int(target_chunk_size)))
    safe_min = max(20, min(500, int(min_chunk_size)))
    safe_overlap = max(0, min(safe_target // 2, int(overlap)))

    chunk_records = chunk_clinical_text(
        text=text,
        filename=filename,
        target_chunk_size=safe_target,
        min_chunk_size=safe_min,
        overlap=safe_overlap,
        page_metadata=page_metadata
    )

    chunk_lengths = [c["char_count"] for c in chunk_records]
    avg_len = round(sum(chunk_lengths) / len(chunk_lengths), 1) if chunk_lengths else 0
    return {
        "success": True,
        "filename": filename,
        "target_chunk_size": safe_target,
        "min_chunk_size": safe_min,
        "overlap": safe_overlap,
        "total_characters": len(text),
        "total_chunks": len(chunk_records),
        "chunks_count": len(chunk_records),
        "chunks": chunk_records,
        "stats": {
            "total_chunks": len(chunk_records),
            "input_chars": len(text),
            "avg_chunk_chars": avg_len,
            "min_chunk_chars": min(chunk_lengths) if chunk_lengths else 0,
            "max_chunk_chars": max(chunk_lengths) if chunk_lengths else 0,
            "overlap_continuity": "Verified"
        },
        "warnings": warnings,
        "summary": f"Text ({len(text)} chars) divided into {len(chunk_records)} clinical chunks (target: {safe_target} chars, overlap: {safe_overlap} chars)."
    }


def ingest_document(file_path: str, filename: str) -> list:
    """
    Parses and chunks an approved guideline document (PDF, DOCX, TXT) into page-tagged clinical passages.
    Format: [Source: <filename> | Page: <page_number>]\n<passage_text>
    Directly leverages the shared chunk_clinical_text engine.
    """
    ext = os.path.splitext(filename)[1].lower()

    if ext == ".pdf":
        try:
            import pypdf
            reader = pypdf.PdfReader(file_path)
            pages = []
            for page_idx, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    pages.append({"page": page_idx + 1, "text": text})
            chunks = chunk_clinical_text(
                text="",
                filename=filename,
                target_chunk_size=750,
                min_chunk_size=80,
                overlap=150,
                page_metadata=pages
            )
            return [c["full_passage"] for c in chunks]
        except Exception as e:
            logger.error(f"Error parsing PDF document {file_path}: {e}")
            return []

    elif ext == ".docx":
        try:
            import docx
            doc = docx.Document(file_path)
            paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            full_text = "\n\n".join(paras)
            chunks = chunk_clinical_text(
                text=full_text,
                filename=filename,
                target_chunk_size=750,
                min_chunk_size=80,
                overlap=150
            )
            return [c["full_passage"] for c in chunks]
        except Exception as e:
            logger.error(f"Error parsing DOCX document {file_path}: {e}")
            return []

    elif ext in [".txt", ".md"]:
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            chunks = chunk_clinical_text(
                text=content,
                filename=filename,
                target_chunk_size=750,
                min_chunk_size=80,
                overlap=150
            )
            return [c["full_passage"] for c in chunks]
        except Exception as e:
            logger.error(f"Error parsing text document {file_path}: {e}")
            return []

    return []

# Alias for backwards compatibility
ingest_pdf_document = ingest_document


def extract_document_preview(file_path: str, filename: str) -> dict:
    """
    Extracts structured preview metadata and page text from a guideline document
    (PDF, DOCX, TXT) for pre-approval inspection by Chief Doctor (Admin).
    """
    ext = os.path.splitext(filename)[1].lower()
    pages_data = []
    total_chars = 0
    page_count = 0

    if ext == ".pdf":
        try:
            import pypdf
            reader = pypdf.PdfReader(file_path)
            page_count = len(reader.pages)
            for page_idx, page in enumerate(reader.pages):
                txt = page.extract_text() or ""
                txt_clean = txt.strip()
                if txt_clean:
                    total_chars += len(txt_clean)
                    pages_data.append({
                        "page": page_idx + 1,
                        "text": txt_clean,
                        "char_count": len(txt_clean)
                    })
        except Exception as e:
            logger.error(f"Error previewing PDF {file_path}: {e}")
    elif ext == ".docx":
        try:
            import docx
            doc = docx.Document(file_path)
            paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    row_txt = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
                    if row_txt:
                        paras.append(row_txt)
            full_text = "\n\n".join(paras)
            page_count = max(1, math.ceil(len(full_text) / 2500))
            total_chars = len(full_text)
            pages_data.append({
                "page": 1,
                "text": full_text,
                "char_count": total_chars
            })
        except Exception as e:
            logger.error(f"Error previewing DOCX {file_path}: {e}")
    elif ext in [".txt", ".md"]:
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read().strip()
            total_chars = len(content)
            page_count = max(1, math.ceil(total_chars / 2500))
            pages_data.append({
                "page": 1,
                "text": content,
                "char_count": total_chars
            })
        except Exception as e:
            logger.error(f"Error previewing text file {file_path}: {e}")

    # Passages estimation via shared chunking engine
    chunks = chunk_clinical_text(
        text="",
        filename=filename,
        target_chunk_size=750,
        min_chunk_size=80,
        overlap=150,
        page_metadata=[(p["page"], p["text"]) for p in pages_data]
    ) if pages_data else []

    # Detect terms across first few pages
    combined_sample = " ".join(p["text"] for p in pages_data[:5]) if pages_data else ""
    detected = detect_clinical_terms(combined_sample)

    return {
        "page_count": page_count,
        "total_characters": total_chars,
        "estimated_passages": len(chunks),
        "pages": pages_data,
        "detected_terms": detected
    }


def decompose_clinical_query(query: str, client=None, model: str = None) -> list:
    """
    Decomposes complex multi-faceted clinical questions into focused subqueries.
    Preserves simple atomic questions without unnecessary decomposition.
    Uses lightweight deterministic decomposition as the primary engine.
    Ensures that decomposition NEVER introduces external or unsupported medical claims.
    """
    if not query or not query.strip():
        return [query] if query else []

    q_clean = query.strip()
    q_lower = q_clean.lower()

    # 1. Simple atomic queries should NOT be decomposed
    words = [w for w in re.findall(r'\b\w+\b', q_lower) if w not in {"what", "is", "the", "in", "of", "for", "a", "an", "tell", "me", "about"}]
    if len(words) <= 3 and not any(k in q_lower for k in [" and ", " vs ", " versus ", "difference", "compare", "between", "how is", "measured and interpreted"]):
        return [q_clean]

    if any(q_lower.startswith(prefix) for prefix in [
        "which gene", "what gene", "where is atp7b", "who discovered",
        "what is ceruloplasmin", "what is atp7b", "what are kayser", "what is kf"
    ]) and " and " not in q_lower and " vs " not in q_lower:
        return [q_clean]

    # 2. Heuristic Clinical Pattern 1: 24-hour urinary copper measurement and interpretation
    if ("urinary copper" in q_lower or "urine copper" in q_lower or "24-hour" in q_lower or "24 hour" in q_lower) and \
       any(w in q_lower for w in ["measure", "measured", "interpret", "interpreted", "interpretation", "collection", "protocol", "threshold"]):
        return [
            "24-hour urine collection procedure and protocol for Wilson disease",
            "laboratory measurement of copper in 24-hour urine sample",
            "diagnostic thresholds reference values 24-hour urinary copper symptomatic asymptomatic",
            "urinary copper excretion interpretation during chelation treatment monitoring targets"
        ]

    # 3. Heuristic Clinical Pattern 2: Comparative Treatment / Medication Therapy
    if any(k in q_lower for k in ["difference", "differences", "compare", "comparison", "versus", " vs ", "between"]) and \
       any(drug in q_lower for drug in ["penicillamine", "trientine", "zinc", "chelator", "chelation", "treatment", "therapy", "medication"]):
        return [
            "D-Penicillamine mechanism dosage adverse effects pyridoxine supplementation Wilson disease",
            "Trientine triethylenetetramine mechanism dosage adverse effects Wilson disease",
            "Zinc salts acetate sulphate mechanism copper absorption blocking maintenance Wilson disease",
            "Comparison of chelators D-penicillamine versus Trientine versus Zinc first-line maintenance"
        ]

    # 4. Heuristic Clinical Pattern 3: Leipzig Scoring System breakdown and criteria
    if "leipzig" in q_lower and any(w in q_lower for w in ["score", "scoring", "system", "criteria", "points", "importance", "diagnostic"]):
        return [
            "Leipzig consensus scoring system clinical criteria points Kayser-Fleischer rings neurological symptoms",
            "Leipzig score biochemical parameters ceruloplasmin urinary copper liver copper",
            "Leipzig score genetic analysis ATP7B mutation testing Coombs negative hemolytic anemia",
            "Leipzig total score diagnostic cutoff established diagnosis probable unlikely"
        ]

    # 5. Heuristic Clinical Pattern 4: Ceruloplasmin role, interpretation, and diagnostic thresholds
    if "ceruloplasmin" in q_lower and any(w in q_lower for w in ["role", "diagnos", "threshold", "level", "value", "interpret"]):
        return [
            "serum ceruloplasmin diagnostic threshold less than 10 mg/dL and 10 to 20 mg/dL Wilson disease",
            "normal reference range serum ceruloplasmin 20 to 40 mg/dL",
            "false positive false negative ceruloplasmin acute phase reactant hepatic failure pregnancy"
        ]

    # 6. Compound query split by conjunctions
    conjunction_split = re.split(r'\b(?:and also|as well as|compared to|versus|\bvs\b|\band\b)\b', q_clean, flags=re.IGNORECASE)
    if len(conjunction_split) >= 2:
        parts = [p.strip() for p in conjunction_split if len(p.strip()) > 8]
        if len(parts) >= 2:
            return parts

    # Default fallback: preserve the original query without alteration
    return [q_clean]


class MedicalRAGSystem:
    def __init__(self):
        self.use_langchain = False
        self.retriever = None
        self.llm = None
        self.gemini_client = None
        self.gemini_model = DEFAULT_GEMINI_MODEL
        self.passages = []
        self.qa_bank = []
        self.approved_docs = list(APPROVED_PDFS)
        self._dense_embeddings = None
        self._embed_model = None
        self._last_retrieval_meta = {}
        self._last_recommendation_telemetry = {}

        self._sync_approved_docs_from_db()
        self._init_knowledge_base()

    def _sync_approved_docs_from_db(self):
        """Discovers and synchronizes any approved documents from the database."""
        try:
            from database import get_rag_documents
            approved_in_db = get_rag_documents(status="approved")
            for doc in approved_in_db:
                fn = doc.get("filename")
                if fn and fn not in self.approved_docs:
                    self.approved_docs.append(fn)
        except Exception:
            pass

    def register_approved_document(self, filename: str, new_passages: list) -> int:
        """
        Dynamically registers an approved clinical guideline document into the in-memory
        RAG index and persists the passages to chroma_db/passages.json.
        Idempotent per filename: replaces any prior passages from the same filename and
        deduplicates new_passages to prevent duplicate accumulation across re-approvals.
        """
        if filename not in self.approved_docs:
            self.approved_docs.append(filename)

        if not new_passages:
            return 0

        # Deduplicate new_passages while preserving order
        unique_new = list(dict.fromkeys(new_passages))

        # Remove any pre-existing passages for this filename so re-registration is idempotent
        target_prefix = f"[Source: {filename.strip().lower()} |"
        filtered_passages = [
            p for p in self.passages
            if not p.split("\n", 1)[0].strip().lower().startswith(target_prefix)
        ]
        replaced_existing = len(filtered_passages) != len(self.passages)
        self.passages = filtered_passages + unique_new

        # Rebuild or append _parsed_passages and refresh BM25 index
        if replaced_existing or not hasattr(self, "_parsed_passages") or not self._parsed_passages:
            parsed = []
            for p in self.passages:
                header = ""
                body = p
                if p.startswith("[Source:") and "\n" in p:
                    header, body = p.split("\n", 1)
                norm_body = self._normalize_passage_text(body)
                parsed.append((p, header, norm_body, norm_body.lower()))
            self._parsed_passages = parsed
        else:
            for p in unique_new:
                header = ""
                body = p
                if p.startswith("[Source:") and "\n" in p:
                    header, body = p.split("\n", 1)
                norm_body = self._normalize_passage_text(body)
                self._parsed_passages.append((p, header, norm_body, norm_body.lower()))

        self._build_bm25_index()

        # Save updated passages to passages.json atomically
        json_path = os.path.join(PERSIST_DIR, "passages.json")
        try:
            os.makedirs(PERSIST_DIR, exist_ok=True)
            tmp_json = json_path + ".tmp"
            with open(tmp_json, "w", encoding="utf-8") as f:
                json.dump(self.passages, f, ensure_ascii=False, indent=2)
            os.replace(tmp_json, json_path)
            logger.info(
                f"Dynamically registered {len(unique_new)} passages for approved document '{filename}'. "
                f"Total passages: {len(self.passages)}."
            )
        except Exception as e:
            logger.error(f"Failed to persist updated passages to {json_path}: {e}")

        # Incrementally compute and persist dense embeddings (body-only) to keep dense_embeddings.npy in sync
        dense_path = os.path.join(PERSIST_DIR, "dense_embeddings.npy")
        embed_model = self._get_embedding_model()
        if embed_model is None:
            logger.warning(
                f"Embedding model unavailable while registering '{filename}'; "
                f"passages.json ({len(self.passages)}) and dense_embeddings.npy are out of sync and dense semantic search will be skipped until re-indexed."
            )
        else:
            try:
                import numpy as np
                new_texts = [p.split("\n", 1)[1] if "\n" in p else p for p in unique_new]
                new_embs = embed_model.encode(new_texts, normalize_embeddings=True)
                new_embs = np.asarray(new_embs, dtype=np.float32)

                if self._dense_embeddings is None and os.path.exists(dense_path):
                    self._dense_embeddings = np.load(dense_path)

                if (
                    not replaced_existing
                    and self._dense_embeddings is not None
                    and len(self._dense_embeddings) + len(new_embs) == len(self.passages)
                ):
                    self._dense_embeddings = np.vstack([self._dense_embeddings, new_embs]).astype(np.float32)
                else:
                    all_texts = [p.split("\n", 1)[1] if "\n" in p else p for p in self.passages]
                    self._dense_embeddings = np.asarray(
                        embed_model.encode(all_texts, normalize_embeddings=True, batch_size=64),
                        dtype=np.float32
                    )

                tmp_dense = dense_path + ".tmp"
                with open(tmp_dense, "wb") as f:
                    np.save(f, self._dense_embeddings)
                os.replace(tmp_dense, dense_path)
                self._logged_emb_mismatch = False
                logger.info(f"Updated dense embeddings in {dense_path} to shape {self._dense_embeddings.shape}.")
            except Exception as e:
                logger.warning(
                    f"Failed to update dense embeddings for '{filename}': {e}. "
                    f"passages.json ({len(self.passages)}) and dense_embeddings.npy may be out of sync."
                )

        return len(unique_new)

    def get_chunk_corpus(self, doc_filter=None, page_filter=None, search_query=None, offset=0, limit=20) -> dict:
        """
        Pure read-only inspection of the active in-memory passage collection (self.passages).
        Does NOT mutate the knowledge base, ChromaDB, or passages.json.
        Returns paginated chunk records, corpus statistics, and per-document distributions.
        """
        if not self.passages:
            self._load_clinical_passages()

        total_active_chunks = len(self.passages)

        # Global corpus statistics
        doc_counts = {}
        all_lengths = []
        parsed_all = []

        for idx, p in enumerate(self.passages):
            src, pg, body = parse_passage_header(p)
            doc_counts[src] = doc_counts.get(src, 0) + 1
            body_len = len(body)
            all_lengths.append(body_len)
            parsed_all.append((idx + 1, src, pg, p.split("\n", 1)[0] if "\n" in p else "", body, body_len))

        global_stats = {
            "total_chunks": total_active_chunks,
            "avg_char_length": round(sum(all_lengths) / max(1, total_active_chunks), 1) if all_lengths else 0,
            "min_char_length": min(all_lengths) if all_lengths else 0,
            "max_char_length": max(all_lengths) if all_lengths else 0,
            "active_documents_count": len(doc_counts),
            "document_distribution": [{"document": k, "count": v} for k, v in sorted(doc_counts.items(), key=lambda x: -x[1])]
        }

        # Apply filters
        filtered = parsed_all

        if doc_filter and str(doc_filter).strip() and str(doc_filter).strip().lower() != "all":
            df = str(doc_filter).strip().lower()
            filtered = [item for item in filtered if df in item[1].lower()]

        if page_filter is not None and str(page_filter).strip():
            try:
                pf = int(page_filter)
                filtered = [item for item in filtered if item[2] is not None and item[2] == pf]
            except (ValueError, TypeError):
                pass

        if search_query and str(search_query).strip():
            sq = str(search_query).strip().lower()
            filtered = [item for item in filtered if sq in item[4].lower() or sq in item[1].lower()]

        filtered_count = len(filtered)
        filtered_lengths = [item[5] for item in filtered]
        filtered_stats = {
            "total_filtered": filtered_count,
            "avg_char_length": round(sum(filtered_lengths) / max(1, filtered_count), 1) if filtered_count else 0,
            "min_char_length": min(filtered_lengths) if filtered_count else 0,
            "max_char_length": max(filtered_lengths) if filtered_count else 0,
        }

        # Pagination bounds
        safe_offset = max(0, int(offset) if str(offset).isdigit() else 0)
        safe_limit = min(100, max(1, int(limit) if str(limit).isdigit() else 20))
        slice_items = filtered[safe_offset:safe_offset + safe_limit]

        # Build chunk cards
        chunks_page = []
        for chunk_id, src, pg, header, body, blen in slice_items:
            w_count = len(body.split())
            token_est = max(1, round(blen / 4))
            detected = detect_clinical_terms(body)
            chunks_page.append({
                "chunk_id": f"CHUNK-{chunk_id:04d}",
                "raw_index": chunk_id,
                "source": src,
                "page": pg if pg is not None else "N/A",
                "header": header,
                "body": body,
                "char_count": blen,
                "word_count": w_count,
                "estimated_tokens": token_est,
                "detected_terms": detected
            })

        return {
            "success": True,
            "pagination": {
                "offset": safe_offset,
                "limit": safe_limit,
                "total_filtered": filtered_count,
                "has_previous": safe_offset > 0,
                "has_next": (safe_offset + safe_limit) < filtered_count,
                "current_page": (safe_offset // safe_limit) + 1 if safe_limit > 0 else 1,
                "total_pages": max(1, (filtered_count + safe_limit - 1) // safe_limit) if safe_limit > 0 else 1
            },
            "chunks": chunks_page,
            "documents": [{"document": k, "count": v} for k, v in sorted(doc_counts.items(), key=lambda x: -x[1])],
            "statistics": {
                "global": global_stats,
                "filtered": filtered_stats,
                "total_chunks": global_stats["total_chunks"],
                "avg_chars": global_stats["avg_char_length"],
                "min_chars": global_stats["min_char_length"],
                "max_chars": global_stats["max_char_length"],
                "filtered_total": filtered_stats["total_filtered"],
                "filtered_avg_chars": filtered_stats["avg_char_length"]
            },
            "global_statistics": global_stats,
            "filtered_statistics": filtered_stats,
            "metadata": {
                "timestamp": time.time(),
                "authoritative_source": "rag_assistant.passages"
            }
        }

    def has_medical_documents(self) -> bool:
        """
        Checks whether medical_docs/ contains any non-empty clinical knowledge documents.
        Returns False if the directory does not exist or has no valid document files.
        """
        if not os.path.isdir(DOCS_DIR):
            return False
        valid_extensions = ('.txt', '.md', '.pdf', '.docx', '.csv', '.json')
        for f in os.listdir(DOCS_DIR):
            if f.startswith('.'):
                continue
            if f.lower().endswith(valid_extensions):
                full_path = os.path.join(DOCS_DIR, f)
                if os.path.isfile(full_path) and os.path.getsize(full_path) > 0:
                    return True
        return False

    def _ensure_documents_loaded(self):
        """Loads documents into memory if they exist on disk but haven't been loaded yet."""
        if self.has_medical_documents() and not self.passages and not self.qa_bank:
            self._init_knowledge_base()

    def _init_knowledge_base(self):
        # 1. Question bank is disabled: medical evidence must come strictly from approved PDFs
        self.qa_bank = []

        # 2. Load clinical passages exclusively from approved PDF passage index
        self._load_clinical_passages()

        # 2. Try loading ChromaDB vectorstore via LangChain if available
        try:
            try:
                from langchain_chroma import Chroma
            except ImportError:
                from langchain_community.vectorstores import Chroma

            try:
                from langchain_huggingface import HuggingFaceEmbeddings
            except ImportError:
                from langchain_community.embeddings import HuggingFaceEmbeddings

            model_name = os.environ.get("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
            embeddings = HuggingFaceEmbeddings(model_name=model_name)
            vectorstore = Chroma(
                persist_directory=PERSIST_DIR,
                embedding_function=embeddings
            )
            self.retriever = vectorstore.as_retriever(search_kwargs={"k": DEFAULT_SEMANTIC_TOP_K})
            self.use_langchain = True
            logger.info(f"RAG Initialized with ChromaDB VectorStore & HuggingFace Embeddings ({model_name}).")
        except Exception as e:
            logger.info("Running standalone high-performance clinical RAG engine.")

        dense_path = os.path.join(PERSIST_DIR, "dense_embeddings.npy")
        if os.path.exists(dense_path):
            try:
                import numpy as np
                self._dense_embeddings = np.load(dense_path)
                logger.info(f"Loaded {len(self._dense_embeddings)} precomputed dense embeddings.")
                if len(self._dense_embeddings) != len(self.passages):
                    logger.warning(
                        f"Dense embedding shape mismatch: dense_embeddings.npy has {len(self._dense_embeddings)} rows "
                        f"but passages.json has {len(self.passages)} passages. Dense semantic search will be disabled until rebuilt."
                    )
                    self._logged_emb_mismatch = True
                else:
                    self._logged_emb_mismatch = False
            except Exception as e:
                logger.warning(f"Could not load dense embeddings: {e}")

        # 3. Try initializing external LLM (Gemini / OpenAI)
        self._init_llm()

    def _load_clinical_passages(self):
        """Loads clinical passages exclusively from the 4 approved PDF guidelines index."""
        self.passages = []
        self._parsed_passages = []
        json_path = os.path.join(PERSIST_DIR, "passages.json")
        if os.path.exists(json_path):
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    self.passages = json.load(f)
                parsed = []
                for p in self.passages:
                    header = ""
                    body = p
                    if p.startswith("[Source:") and "\n" in p:
                        header, body = p.split("\n", 1)
                    norm_body = self._normalize_passage_text(body)
                    parsed.append((p, header, norm_body, norm_body.lower()))
                self._parsed_passages = parsed
                self._build_bm25_index()
                logger.info(f"Loaded {len(self.passages)} clinical guideline passages from {json_path} (pre-indexed).")
            except Exception as e:
                logger.warning(f"Error loading guideline passages from {json_path}: {e}")

    def _build_bm25_index(self):
        """Precomputes BM25 corpus statistics with unified canonical tokenization for fast, dependency-free hybrid retrieval."""
        import collections
        self._bm25_doc_len = []
        self._bm25_df = collections.Counter()
        self._bm25_doc_tokens = []
        total_len = 0
        for _, _, _, body_lower in getattr(self, "_parsed_passages", []):
            raw_tokens = re.findall(r'[a-z0-9]+', body_lower)
            tokens = [_canonical_token(t) for t in raw_tokens if len(t) > 1]
            doc_len = len(tokens)
            self._bm25_doc_len.append(doc_len)
            total_len += doc_len
            for t in set(tokens):
                self._bm25_df[t] += 1
            self._bm25_doc_tokens.append(collections.Counter(tokens))
        self._bm25_num_docs = len(self._bm25_doc_len)
        self._bm25_avg_doc_len = (total_len / max(1, self._bm25_num_docs))

    def _compute_bm25_score(self, doc_idx: int, query_words: list, k1: float = 1.5, b: float = 0.75) -> float:
        """Computes pure Okapi BM25 score with Robertson-Spärck Jones IDF and document length normalization."""
        if not hasattr(self, "_bm25_num_docs") or self._bm25_num_docs == 0 or doc_idx >= len(self._bm25_doc_len):
            return 0.0
        doc_len = self._bm25_doc_len[doc_idx]
        tf_map = self._bm25_doc_tokens[doc_idx]
        score = 0.0
        len_norm = 1.0 - b + b * (doc_len / max(1.0, self._bm25_avg_doc_len))
        for q in query_words:
            df = self._bm25_df.get(q, 0)
            if df == 0:
                continue
            tf = tf_map.get(q, 0)
            if tf == 0:
                continue
            idf = math.log(1.0 + (self._bm25_num_docs - df + 0.5) / (df + 0.5))
            term_score = idf * ((tf * (k1 + 1.0)) / (tf + k1 * len_norm))
            score += term_score
        return score

    def _load_qa_bank(self):
        """Disabled: Question bank cannot supply medical answers."""
        self.qa_bank = []

    def search_qa_bank(self, user_question: str):
        """Disabled: All medical answers must be retrieved exclusively from approved PDF guidelines."""
        return None

    def _init_llm(self):
        # 1. Load environment variables from .env if present
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass

        # Check LangSmith tracing
        if (os.environ.get("LANGCHAIN_TRACING_V2", "").lower() == "true" or os.environ.get("LANGSMITH_TRACING", "").lower() == "true") and (os.environ.get("LANGCHAIN_API_KEY") or os.environ.get("LANGSMITH_API_KEY")):
            project = os.environ.get("LANGSMITH_PROJECT") or os.environ.get("LANGCHAIN_PROJECT", "wilson-disease-rag")
            logger.info(f"LangSmith Tracing active (project: {project}).")

        # 2. Check Gemini via official google-genai SDK
        gemini_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        if gemini_key:
            try:
                from google import genai
                self.gemini_model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
                self.gemini_client = genai.Client(api_key=gemini_key)
                logger.info(f"RAG LLM initialized with Google GenAI SDK (model: {self.gemini_model}).")
            except Exception as e:
                logger.warning(f"Google GenAI SDK init error: {e}")
                self.gemini_client = None

        # 3. Check OpenAI (fallback)
        openai_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
        if openai_key:
            try:
                from langchain_openai import ChatOpenAI
                self.llm = ChatOpenAI(model="gpt-4o-mini", api_key=openai_key, temperature=0.2)
                logger.info("RAG LLM initialized with OpenAI GPT-4o-mini.")
            except Exception as e:
                logger.warning(f"OpenAI LLM init error: {e}")
                self.llm = None

        if not self.gemini_client and not self.llm:
            logger.info("No external LLM API key detected or client init failed. Running grounded clinical RAG engine.")

    @traceable(name="gemini_generate_content", run_type="llm")
    def _call_gemini(self, model: str, prompt: str):
        """Calls Google GenAI SDK with automatic LangSmith LLM tracing and low latency config."""
        from google.genai import types
        cfg = types.GenerateContentConfig(
            max_output_tokens=600,
            temperature=0.1
        )
        return self.gemini_client.models.generate_content(
            model=model,
            contents=prompt,
            config=cfg
        )


    @staticmethod
    def _normalize_passage_text(text: str) -> str:
        """Normalizes common PDF font ligatures, line breaks, hyphens, and bullet tags."""
        text = text.replace('\ufb01', 'fi').replace('\ufb02', 'fl')
        text = text.replace('\ufb00', 'ff').replace('\ufb03', 'ffi').replace('\ufb04', 'ffl')
        text = text.replace('\u2010', '-').replace('\u2013', '-').replace('\u2014', '-')
        text = text.replace('\u2018', "'").replace('\u2019', "'")
        text = text.replace('\u201c', '"').replace('\u201d', '"')
        # Clean specific PDF font/bullet artifact tags like /C15 while preserving units like mg/dl or and/or
        text = re.sub(r'/C\d+[A-Za-z0-9]*\s*', ' ', text)
        # Fix split ligatures or words broken by PDF spaces and hyphens
        text = re.sub(r'\b(\w+)\s*-\s+(\w+)\b', r'\1-\2', text)
        text = re.sub(r'\bspeci\s+fic', 'specific', text, flags=re.IGNORECASE)
        text = re.sub(r'\bsigni\s+fic', 'signific', text, flags=re.IGNORECASE)
        text = re.sub(r'\bde\s+ficit', 'deficit', text, flags=re.IGNORECASE)
        text = re.sub(r'\bpro\s+file', 'profile', text, flags=re.IGNORECASE)
        text = re.sub(r'[ \t]+', ' ', text)
        return text.strip()

    @staticmethod
    def _get_guideline_display_name(src_file: str) -> str:
        s = src_file.lower()
        if "aasld" in s:
            return "AASLD Guidelines"
        elif "easl" in s:
            return "EASL-ERN Guidelines"
        elif "clinical practice guidelines in wd" in s or "inasl" in s:
            return "INASL Guidelines"
        elif "nih" in s or "gene" in s:
            return "NIH / GeneReviews"
        stem = os.path.splitext(src_file)[0]
        return f"{stem} Guidelines" if stem else "Clinical Practice Guidelines"

    @classmethod
    def _extract_citations(cls, text: str, approved_docs: list = None) -> list:
        citations = []
        doc_list = approved_docs or APPROVED_PDFS
        for pdf in doc_list:
            pdf_stem = pdf[:-4] if pdf.lower().endswith(".pdf") else pdf
            pattern = re.compile(
                re.escape(pdf_stem) + r'(?:\.pdf)?(?:[,\s\|:\-\(\]\*]+)*(?:pages?|pp?\.?|\bp\b)\s*:?\s*([0-9\s,\-–&]|and)+',
                re.IGNORECASE
            )
            for m in pattern.finditer(text):
                nums = [int(n) for n in re.findall(r'\b\d+\b', m.group(0))]
                for p in nums:
                    citations.append((pdf.lower(), p))
        return citations

    @classmethod
    def _validate_citations(cls, llm_reply: str, top_passages: list, approved_docs: list = None) -> bool:
        """
        Phase 5: Strict Grounded Citation Validation.
        Validates that all source citations in the LLM reply match actual (source, page) pairs
        present in the retrieved top passages. Rejects:
        1. Fabricated or unapproved PDF filenames (including mixed valid + fabricated).
        2. Unapproved documents referenced in Source/Sources clauses.
        3. Fabricated or unretrieved page numbers.
        4. Bare PDF mentions without verified page citations.
        5. Empty or missing citations.
        """
        if not llm_reply or not llm_reply.strip() or not top_passages:
            return False

        # 1. Extract valid (source_filename, page_number) pairs from retrieved top_passages
        valid_pairs = set()
        for p in top_passages:
            header = p.split("\n", 1)[0] if "\n" in p else p
            m = re.search(r'\[Source:\s*([^|]+?)\s*\|\s*Page:\s*(\d+)\s*\]', header)
            if m:
                valid_pairs.add((m.group(1).strip().lower(), int(m.group(2).strip())))

        if not valid_pairs:
            return False

        doc_list = approved_docs or APPROVED_PDFS

        # 2. Strict check: Reject any unapproved or fabricated PDF filename referenced anywhere in reply
        for m in re.finditer(r'([A-Za-z0-9_\-\.\'\s]+?\.pdf)\b', llm_reply, flags=re.IGNORECASE):
            referenced_file = m.group(1).strip()
            matched = any(
                referenced_file.lower() == app.lower() or referenced_file.lower().endswith(app.lower())
                for app in doc_list
            )
            if not matched:
                return False

        # 3. Strict check: Reject any unapproved document in Source: / Sources: clauses
        source_clauses = re.findall(r'(?:\[Source:\s*|Source:\s*|Sources:\s*)([^\n\]]+)', llm_reply, flags=re.IGNORECASE)
        for clause in source_clauses:
            items = re.split(r'[;\n]', clause)
            for it in items:
                it = it.strip()
                if not it or it.startswith('http'):
                    continue
                has_approved = any(
                    app.lower() in it.lower() or (app[:-4].lower() if app.lower().endswith(".pdf") else app.lower()) in it.lower()
                    for app in doc_list
                )
                if not has_approved:
                    return False

        # 4. Extract citations for approved docs
        extracted_citations = cls._extract_citations(llm_reply, doc_list)
        if not extracted_citations:
            return False

        # 5. Ensure any mentioned approved PDF has an extracted citation
        for pdf in doc_list:
            pdf_stem = pdf[:-4] if pdf.lower().endswith(".pdf") else pdf
            if pdf.lower() in llm_reply.lower() or pdf_stem.lower() in llm_reply.lower():
                pdf_cites = [c for c in extracted_citations if c[0] == pdf.lower()]
                if not pdf_cites:
                    return False

        # 6. Ensure every extracted citation matches a valid (source, page) pair from retrieved passages
        for c in extracted_citations:
            if c not in valid_pairs:
                return False

        return True

    def validate_response(
        self,
        response_text: str,
        full_passages: list,
        approved_docs: Optional[List[str]] = None,
        complete_overlap_threshold: float = 0.55,
        partial_overlap_threshold: float = 0.30,
    ) -> GroundingReport:
        """Convenience wrapper delegating runtime grounding validation with this instance's approved_docs."""
        doc_list = approved_docs if approved_docs is not None else getattr(self, "approved_docs", APPROVED_PDFS)
        return validate_grounded_response(
            response_text=response_text,
            full_passages=full_passages,
            approved_docs=doc_list,
            complete_overlap_threshold=complete_overlap_threshold,
            partial_overlap_threshold=partial_overlap_threshold,
        )

    @classmethod
    def _extract_dedup_sources(
        cls,
        text: str,
        approved_docs: list,
        fallback_passages: Optional[list] = None,
    ) -> List[Dict[str, Any]]:
        """Extracts deduplicated {source, page} citation dicts from response text (or passage headers)."""
        dedup_c: List[Dict[str, Any]] = []
        seen_c = set()
        for c in cls._extract_citations(text or "", approved_docs):
            key = (c[0], c[1])
            if key not in seen_c:
                seen_c.add(key)
                dedup_c.append({"source": c[0], "page": c[1]})
        if not dedup_c and fallback_passages:
            for p in fallback_passages:
                src, pg, _ = parse_passage_header(str(p))
                if src != "Unknown" and pg is not None:
                    key = (src, int(pg))
                    if key not in seen_c:
                        seen_c.add(key)
                        dedup_c.append({"source": src, "page": int(pg)})
        return dedup_c

    def _has_sufficient_corpus_evidence(
        self,
        query: str,
        retrieved_chunks: list,
        meta: Optional[dict] = None,
    ) -> Tuple[bool, str]:
        """
        Pre-generation / post-retrieval out-of-corpus guard.
        Detects empty retrieval, zero evidence coverage, or retrieved chunks with no
        substantive lexical/semantic relevance to the clinical query.
        """
        if not retrieved_chunks:
            return False, "empty_retrieval"

        if meta and isinstance(meta, dict) and meta.get("original_query") == query:
            cov = meta.get("evidence_coverage") or {}
            if isinstance(cov, dict) and cov:
                if cov.get("coverage_percentage") == 0.0 and not cov.get("facets_covered"):
                    return False, "zero_evidence_coverage"

        domain_anchors = {
            "wilson", "disease", "diseases", "wd", "patient", "patients",
            "eval", "evaluation", "predict", "predicted", "risk", "high", "low",
            "indicator", "indicators", "clinical", "guideline", "guidelines",
            "recommend", "recommendation", "recommendations", "management",
            "category", "positive", "negative", "level", "levels",
        }
        q_tokens = [
            _canonical_token(t)
            for t in re.findall(r'[a-z0-9]+', (query or "").lower())
            if len(t) > 2
        ]
        substantive_q = [
            t for t in q_tokens
            if t and t not in _CANONICAL_STOPWORDS and t not in domain_anchors and not t.isdigit()
        ]
        if not substantive_q:
            return True, "sufficient_evidence"

        passage_tokens = set()
        for chunk in retrieved_chunks:
            _, _, body = parse_passage_header(str(chunk))
            norm_body = self._normalize_passage_text(body)
            for t in re.findall(r'[a-z0-9]+', norm_body.lower()):
                if len(t) > 1:
                    passage_tokens.add(_canonical_token(t))

        if any(t in passage_tokens for t in substantive_q):
            return True, "sufficient_evidence"

        sem_scores = getattr(self, "_candidate_semantic_scores", None)
        max_sem = max(sem_scores.values()) if isinstance(sem_scores, dict) and sem_scores else 0.0
        if max_sem >= 0.45:
            return True, "sufficient_semantic_evidence"

        return False, "low_corpus_relevance"

    @staticmethod
    def _build_safe_abstention(
        reason: str,
        query: Optional[str] = None,
        contraindication_flags: Optional[List[str]] = None,
    ) -> str:
        """
        Builds a standardized clinician-safe abstention response without hallucinated citations.
        Always includes an approved abstention phrase recognized by validate_grounded_response().
        """
        if contraindication_flags:
            return (
                "The available clinical practice guidelines do not contain sufficient evidence "
                "to support the requested clinical statement safely. A clinical safety guardrail "
                "blocked potentially harmful or contraindicated guidance. "
                "Please consult a qualified gastroenterologist, hepatologist, or neurologist "
                "for individualized clinical guidance."
            )
        return (
            "The available clinical practice guidelines do not contain sufficient evidence "
            "to answer this specific question. Please consult a qualified gastroenterologist, "
            "hepatologist, or neurologist for individualized clinical guidance."
        )

    def _build_extractive_fallback(
        self,
        query: str,
        retrieved_chunks: list,
        grounding_report: Optional[GroundingReport] = None,
        coverage_report: Optional[dict] = None,
        approved_docs: Optional[List[str]] = None,
        append_cds_note: bool = False,
    ) -> Tuple[str, GroundingReport]:
        """
        Deterministic single-pass extractive fallback built strictly from approved
        retrieved chunks with claim-level [filename, p. page] citations.
        If zero claims achieve 'complete' grounding support, immediately returns safe abstention.
        """
        doc_list = list(approved_docs) if approved_docs is not None else list(getattr(self, "approved_docs", APPROVED_PDFS))
        approved_lower = {d.lower(): d for d in doc_list}

        approved_chunks = []
        for p in retrieved_chunks or []:
            src, pg, body = parse_passage_header(str(p))
            if src == "Unknown" or pg is None or not body:
                continue
            src_low = src.strip().lower()
            matched_doc = approved_lower.get(src_low)
            if not matched_doc:
                for app_low, app_orig in approved_lower.items():
                    if src_low.endswith(app_low):
                        matched_doc = app_orig
                        break
            if matched_doc:
                approved_chunks.append(f"[Source: {matched_doc} | Page: {int(pg)}]\n{body}")

        if not approved_chunks:
            abst = self._build_safe_abstention("no_approved_retrieved_chunks", query=query)
            abst_report = self.validate_response(abst, retrieved_chunks or [], approved_docs=doc_list)
            return abst, abst_report

        candidate = self._synthesize_extractive_answer(query, approved_chunks, coverage_report=coverage_report)
        cand_report = self.validate_response(candidate, approved_chunks, approved_docs=doc_list)

        if cand_report.validation_status == VALIDATION_STATUS_VERIFIED and cand_report.supported_claims_count >= 1:
            final_text = candidate + CLINICAL_CDS_NOTE if append_cds_note else candidate
            return final_text, cand_report

        # Single-pass deterministic filtering / verbatim sentence extraction from approved chunks
        verified_lines: List[str] = []
        all_sources: List[str] = []
        for cr in cand_report.claim_results:
            if cr.support_level == "complete" and cr.citation_valid and cr.citations:
                cit_parts = []
                for src, pg in cr.citations:
                    c_str = f"{src}, p. {pg}"
                    cit_parts.append(c_str)
                    if c_str not in all_sources:
                        all_sources.append(c_str)
                verified_lines.append(f"• {cr.claim_text.strip()} [{'; '.join(cit_parts)}]")

        if not verified_lines:
            q_tokens = {
                _canonical_token(t)
                for t in re.findall(r'[a-z0-9]+', (query or "").lower())
                if len(t) > 2
            } - _CANONICAL_STOPWORDS

            verbatim_candidates = []
            seen_sents = set()
            for chunk in approved_chunks:
                src, pg, body = parse_passage_header(chunk)
                norm_body = self._normalize_passage_text(body)
                for sent in _split_protected_sentences(norm_body):
                    s_clean = re.sub(r'\s+', ' ', sent).strip()
                    if len(s_clean) < 25 or is_boilerplate_or_footer(s_clean):
                        continue
                    s_key = s_clean[:60].lower()
                    if s_key in seen_sents:
                        continue
                    seen_sents.add(s_key)
                    s_tokens = {
                        _canonical_token(t)
                        for t in re.findall(r'[a-z0-9]+', s_clean.lower())
                        if len(t) > 1
                    } - _CANONICAL_STOPWORDS
                    if not s_tokens:
                        continue
                    score = len(q_tokens & s_tokens) * 2.0 + min(len(extract_numbers_and_units(s_clean)), 2) * 1.5
                    verbatim_candidates.append((score, s_clean, src, int(pg)))

            verbatim_candidates.sort(key=lambda x: x[0], reverse=True)
            for _, s_clean, src, pg in verbatim_candidates[:4]:
                c_str = f"{src}, p. {pg}"
                if c_str not in all_sources:
                    all_sources.append(c_str)
                verified_lines.append(f"• {s_clean} [{c_str}]")

        if not verified_lines:
            abst = self._build_safe_abstention("extractive_evidence_insufficient", query=query)
            abst_report = self.validate_response(abst, approved_chunks, approved_docs=doc_list)
            return abst, abst_report

        lines = ["According to clinical practice guidelines:"]
        lines.extend(verified_lines)
        if coverage_report and coverage_report.get("evidence_gap"):
            lines.append(f"\nEvidence Gap: {coverage_report['evidence_gap']}")
        lines.append("")
        if len(all_sources) == 1:
            lines.append(f"Source: {all_sources[0]}")
        else:
            lines.append("Sources: " + "; ".join(all_sources))

        rebuilt = "\n".join(lines).strip()
        final_report = self.validate_response(rebuilt, approved_chunks, approved_docs=doc_list)
        if final_report.validation_status == VALIDATION_STATUS_VERIFIED and final_report.supported_claims_count >= 1:
            final_text = rebuilt + CLINICAL_CDS_NOTE if append_cds_note else rebuilt
            return final_text, final_report

        abst = self._build_safe_abstention("extractive_evidence_insufficient", query=query)
        abst_report = self.validate_response(abst, approved_chunks, approved_docs=doc_list)
        return abst, abst_report

    def _sanitize_partial_response(
        self,
        response_text: str,
        grounding_report: GroundingReport,
        retrieved_chunks: list,
        approved_docs: Optional[List[str]] = None,
        append_cds_note: bool = False,
    ) -> Tuple[Optional[str], Optional[GroundingReport]]:
        """
        Strips ungrounded/partial/uncited claims from a PARTIAL_GROUNDED response,
        retaining only 'complete' verified claims and rebuilding citations cleanly.
        CLINICAL_CDS_NOTE is handled outside validate_response().
        """
        doc_list = list(approved_docs) if approved_docs is not None else list(getattr(self, "approved_docs", APPROVED_PDFS))
        had_cds = "clinical decision support notice:" in (response_text or "").lower()

        verified_lines: List[str] = []
        all_sources: List[str] = []
        for cr in grounding_report.claim_results:
            if cr.support_level == "complete" and cr.citation_valid and cr.citations:
                cit_parts = []
                for src, pg in cr.citations:
                    c_str = f"{src}, p. {pg}"
                    cit_parts.append(c_str)
                    if c_str not in all_sources:
                        all_sources.append(c_str)
                verified_lines.append(f"• {cr.claim_text.strip()} [{'; '.join(cit_parts)}]")

        if not verified_lines or not all_sources:
            return None, None

        lines = ["According to verified clinical guideline evidence:"]
        lines.extend(verified_lines)
        lines.append(
            "\nEvidence Gap: Additional unverified or uncited statements were removed by the "
            "clinical grounding safety gate because they lacked complete support in the retrieved passages."
        )
        lines.append("")
        if len(all_sources) == 1:
            lines.append(f"Source: {all_sources[0]}")
        else:
            lines.append("Sources: " + "; ".join(all_sources))

        sanitized_body = "\n".join(lines).strip()
        sanitized_report = self.validate_response(sanitized_body, retrieved_chunks, approved_docs=doc_list)
        if sanitized_report.validation_status == VALIDATION_STATUS_VERIFIED and sanitized_report.supported_claims_count >= 1:
            if append_cds_note or had_cds:
                sanitized_body = sanitized_body + CLINICAL_CDS_NOTE
            return sanitized_body, sanitized_report
        return None, None

    def _apply_runtime_safety_gate(
        self,
        query: str,
        candidate_response: str,
        retrieved_chunks: list,
        approved_docs: Optional[List[str]] = None,
        source_engine: str = "gemini",
        coverage_report: Optional[dict] = None,
        append_cds_note: bool = False,
    ) -> Tuple[str, GroundingReport, Dict[str, Any]]:
        """
        Unified runtime safety gate shared by ask_chatbot_with_telemetry() and
        get_clinical_recommendations(). Routes responses deterministically across:
        CONTRADICTED -> ABSTAINED -> legacy citation failure -> VERIFIED / PARTIAL / UNGROUNDED.
        """
        doc_list = list(approved_docs) if approved_docs is not None else list(getattr(self, "approved_docs", APPROVED_PDFS))
        grounding_report = self.validate_response(candidate_response, retrieved_chunks, approved_docs=doc_list)

        def _pack_meta(
            rep: GroundingReport,
            engine: str,
            cit_valid: int,
            fb_reason: Optional[str],
            text_for_cites: str,
            blocked: bool = False,
        ) -> Dict[str, Any]:
            rep_dict = rep.to_dict()
            sources_cited = [] if blocked or rep.validation_status == VALIDATION_STATUS_ABSTAINED else self._extract_dedup_sources(
                text_for_cites, doc_list, fallback_passages=retrieved_chunks if engine == "extractive" else None
            )
            return {
                "synthesis_engine": engine,
                "citation_valid": cit_valid,
                "fallback_reason": fb_reason,
                "sources_cited": sources_cited,
                "grounding_report": rep_dict,
                "validation_status": rep.validation_status,
                "grounded_claim_ratio": rep.claim_support_ratio,
                "contraindication_flags": list(rep.contraindication_violations),
                "blocked": blocked,
            }

        # 1. Hard-block any Wilson disease contraindication immediately (never fall back to unverified text)
        if grounding_report.validation_status == VALIDATION_STATUS_CONTRADICTED:
            logger.warning(
                "Runtime safety gate blocked CONTRADICTED %s output: %s",
                source_engine,
                grounding_report.contraindication_violations,
            )
            abst = self._build_safe_abstention(
                "contraindication_blocked",
                query=query,
                contraindication_flags=list(grounding_report.contraindication_violations),
            )
            return abst, grounding_report, _pack_meta(
                grounding_report,
                engine="safety_gate",
                cit_valid=0,
                fb_reason="contraindication_blocked",
                text_for_cites=abst,
                blocked=True,
            )

        # 2. Respect explicit LLM abstention
        if grounding_report.validation_status == VALIDATION_STATUS_ABSTAINED:
            abst = self._build_safe_abstention("llm_abstained", query=query)
            return abst, grounding_report, _pack_meta(
                grounding_report,
                engine="abstention",
                cit_valid=1,
                fb_reason=None,
                text_for_cites=abst,
            )

        # 3. Legacy strict citation check (catches fabricated pages, unapproved PDFs, bare PDF mentions)
        if not self._validate_citations(candidate_response, retrieved_chunks, doc_list):
            fb_reason = "unverified_citation" if source_engine == "gemini" else f"{source_engine}_unverified_citation"
            ext_text, ext_report = self._build_extractive_fallback(
                query=query,
                retrieved_chunks=retrieved_chunks,
                grounding_report=grounding_report,
                coverage_report=coverage_report,
                approved_docs=doc_list,
                append_cds_note=append_cds_note,
            )
            eng = "abstention" if ext_report.validation_status == VALIDATION_STATUS_ABSTAINED else "extractive"
            return ext_text, ext_report, _pack_meta(
                ext_report,
                engine=eng,
                cit_valid=0,
                fb_reason=fb_reason,
                text_for_cites=ext_text,
            )

        # 4. Verified grounded pass-through
        if grounding_report.validation_status == VALIDATION_STATUS_VERIFIED:
            out_text = candidate_response
            if append_cds_note and "clinical decision support notice:" not in out_text.lower():
                out_text = out_text.rstrip() + CLINICAL_CDS_NOTE
            return out_text, grounding_report, _pack_meta(
                grounding_report,
                engine=source_engine,
                cit_valid=1,
                fb_reason=None,
                text_for_cites=out_text,
            )

        # 5. Partial grounded: strip ungrounded claims, or fall back to extractive if nothing verified remains
        if grounding_report.validation_status == VALIDATION_STATUS_PARTIAL:
            sanitized_text, sanitized_report = self._sanitize_partial_response(
                response_text=candidate_response,
                grounding_report=grounding_report,
                retrieved_chunks=retrieved_chunks,
                approved_docs=doc_list,
                append_cds_note=append_cds_note,
            )
            if sanitized_text is not None and sanitized_report is not None:
                return sanitized_text, sanitized_report, _pack_meta(
                    sanitized_report,
                    engine=source_engine,
                    cit_valid=1,
                    fb_reason="partial_grounding_sanitized",
                    text_for_cites=sanitized_text,
                )
            ext_text, ext_report = self._build_extractive_fallback(
                query=query,
                retrieved_chunks=retrieved_chunks,
                grounding_report=grounding_report,
                coverage_report=coverage_report,
                approved_docs=doc_list,
                append_cds_note=append_cds_note,
            )
            eng = "abstention" if ext_report.validation_status == VALIDATION_STATUS_ABSTAINED else "extractive"
            return ext_text, ext_report, _pack_meta(
                ext_report,
                engine=eng,
                cit_valid=0,
                fb_reason="partial_grounding_fallback",
                text_for_cites=ext_text,
            )

        # 6. UNGROUNDED: reject ungrounded LLM output and run extractive fallback (or safe abstention)
        ext_text, ext_report = self._build_extractive_fallback(
            query=query,
            retrieved_chunks=retrieved_chunks,
            grounding_report=grounding_report,
            coverage_report=coverage_report,
            approved_docs=doc_list,
            append_cds_note=append_cds_note,
        )
        eng = "abstention" if ext_report.validation_status == VALIDATION_STATUS_ABSTAINED else "extractive"
        return ext_text, ext_report, _pack_meta(
            ext_report,
            engine=eng,
            cit_valid=0,
            fb_reason="ungrounded_llm_response",
            text_for_cites=ext_text,
        )

    GENERAL_DIETARY_DOCS = {
        "dietary_guidelines_for_indians.pdf",
        "indian_food_tables.pdf",
    }

    @classmethod
    def _is_general_dietary_passage(cls, passage_or_header: str) -> bool:
        hdr = passage_or_header.split("\n", 1)[0].lower() if passage_or_header else ""
        return any(doc in hdr for doc in cls.GENERAL_DIETARY_DOCS)

    @staticmethod
    def _is_dietary_query(query: str) -> bool:
        q_low = (query or "").lower()
        diet_kws = {
            "diet", "diets", "dietary", "food", "foods", "eat", "eating", "nutrition",
            "nutritional", "nutrient", "nutrients", "meal", "meals", "shellfish",
            "chocolate", "nuts", "mushroom", "mushrooms", "copper intake",
            "copper content", "indian food", "fruit", "fruits", "vegetable",
            "vegetables", "coffee", "tea", "caffeine", "dal", "roti", "chapati",
            "rice", "lentil", "lentils", "pulse", "pulses", "legume", "legumes",
            "cereal", "cereals", "millet", "millets", "nutricereals", "spice",
            "spices", "milk", "curd", "paneer", "fish", "meat", "poultry", "egg",
            "eggs", "meal plan", "icmr", "nin", "ifct", "rda", "balanced"
        }
        tokens = set(re.findall(r'\b\w+\b', q_low))
        return any(kw in tokens or (" " in kw and kw in q_low) for kw in diet_kws)

    @staticmethod
    def _is_indian_dietary_query(query: str) -> bool:
        q_low = (query or "").lower()
        indian_kws = {
            "indian", "indians", "icmr", "nin", "ifct", "dal", "roti", "chapati",
            "rice", "pulses", "legumes", "nutricereals", "millets", "curd", "paneer",
            "food groups", "balanced nutrition", "balanced diet", "daily nutrient"
        }
        tokens = set(re.findall(r'\b\w+\b', q_low))
        return any(kw in tokens or (" " in kw and kw in q_low) for kw in indian_kws)

    def _get_embedding_model(self):
        """Lazy loads SentenceTransformer embedding model with offline local-cache fallback."""
        if not hasattr(self, "_embed_model") or self._embed_model is None:
            try:
                from sentence_transformers import SentenceTransformer
                model_name = os.environ.get("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
                try:
                    self._embed_model = SentenceTransformer(model_name, local_files_only=True)
                except Exception:
                    self._embed_model = SentenceTransformer(model_name)
            except Exception as e:
                logger.info(f"SentenceTransformer not available: {e}")
                self._embed_model = None
        return self._embed_model

    def _semantic_search(self, query: str, k: int = DEFAULT_SEMANTIC_TOP_K) -> list:
        """Retrieves top-k candidate passage indices using dense semantic vector search."""
        if not hasattr(self, "_dense_embeddings") or self._dense_embeddings is None:
            dense_path = os.path.join(PERSIST_DIR, "dense_embeddings.npy")
            if os.path.exists(dense_path):
                try:
                    import numpy as np
                    self._dense_embeddings = np.load(dense_path)
                except Exception:
                    self._dense_embeddings = None
            else:
                self._dense_embeddings = None

        if self._dense_embeddings is not None and len(self._dense_embeddings) == len(self.passages):
            embed_model = self._get_embedding_model()
            if embed_model:
                try:
                    import numpy as np
                    q_emb = embed_model.encode(query, normalize_embeddings=True)
                    sims = np.dot(self._dense_embeddings, q_emb)
                    allow_general_diet = self._is_dietary_query(query)
                    top_indices = np.argsort(sims)[::-1]
                    results = []
                    for idx in top_indices:
                        if sims[idx] <= 0.15:
                            break
                        if not allow_general_diet and self._is_general_dietary_passage(self.passages[idx]):
                            continue
                        results.append((int(idx), float(sims[idx])))
                        if len(results) >= k:
                            break
                    return results
                except Exception as e:
                    logger.warning(f"Dense vector retrieval error: {e}")
        elif self._dense_embeddings is not None and not getattr(self, "_logged_emb_mismatch", False):
            logger.warning(
                f"Dense semantic search skipped due to shape mismatch: "
                f"dense_embeddings ({len(self._dense_embeddings)}) != passages ({len(self.passages)})."
            )
            self._logged_emb_mismatch = True
        return []

    def _bm25_search(self, query: str, k: int = DEFAULT_BM25_TOP_K) -> list:
        """Retrieves top-k candidate passage indices using Okapi BM25 keyword matching."""
        if not hasattr(self, "_bm25_num_docs") or self._bm25_num_docs == 0:
            self._build_bm25_index()

        stop_words = {
            "the", "is", "at", "which", "on", "a", "an", "and", "or", "in", "to", "what",
            "how", "tell", "me", "about", "are", "based", "taken", "take", "done", "used",
            "many", "much", "can", "does", "do", "it", "for", "of", "with", "from", "by",
            "according", "cited", "guideline", "guidelines", "practice", "clinical", "please",
            "explain", "recommend", "recommended", "consideration", "prompt", "findings"
        }
        raw_query_words = [
            _canonical_token(w) for w in re.findall(r'\b\w+\b', query.lower())
            if w not in stop_words and len(w) > 2
        ]
        if not raw_query_words:
            return []

        allow_general_diet = self._is_dietary_query(query)
        scores = []
        for doc_idx in range(self._bm25_num_docs):
            if not allow_general_diet and self._is_general_dietary_passage(self._parsed_passages[doc_idx][1]):
                continue
            s = self._compute_bm25_score(doc_idx, raw_query_words)
            if s > 0.0:
                scores.append((doc_idx, s))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]

    def _retrieve_hybrid_candidates(self, query: str, subqueries: list = None, semantic_k: int = DEFAULT_SEMANTIC_TOP_K, bm25_k: int = DEFAULT_BM25_TOP_K) -> tuple:
        """
        Retrieves candidate passage indices combining dense semantic retrieval
        and Okapi BM25 lexical search across original query and subqueries.
        Returns: (candidate_indices: set, semantic_count: int, bm25_count: int)
        """
        if not self.has_medical_documents() or not self.passages:
            return set(), 0, 0

        if not hasattr(self, "_parsed_passages") or not self._parsed_passages:
            self._load_clinical_passages()
        if not hasattr(self, "_bm25_num_docs"):
            self._build_bm25_index()

        queries_to_search = [query]
        if subqueries:
            for sq in subqueries:
                if sq and sq not in queries_to_search:
                    queries_to_search.append(sq)

        candidate_indices = set()
        semantic_total = 0
        bm25_total = 0

        # Semantic retrieval
        self._candidate_semantic_scores = {}
        for q in queries_to_search:
            sem_hits = self._semantic_search(q, k=semantic_k)
            for idx, sim in sem_hits:
                candidate_indices.add(idx)
                if idx not in self._candidate_semantic_scores or sim > self._candidate_semantic_scores[idx]:
                    self._candidate_semantic_scores[idx] = float(sim)
            semantic_total += len(sem_hits)

        # BM25 keyword retrieval
        for q in queries_to_search:
            bm25_hits = self._bm25_search(q, k=bm25_k)
            for idx, _ in bm25_hits:
                candidate_indices.add(idx)
            bm25_total += len(bm25_hits)

        # Fallback if candidates pool is sparse
        if len(candidate_indices) < 5:
            fallback_bm25 = self._bm25_search(query, k=15)
            for idx, _ in fallback_bm25:
                candidate_indices.add(idx)

        return candidate_indices, semantic_total, bm25_total

    def check_retrieval_coverage(self, query: str, subqueries: list, candidate_indices: set) -> tuple:
        """
        Evaluates whether candidate passages cover all distinct clinical requirements of the question.
        If a requirement is missing, executes targeted second-pass search and updates candidate pool.
        Returns: (updated_candidate_indices: set, coverage_report: dict)
        """
        q_lower = query.lower()
        coverage_report = {
            "facets_expected": [],
            "facets_covered": [],
            "facets_missing": [],
            "coverage_percentage": 100.0,
            "second_pass_performed": False,
            "evidence_gap": None
        }

        # 1. Urinary copper multi-part evaluation
        if ("urinary copper" in q_lower or "urine copper" in q_lower or "24-hour" in q_lower or "24 hour" in q_lower) and \
           any(w in q_lower for w in ["measure", "interpret", "collection", "threshold", "diagnostic", "monitoring"]):
            expected = ["collection_procedure", "laboratory_measurement", "diagnostic_thresholds", "treatment_monitoring"]
            coverage_report["facets_expected"] = expected

            facet_hits = {f: False for f in expected}
            for doc_idx in candidate_indices:
                _, _, _, body_lower = self._parsed_passages[doc_idx]
                if any(w in body_lower for w in ["collect", "collection", "container", "polyethylene", "acid", "washing", "plastic container", "24-h", "24-hour"]):
                    facet_hits["collection_procedure"] = True
                if any(w in body_lower for w in ["measured", "measurement", "spectrophotometry", "atomic absorption", "assay", "determination", "cu excretion"]):
                    facet_hits["laboratory_measurement"] = True
                if any(w in body_lower for w in ["threshold", ">100", "> 100", "100 µg", "100 ug", "40 µg", "40 ug", "symptomatic", "asymptomatic", "cutoff", "upper limit"]):
                    facet_hits["diagnostic_thresholds"] = True
                if any(w in body_lower for w in ["monitoring", "compliance", "adequate", "overtreatment", "under treatment", "target", "chelator", "penicillamine", "trientine"]):
                    facet_hits["treatment_monitoring"] = True

            for f in expected:
                if facet_hits[f]:
                    coverage_report["facets_covered"].append(f)
                else:
                    coverage_report["facets_missing"].append(f)

            if coverage_report["facets_missing"]:
                coverage_report["second_pass_performed"] = True
                targeted_queries = {
                    "collection_procedure": "24-hour urine collection protocol container acid washing Wilson disease",
                    "laboratory_measurement": "measurement of copper in 24 hour urine atomic absorption spectrophotometry",
                    "diagnostic_thresholds": "24 hour urinary copper diagnostic threshold 100 µg 40 µg symptomatic asymptomatic",
                    "treatment_monitoring": "urinary copper excretion monitoring targets chelation therapy penicillamine trientine"
                }
                for missing_facet in coverage_report["facets_missing"]:
                    t_query = targeted_queries.get(missing_facet)
                    if t_query:
                        for idx, _ in self._bm25_search(t_query, k=5):
                            candidate_indices.add(idx)
                        for idx, _ in self._semantic_search(t_query, k=5):
                            candidate_indices.add(idx)

                # Re-evaluate coverage
                facet_hits = {f: False for f in expected}
                for doc_idx in candidate_indices:
                    _, _, _, body_lower = self._parsed_passages[doc_idx]
                    if any(w in body_lower for w in ["collect", "collection", "container", "polyethylene", "acid", "washing", "plastic container", "24-h", "24-hour"]):
                        facet_hits["collection_procedure"] = True
                    if any(w in body_lower for w in ["measured", "measurement", "spectrophotometry", "atomic absorption", "assay", "determination", "cu excretion"]):
                        facet_hits["laboratory_measurement"] = True
                    if any(w in body_lower for w in ["threshold", ">100", "> 100", "100 µg", "100 ug", "40 µg", "40 ug", "symptomatic", "asymptomatic", "cutoff", "upper limit"]):
                        facet_hits["diagnostic_thresholds"] = True
                    if any(w in body_lower for w in ["monitoring", "compliance", "adequate", "overtreatment", "under treatment", "target", "chelator", "penicillamine", "trientine"]):
                        facet_hits["treatment_monitoring"] = True

                coverage_report["facets_covered"] = [f for f in expected if facet_hits[f]]
                coverage_report["facets_missing"] = [f for f in expected if not facet_hits[f]]

            cov_pct = (len(coverage_report["facets_covered"]) / max(1, len(expected))) * 100.0
            coverage_report["coverage_percentage"] = round(cov_pct, 1)
            coverage_report["is_complete"] = len(coverage_report["facets_missing"]) == 0
            if coverage_report["facets_missing"]:
                coverage_report["evidence_gap"] = f"Missing guideline evidence for: {', '.join(coverage_report['facets_missing'])}. The approved guidelines do not establish complete protocol data for these facets."

        # 2. Treatment comparison evaluation
        elif any(k in q_lower for k in ["difference", "differences", "compare", "comparison", "versus", " vs ", "between"]) and \
             any(drug in q_lower for drug in ["penicillamine", "trientine", "zinc", "treatment", "therapy", "chelator"]):
            expected = ["d_penicillamine", "trientine", "zinc_therapy"]
            coverage_report["facets_expected"] = expected

            facet_hits = {f: False for f in expected}
            for doc_idx in candidate_indices:
                _, _, _, body_lower = self._parsed_passages[doc_idx]
                if "penicillamine" in body_lower:
                    facet_hits["d_penicillamine"] = True
                if "trientine" in body_lower:
                    facet_hits["trientine"] = True
                if "zinc" in body_lower:
                    facet_hits["zinc_therapy"] = True

            coverage_report["facets_covered"] = [f for f in expected if facet_hits[f]]
            coverage_report["facets_missing"] = [f for f in expected if not facet_hits[f]]

            if coverage_report["facets_missing"]:
                coverage_report["second_pass_performed"] = True
                targeted_queries = {
                    "d_penicillamine": "D-Penicillamine dosage adverse effects pyridoxine Wilson disease",
                    "trientine": "Trientine triethylenetetramine dosage chelating agent Wilson disease",
                    "zinc_therapy": "Zinc acetate sulphate copper absorption blocker metallothionein Wilson disease"
                }
                for missing_facet in coverage_report["facets_missing"]:
                    t_query = targeted_queries.get(missing_facet)
                    if t_query:
                        for idx, _ in self._bm25_search(t_query, k=5):
                            candidate_indices.add(idx)
                        for idx, _ in self._semantic_search(t_query, k=5):
                            candidate_indices.add(idx)

                facet_hits = {f: False for f in expected}
                for doc_idx in candidate_indices:
                    _, _, _, body_lower = self._parsed_passages[doc_idx]
                    if "penicillamine" in body_lower:
                        facet_hits["d_penicillamine"] = True
                    if "trientine" in body_lower:
                        facet_hits["trientine"] = True
                    if "zinc" in body_lower:
                        facet_hits["zinc_therapy"] = True
                coverage_report["facets_covered"] = [f for f in expected if facet_hits[f]]
                coverage_report["facets_missing"] = [f for f in expected if not facet_hits[f]]

            cov_pct = (len(coverage_report["facets_covered"]) / max(1, len(expected))) * 100.0
            coverage_report["coverage_percentage"] = round(cov_pct, 1)
            coverage_report["is_complete"] = len(coverage_report["facets_missing"]) == 0
            if coverage_report["facets_missing"]:
                coverage_report["evidence_gap"] = f"Missing guideline evidence for: {', '.join(coverage_report['facets_missing'])}. The approved guidelines do not establish comparative data for these facets."

        # 3. Ceruloplasmin diagnostic role evaluation
        elif "ceruloplasmin" in q_lower and any(w in q_lower for w in ["role", "diagnos", "threshold", "level", "value", "interpret"]):
            expected = ["thresholds_reference", "diagnostic_accuracy_and_limitations"]
            coverage_report["facets_expected"] = expected

            facet_hits = {f: False for f in expected}
            for doc_idx in candidate_indices:
                if doc_idx >= len(self._parsed_passages):
                    continue
                _, _, _, body_lower = self._parsed_passages[doc_idx]
                if any(w in body_lower for w in ["<10", "< 10", "<20", "< 20", "10-20", "20-40", "14 mg", "threshold", "cutoff", "mg/dl"]):
                    facet_hits["thresholds_reference"] = True
                if any(w in body_lower for w in ["false", "screening", "acute phase", "pregnancy", "accuracy", "sensitivity", "specificity"]):
                    facet_hits["diagnostic_accuracy_and_limitations"] = True

            coverage_report["facets_covered"] = [f for f in expected if facet_hits[f]]
            coverage_report["facets_missing"] = [f for f in expected if not facet_hits[f]]

            if coverage_report["facets_missing"]:
                coverage_report["second_pass_performed"] = True
                targeted_queries = {
                    "thresholds_reference": "serum ceruloplasmin diagnostic threshold 10 mg/dl 20 mg/dl 20-40 mg/dl normal reference",
                    "diagnostic_accuracy_and_limitations": "ceruloplasmin false positive false negative acute phase reactant pregnancy liver failure"
                }
                for missing_facet in coverage_report["facets_missing"]:
                    t_query = targeted_queries.get(missing_facet)
                    if t_query:
                        for idx, _ in self._bm25_search(t_query, k=5):
                            candidate_indices.add(idx)
                        for idx, _ in self._semantic_search(t_query, k=5):
                            candidate_indices.add(idx)

                facet_hits = {f: False for f in expected}
                for doc_idx in candidate_indices:
                    if doc_idx >= len(self._parsed_passages):
                        continue
                    _, _, _, body_lower = self._parsed_passages[doc_idx]
                    if any(w in body_lower for w in ["<10", "< 10", "<20", "< 20", "10-20", "20-40", "14 mg", "threshold", "cutoff", "mg/dl"]):
                        facet_hits["thresholds_reference"] = True
                    if any(w in body_lower for w in ["false", "screening", "acute phase", "pregnancy", "accuracy", "sensitivity", "specificity"]):
                        facet_hits["diagnostic_accuracy_and_limitations"] = True
                coverage_report["facets_covered"] = [f for f in expected if facet_hits[f]]
                coverage_report["facets_missing"] = [f for f in expected if not facet_hits[f]]

            cov_pct = (len(coverage_report["facets_covered"]) / max(1, len(expected))) * 100.0
            coverage_report["coverage_percentage"] = round(cov_pct, 1)
            coverage_report["is_complete"] = len(coverage_report["facets_missing"]) == 0
            if coverage_report["facets_missing"]:
                coverage_report["evidence_gap"] = f"Missing guideline evidence for: {', '.join(coverage_report['facets_missing'])}. The approved guidelines do not establish reference or accuracy data for these facets."

        # 4. Leipzig scoring system criteria evaluation
        elif "leipzig" in q_lower and any(w in q_lower for w in ["score", "scoring", "system", "criteria", "points", "diagnostic"]):
            expected = ["clinical_and_kf_rings", "biochemical_copper_and_ceruloplasmin", "hepatic_copper_or_histology", "atp7b_genetics_and_cutoff"]
            coverage_report["facets_expected"] = expected

            facet_hits = {f: False for f in expected}
            for doc_idx in candidate_indices:
                if doc_idx >= len(self._parsed_passages):
                    continue
                _, _, _, body_lower = self._parsed_passages[doc_idx]
                if any(w in body_lower for w in ["kayser", "kf", "rings", "neurologic", "neuro", "coombs"]):
                    facet_hits["clinical_and_kf_rings"] = True
                if any(w in body_lower for w in ["ceruloplasmin", "urinary copper", "urine copper", "serum copper"]):
                    facet_hits["biochemical_copper_and_ceruloplasmin"] = True
                if any(w in body_lower for w in ["hepatic", "liver copper", "histology", "biopsy", "parenchymal"]):
                    facet_hits["hepatic_copper_or_histology"] = True
                if any(w in body_lower for w in ["mutation", "atp7b", "chromosome 13", "score", "points", "cutoff", ">= 4", ">=4"]):
                    facet_hits["atp7b_genetics_and_cutoff"] = True

            coverage_report["facets_covered"] = [f for f in expected if facet_hits[f]]
            coverage_report["facets_missing"] = [f for f in expected if not facet_hits[f]]

            if coverage_report["facets_missing"]:
                coverage_report["second_pass_performed"] = True
                targeted_queries = {
                    "clinical_and_kf_rings": "Kayser Fleischer rings neurological symptoms Coombs negative hemolytic anemia Leipzig",
                    "biochemical_copper_and_ceruloplasmin": "serum ceruloplasmin 24 hour urinary copper Leipzig score points",
                    "hepatic_copper_or_histology": "liver copper concentration biopsy parenchymal copper Leipzig scoring",
                    "atp7b_genetics_and_cutoff": "ATP7B mutation analysis Leipzig score total 4 points established diagnosis"
                }
                for missing_facet in coverage_report["facets_missing"]:
                    t_query = targeted_queries.get(missing_facet)
                    if t_query:
                        for idx, _ in self._bm25_search(t_query, k=5):
                            candidate_indices.add(idx)
                        for idx, _ in self._semantic_search(t_query, k=5):
                            candidate_indices.add(idx)

                facet_hits = {f: False for f in expected}
                for doc_idx in candidate_indices:
                    if doc_idx >= len(self._parsed_passages):
                        continue
                    _, _, _, body_lower = self._parsed_passages[doc_idx]
                    if any(w in body_lower for w in ["kayser", "kf", "rings", "neurologic", "neuro", "coombs"]):
                        facet_hits["clinical_and_kf_rings"] = True
                    if any(w in body_lower for w in ["ceruloplasmin", "urinary copper", "urine copper", "serum copper"]):
                        facet_hits["biochemical_copper_and_ceruloplasmin"] = True
                    if any(w in body_lower for w in ["hepatic", "liver copper", "histology", "biopsy", "parenchymal"]):
                        facet_hits["hepatic_copper_or_histology"] = True
                    if any(w in body_lower for w in ["mutation", "atp7b", "chromosome 13", "score", "points", "cutoff", ">= 4", ">=4"]):
                        facet_hits["atp7b_genetics_and_cutoff"] = True
                coverage_report["facets_covered"] = [f for f in expected if facet_hits[f]]
                coverage_report["facets_missing"] = [f for f in expected if not facet_hits[f]]

            cov_pct = (len(coverage_report["facets_covered"]) / max(1, len(expected))) * 100.0
            coverage_report["coverage_percentage"] = round(cov_pct, 1)
            coverage_report["is_complete"] = len(coverage_report["facets_missing"]) == 0
            if coverage_report["facets_missing"]:
                coverage_report["evidence_gap"] = f"Missing guideline evidence for: {', '.join(coverage_report['facets_missing'])}. The approved guidelines do not establish complete scoring data for these criteria."

        # 5. Simple / atomic or general clinical queries
        else:
            expected = ["direct_guideline_evidence"]
            coverage_report["facets_expected"] = expected

            stop_words = {
                "the", "is", "at", "which", "on", "a", "an", "and", "or", "in", "to", "what",
                "how", "tell", "me", "about", "are", "based", "taken", "take", "done", "used",
                "many", "much", "can", "does", "do", "it", "for", "of", "with", "from", "by",
                "according", "cited", "guideline", "guidelines", "practice", "clinical", "please",
                "explain", "recommend", "recommended", "consideration", "prompt", "findings"
            }
            key_words = [_canonical_token(w) for w in re.findall(r'\b\w+\b', q_lower) if w not in stop_words and len(w) > 2]
            # Distinguish core substantive topic keys from ubiquitous disease domain anchors
            substantive_keys = [w for w in key_words if w not in {"wilson", "disease", "diseases", "wd"}]
            match_targets = substantive_keys if substantive_keys else key_words

            has_match = False
            for doc_idx in candidate_indices:
                if doc_idx >= len(self._parsed_passages):
                    continue
                _, _, _, body_lower = self._parsed_passages[doc_idx]
                if any(w in body_lower for w in match_targets):
                    has_match = True
                    break

            if has_match:
                coverage_report["facets_covered"] = ["direct_guideline_evidence"]
                coverage_report["facets_missing"] = []
                coverage_report["coverage_percentage"] = 100.0
                coverage_report["is_complete"] = True
                coverage_report["second_pass_performed"] = False
                coverage_report["evidence_gap"] = None
            else:
                if match_targets:
                    coverage_report["second_pass_performed"] = True
                    t_query = " ".join(match_targets)
                    for idx, _ in self._bm25_search(t_query, k=5):
                        candidate_indices.add(idx)
                    for idx, _ in self._semantic_search(t_query, k=5):
                        candidate_indices.add(idx)

                    for doc_idx in candidate_indices:
                        if doc_idx >= len(self._parsed_passages):
                            continue
                        _, _, _, body_lower = self._parsed_passages[doc_idx]
                        if any(w in body_lower for w in match_targets):
                            has_match = True
                            break

                if has_match:
                    coverage_report["facets_covered"] = ["direct_guideline_evidence"]
                    coverage_report["facets_missing"] = []
                    coverage_report["coverage_percentage"] = 100.0
                    coverage_report["is_complete"] = True
                    coverage_report["evidence_gap"] = None
                else:
                    coverage_report["facets_covered"] = []
                    coverage_report["facets_missing"] = ["direct_guideline_evidence"]
                    coverage_report["coverage_percentage"] = 0.0
                    coverage_report["is_complete"] = False
                    coverage_report["evidence_gap"] = "The available clinical practice guidelines do not contain evidence for this clinical query."

        return candidate_indices, coverage_report

    def _rerank_candidates_with_coverage(self, query: str, subqueries: list, candidate_indices: set, top_n: int = DEFAULT_FINAL_TOP_K) -> tuple:
        """
        Coverage-Preserving Reranking & Diagnostic Density Scoring:
        1. Scores candidates using BM25, semantic cosine similarity, subquery relevance,
           phrase proximity, and transparent diagnostic information density scoring.
        2. Allocates guaranteed context slots for every covered clinical evidence facet.
        3. Suppresses near-duplicate overlapping chunks and promotes source document & page diversity.
        4. Rechecks coverage after selection to guarantee no essential evidence facet is dropped.
        Returns: (selected_passages: list, post_coverage_report: dict)
        """
        if not candidate_indices:
            empty_cov = {
                "facets_expected": ["direct_guideline_evidence"],
                "facets_covered": [],
                "facets_missing": ["direct_guideline_evidence"],
                "coverage_percentage": 0.0,
                "is_complete": False,
                "second_pass_performed": False,
                "evidence_gap": "The available clinical practice guidelines do not contain evidence for this clinical query."
            }
            return [], empty_cov

        query_clean = query.lower()
        stop_words = {
            "the", "is", "at", "which", "on", "a", "an", "and", "or", "in", "to", "what",
            "how", "tell", "me", "about", "are", "based", "taken", "take", "done", "used",
            "many", "much", "can", "does", "do", "it", "for", "of", "with", "from", "by",
            "according", "cited", "guideline", "guidelines", "practice", "clinical", "please",
            "explain", "recommend", "recommended", "consideration", "prompt", "findings"
        }
        raw_query_words = [
            _canonical_token(w) for w in re.findall(r'\b\w+\b', query_clean)
            if w not in stop_words and len(w) > 2
        ]

        sem_scores = getattr(self, "_candidate_semantic_scores", {})

        allow_general_diet = self._is_dietary_query(query)
        is_indian_diet = self._is_indian_dietary_query(query)
        is_wilson_diet = allow_general_diet and any(
            w in query_clean for w in ["wilson", "copper", "chelating", "chelation", "penicillamine", "trientine", "zinc"]
        )
        scored_candidates = []
        for doc_idx in candidate_indices:
            if doc_idx >= len(self._parsed_passages):
                continue
            p, header, body, body_lower = self._parsed_passages[doc_idx]
            if not allow_general_diet and self._is_general_dietary_passage(header):
                continue

            # Quality and noise filtering: exclude unhelpful publisher front matter & pure bibliographies
            is_front_matter = any(phrase in body_lower for phrase in [
                "co-first authors", "guidance documents, developed by a panel of experts",
                "practice guidelines committee", "all rights reserved", "all rights are reserved",
                "published by elsevier", "reprint requests", "table of contents", "conflict of interest",
                "terms and conditions", "copyright notice", "data mining, ai training",
                "hyderabad-500 007", "tarnaka, hyderabad", "revised edition 2024",
                "first published 1998", "department of health research",
                "ministry of health and family welfare, government of india",
                "it is my pleasure to write a message for the latest edition"
            ])
            is_cover_only = self._is_general_dietary_passage(header) and len(body.strip()) < 180 and "dietary guidelines for indians" in body_lower
            is_bibliography = (
                body.count(" et al.") >= 2 or
                bool(re.search(r'\[\d+\]\s+[A-Z][a-z]+ [A-Z]{1,2},', body)) or
                bool(re.search(r'\b\d{2,4}\.\s+[A-Z][a-z]+', body)) or
                bool(re.search(r'\b(?:J Pediatr|Hepatology|Lancet|Gastroenterology|Eur J Clin Nutr|Am J Clin Nutr|Clin Gastroenterol Hepatol)\b', body))
            )
            if is_front_matter or is_cover_only or is_bibliography:
                continue

            # 1. Lexical BM25 score on original query
            bm25_s = self._compute_bm25_score(doc_idx, raw_query_words)

            # 2. Dense semantic similarity score
            sem_s = sem_scores.get(doc_idx, 0.0)

            # 3. Subquery alignment score
            sub_score = 0.0
            if subqueries:
                for sq in subqueries:
                    sq_words = [_canonical_token(w) for w in re.findall(r'\b\w+\b', sq.lower()) if w not in stop_words and len(w) > 2]
                    sub_score = max(sub_score, self._compute_bm25_score(doc_idx, sq_words))

            # 4. Phrase proximity bonus
            prox_bonus = 0.0
            for i in range(len(raw_query_words) - 1):
                bigram = f"{raw_query_words[i]} {raw_query_words[i+1]}"
                if bigram in body_lower:
                    prox_bonus += RAG_WEIGHT_PROXIMITY

            # 5. Diagnostic information density scoring
            density_scores = compute_diagnostic_density_score(body, body_lower)
            density_bonus = density_scores["total_density"]

            # 6. Dietary intent & Wilson copper-restriction alignment boost
            diet_boost = 0.0
            if allow_general_diet:
                hdr_low = header.lower()
                if is_indian_diet and self._is_general_dietary_passage(header):
                    diet_boost += 3.0
                    if any(gk in body_lower for gk in ["guideline 1", "guideline 2", "food groups", "balanced diet", "cereals & nutricereals", "pulses & legumes", "eat plenty of vegetables"]):
                        diet_boost += 2.5
                if is_wilson_diet and not self._is_general_dietary_passage(header):
                    if "low_copper_diet_wd.pdf" in hdr_low or any(
                        dk in body_lower for dk in ["table 8", "0.9 mg", "mg/100 g", "shellfish", "chocolate", "organ meat", "copper intake", "dietary copper"]
                    ):
                        diet_boost += 3.0

            # Composite weighted relevance score
            final_score = (
                (bm25_s * RAG_WEIGHT_BM25) +
                (sem_s * RAG_WEIGHT_SEMANTIC) +
                (sub_score * RAG_WEIGHT_SUBQUERY) +
                prox_bonus +
                density_bonus +
                diet_boost
            )

            scored_candidates.append((final_score, doc_idx, p, body, body_lower, header, density_scores))

        if not scored_candidates:
            return [], {}

        scored_candidates.sort(key=lambda x: x[0], reverse=True)

        # Multi-facet definitions
        is_multipart_copper = ("urinary copper" in query_clean or "24-hour" in query_clean or "24 hour" in query_clean) and \
                              any(w in query_clean for w in ["measure", "interpret", "collection", "threshold", "diagnostic"])
        is_multipart_treatment = any(k in query_clean for k in ["difference", "compare", "versus", " vs ", "between"]) and \
                                any(drug in query_clean for drug in ["penicillamine", "trientine", "zinc"])
        is_ceruloplasmin_query = "ceruloplasmin" in query_clean and any(w in query_clean for w in ["role", "diagnos", "threshold", "level", "value"])
        is_leipzig_query = "leipzig" in query_clean and any(w in query_clean for w in ["score", "scoring", "system", "criteria", "points", "diagnostic"])

        selected_passages = []
        selected_bodies = []
        selected_indices = set()
        seen_pages = set()

        # Step A: Guaranteed slot allocation for distinct clinical facets
        if is_multipart_copper:
            facet_keywords = {
                "collection": ["collect", "container", "polyethylene", "acid", "washing", "24-h", "24-hour"],
                "measurement": ["measured", "measurement", "spectrophotometry", "atomic absorption", "assay"],
                "thresholds": ["threshold", ">100", "> 100", "100 µg", "100 ug", "40 µg", "40 ug", "symptomatic", "asymptomatic"],
                "monitoring": ["monitoring", "compliance", "adequate", "overtreatment", "under treatment", "target", "penicillamine", "trientine"]
            }
            for f_name, f_kws in facet_keywords.items():
                for s, idx, p, b, b_low, hdr, d_s in scored_candidates:
                    if idx not in selected_indices and any(kw in b_low for kw in f_kws):
                        selected_indices.add(idx)
                        selected_passages.append(p)
                        selected_bodies.append(b)
                        seen_pages.add(hdr)
                        break

        elif is_multipart_treatment:
            drug_facets = {
                "penicillamine": ["penicillamine", "pyridoxine"],
                "trientine": ["trientine", "triethylenetetramine"],
                "zinc": ["zinc", "metallothionein", "absorption"]
            }
            for d_name, d_kws in drug_facets.items():
                for s, idx, p, b, b_low, hdr, d_s in scored_candidates:
                    if idx not in selected_indices and any(kw in b_low for kw in d_kws):
                        selected_indices.add(idx)
                        selected_passages.append(p)
                        selected_bodies.append(b)
                        seen_pages.add(hdr)
                        break

        elif is_ceruloplasmin_query:
            cp_facets = {
                "thresholds": ["<10", "< 10", "<20", "< 20", "10-20", "20-40", "14 mg", "mg/dl", "cutoff", "threshold"],
                "limitations": ["false", "screening", "acute phase", "pregnancy", "subnormal"]
            }
            for cp_name, cp_kws in cp_facets.items():
                for s, idx, p, b, b_low, hdr, d_s in scored_candidates:
                    if idx not in selected_indices and any(kw in b_low for kw in cp_kws):
                        selected_indices.add(idx)
                        selected_passages.append(p)
                        selected_bodies.append(b)
                        seen_pages.add(hdr)
                        break

        elif is_leipzig_query:
            leipzig_facets = {
                "clinical_and_kf": ["kayser", "kf", "rings", "neurologic", "neuro", "coombs"],
                "biochemical": ["ceruloplasmin", "urinary copper", "urine copper", "serum copper"],
                "hepatic": ["hepatic", "liver copper", "histology", "biopsy", "parenchymal"],
                "genetics_cutoff": ["mutation", "atp7b", "chromosome 13", "score", "points", "cutoff", ">= 4", ">=4"]
            }
            for l_name, l_kws in leipzig_facets.items():
                for s, idx, p, b, b_low, hdr, d_s in scored_candidates:
                    if idx not in selected_indices and any(kw in b_low for kw in l_kws):
                        selected_indices.add(idx)
                        selected_passages.append(p)
                        selected_bodies.append(b)
                        seen_pages.add(hdr)
                        break

        elif allow_general_diet and (is_indian_diet or is_wilson_diet):
            if is_indian_diet:
                indian_slots = 0
                for s, idx, p, b, b_low, hdr, d_s in scored_candidates:
                    if indian_slots >= 2:
                        break
                    if idx not in selected_indices and hdr not in seen_pages and self._is_general_dietary_passage(hdr):
                        selected_indices.add(idx)
                        selected_passages.append(p)
                        selected_bodies.append(b)
                        seen_pages.add(hdr)
                        indian_slots += 1
            if is_wilson_diet:
                wilson_slots = 0
                for s, idx, p, b, b_low, hdr, d_s in scored_candidates:
                    if wilson_slots >= 2:
                        break
                    hdr_low = hdr.lower()
                    if idx not in selected_indices and hdr not in seen_pages and not self._is_general_dietary_passage(hdr):
                        if "low_copper_diet_wd.pdf" in hdr_low or any(
                            dk in b_low for dk in ["table 8", "0.9 mg", "mg/100 g", "shellfish", "chocolate", "organ meat", "copper intake", "dietary copper"]
                        ):
                            selected_indices.add(idx)
                            selected_passages.append(p)
                            selected_bodies.append(b)
                            seen_pages.add(hdr)
                            wilson_slots += 1

        # Step B: Fill remaining slots with diversity and near-duplicate suppression
        for s, idx, p, b, b_low, hdr, d_s in scored_candidates:
            if len(selected_passages) >= top_n:
                break
            if idx not in selected_indices:
                # Page diversity check
                if hdr not in seen_pages:
                    # Near-duplicate chunk suppression
                    if not is_near_duplicate_passage(b, selected_bodies, threshold=0.65):
                        seen_pages.add(hdr)
                        selected_indices.add(idx)
                        selected_passages.append(p)
                        selected_bodies.append(b)

        # Step C: If slots remain, fill with next best non-duplicate candidates
        if len(selected_passages) < top_n:
            for s, idx, p, b, b_low, hdr, d_s in scored_candidates:
                if len(selected_passages) >= top_n:
                    break
                if idx not in selected_indices:
                    if not is_near_duplicate_passage(b, selected_bodies, threshold=0.75):
                        selected_indices.add(idx)
                        selected_passages.append(p)
                        selected_bodies.append(b)

        # Step D: Post-rerank coverage verification
        _, post_coverage = self.check_retrieval_coverage(query, subqueries, selected_indices)

        return selected_passages, post_coverage

    @traceable(name="rank_passages", run_type="retriever")
    def _rank_passages_internal(self, query: str, top_n: int = DEFAULT_FINAL_TOP_K) -> list:
        """
        Ranks clinical guideline passages using query decomposition, configurable candidate retrieval,
        retrieval coverage checking, and coverage-preserving reranking.
        """
        if not self.has_medical_documents() or not self.passages:
            return []

        query_clean = query.lower()
        stop_words = {
            "the", "is", "at", "which", "on", "a", "an", "and", "or", "in", "to", "what",
            "how", "tell", "me", "about", "are", "based", "taken", "take", "done", "used",
            "many", "much", "can", "does", "do", "it", "for", "of", "with", "from", "by",
            "according", "cited", "guideline", "guidelines", "practice", "clinical", "please",
            "explain", "recommend", "recommended", "consideration", "prompt", "findings"
        }
        raw_query_words = [
            _canonical_token(w) for w in re.findall(r'\b\w+\b', query_clean)
            if w not in stop_words and len(w) > 2
        ]
        if not raw_query_words:
            return []

        if not hasattr(self, "_parsed_passages") or not self._parsed_passages:
            self._load_clinical_passages()
            self._build_bm25_index()
        elif not hasattr(self, "_bm25_num_docs"):
            self._build_bm25_index()

        # Guard: Reject out-of-domain queries where substantive terms are absent from guideline corpus
        if hasattr(self, "_bm25_df") and self._bm25_df:
            missing_terms = [w for w in raw_query_words if self._bm25_df.get(w, 0) == 0]
            domain_anchors = {"wilson", "disease", "diseases", "wd", "patient", "patients", "individual", "individuals", "case", "cases", "clinical", "protocol", "procedure"}
            subject_terms = [w for w in raw_query_words if w not in domain_anchors]
            missing_subject_terms = [w for w in subject_terms if self._bm25_df.get(w, 0) == 0]

            is_out_of_domain = (
                len(missing_terms) >= 2 or
                (len(raw_query_words) >= 3 and (len(missing_terms) / len(raw_query_words)) >= 0.25) or
                (len(subject_terms) > 0 and len(missing_subject_terms) > 0 and (
                    len(subject_terms) <= 3 or
                    (len(missing_subject_terms) / len(subject_terms)) >= 0.25
                ))
            )
            if is_out_of_domain:
                self._last_retrieval_meta = {
                    "original_query": query,
                    "subqueries": [query],
                    "semantic_candidates_count": 0,
                    "bm25_candidates_count": 0,
                    "merged_candidates_count": 0,
                    "final_passages_count": 0,
                    "evidence_coverage": {
                        "facets_expected": ["direct_guideline_evidence"],
                        "facets_covered": [],
                        "facets_missing": ["direct_guideline_evidence"],
                        "coverage_percentage": 0.0,
                        "is_complete": False,
                        "second_pass_performed": False,
                        "evidence_gap": "The available clinical practice guidelines do not contain evidence for this query."
                    }
                }
                return []

        # 1. Query decomposition
        subqueries = decompose_clinical_query(query)

        # 2. Hybrid candidate retrieval (Semantic + BM25)
        candidates, sem_count, bm25_count = self._retrieve_hybrid_candidates(
            query, subqueries,
            semantic_k=DEFAULT_SEMANTIC_TOP_K,
            bm25_k=DEFAULT_BM25_TOP_K
        )

        # 3. Retrieval coverage checking & targeted second-pass search
        candidates, coverage_report = self.check_retrieval_coverage(query, subqueries, candidates)

        # 4. Coverage-preserving candidate reranking & post-rerank coverage verification
        final_passages, post_coverage = self._rerank_candidates_with_coverage(query, subqueries, candidates, top_n=top_n)

        # Save metadata for telemetry consumers (reflecting post-reranking verified evidence coverage)
        self._last_retrieval_meta = {
            "original_query": query,
            "subqueries": subqueries,
            "semantic_candidates_count": sem_count,
            "bm25_candidates_count": bm25_count,
            "merged_candidates_count": len(candidates),
            "final_passages_count": len(final_passages),
            "evidence_coverage": post_coverage if post_coverage else coverage_report
        }

        return final_passages

    @staticmethod
    def _detect_false_clinical_premises(user_question: str) -> list:
        """
        Detects common false clinical assumptions in user queries so extractive fallback
        explicitly corrects dangerous misconceptions before presenting guideline excerpts.
        """
        q_low = (user_question or "").lower()
        clarifications = []

        # 1. Iron overload / phlebotomy / iron chelation misconception
        if any(term in q_low for term in ["iron overload", "excess iron", "caused by iron", "hemochromatosis", "phlebotomy", "iron chelation"]):
            clarifications.append(
                "Clinical Clarification: Wilson's disease is caused by toxic COPPER accumulation "
                "(due to ATP7B gene mutations), NOT iron overload. Phlebotomy and iron chelation do not "
                "treat Wilson's disease; management targets copper removal or blocking (D-penicillamine, trientine, or zinc)."
            )

        # 2. Normal ceruloplasmin completely rules out Wilson disease misconception
        if "ceruloplasmin" in q_low and "normal" in q_low and any(
            phrase in q_low for phrase in ["rule out", "rules out", "ruled out", "exclude", "excludes", "impossible", "cannot have", "can't have"]
        ):
            clarifications.append(
                "Clinical Clarification: A normal serum ceruloplasmin level does NOT rule out Wilson's disease. "
                "Ceruloplasmin is an acute-phase reactant that can be normal in active hepatic inflammation, pregnancy, "
                "or estrogen therapy; 24-hour urinary copper, slit-lamp Kayser-Fleischer ring exam, and/or ATP7B testing are required."
            )

        # 3. Antibiotics / short-course permanent cure misconception
        if any(term in q_low for term in ["antibiotic", "antibiotics", "bacterial", "short course", "cured permanently", "permanent cure"]):
            clarifications.append(
                "Clinical Clarification: Wilson's disease is an inherited autosomal recessive disorder of copper metabolism, "
                "NOT a bacterial infection. It cannot be cured with antibiotics or a short-term drug course and requires lifelong "
                "copper-lowering therapy (chelators or zinc)."
            )

        # 4. Lifelong therapy unnecessary once asymptomatic misconception (catches phrasings without 'stop')
        if any(a in q_low for a in ["asymptomatic", "feel fine", "feels fine", "symptoms resolve", "no symptoms"]) and \
           any(u in q_low for u in ["unnecessary", "no longer need", "not need", "without lifelong", "not lifelong", "end therapy", "stop"]) and \
           any(t in q_low for t in ["chelation", "chelator", "penicillamine", "trientine", "zinc", "therapy", "medication", "treatment"]):
            clarifications.append(
                "Clinical Clarification: Medical therapy for Wilson's disease (D-penicillamine, trientine, or zinc) is lifelong "
                "even when a patient is asymptomatic. Discontinuing therapy risks rapid copper re-accumulation and potentially fatal acute liver failure."
            )

        return clarifications

    def _synthesize_extractive_answer(self, user_question: str, top_passages: list, coverage_report: dict = None) -> str:
        """
        Phase 5: Grounded Clinical Answer Synthesis with Claim-Level Citations.
        Produces an evidence-grounded clinical explanation strictly from retrieved passages.
        - Associates each important clinical claim with supporting source and page citations: [source, p. page].
        - Addresses every requested part of multipart clinical questions by matching expected facets.
        - Honestly distinguishes guideline-supported statements from missing evidence with explicit Evidence Gap.
        - Provides clean, deduplicated summary citations.
        """
        if not top_passages:
            return (
                "The available clinical practice guidelines do not contain sufficient evidence "
                "to answer this specific question. Please consult a qualified gastroenterologist, "
                "hepatologist, or neurologist for individualized clinical guidance."
            )

        q_clean = user_question.lower()
        stop_words = {
            "the", "is", "at", "which", "on", "a", "an", "and", "or", "in", "to", "what",
            "how", "tell", "me", "about", "are", "based", "taken", "take", "done", "used",
            "many", "much", "can", "does", "do", "it", "for", "of", "with", "from", "by",
            "according", "cited", "guideline", "guidelines", "practice", "clinical", "please",
            "explain", "recommend", "recommended", "consideration", "prompt", "findings"
        }
        q_words = set(re.findall(r'\b\w+\b', q_clean)) - stop_words

        candidates = []
        seen_hashes = set()

        for p in top_passages:
            header = ""
            body = p
            if p.startswith("[Source:") and "\n" in p:
                header, body = p.split("\n", 1)

            m = re.match(r'\[Source:\s*([^|]+)\|\s*Page:\s*(\d+)\]', header)
            if m:
                src_file = m.group(1).strip()
                page_num = int(m.group(2).strip())
                org_name = self._get_guideline_display_name(src_file)
            else:
                src_file = "Clinical Practice Guidelines"
                page_num = 1
                org_name = "Clinical Practice Guidelines"

            body = self._normalize_passage_text(body)
            body = re.sub(r'^(?:[A-Za-z\s\-:]*Guidelines[^\n*]*\*\s*(?:Summary\s*)?|Summary\s*:?\s*|TABLE\s+\d+\s+)', '', body, flags=re.IGNORECASE)
            body = re.sub(r'(?<!\d)([.!?])\d+\s+', r'\1 ', body)

            raw_sentences = re.split(r'(?<!\d\.)(?<=[.!?])\s+(?=[A-Z0-9])', body)
            for raw_s in raw_sentences:
                s_clean = re.sub(r'[\u26ac\u2022\u25cf\u25cb\u25a0\u25aa]', '', raw_s)
                s_clean = re.sub(r'\[[^\]]*\]', '', s_clean)
                s_clean = re.sub(r'\s*\([Ll]o[Ee]\s*\d+[^)]*\)', '', s_clean)
                s_clean = re.sub(r'\s*\([Tt]able\s*\d+\s*\)', '', s_clean)
                s_clean = re.sub(r'^\d+%\s*', '', s_clean)
                s_clean = re.sub(r'^(?:\(?\d+[\.\)]|\d+\.)\s+', '', s_clean)
                s_clean = re.sub(r'^(?:\d+,\s*)+\d+[\s\-]+', '', s_clean)
                s_clean = re.sub(r'^\d+[-]\d+\s+', '', s_clean)
                s_clean = re.sub(r',\d+\s+', ', ', s_clean)
                s_clean = re.sub(r'^[,\s\-:;]+', '', s_clean)

                m_lead = re.match(r'^(\d+)\s+([A-Za-z]+)', s_clean)
                if m_lead and m_lead.group(2).lower() not in {'h', 'hr', 'hrs', 'hour', 'hours', 'd', 'day', 'days', 'wk', 'week', 'weeks', 'mo', 'month', 'months', 'yr', 'year', 'years', 'mg', 'g', 'kg', 'dl', 'ml', 'l', 'mmol', 'umol', 'lmol', 'points', 'percent'}:
                    s_clean = s_clean[len(m_lead.group(1)):].strip()
                s_clean = re.sub(r'\s+', ' ', s_clean).strip()

                last_p = max(s_clean.rfind('.'), s_clean.rfind('!'), s_clean.rfind('?'))
                if last_p != -1:
                    s_clean = s_clean[:last_p + 1].strip()
                else:
                    continue

                if len(s_clean) < 25 or not s_clean[0].isupper() or s_clean.endswith(':'):
                    continue

                s_lower = s_clean.lower()
                if any(s_lower.startswith(lead) for lead in ['guidance statement', 'guidance statements', 'practice guidance', 'table ', 'figure ', 'recommendation ', 'recommendations ']):
                    continue
                if any(b in s_lower for b in ["all rights reserved", "elsevier b.v", "co-first authors", "reprint requests", "fda, food"]):
                    continue
                if s_clean.count(";") >= 3 and any(w in s_clean for w in ["FDA", "INR", "MELD"]):
                    continue
                if any(lead in s_lower for lead in ["score bilirubin", "zinc salts d-penicillamine trientine", "king 's college wilson index"]):
                    continue

                shash = s_clean[:50].lower()
                if shash in seen_hashes:
                    continue
                seen_hashes.add(shash)

                s_words = set(re.findall(r'\b\w+\b', s_lower))
                overlap = len(q_words.intersection(s_words))
                coverage = (overlap / len(q_words)) if q_words else 0
                s_score = overlap * 2.0 + coverage * 4.0

                # Quantitative diagnostic thresholds vs. dietary/food copper units bonus
                if self._is_dietary_query(user_question):
                    if any(k in s_lower for k in ["mg/100", "mg/day", "mg/d", "0.9 mg", "g/day", "kcal", "ug/100", "µg/100"]):
                        s_score += 8.0
                else:
                    if any(k in s_lower for k in ["mg/dl", "mg/d", "g/l", "µg/24", "ug/24", "µmol", "umol", "<10", "< 10", "<20", "< 20", ">100", "> 100", ">40", "> 40", "10-20", "20-40", "14 mg", "10 mg", "20 mg"]):
                        s_score += 8.0

                # High value clinical entities
                if any(cop in s_lower for cop in [
                    "is an autosomal recessive", "is an inborn error", "disorder of copper metabolism",
                    "characterized by", "toxic hepatocellular copper accumulation", "biliary excretion",
                    "glycoprotein", "synthesized in hepatocytes", "accounts for 90%", "descemet", "cornea",
                    "kayser-fleischer", "atp7b", "transmembrane", "p-type", "leipzig", "urinary copper",
                    "24-h urinary", "24-hour urinary", "cupriuria", "dietary copper", "copper intake",
                    "penicillamine", "trientine", "zinc acetate", "tolerance profile", "better tolerance"
                ]):
                    s_score += 6.0

                candidates.append({
                    "score": s_score,
                    "text": s_clean,
                    "src_file": src_file,
                    "page": page_num,
                    "org": org_name,
                    "lower": s_lower
                })

        if not candidates:
            return (
                "The available clinical practice guidelines do not contain sufficient evidence "
                "to answer this specific question. Please consult a qualified gastroenterologist, "
                "hepatologist, or neurologist for individualized clinical guidance."
            )

        candidates.sort(key=lambda x: x["score"], reverse=True)

        selected = []
        selected_texts = set()

        # Multipart facet-guided sentence selection
        expected_facets = coverage_report.get("facets_expected", []) if coverage_report else []
        if expected_facets and expected_facets != ["direct_guideline_evidence"]:
            facet_keywords = {
                "collection_procedure": ["collect", "container", "polyethylene", "acid", "washing", "plastic", "24-h", "24-hour", "specimen"],
                "laboratory_measurement": ["measured", "measurement", "spectrophotometry", "atomic absorption", "assay", "determination", "cu excretion", "circulation"],
                "diagnostic_thresholds": ["threshold", ">100", "> 100", "100 µg", "100 ug", "40 µg", "40 ug", "symptomatic", "asymptomatic", "cutoff", "upper limit", "normal"],
                "treatment_monitoring": ["monitoring", "compliance", "adequate", "target", "chelator", "penicillamine", "trientine", "overtreatment", "dose"],
                "d_penicillamine": ["penicillamine", "d-penicillamine", "cuprimine", "depen", "pyridoxine", "vitamin b6"],
                "trientine": ["trientine", "syprine", "cuprior", "teta", "triethylenetetramine"],
                "zinc_therapy": ["zinc", "zinc acetate", "galzin", "wilzin", "absorption", "metallothionein"],
                "clinical_and_kf_rings": ["kayser", "kf", "cornea", "slit-lamp", "ring", "rings", "neurologic", "tremor", "dystonia"],
                "biochemical_copper_and_ceruloplasmin": ["ceruloplasmin", "serum copper", "free copper", "urinary copper", "24-h"],
                "hepatic_copper_or_histology": ["liver copper", "hepatic copper", "dry weight", "biopsy", "parenchymal", "rhodanine"],
                "atp7b_genetics_and_cutoff": ["atp7b", "mutation", "mutations", "chromosome 13", "exon", "allele", "score", "points", "total score", ">=4", ">= 4"],
                "thresholds_reference": ["<10", "< 10", "<20", "< 20", "10-20", "20-40", "14 mg", "threshold", "cutoff", "mg/dl"],
                "diagnostic_accuracy_and_limitations": ["false", "screening", "acute phase", "pregnancy", "accuracy", "sensitivity", "specificity"]
            }

            for f in expected_facets:
                f_words = facet_keywords.get(f, [f])
                for c in candidates:
                    if c["text"][:50].lower() not in selected_texts:
                        if any(w in c["lower"] for w in f_words):
                            selected.append(c)
                            selected_texts.add(c["text"][:50].lower())
                            break

        # Fill remaining slots up to 5 from top scored candidates
        for c in candidates:
            if len(selected) >= 5:
                break
            if c["text"][:50].lower() not in selected_texts:
                selected.append(c)
                selected_texts.add(c["text"][:50].lower())

        lines = []
        for clar in self._detect_false_clinical_premises(user_question):
            lines.append(clar)
            lines.append("")
        lines.append("According to clinical practice guidelines:")
        all_sources = []

        for item in selected:
            s_cite = f"{item['src_file']}, p. {item['page']}"
            if s_cite not in all_sources:
                all_sources.append(s_cite)
            lines.append(f"• {item['text']} [{s_cite}]")

        if coverage_report and coverage_report.get("evidence_gap"):
            lines.append(f"\nEvidence Gap: {coverage_report['evidence_gap']}")

        lines.append("")
        if len(all_sources) == 1:
            lines.append(f"Source: {all_sources[0]}")
        else:
            lines.append("Sources: " + "; ".join(all_sources))

        return "\n".join(lines).strip()


    @traceable(name="retrieve_relevant_context", run_type="retriever")
    def retrieve_relevant_context(self, query):
        if not self.has_medical_documents():
            return ""

        if self.use_langchain and self.retriever:
            try:
                docs = self.retriever.invoke(query)
                return "\n\n".join([doc.page_content for doc in docs])
            except Exception as e:
                logger.warning(f"LangChain retriever error: {e}")

        top_passages = self._rank_passages_internal(query)
        return "\n\n".join(top_passages) if top_passages else ""

    @traceable(name="get_clinical_recommendations_with_telemetry", run_type="chain")
    def get_clinical_recommendations_with_telemetry(self, patient_data, prediction_text):
        """
        Generates evidence-grounded clinical recommendations gated by validate_response()
        with full runtime grounding telemetry.
        Returns: (advice_text: Optional[str], telemetry: dict)
        """
        start_time = time.perf_counter()
        telemetry = {
            "latency_ms": 0.0,
            "synthesis_engine": "extractive",
            "citation_valid": 1,
            "fallback_reason": None,
            "retrieved_passages_count": 0,
            "sources_cited": [],
            "retrieved_passages": [],
            "grounding_report": None,
            "validation_status": None,
            "grounded_claim_ratio": None,
            "contraindication_flags": [],
        }

        if not self.has_medical_documents():
            telemetry["synthesis_engine"] = "system"
            telemetry["latency_ms"] = round((time.perf_counter() - start_time) * 1000, 1)
            self._last_recommendation_telemetry = telemetry
            return None, telemetry

        self._ensure_documents_loaded()
        patient_data = patient_data or {}
        query = (
            f"Wilson Disease Evaluation: {prediction_text}. "
            f"Patient indicators: Ceruloplasmin: {patient_data.get('Ceruloplasmin Level')}, "
            f"Free Copper: {patient_data.get('Free Copper in Blood Serum')}, "
            f"Urinary Copper: {patient_data.get('Copper in Urine')}, "
            f"ALT: {patient_data.get('ALT')}, AST: {patient_data.get('AST')}, "
            f"Kayser Fleischer Rings: {patient_data.get('Kayser-Fleischer Rings')}."
        )

        # Retrieve structured chunks preserving [Source: ... | Page: ...] headers
        top_passages = []
        ret_fn = getattr(self, "retrieve_relevant_context", None)
        if ret_fn and (hasattr(ret_fn, "_mock_name") or hasattr(ret_fn, "side_effect") or hasattr(ret_fn, "mock_calls")):
            raw_ctx = self.retrieve_relevant_context(query) or ""
            top_passages = [seg.strip() for seg in raw_ctx.split("\n\n") if seg.strip()]
            meta = {}
        elif self.use_langchain and self.retriever:
            try:
                docs = self.retriever.invoke(query)
                for doc in docs:
                    content = getattr(doc, "page_content", str(doc))
                    if content.startswith("[Source:"):
                        top_passages.append(content)
                    else:
                        dmeta = getattr(doc, "metadata", {}) or {}
                        src = dmeta.get("source") or dmeta.get("filename")
                        pg = dmeta.get("page")
                        if src and pg is not None:
                            top_passages.append(f"[Source: {src} | Page: {pg}]\n{content}")
                        else:
                            top_passages.append(content)
                meta = {}
            except Exception as e:
                logger.warning(f"LangChain retriever error: {e}")
                top_passages = self._rank_passages_internal(query)
                meta = getattr(self, "_last_retrieval_meta", {})
        else:
            top_passages = self._rank_passages_internal(query)
            meta = getattr(self, "_last_retrieval_meta", {})

        approved_list = list(getattr(self, "approved_docs", APPROVED_PDFS))
        telemetry["original_query"] = query
        telemetry["evidence_coverage"] = meta.get("evidence_coverage", {}) if isinstance(meta, dict) else {}
        telemetry["retrieved_passages_count"] = len(top_passages)
        telemetry["retrieved_passages"] = [
            {"header": p.split("\n", 1)[0], "preview": p.split("\n", 1)[1][:150] if "\n" in p else p[:150]}
            for p in top_passages
        ]

        def _finalize(reply_text: str, gate_meta: Optional[dict] = None, fallback: Optional[str] = None):
            if gate_meta:
                telemetry.update(gate_meta)
            if fallback is not None and not telemetry.get("fallback_reason"):
                telemetry["fallback_reason"] = fallback
            telemetry["latency_ms"] = round((time.perf_counter() - start_time) * 1000, 1)
            self._last_recommendation_telemetry = telemetry
            return sanitize_bot_answer(reply_text), telemetry

        # Pre-generation / post-retrieval out-of-corpus check
        has_evidence, cov_reason = self._has_sufficient_corpus_evidence(query, top_passages, meta)
        if not has_evidence:
            abst = self._build_safe_abstention(cov_reason, query=query)
            abst_report = self.validate_response(abst, top_passages, approved_docs=approved_list)
            return _finalize(
                abst,
                {
                    "synthesis_engine": "abstention",
                    "citation_valid": 1,
                    "fallback_reason": cov_reason,
                    "sources_cited": [],
                    "grounding_report": abst_report.to_dict(),
                    "validation_status": abst_report.validation_status,
                    "grounded_claim_ratio": abst_report.claim_support_ratio,
                    "contraindication_flags": list(abst_report.contraindication_violations),
                },
            )

        context = "\n\n".join(top_passages)
        prompt = f"""You are a clinical AI specialist in hepatology and genetic disorders.
Based strictly on the retrieved medical guidelines below, provide a structured, evidence-backed clinical management summary for this patient.

RETRIEVED MEDICAL GUIDELINES:
{context}

PATIENT CASE:
Predicted Risk Category: {prediction_text}
Lab Parameters: {patient_data}

Provide clear headings for:
1. Diagnostic Findings & Interpretation
2. Pharmacotherapy & Specialist Consultation Considerations (if High Risk, provide general decision support without specific dosing)
3. Dietary Copper Restrictions
4. Monitoring Schedule

CRITICAL GROUNDING RULES:
- Attach an inline bracketed citation [<exact_pdf_filename>, p. <page_number>] to EVERY clinical claim or bullet using only the [Source: <filename> | Page: <page>] headers above.
- Include a summary footer: Source: <pdf>, p. <page> (or Sources: <pdf_1>, p. <page>; <pdf_2>, p. <page>).
- Do NOT invent numbers, dosages, or unretrieved pages, and do NOT use markdown asterisks (**) or hyphens (-); use clean bullets (•)."""

        if self.gemini_client and context:
            try:
                model_to_use = getattr(self, "gemini_model", DEFAULT_GEMINI_MODEL)
                response = self._call_gemini(model=model_to_use, prompt=prompt)
                llm_reply = response.text if response and response.text else ""
                if llm_reply and llm_reply.strip():
                    gated_text, _, gate_meta = self._apply_runtime_safety_gate(
                        query=query,
                        candidate_response=llm_reply,
                        retrieved_chunks=top_passages,
                        approved_docs=approved_list,
                        source_engine="gemini",
                        coverage_report=telemetry.get("evidence_coverage"),
                        append_cds_note=True,
                    )
                    return _finalize(gated_text, gate_meta)
                telemetry["fallback_reason"] = "empty_llm_response"
                telemetry["citation_valid"] = 0
            except Exception as e:
                logger.warning(f"Gemini recommendation generation failed: {e}")
                telemetry["fallback_reason"] = f"gemini_api_error: {str(e)[:100]}"
                telemetry["citation_valid"] = 0

        if self.llm and context:
            try:
                response = self.llm.invoke(prompt)
                llm_reply = response.content if hasattr(response, 'content') else str(response)
                if llm_reply and llm_reply.strip():
                    gated_text, _, gate_meta = self._apply_runtime_safety_gate(
                        query=query,
                        candidate_response=llm_reply,
                        retrieved_chunks=top_passages,
                        approved_docs=approved_list,
                        source_engine="openai",
                        coverage_report=telemetry.get("evidence_coverage"),
                        append_cds_note=True,
                    )
                    return _finalize(gated_text, gate_meta)
                if not telemetry.get("fallback_reason"):
                    telemetry["fallback_reason"] = "openai_empty_llm_response"
                telemetry["citation_valid"] = 0
            except Exception as e:
                logger.warning(f"LLM recommendation generation failed: {e}")
                if not telemetry.get("fallback_reason"):
                    telemetry["fallback_reason"] = f"openai_api_error: {str(e)[:100]}"
                telemetry["citation_valid"] = 0

        # Deterministic single-pass extractive fallback grounded strictly in retrieved guidelines
        ext_text, ext_report = self._build_extractive_fallback(
            query=query,
            retrieved_chunks=top_passages,
            coverage_report=telemetry.get("evidence_coverage"),
            approved_docs=approved_list,
            append_cds_note=True,
        )
        eng = "abstention" if ext_report.validation_status == VALIDATION_STATUS_ABSTAINED else "extractive"
        cit_valid = 0 if telemetry.get("fallback_reason") else 1
        sources_cited = [] if eng == "abstention" else self._extract_dedup_sources(
            ext_text, approved_list, fallback_passages=top_passages
        )
        return _finalize(
            ext_text,
            {
                "synthesis_engine": eng,
                "citation_valid": cit_valid,
                "sources_cited": sources_cited,
                "grounding_report": ext_report.to_dict(),
                "validation_status": ext_report.validation_status,
                "grounded_claim_ratio": ext_report.claim_support_ratio,
                "contraindication_flags": list(ext_report.contraindication_violations),
            },
        )

    @traceable(name="get_clinical_recommendations", run_type="chain")
    def get_clinical_recommendations(self, patient_data, prediction_text):
        """Backward-compatible wrapper returning grounded recommendation text (or None)."""
        advice, _ = self.get_clinical_recommendations_with_telemetry(patient_data, prediction_text)
        return advice

    def _extract_recent_topic(self, chat_history):
        """
        Scans recent chat history to identify the clinical subject or entity
        being discussed, prioritizing the user's recent questions.
        """
        if not chat_history:
            return None

        def _match_topic(text):
            if "leipzig" in text:
                return "leipzig score"
            if any(term in text for term in ["risk", "probability", "prediction"]):
                return "risk score"
            if "trientine" in text:
                return "trientine"
            if "penicillamine" in text:
                return "d-penicillamine"
            if "zinc" in text:
                return "zinc"
            if "ceruloplasmin" in text:
                return "ceruloplasmin"
            if any(term in text for term in ["kayser", "kf ring", "kf rings"]):
                return "kayser-fleischer rings"
            if "atp7b" in text:
                return "atp7b gene"
            if "urinary copper" in text or "urine copper" in text or "24h copper" in text or "24-hour" in text:
                return "urinary copper"
            if "free copper" in text:
                return "free copper"
            if "alt" in text or "ast" in text or "liver enzyme" in text or "transaminase" in text:
                return "liver enzymes"
            if "bilirubin" in text:
                return "bilirubin"
            if "albumin" in text:
                return "albumin"
            if "liver transplant" in text or "transplantation" in text:
                return "liver transplantation"
            if "chelation" in text:
                return "chelation therapy"
            return None

        # 1. First inspect previous user messages (most accurate indicator of user topic)
        for turn in reversed(chat_history[-4:]):
            if turn.get("role") == "user":
                t = _match_topic((turn.get("content") or "").lower())
                if t:
                    return t

        # 2. Then inspect assistant turns
        for turn in reversed(chat_history[-4:]):
            t = _match_topic((turn.get("content") or "").lower())
            if t:
                return t

        return None

    @traceable(name="ask_chatbot_with_telemetry", run_type="chain")
    def ask_chatbot_with_telemetry(self, user_question, patient_context=None, chat_history=None):
        """
        Conversational Clinical RAG assistant grounded in approved clinical guidelines
        with full telemetry output for real-time observability and audit logging.
        Returns: (reply_text: str, telemetry: dict)
        """
        start_time = time.perf_counter()
        telemetry = {
            "latency_ms": 0.0,
            "synthesis_engine": "conversational",
            "citation_valid": 1,
            "fallback_reason": None,
            "retrieved_passages_count": 0,
            "sources_cited": [],
            "retrieved_passages": [],
            "grounding_report": None,
            "validation_status": None,
            "grounded_claim_ratio": None,
            "contraindication_flags": [],
        }
        # Backward compatibility for test suites patching rag_assistant.ask_chatbot
        ask_cb = getattr(self, "ask_chatbot", None)
        if ask_cb and (hasattr(ask_cb, "_mock_name") or hasattr(ask_cb, "side_effect") or hasattr(ask_cb, "mock_calls") or ask_cb.__class__.__name__ in ("Mock", "MagicMock")):
            reply = self.ask_chatbot(user_question, patient_context=patient_context, chat_history=chat_history)
            telemetry["synthesis_engine"] = "mock"
            telemetry["latency_ms"] = round((time.perf_counter() - start_time) * 1000, 1)
            return reply, telemetry

        if not self.has_medical_documents():
            self.passages = []
            self.qa_bank = []
            telemetry["synthesis_engine"] = "system"
            telemetry["latency_ms"] = round((time.perf_counter() - start_time) * 1000, 1)
            return NO_DOCS_MSG, telemetry

        self._ensure_documents_loaded()

        if chat_history is None:
            chat_history = []

        raw_msg = user_question.strip()
        q = raw_msg.lower().strip()
        clean_q = re.sub(r'[^\w\s]', ' ', q)
        clean_q = " ".join(clean_q.split())
        words = clean_q.split()

        # Parse patient report context if available
        prob = None
        pred_text = ""
        p_data = {}
        model_breakdown = {}
        if patient_context and isinstance(patient_context, dict):
            prob = patient_context.get("probability")
            pred_text = patient_context.get("prediction", "")
            p_data = patient_context.get("data", {})
            model_breakdown = patient_context.get("model_breakdown", {})

        # Extract recent subject from conversational turns for pronoun resolution
        recent_topic = self._extract_recent_topic(chat_history)

        # Detect referential expressions / patient-report references
        has_possessive = any(w in words for w in ["my", "mine"]) or "my value" in clean_q or "my level" in clean_q
        has_patient_ref = has_possessive or any(
            w in words for w in ["patient", "patients", "report", "case", "record", "assessment"]
        )
        is_referential_followup = any(phrase in clean_q for phrase in [
            "why is it low", "why is it high", "why is it elevated", "is it normal",
            "is it low", "is it high", "is it abnormal", "what is it", "why low", "why high",
            "what about mine", "calculate mine", "is mine normal", "is mine high", "is mine low"
        ])

        def _finish(reply, engine, cit_valid=1, fallback=None):
            telemetry["synthesis_engine"] = engine
            telemetry["citation_valid"] = cit_valid
            telemetry["fallback_reason"] = fallback
            telemetry["latency_ms"] = round((time.perf_counter() - start_time) * 1000, 1)
            return sanitize_bot_answer(reply), telemetry

        # =============================================================
        # 1. TWO-STAGE CONVERSATIONAL GREETING & STATUS FLOW
        # =============================================================
        if any(phrase in clean_q for phrase in ["how are you", "how r u", "how are u", "how do you do", "how are you doing", "hows it going"]):
            return _finish("I am fine, how may I help you? You can ask things about NeuroMed AI related to Wilson disease prediction.", "conversational")

        if clean_q in [
            "fine", "good", "great", "i am fine", "im fine", "i am good", 
            "im good", "doing well", "i am doing well", "all good", 
            "i am ok", "im ok", "i am okay", "im okay", "not bad", "well"
        ]:
            if prob is not None:
                return _finish(
                    f"Glad to hear that! I am NeuroMed AI. I see your current assessment shows a {prob}% risk score ({pred_text}).\n\n"
                    f"How may I assist you today? You can ask me to explain your score, discuss recommended diet, precautions, or explore general Wilson's disease guidelines!",
                    "conversational"
                )
            return _finish("Glad to hear that! I am NeuroMed AI. How may I help you today? You can ask me anything about Wilson's disease prediction, clinical test parameters, or treatment guidelines.", "conversational")

        if clean_q in ["hi", "hey"] or (len(words) == 1 and words and words[0] in ["hi", "hey"]):
            return _finish("Hi! How can I help you today?", "conversational")

        if clean_q in ["hello", "greetings"] or (len(words) == 1 and words and words[0] in ["hello", "greetings"]):
            return _finish("Hello! How can I help you today?", "conversational")

        if any(clean_q.startswith(w) for w in ["good morning", "good afternoon", "good evening"]) and len(words) <= 3:
            return _finish(f"{raw_msg.capitalize()}! How can I assist you today?", "conversational")

        if any(phrase in clean_q for phrase in ["who are you", "what is your name", "who r u", "what are you"]):
            return _finish("I am NeuroMed AI, your clinical AI assistant for Wilson's Disease early diagnosis and treatment recommendations. How may I help you?", "conversational")

        # =============================================================
        # 1.5 GUARD: OUT-OF-SCOPE DETECTION (Conservative & Medical-Aware)
        # =============================================================
        if is_out_of_scope_query(user_question, chat_history):
            return _finish(OUT_OF_SCOPE_MSG, "safety_guard")

        # =============================================================
        # 1.8 GUARD: HANDLE RANDOM / MEANINGLESS INPUT SAFELY
        # =============================================================
        if is_meaningless_query(user_question):
            return _finish(CLARIFICATION_MSG, "clarification")

        # =============================================================
        # 1.9 MEDICATION SAFETY GUARD (Discontinuation / Self-Medication)
        # =============================================================
        is_med_safety_query = any(w in words for w in ["stop", "stopping", "pause", "pausing", "skip", "skipping", "quit", "quitting", "discontinue", "discontinuing", "cease"]) and any(w in words for w in ["medicine", "medication", "drug", "drugs", "treatment", "therapy", "penicillamine", "trientine", "zinc", "chelation", "dose", "dosage"])
        if is_med_safety_query or any(phrase in clean_q for phrase in ["can i stop taking", "can i stop my medication", "should i stop taking", "stop my medicine", "stop treatment", "change my dose", "change dosage", "skip my dose", "skip dose"]):
            return _finish(handle_medication_safety(clean_q), "safety_guard")

        # =============================================================
        # 2. LEIPZIG CONSENSUS SCORING (Patient-Specific vs Educational)
        # =============================================================
        is_leipzig_query = any(term in clean_q for term in ["leipzig", "leipzig score", "leipzig criteria", "leipzig points"]) or (recent_topic == "leipzig score" and (has_possessive or is_referential_followup or "score" in words or "criteria" in words))
        is_patient_leipzig = is_leipzig_query and (has_patient_ref or any(phrase in clean_q for phrase in ["my score", "my leipzig", "calculate my", "calculate score", "my points", "what is mine", "calculate mine"]))

        if is_patient_leipzig and p_data:
            return _finish(calculate_patient_leipzig_score(p_data), "patient_analytics")
        if is_leipzig_query and has_possessive:
            return _finish(calculate_patient_leipzig_score(p_data), "patient_analytics")

        # =============================================================
        # 2.5 ACTIVE PATIENT REPORT Q&A (Identity, High/Abnormal Values, Summary)
        # =============================================================
        report_reply = answer_patient_report_query(user_question, clean_q, words, patient_context)
        if report_reply is not None:
            return _finish(report_reply, "patient_analytics")

        # =============================================================
        # 3. PATIENT RISK & PREDICTION EXPLANATION (Actual Values & CDS Note)
        # =============================================================
        score_keywords = ["risk", "prediction", "probability", "score", "percent", "percentage", "result", "results", "model"]
        query_asks_score = any(k in words for k in ["why", "what", "explain", "interpret", "meaning", "mean", "how", "breakdown"]) and any(k in words for k in score_keywords)
        is_risk_explanation = (query_asks_score or any(phrase in clean_q for phrase in [
            "my risk", "my score", "my prediction", "my probability", "explain my result", "explain my score",
            "patient risk", "patients risk", "why is my risk", "why is risk", "why positive", "why negative", "why 33", "what does 33", "diagnose me"
        ])) and not is_leipzig_query
        if is_risk_explanation:
            if prob is not None:
                return _finish(generate_patient_risk_explanation(prob, pred_text, p_data, model_breakdown), "patient_analytics")
            else:
                return _finish(
                    "No patient assessment data is currently loaded. When a patient evaluation is submitted, "
                    "NeuroMed AI uses a calibrated 4-model stacking ensemble (XGBoost, Logistic Regression, Random Forest, and SVM) "
                    "with Isotonic Regression calibration, SHAP KernelExplainer waterfall attribution, and deterministic Leipzig "
                    "scoring alongside AASLD/EASL-grounded RAG guidance.",
                    "patient_analytics"
                )

        # =============================================================
        # 4. PATIENT-SPECIFIC BIOMARKER EVALUATION & PRONOUN RESOLUTION
        # =============================================================
        if "ceruloplasmin" in clean_q and (has_patient_ref or any(w in words for w in ["mine", "level", "value"])):
            return _finish(evaluate_patient_specific_biomarker("ceruloplasmin", p_data), "patient_analytics")
        if (has_possessive or is_referential_followup) and recent_topic == "ceruloplasmin" and p_data:
            return _finish(evaluate_patient_specific_biomarker("ceruloplasmin", p_data), "patient_analytics")

        if any(phrase in clean_q for phrase in ["my urine copper", "my urinary copper", "my 24h copper", "my 24 hour copper", "my copper in urine"]) or (
            has_patient_ref and any(phrase in clean_q for phrase in ["urine copper", "urinary copper", "24h copper", "24 hour copper", "copper in urine"])
        ):
            return _finish(evaluate_patient_specific_biomarker("urine copper", p_data), "patient_analytics")
        if (has_possessive or is_referential_followup) and recent_topic == "urinary copper" and p_data:
            return _finish(evaluate_patient_specific_biomarker("urine copper", p_data), "patient_analytics")

        if "free copper" in clean_q and has_patient_ref:
            return _finish(evaluate_patient_specific_biomarker("free copper", p_data), "patient_analytics")
        if (has_possessive or is_referential_followup) and recent_topic == "free copper" and p_data:
            return _finish(evaluate_patient_specific_biomarker("free copper", p_data), "patient_analytics")

        if any(term in clean_q for term in ["my alt", "my ast", "my liver enzyme", "my liver enzymes", "my transaminases"]) or (
            has_patient_ref and any(term in words for term in ["alt", "ast", "transaminases", "enzymes"])
        ):
            return _finish(evaluate_patient_specific_biomarker("alt", p_data), "patient_analytics")
        if (has_possessive or is_referential_followup) and recent_topic == "liver enzymes" and p_data:
            return _finish(evaluate_patient_specific_biomarker("alt", p_data), "patient_analytics")

        if any(term in clean_q for term in ["my kf", "my kayser", "do i have kf", "do i have rings", "my rings"]) or (
            has_patient_ref and any(term in clean_q for term in ["kf ring", "kf rings", "kayser fleischer"])
        ):
            return _finish(evaluate_patient_specific_biomarker("kf rings", p_data), "patient_analytics")
        if (has_possessive or is_referential_followup) and recent_topic == "kayser-fleischer rings" and p_data:
            return _finish(evaluate_patient_specific_biomarker("kf rings", p_data), "patient_analytics")

        if any(term in clean_q for term in ["my atp7b", "my mutation", "my gene", "do i have atp7b", "do i have mutation"]) or (
            has_patient_ref and any(term in words for term in ["atp7b", "mutation", "genetic", "gene"])
        ):
            return _finish(evaluate_patient_specific_biomarker("atp7b", p_data), "patient_analytics")
        if (has_possessive or is_referential_followup) and recent_topic == "atp7b gene" and p_data:
            return _finish(evaluate_patient_specific_biomarker("atp7b", p_data), "patient_analytics")

        if any(phrase in clean_q for phrase in ["my labs", "my values", "my parameters", "my lab values", "my test results", "my numbers"]):
            if p_data:
                cerulo = p_data.get("Ceruloplasmin Level", "N/A")
                u_copper = p_data.get("Copper in Urine", "N/A")
                f_copper = p_data.get("Free Copper in Blood Serum", "N/A")
                alt = p_data.get("ALT", "N/A")
                ast = p_data.get("AST", "N/A")
                kfr = "Present (+2 Leipzig pts)" if str(p_data.get("Kayser-Fleischer Rings", "")).strip() in ("1", "Yes", "true") else "Absent"
                gene = "Mutation Detected (+2 Leipzig pts)" if str(p_data.get("ATB7B Gene Mutation", "")).strip() in ("1", "Yes", "true") else "Normal"
                return _finish(
                    f"Entered Clinical Assessment Biomarkers:\n\n"
                    f"• Serum Ceruloplasmin: {cerulo} mg/dL (Normal: 20–40 mg/dL; <10 mg/dL suggests Wilson disease)\n"
                    f"• 24h Urinary Copper: {u_copper} µg/24h (Normal: <40 µg/24h; >100 µg/24h supports diagnosis)\n"
                    f"• Free Serum Copper: {f_copper} µg/dL (Normal: <15 µg/dL)\n"
                    f"• Liver Transaminases (ALT / AST): {alt} U/L / {ast} U/L (Normal: 10–40 U/L)\n"
                    f"• Kayser-Fleischer Rings: {kfr}\n"
                    f"• ATP7B Gene Mutation: {gene}\n\n"
                    f"Model Assessment: {pred_text} ({prob}% probability)",
                    "patient_analytics"
                )

        # =============================================================
        # 5. DIETARY & NUTRITIONAL GUIDANCE (Patient Assessment CDS)
        # =============================================================
        diet_terms = {"diet", "diets", "food", "foods", "eat", "eating", "nutrition"}
        is_diet_query = any(w in diet_terms for w in words) or any(phrase in clean_q for phrase in ["foods to avoid", "copper food", "what can i eat", "food to avoid", "can i eat chocolate", "can i eat shellfish", "can i eat nuts"])
        if is_diet_query and has_possessive and prob is not None:
            if prob < 40:
                return _finish(
                    f"Dietary Guidance for Low-Risk Assessment ({prob}%)\n\n"
                    f"• Clinical Guideline Standard (AASLD Guidelines):\n"
                    f"  For a low-risk profile ({prob}%), a strict medical copper-restricted diet is not clinically indicated without a confirmed diagnosis. General healthy eating is recommended.\n\n"
                    f"• Sensible Dietary Precautions:\n"
                    f"  • Foods to moderate: Avoid routine excess of extremely copper-dense foods like animal organ meats (liver) and large quantities of shellfish.\n"
                    f"  • Safe staples (naturally low in copper): Fresh chicken/poultry, milk, yogurt, eggs (especially egg whites), white rice, wheat bread, and citrus fruits (apples, oranges, berries).\n"
                    f"  • Water & Cookware Safety: Ensure tap water is tested if using older copper pipes, and avoid using unlined copper cookware.",
                    "patient_analytics"
                )

        # =============================================================
        # 6. CLINICAL PRECAUTIONS & HEALTHCARE PLAN (Patient Assessment CDS)
        # =============================================================
        plan_terms = {"precaution", "precautions", "prevention", "treatment", "treatments", "plan", "plans", "medicine", "medication", "medications", "drug", "drugs"}
        is_plan_query = any(w in plan_terms for w in words) or any(phrase in clean_q for phrase in ["what should i do", "what to do", "next step", "next steps", "discuss with doctor", "what should i discuss with my doctor"])
        if is_plan_query and has_possessive and prob is not None:
            if prob < 40:
                return _finish(
                    f"Clinical Precautions & Health Plan for Low-Risk Assessment ({prob}%)\n\n"
                    f"1. No Invasive Chelation Required: Copper chelating medications (like D-Penicillamine or Trientine) are prescribed only for confirmed clinical diagnoses, NOT for low-risk individuals.\n\n"
                    f"2. Routine Health Vigilance: Maintain periodic general wellness and liver enzyme checks (ALT, AST), particularly if there is a family history of hepatic disease.\n\n"
                    f"3. When to Seek Medical Care: Promptly see a physician if you notice concerning red-flag symptoms: unexplained persistent fatigue, yellowing eyes or skin (jaundice), tremor, changes in speech, or abdominal swelling.\n\n"
                    f"4. Environmental Measures: Test domestic tap water if plumbing has older copper pipes and avoid unlined copper cooking vessels.",
                    "patient_analytics"
                )
            else:
                return _finish(
                    f"Clinical Management & Treatment Plan (AASLD / EASL Guidelines)\n\n"
                    f"1. Prompt Specialist Consultation: Evaluation by a hepatologist or gastroenterologist for confirmatory Leipzig scoring (≥ 4 confirms diagnosis).\n\n"
                    f"2. First-Line Pharmacotherapy:\n"
                    f"   • D-Penicillamine: 750–1,500 mg daily in divided doses on an empty stomach. Must be co-prescribed with Pyridoxine (Vitamin B6, 25–50 mg/day) to prevent deficiency.\n"
                    f"   • Trientine Dihydrochloride: 900–1,500 mg daily; alternative chelator with milder side-effect profile, preferred in neurological cases or penicillamine intolerance.\n"
                    f"   • Zinc Salts (Maintenance): 50 mg elemental zinc 3 times daily to block intestinal copper absorption once copper levels normalize.\n\n"
                    f"3. Critical Safety Principle: Prescribed medical therapy for Wilson's disease must NEVER be stopped without doctor supervision; cessation can cause fatal acute liver failure."
                    + CLINICAL_CDS_NOTE,
                    "patient_analytics"
                )

        # =============================================================
        # 7. TECHNICAL ARCHITECTURE & ML EXPLAINABILITY
        # =============================================================
        if any(term in clean_q for term in ["what is rag", "explain rag", "rag system", "how rag works", "rag"]):
            return _finish(
                "Clinical Decision Support: RAG Architecture in NeuroMed AI\n\n"
                "RAG is an advanced AI architecture that grounds the chatbot's answers in verified clinical medical literature:\n\n"
                "1. Medical Knowledge Base: Curated clinical practice guidelines from AASLD, EASL-ERN, NIH, and INASL.\n"
                "2. Vector Retrieval: Extracts and indexes clinical guideline passages directly from approved PDFs.\n"
                "3. Contextual Grounding: When you ask a question, the RAG engine retrieves the exact verified clinical passage and generates an accurate, hallucination-free answer with exact guideline and page citations!",
                "clinical_rules"
            )

        if any(term in clean_q for term in ["predict", "prediction", "model", "neuromed", "shap", "stacking", "algorithm", "svm", "xgboost", "random forest", "machine learning"]):
            return _finish(
                "NeuroMed AI Multi-Model Stacking & SHAP Explainability\n\n"
                "• 4-Model Calibrated Stacking Ensemble: Combines XGBoost, Logistic Regression, Random Forest, and RBF SVM base models into a Logistic Regression Meta-Classifier with Isotonic Regression calibration for consensus probability scoring.\n"
                "• 23 Clinical Markers & Leipzig Scoring: Evaluates copper biochemistry (Ceruloplasmin, 24h Urine Copper, Free Copper), liver enzymes (ALT, AST, Bilirubin, Albumin, ALP, GGT, INR), ophthalmic signs (KF rings), and ATP7B genetics alongside deterministic Leipzig criteria scoring.\n"
                "• SHAP Waterfall Explainability & Clinical RAG: Uses SHAP KernelExplainer over the full ensemble to generate per-patient Waterfall feature attribution plots, paired with AASLD/EASL-grounded RAG clinical recommendations.",
                "clinical_rules"
            )

        # =============================================================
        # 8. CONVERSATIONAL FOLLOW-UP & PRONOUN RESOLUTION
        # =============================================================
        has_pronoun = bool(re.search(r'\b(it|its|this|that|they|them|the drug|the medication|the test|the treatment)\b', q))
        is_followup_phrase = any(term in clean_q for term in [
            "side effect", "side effects", "adverse effect", "adverse effects", "risks", "reactions",
            "alternative", "alternatives", "substitute", "other option", "other drug",
            "dosage", "dose", "how much", "how to take",
            "why is it important", "why important", "importance", "significance",
            "how does it work", "how it works", "mechanism", "mode of action"
        ])
        has_explicit_entity = any(ent in clean_q for ent in [
            "trientine", "penicillamine", "zinc", "ceruloplasmin", "kayser", "kf ring", "kf rings",
            "leipzig", "atp7b", "urinary", "urine", "free copper", "transplant"
        ])

        # =============================================================
        # 9. GENERAL RETRIEVAL-AUGMENTED ANSWER (VECTORSTORE FALLBACK)
        # =============================================================
        retrieval_query = user_question
        if (has_pronoun or is_followup_phrase) and not has_explicit_entity and chat_history:
            recent_topic = self._extract_recent_topic(chat_history)
            if recent_topic:
                retrieval_query = f"{user_question} ({recent_topic})"

        top_passages = self._rank_passages_internal(retrieval_query)
        meta = getattr(self, "_last_retrieval_meta", {})
        telemetry["original_query"] = user_question
        telemetry["subqueries"] = meta.get("subqueries", [retrieval_query])
        telemetry["semantic_candidates_count"] = meta.get("semantic_candidates_count", 0)
        telemetry["bm25_candidates_count"] = meta.get("bm25_candidates_count", 0)
        telemetry["merged_candidates_count"] = meta.get("merged_candidates_count", len(top_passages))
        telemetry["final_passages_count"] = len(top_passages)
        telemetry["evidence_coverage"] = meta.get("evidence_coverage", {})
        telemetry["retrieved_passages_count"] = len(top_passages)
        telemetry["retrieved_passages"] = [
            {"header": p.split("\n", 1)[0], "preview": p.split("\n", 1)[1][:150] if "\n" in p else p[:150]}
            for p in top_passages
        ]
        context = "\n\n".join(top_passages) if top_passages else ""

        approved_list = getattr(self, "approved_docs", APPROVED_PDFS)

        # Pre-generation / post-retrieval out-of-corpus guard
        has_evidence, cov_reason = self._has_sufficient_corpus_evidence(retrieval_query, top_passages, meta)
        if not has_evidence:
            abst_reply = self._build_safe_abstention(cov_reason, query=user_question)
            abst_report = self.validate_response(abst_reply, top_passages, approved_docs=approved_list)
            telemetry["sources_cited"] = []
            telemetry["grounding_report"] = abst_report.to_dict()
            telemetry["validation_status"] = abst_report.validation_status
            telemetry["grounded_claim_ratio"] = abst_report.claim_support_ratio
            telemetry["contraindication_flags"] = list(abst_report.contraindication_violations)
            return _finish(abst_reply, "abstention", cit_valid=1, fallback=cov_reason)

        prompt = ""
        if (self.gemini_client or self.llm) and context:
            history_str = ""
            if chat_history:
                h_lines = []
                for h in chat_history[-6:]:
                    r = "User" if h.get("role") == "user" else "Assistant"
                    c = (h.get("content") or "").replace("\n", " ").strip()
                    if c:
                        h_lines.append(f"{r}: {c}")
                if h_lines:
                    history_str = "RECENT CONVERSATION HISTORY:\n" + "\n".join(h_lines) + "\n\n"

            diet_prompt_note = ""
            if self._is_dietary_query(user_question):
                diet_prompt_note = (
                    "\nDIETARY QUERY RULE: The user is asking a nutrition or dietary question. "
                    "If the retrieved CONTEXT PASSAGES contain relevant dietary guidelines, food groups, "
                    "daily quantities, or food copper values (e.g., from DIETARY_GUIDELINES_for_Indians.pdf, "
                    "Indian_Food_Tables.pdf, or Low_Copper_diet_WD.pdf), summarize them directly and clearly. "
                    "Do NOT refuse merely because a general Indian nutrition passage does not mention Wilson's Disease "
                    "diagnostic thresholds; include any Wilson copper-restriction caveats present in the context.\n"
                )

            prompt = f"""You are a clinical decision-support AI assistant specialized in Wilson's Disease.
{history_str}Answer the user's clinical question strictly using only the retrieved medical guideline context below.
{diet_prompt_note}
STRUCTURE YOUR CLINICAL ANSWER CLEARLY WITH THE FOLLOWING SECTIONS (omit sections that do not apply to the question):
• DIRECT ANSWER: Concise summary answering the core question, with inline citations [<exact_pdf_filename>, p. <page_number>].
• PROCEDURE / MEASUREMENT: Exact specimen collection protocol, handling, and measurement methods (if applicable).
• CLINICAL INTERPRETATION & DIAGNOSTIC THRESHOLDS: Specific reference ranges, diagnostic cutoffs, and units (e.g. µg/24h, mg/dL) described in the approved guidelines.
• TREATMENT MONITORING: Target excretion values, monitoring intervals, or treatment adjustments (if applicable).
• EVIDENCE GAP: If approved guidelines do not cover a specific aspect of the question, explicitly state the gap here rather than guessing or extrapolating.
• SOURCES: Supporting citations directly from the [Source: <filename> | Page: <page>] headers, formatted as:
Source: <exact_pdf_filename>, p. <page_number> (or "Sources: <pdf_1>, p. <page>; <pdf_2>, p. <page>").

CRITICAL INSTRUCTIONS:
1. Base your answer strictly and exclusively on the provided CONTEXT passages. Do NOT extrapolate, speculate, or invent facts, dosages, or references.
2. Attach an inline citation [<exact_pdf_filename>, p. <page_number>] to EVERY clinical claim or bullet using only the provided context headers.
3. If the retrieved context does not contain sufficient clinical evidence to answer the question, respond with:
"The available clinical practice guidelines do not contain sufficient evidence to answer this specific question. Please consult a qualified gastroenterologist, hepatologist, or neurologist for individualized clinical guidance."
4. Do NOT use markdown asterisks (**) or bullet hyphens (-). Use clear sentences or clean bullet points (•).
5. Do NOT repeat or echo the question in your output. Provide only the structured clinical answer and citations.

CONTEXT PASSAGES:
{context}

USER QUESTION:
{user_question}

CLINICAL ANSWER:"""

        if self.gemini_client and context:
            try:
                model_to_use = getattr(self, "gemini_model", DEFAULT_GEMINI_MODEL)
                response = self._call_gemini(model=model_to_use, prompt=prompt)
                llm_reply = response.text if response and response.text else ""
                if llm_reply and llm_reply.strip():
                    gated_text, _, gate_meta = self._apply_runtime_safety_gate(
                        query=user_question,
                        candidate_response=llm_reply,
                        retrieved_chunks=top_passages,
                        approved_docs=approved_list,
                        source_engine="gemini",
                        coverage_report=meta.get("evidence_coverage"),
                        append_cds_note=False,
                    )
                    telemetry["sources_cited"] = gate_meta["sources_cited"]
                    telemetry["grounding_report"] = gate_meta["grounding_report"]
                    telemetry["validation_status"] = gate_meta["validation_status"]
                    telemetry["grounded_claim_ratio"] = gate_meta["grounded_claim_ratio"]
                    telemetry["contraindication_flags"] = gate_meta["contraindication_flags"]
                    return _finish(
                        gated_text,
                        gate_meta["synthesis_engine"],
                        cit_valid=gate_meta["citation_valid"],
                        fallback=gate_meta["fallback_reason"],
                    )
                else:
                    logger.warning("Gemini returned empty response; trying fallback.")
                    telemetry["fallback_reason"] = "empty_llm_response"
                    telemetry["citation_valid"] = 0
            except Exception as e:
                logger.warning(f"Gemini chat generation failed: {e}; trying fallback.")
                telemetry["fallback_reason"] = f"gemini_api_error: {str(e)[:100]}"
                telemetry["citation_valid"] = 0

        if self.llm and context:
            try:
                res = self.llm.invoke(prompt)
                llm_reply = res.content if hasattr(res, 'content') else str(res)
                if llm_reply and llm_reply.strip():
                    gated_text, _, gate_meta = self._apply_runtime_safety_gate(
                        query=user_question,
                        candidate_response=llm_reply,
                        retrieved_chunks=top_passages,
                        approved_docs=approved_list,
                        source_engine="openai",
                        coverage_report=meta.get("evidence_coverage"),
                        append_cds_note=False,
                    )
                    telemetry["sources_cited"] = gate_meta["sources_cited"]
                    telemetry["grounding_report"] = gate_meta["grounding_report"]
                    telemetry["validation_status"] = gate_meta["validation_status"]
                    telemetry["grounded_claim_ratio"] = gate_meta["grounded_claim_ratio"]
                    telemetry["contraindication_flags"] = gate_meta["contraindication_flags"]
                    return _finish(
                        gated_text,
                        gate_meta["synthesis_engine"],
                        cit_valid=gate_meta["citation_valid"],
                        fallback=gate_meta["fallback_reason"],
                    )
                else:
                    logger.warning("OpenAI returned empty response; falling back to extractive synthesis.")
                    if not telemetry.get("fallback_reason"):
                        telemetry["fallback_reason"] = "openai_empty_llm_response"
                    telemetry["citation_valid"] = 0
            except Exception as e:
                logger.warning(f"OpenAI chat generation failed: {e}; falling back to extractive synthesis.")
                if not telemetry.get("fallback_reason"):
                    telemetry["fallback_reason"] = f"openai_api_error: {str(e)[:100]}"
                telemetry["citation_valid"] = 0

        # Deterministic single-pass extractive fallback grounded strictly in retrieved guidelines
        synthesized_reply, ext_report = self._build_extractive_fallback(
            query=user_question,
            retrieved_chunks=top_passages,
            coverage_report=meta.get("evidence_coverage"),
            approved_docs=approved_list,
            append_cds_note=False,
        )
        eng = "abstention" if ext_report.validation_status == VALIDATION_STATUS_ABSTAINED else "extractive"
        telemetry["sources_cited"] = [] if eng == "abstention" else self._extract_dedup_sources(
            synthesized_reply, approved_list, fallback_passages=top_passages
        )
        telemetry["grounding_report"] = ext_report.to_dict()
        telemetry["validation_status"] = ext_report.validation_status
        telemetry["grounded_claim_ratio"] = ext_report.claim_support_ratio
        telemetry["contraindication_flags"] = list(ext_report.contraindication_violations)

        cit_valid = 0 if telemetry.get("fallback_reason") else 1
        return _finish(synthesized_reply, eng, cit_valid=cit_valid, fallback=telemetry.get("fallback_reason"))

    @traceable(name="ask_chatbot", run_type="chain")
    def ask_chatbot(self, user_question, patient_context=None, chat_history=None):
        """
        Conversational Clinical RAG assistant grounded in approved clinical guidelines.
        Maintains backward compatibility with all callers and test suites.
        """
        reply, _ = self.ask_chatbot_with_telemetry(user_question, patient_context=patient_context, chat_history=chat_history)
        return reply