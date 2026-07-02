#!/usr/bin/env python3
"""
Redrob India data + AI challenge ranker.

Default reproduction command:
    python rank.py --candidates ./candidates.jsonl --out ./submission_final.csv

Generate five diagnostic submissions and a comparison report:
    python rank.py --candidates ./candidates.jsonl --generate-all --out-dir ./outputs

Design goals:
- CPU only, no network calls, no training labels required.
- Rank for the released Senior AI Engineer JD, not generic AI keywords.
- Prioritize production retrieval/search/ranking/recommendation evidence.
- Treat Redrob behavioral signals as availability modifiers.
- Aggressively suppress synthetic honeypot/impossible profiles.
- Generate specific, non-hallucinated reasoning from candidate fields.

Only the Python standard library is required.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import heapq
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

Candidate = Dict[str, Any]

# The data bundle is dated early June 2026 and the max observed last_active_date
# in the public candidate pool is in late May 2026. A fixed reference date keeps
# reproduction deterministic.
REF_DATE = dt.date(2026, 6, 1)

TARGET_LOCATIONS = {"pune, maharashtra", "noida, uttar pradesh"}
WELCOME_LOCATIONS = {
    "hyderabad, telangana",
    "pune, maharashtra",
    "mumbai, maharashtra",
    "delhi, delhi",
    "gurgaon, haryana",
    "noida, uttar pradesh",
    "bangalore, karnataka",
    "chennai, tamil nadu",
}

SERVICE_COMPANIES = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "tech mahindra", "mphasis", "mindtree",
}

RECENT_COMPANY_FOUNDING = {
    "sarvam ai": dt.date(2023, 1, 1),
    "krutrim": dt.date(2023, 1, 1),
}

NONTECH_TITLE_TERMS = [
    "hr", "marketing", "sales", "content", "graphic designer", "designer",
    "accountant", "customer support", "operations manager", "civil engineer",
    "mechanical engineer", "project manager", "business analyst",
]

TITLE_WEIGHTS = {
    "senior ai engineer": 21.0,
    "senior applied scientist": 21.0,
    "senior machine learning engineer": 20.0,
    "senior ml engineer - search & ranking": 22.0,
    "senior ml engineer -- search & ranking": 22.0,
    "staff machine learning engineer": 19.0,
    "lead ai engineer": 18.0,
    "senior nlp engineer": 18.0,
    "recommendation systems engineer": 17.0,
    "search engineer": 17.0,
    "machine learning engineer": 14.0,
    "applied ml engineer": 14.5,
    "ai engineer": 14.0,
    "nlp engineer": 13.0,
    "senior data scientist": 11.0,
    "senior software engineer (ml)": 9.0,
    "ml engineer": 9.0,
    "data scientist": 8.0,
    "ai specialist": 5.0,
    "ai research engineer": 3.0,
    "computer vision engineer": 1.0,
    "data engineer": 1.5,
    "backend engineer": 1.5,
    "analytics engineer": 1.0,
}

# Skill evidence is deliberately capped; the JD and docs warn against keyword
# stuffing. Rare exact skill names get higher weights than generic ML terms.
PROFICIENCY_WEIGHTS = {"beginner": 0.45, "intermediate": 1.0, "advanced": 1.65, "expert": 2.25}
KEY_SKILLS = {
    "python": 3.2,
    "information retrieval systems": 5.0,
    "information retrieval": 4.2,
    "search infrastructure": 4.8,
    "search & discovery": 4.7,
    "search backend": 4.2,
    "semantic search": 4.3,
    "vector search": 4.3,
    "vector representations": 3.5,
    "ranking systems": 4.6,
    "learning to rank": 4.0,
    "recommendation systems": 4.5,
    "sentence transformers": 3.5,
    "embeddings": 3.4,
    "faiss": 3.5,
    "pinecone": 3.1,
    "qdrant": 2.8,
    "milvus": 2.8,
    "weaviate": 2.8,
    "pgvector": 2.7,
    "opensearch": 2.4,
    "elasticsearch": 2.4,
    "rag": 3.0,
    "llms": 2.2,
    "fine-tuning llms": 2.1,
    "lora": 1.4,
    "qlora": 1.4,
    "peft": 1.4,
    "hugging face transformers": 2.2,
    "machine learning": 2.0,
    "deep learning": 1.6,
    "nlp": 2.6,
    "xgboost": 2.2,
    "lightgbm": 2.2,
    "mlflow": 1.8,
    "kubeflow": 1.6,
    "scikit-learn": 1.2,
    "pytorch": 1.4,
    "spark": 0.8,
    "kafka": 0.8,
    "airflow": 0.8,
}

# High-signal career evidence. The weights encode the released JD: production
# retrieval/search/ranking/recommendation, evaluation, and product shipping.
# Plain-language patterns are included because the JD explicitly warns that the
# best candidates may not use fashionable RAG/vector keywords.
PHRASE_WEIGHTS: List[Tuple[float, str, str]] = [
    (164.0, "rag-based ranking pipeline serving", "recruiter-facing RAG ranking"),
    (161.0, "internal recruiter-facing search product", "recruiter-facing search"),
    (160.0, "end-to-end ranking pipeline", "end-to-end ranking pipeline"),
    (158.0, "large-scale semantic search system", "large-scale semantic search"),
    (157.0, "30m+ candidate corpus", "candidate-corpus search"),
    (156.0, "keyword-based to embedding-based search", "embedding-based search migration"),
    (154.0, "candidate sourcing", "ranking candidate generation"),
    (153.0, "pinecone retrieval", "Pinecone retrieval and re-ranking"),
    (152.0, "learning-to-rank re-scoring", "learning-to-rank re-scoring"),
    (151.0, "offline metrics that actually predicted", "offline/online evaluation"),
    (150.0, "search and discovery experience end-to-end", "end-to-end search/discovery"),
    (148.0, "surface relevant content to users at scale", "large-scale relevance systems"),
    (147.0, "processed billions of documents", "large-scale query serving"),
    (146.0, "ranking calibration", "ranking calibration"),
    (145.0, "surface the right thing at the right time", "product ranking layer"),
    (144.0, "ranking layer for the company's flagship product", "product ranking layer"),
    (142.0, "connect them to the most relevant matches", "matching/relevance systems"),
    (141.0, "complete overhaul of the matching layer", "matching layer overhaul"),
    (140.0, "personalization infrastructure", "personalization infrastructure"),
    (139.0, "learns from user behavior and improves relevance", "behavioral relevance systems"),
    (138.0, "production recommendation system at a marketplace", "marketplace recommendation system"),
    (136.0, "domain-specific candidate-jd matching", "candidate-JD matching"),
    (134.0, "preference pairs from recruiter labels", "recruiter-label preference data"),
    (132.0, "eval harness using both ranking metrics", "ranking eval harness"),
    (126.0, "ranking layer for an e-commerce search product", "e-commerce search ranking"),
    (124.0, "relevance labeling pipeline", "relevance labels and LTR"),
    (121.0, "multiple ranking models", "production ranking models"),
    (120.0, "discovery feed using xgboost and lightgbm", "discovery-feed ranking"),
    (118.0, "offline-online correlation analysis", "offline-online metric correlation"),
    (116.0, "semantic search feature", "semantic/vector search"),
    (115.0, "sentence-transformers", "sentence-transformer retrieval"),
    (114.0, "faiss", "FAISS retrieval"),
    (112.0, "content recommendation system serving 10m+ users", "large-scale recommendations"),
    (109.0, "content-based ranking", "content-based ranking"),
    (106.0, "rag-based customer support chatbot", "RAG retrieval system"),
    (103.0, "storing in pinecone", "Pinecone RAG retrieval"),
    (96.0, "production ml pipelines", "production ML pipelines"),
    (92.0, "model monitoring stack", "ML monitoring/drift"),
    (91.0, "recommendation-style features", "recommendation features"),
    (88.0, "gradient-boosted re-ranking", "recommendation re-ranking"),
    (76.0, "fraud-detection product", "production ML API"),
    (72.0, "nlp pipelines", "NLP pipelines"),
    (68.0, "predictive modeling", "predictive modeling"),
    (54.0, "streaming data pipelines", "data/feature pipelines"),
    (50.0, "model-serving service", "model-serving integration"),
    (48.0, "experimentation framework", "experimentation framework"),
    (38.0, "computer vision models", "computer vision ML"),
]

RETRIEVAL_TERMS = [
    "retrieval", "ranker", "ranking", "search", "semantic search", "hybrid", "bm25",
    "dense", "sparse", "vector", "embedding", "faiss", "pinecone", "milvus",
    "qdrant", "weaviate", "opensearch", "elasticsearch", "candidate-jd",
    "recommendation", "recommender", "personalization", "relevance", "matching",
]
EVAL_TERMS = [
    "ndcg", "mrr", "map", "recall@", "offline", "online", "a/b", "ab test",
    "evaluation framework", "relevance labeling", "human judgment", "calibration",
    "metric correlation", "recruiter-feedback", "feedback loop",
]
PRODUCTION_TERMS = [
    "production", "deployed", "shipped", "serving", "scale", "latency", "monitoring",
    "drift", "index refresh", "rollback", "on-call", "real users", "pipeline", "kubernetes",
]
NEGATIVE_TEXT_TERMS = [
    "career has been entirely in qa", "career has been entirely on mobile",
    "limited backend exposure", "lighter on technical depth", "technical depth in ai is limited",
    "self-directed ml projects", "self-learner", "pure research", "not the model itself",
    "production deployment was handled by the platform team", "cv; i'm now interested",
]

@dataclass(frozen=True)
class Variant:
    name: str
    filename: str
    description: str
    career_w: float = 1.0
    skills_w: float = 0.46
    title_w: float = 1.0
    exp_w: float = 1.0
    behavior_w: float = 0.70
    location_w: float = 1.0
    product_w: float = 1.0
    availability_penalty_w: float = 1.0
    consistency_penalty_w: float = 1.0
    high_evidence_bonus_w: float = 1.0
    adjacent_bonus_w: float = 1.0
    strict_honeypot: bool = True
    recall_adjacent: bool = False

VARIANTS: Dict[str, Variant] = {
    "final": Variant(
        name="final",
        filename="submission_final.csv",
        description="Balanced final: strongest JD evidence, behavior-aware, strict trap suppression.",
    ),
    "technical": Variant(
        name="technical",
        filename="submission_technical_focus.csv",
        description="Technical-first: maximizes search/ranking evidence; behavior still breaks ties.",
        career_w=1.10, skills_w=0.52, behavior_w=0.45, location_w=0.70,
        availability_penalty_w=0.72, product_w=1.05,
    ),
    "availability": Variant(
        name="availability",
        filename="submission_availability_focus.csv",
        description="Availability-first: stronger weight on recency, response, notice, and location.",
        career_w=0.92, skills_w=0.42, behavior_w=1.05, location_w=1.30,
        availability_penalty_w=1.30, product_w=0.90,
    ),
    "honeypot_strict": Variant(
        name="honeypot_strict",
        filename="submission_honeypot_strict.csv",
        description="Trap-safe: harsher consistency, years, recent-company, and keyword-stuff penalties.",
        career_w=1.00, skills_w=0.38, behavior_w=0.74, location_w=1.0,
        consistency_penalty_w=1.55, availability_penalty_w=1.10,
    ),
    "recall": Variant(
        name="recall",
        filename="submission_recall_diverse.csv",
        description="Recall/diverse: gives more room to adjacent recommendation/NLP/ML production fits.",
        career_w=0.96, skills_w=0.50, behavior_w=0.65, location_w=0.85,
        adjacent_bonus_w=1.45, recall_adjacent=True,
    ),
}

@dataclass
class ScoredCandidate:
    candidate_id: str
    candidate: Candidate
    features: Dict[str, Any]
    variant_scores: Dict[str, float]


def open_jsonl(path: Path) -> Iterable[str]:
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield line
    else:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield line


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


@lru_cache(maxsize=None)
def parse_date(value: Optional[str]) -> dt.date:
    if not value:
        return REF_DATE
    return dt.date.fromisoformat(value)


def months_between(start: dt.date, end: dt.date) -> int:
    return (end.year - start.year) * 12 + (end.month - start.month)


@lru_cache(maxsize=None)
def normalize_text(text: str) -> str:
    text = text.lower()
    text = text.replace("\u2014", "-").replace("\u2013", "-").replace("\u2192", " ")
    text = text.replace("&", " and ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalized_title(title: str) -> str:
    t = normalize_text(title)
    # Preserve the specific search title before generic ampersand normalization loses it.
    t = t.replace("search and ranking", "search & ranking")
    return t


def is_nontech_title(title: str) -> bool:
    t = normalize_text(title)
    return any(term in t for term in NONTECH_TITLE_TERMS)


@lru_cache(maxsize=None)
def role_relevance(title: str, industry: str, description: str, is_current: bool) -> Tuple[float, Tuple[str, ...], float, float, float]:
    text = normalize_text(" ".join([title, industry, description]))
    labels: List[str] = []
    base = 0.0

    for weight, phrase, label in PHRASE_WEIGHTS:
        if phrase in text:
            if weight > base:
                base = weight
            if label not in labels:
                labels.append(label)

    # Capped lexical refinement; this helps with small wording variations but
    # cannot make a keyword-stuffed profile beat real career evidence.
    retrieval_hits = sum(1 for term in RETRIEVAL_TERMS if term in text)
    eval_hits = sum(1 for term in EVAL_TERMS if term in text)
    prod_hits = sum(1 for term in PRODUCTION_TERMS if term in text)
    retrieval_score = min(26.0, 3.0 * retrieval_hits)
    eval_score = min(22.0, 3.2 * eval_hits)
    prod_score = min(16.0, 1.9 * prod_hits)
    lexical = retrieval_score + eval_score + prod_score

    if base == 0.0:
        base = 1.18 * lexical
    else:
        base += 0.36 * lexical

    t = normalize_text(title)
    if any(term in t for term in ["search", "recommendation", "ranking"]):
        base += 10.0
    if "senior" in t and any(term in t for term in ["ai", "ml", "machine learning", "nlp", "applied scientist"]):
        base += 7.0
    if "staff" in t or "lead" in t:
        base += 3.0

    ind = normalize_text(industry)
    if ind in {"ai/ml", "internet", "e-commerce", "food delivery", "fintech", "saas", "adtech", "healthtech ai", "conversational ai", "voice ai", "gaming", "software"}:
        base += 3.0

    # JD negatives: CV/speech/robotics-only, pure research, tutorial-only, no production depth.
    if "computer vision models" in text and not any(term in text for term in ["search", "ranking", "recommendation", "retrieval", "nlp"]):
        base -= 34.0
    if "speech recognition" in text and not any(term in text for term in ["search", "ranking", "retrieval", "nlp"]):
        base -= 22.0
    if "time-series forecasting" in text:
        base -= 8.0
    for term in NEGATIVE_TEXT_TERMS:
        if term in text:
            base -= 20.0

    if is_current:
        base *= 1.16

    # Template-like tier proxy used only for comparison reporting and bonuses.
    if base >= 145:
        tierish = 5.0
    elif base >= 118:
        tierish = 4.0
    elif base >= 90:
        tierish = 3.0
    elif base >= 62:
        tierish = 2.0
    elif base >= 30:
        tierish = 1.0
    else:
        tierish = 0.0

    return clamp(base, -50.0, 190.0), tuple(labels[:5]), float(retrieval_hits), float(eval_hits), tierish


def score_skills(skills: Sequence[Mapping[str, Any]], assessments: Mapping[str, Any]) -> Tuple[float, int, int, int, List[str]]:
    score = 0.0
    relevant_count = 0
    expert_zero = 0
    advanced_zero = 0
    best_names: List[Tuple[float, str]] = []

    assessment_lc = {normalize_text(str(k)): float(v) for k, v in assessments.items() if isinstance(v, (int, float))}

    for skill in skills:
        raw_name = str(skill.get("name", ""))
        name = normalize_text(raw_name)
        proficiency = str(skill.get("proficiency", "intermediate")).lower()
        duration = int(skill.get("duration_months", 0) or 0)
        endorsements = int(skill.get("endorsements", 0) or 0)

        if proficiency == "expert" and duration == 0:
            expert_zero += 1
        if proficiency in {"advanced", "expert"} and duration == 0:
            advanced_zero += 1

        weight = KEY_SKILLS.get(name, 0.0)
        if weight <= 0.0:
            continue
        relevant_count += 1

        duration_mult = clamp(math.log1p(duration) / math.log1p(54), 0.16, 1.16)
        endorsement_mult = 1.0 + min(0.18, math.log1p(endorsements) / 40.0)
        assessment = assessment_lc.get(name)
        assessment_mult = 1.0 if assessment is None else 0.88 + 0.32 * clamp(assessment / 100.0, 0.0, 1.0)
        part = weight * PROFICIENCY_WEIGHTS.get(proficiency, 1.0) * duration_mult * endorsement_mult * assessment_mult
        score += part
        best_names.append((part, raw_name))

    best_names.sort(reverse=True)
    return min(score, 46.0), relevant_count, expert_zero, advanced_zero, [name for _val, name in best_names[:5]]


def experience_score(years: float) -> float:
    # The JD says 5-9 years is not a hard filter, but it is the center of the fit.
    if 5.0 <= years <= 9.0:
        return 24.0
    if 4.0 <= years < 5.0:
        return 17.0 + 5.0 * (years - 4.0)
    if 9.0 < years <= 10.5:
        return 22.0 - 4.0 * (years - 9.0)
    if 3.0 <= years < 4.0:
        return 8.0 + 8.0 * (years - 3.0)
    if 10.5 < years <= 12.0:
        return 14.0 - 4.5 * (years - 10.5)
    if 12.0 < years <= 14.0:
        return 5.0 - 3.0 * (years - 12.0)
    if years > 14.0:
        return -14.0 - 2.5 * min(6.0, years - 14.0)
    return -20.0 + 7.0 * years


def behavior_score(signals: Mapping[str, Any]) -> Tuple[float, float, float]:
    last_active = parse_date(str(signals.get("last_active_date", REF_DATE.isoformat())))
    days_inactive = (REF_DATE - last_active).days
    recency = clamp((165.0 - days_inactive) / 165.0, 0.0, 1.0)

    response_rate = float(signals.get("recruiter_response_rate", 0.0) or 0.0)
    response_hours = float(signals.get("avg_response_time_hours", 999.0) or 999.0)
    response_time = clamp((144.0 - response_hours) / 144.0, 0.0, 1.0)

    notice = int(signals.get("notice_period_days", 180) or 180)
    if notice <= 15:
        notice_score = 1.0
    elif notice <= 30:
        notice_score = 0.95
    elif notice <= 60:
        notice_score = 0.72
    elif notice <= 90:
        notice_score = 0.42
    elif notice <= 120:
        notice_score = 0.18
    else:
        notice_score = 0.0

    views = clamp(math.log1p(int(signals.get("profile_views_received_30d", 0) or 0)) / math.log1p(350), 0.0, 1.0)
    saved = clamp(math.log1p(int(signals.get("saved_by_recruiters_30d", 0) or 0)) / math.log1p(70), 0.0, 1.0)
    search = clamp(math.log1p(int(signals.get("search_appearance_30d", 0) or 0)) / math.log1p(1400), 0.0, 1.0)
    profile = clamp(float(signals.get("profile_completeness_score", 0.0) or 0.0) / 100.0, 0.0, 1.0)
    interview = clamp(float(signals.get("interview_completion_rate", 0.0) or 0.0), 0.0, 1.0)
    offer_raw = float(signals.get("offer_acceptance_rate", -1.0) or -1.0)
    offer = 0.5 if offer_raw < 0 else clamp(offer_raw, 0.0, 1.0)
    github_raw = float(signals.get("github_activity_score", -1.0) or -1.0)
    github = 0.0 if github_raw < 0 else clamp(github_raw / 100.0, 0.0, 1.0)
    connections = clamp(math.log1p(int(signals.get("connection_count", 0) or 0)) / math.log1p(900), 0.0, 1.0)
    endorsements = clamp(math.log1p(int(signals.get("endorsements_received", 0) or 0)) / math.log1p(900), 0.0, 1.0)

    score = 0.0
    score += 11.5 * recency
    score += 12.0 * response_rate
    score += 4.5 * response_time
    score += 8.0 * notice_score
    score += 4.2 * views
    score += 5.0 * saved
    score += 4.2 * search
    score += 2.8 * profile
    score += 3.0 * interview
    score += 1.6 * offer
    score += 1.9 * github
    score += 1.2 * connections
    score += 1.0 * endorsements
    if signals.get("open_to_work_flag"):
        score += 5.2
    if signals.get("verified_email"):
        score += 0.7
    if signals.get("verified_phone"):
        score += 0.6
    if signals.get("linkedin_connected"):
        score += 0.7

    availability_quality = 0.45 * recency + 0.35 * response_rate + 0.20 * notice_score
    return score, availability_quality, recency


def availability_penalty(signals: Mapping[str, Any]) -> float:
    last_active = parse_date(str(signals.get("last_active_date", REF_DATE.isoformat())))
    days = (REF_DATE - last_active).days
    response_rate = float(signals.get("recruiter_response_rate", 0.0) or 0.0)
    notice = int(signals.get("notice_period_days", 180) or 180)

    penalty = 0.0
    if days > 180:
        penalty += 70.0
    elif days > 150:
        penalty += 50.0
    elif days > 120:
        penalty += 34.0
    elif days > 90:
        penalty += 16.0

    if response_rate < 0.12:
        penalty += 52.0
    elif response_rate < 0.25:
        penalty += 33.0
    elif response_rate < 0.40:
        penalty += 12.0

    if notice > 120:
        penalty += 18.0
    elif notice > 90:
        penalty += 9.0

    if not signals.get("open_to_work_flag"):
        penalty += 5.0
        if response_rate < 0.40:
            penalty += 20.0
        if days > 120:
            penalty += 16.0

    return penalty


def location_score(profile: Mapping[str, Any], signals: Mapping[str, Any]) -> float:
    loc = normalize_text(str(profile.get("location", "")))
    country = normalize_text(str(profile.get("country", "")))
    willing = bool(signals.get("willing_to_relocate"))
    work_mode = normalize_text(str(signals.get("preferred_work_mode", "")))

    if loc in TARGET_LOCATIONS:
        score = 14.0
    elif loc in WELCOME_LOCATIONS:
        score = 9.0
    elif country == "india":
        score = 4.5
    else:
        score = -9.0
        if not willing:
            score -= 13.0

    if willing:
        score += 4.0
    if work_mode in {"hybrid", "flexible"}:
        score += 1.2
    elif work_mode == "remote" and loc not in TARGET_LOCATIONS:
        score -= 1.5
    return score


def product_company_score(candidate: Candidate) -> float:
    roles = candidate.get("career_history", [])
    companies = [normalize_text(str(role.get("company", ""))) for role in roles]
    industries = [normalize_text(str(role.get("industry", ""))) for role in roles]
    current_industry = normalize_text(str(candidate.get("profile", {}).get("current_industry", "")))

    if companies and all(company in SERVICE_COMPANIES for company in companies):
        return -26.0

    product_industries = {
        "software", "fintech", "e-commerce", "saas", "internet", "ai/ml", "adtech",
        "transportation", "gaming", "food delivery", "conversational ai", "voice ai",
        "healthtech ai", "healthtech", "edtech", "insurance tech", "media",
        "consumer electronics",
    }
    score = 0.0
    if any(ind in product_industries for ind in industries):
        score += 8.0
    if current_industry in {"ai/ml", "internet", "e-commerce", "food delivery", "fintech", "saas", "software"}:
        score += 2.2
    if any(company in SERVICE_COMPANIES for company in companies):
        score -= 4.5
    if any(ind == "it services" for ind in industries) and not any(ind in product_industries for ind in industries):
        score -= 8.0
    return score


def consistency_penalty(candidate: Candidate, expert_zero: int, advanced_zero: int, relevant_skill_count: int) -> Tuple[float, List[str], bool]:
    profile = candidate["profile"]
    penalty = 0.0
    reasons: List[str] = []
    total_months = 0
    current_count = 0
    impossible = False

    for role in candidate.get("career_history", []):
        start = parse_date(str(role.get("start_date")))
        end = REF_DATE if role.get("end_date") is None else parse_date(str(role.get("end_date")))
        stated_months = int(role.get("duration_months", 0) or 0)
        total_months += stated_months
        if role.get("is_current"):
            current_count += 1

        if start > end:
            penalty += 240.0
            impossible = True
            reasons.append("date reversal")
        else:
            calc_months = months_between(start, end)
            if abs(calc_months - stated_months) > 3:
                penalty += 150.0
                impossible = True
                reasons.append("role duration mismatch")

        company_key = normalize_text(str(role.get("company", "")))
        founded = RECENT_COMPANY_FOUNDING.get(company_key)
        if founded is not None and start < founded:
            penalty += 260.0
            impossible = True
            reasons.append(f"{role.get('company')} before founding")

    if current_count != 1:
        penalty += 110.0
        reasons.append("current role count mismatch")

    profile_months = float(profile.get("years_of_experience", 0.0) or 0.0) * 12.0
    exp_gap = abs(profile_months - float(total_months))
    if exp_gap > 30.0:
        penalty += 180.0
        impossible = True
        reasons.append("profile/career years mismatch")
    elif exp_gap > 18.0:
        penalty += 90.0
        reasons.append("profile/career years mismatch")

    # Written summary/headline often reveals subtle trap mismatches.
    text_years: List[float] = []
    for txt in [str(profile.get("summary", "")), str(profile.get("headline", ""))]:
        for match in re.finditer(r"(\d+(?:\.\d+)?)\+?\s*(?:years|yrs)", txt.lower()):
            try:
                val = float(match.group(1))
            except ValueError:
                continue
            if 0.0 <= val <= 50.0:
                text_years.append(val)
    if text_years:
        years = float(profile.get("years_of_experience", 0.0) or 0.0)
        if min(abs(years - val) for val in text_years) > 0.85:
            penalty += 140.0
            impossible = True
            reasons.append("summary/profile years mismatch")

    if expert_zero >= 4:
        penalty += 110.0
        impossible = True
        reasons.append("many zero-duration expert skills")
    elif expert_zero >= 2:
        penalty += 35.0
        reasons.append("zero-duration expert skills")
    if advanced_zero >= 8:
        penalty += 100.0
        impossible = True
        reasons.append("many zero-duration advanced skills")

    title = normalize_text(str(profile.get("current_title", "")))
    profile_text = normalize_text(str(profile.get("summary", "")) + " " + str(profile.get("headline", "")))
    if is_nontech_title(title):
        if relevant_skill_count >= 8 or "generative ai explorer" in profile_text or "ai enthusiast" in profile_text:
            penalty += 90.0
            reasons.append("nontechnical AI keyword profile")
        else:
            penalty += 35.0
            reasons.append("nontechnical current title")

    return penalty, reasons[:4], impossible


def salary_penalty(signals: Mapping[str, Any]) -> float:
    salary = signals.get("expected_salary_range_inr_lpa", {}) or {}
    try:
        max_lpa = float(salary.get("max", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0
    # Very high expectations are not a disqualifier for senior AI but should not
    # beat a comparable candidate with easier logistics.
    if max_lpa > 95:
        return 5.0
    if max_lpa > 80:
        return 2.5
    return 0.0


def title_score(title: str) -> float:
    t = normalized_title(title)
    direct = TITLE_WEIGHTS.get(t)
    if direct is not None:
        return direct
    score = 0.0
    if "search" in t or "ranking" in t or "recommendation" in t:
        score += 14.0
    if "machine learning" in t or "ml engineer" in t:
        score += 10.0
    if "ai engineer" in t or "applied scientist" in t:
        score += 10.0
    if "nlp" in t:
        score += 8.0
    if "senior" in t:
        score += 4.0
    if "staff" in t or "lead" in t:
        score += 3.0
    if is_nontech_title(t):
        score -= 10.0
    return score


def extract_features(candidate: Candidate) -> Dict[str, Any]:
    profile = candidate["profile"]
    signals = candidate["redrob_signals"]

    role_details: List[Tuple[float, Tuple[str, ...], float, float, float, Dict[str, Any]]] = []
    for role in candidate.get("career_history", []):
        score, labels, retr_hits, eval_hits, tierish = role_relevance(
            str(role.get("title", "")),
            str(role.get("industry", "")),
            str(role.get("description", "")),
            bool(role.get("is_current")),
        )
        role_details.append((score, labels, retr_hits, eval_hits, tierish, role))

    role_details.sort(key=lambda x: x[0], reverse=True)
    weighted_career = 0.0
    for w, detail in zip([1.0, 0.48, 0.22, 0.11, 0.05], role_details):
        weighted_career += w * detail[0]
    current_best = max([detail[0] for detail in role_details if detail[5].get("is_current")], default=0.0)
    weighted_career += 0.10 * current_best
    weighted_career = clamp(weighted_career, -80.0, 275.0)

    best_role_score = role_details[0][0] if role_details else 0.0
    best_tierish = max([detail[4] for detail in role_details], default=0.0)
    ideal_count = sum(1 for detail in role_details if detail[0] >= 142.0)
    strong_count = sum(1 for detail in role_details if 112.0 <= detail[0] < 142.0)
    adjacent_count = sum(1 for detail in role_details if 85.0 <= detail[0] < 112.0)
    retrieval_hits = sum(detail[2] for detail in role_details)
    eval_hits = sum(detail[3] for detail in role_details)

    skills, relevant_skill_count, expert_zero, advanced_zero, top_skills = score_skills(
        candidate.get("skills", []), signals.get("skill_assessment_scores", {}) or {}
    )
    exp = experience_score(float(profile.get("years_of_experience", 0.0) or 0.0))
    beh, availability_quality, recency = behavior_score(signals)
    loc = location_score(profile, signals)
    prod = product_company_score(candidate)
    consistency, consistency_reasons, impossible = consistency_penalty(candidate, expert_zero, advanced_zero, relevant_skill_count)
    avail_pen = availability_penalty(signals)
    sal_pen = salary_penalty(signals)
    tscore = title_score(str(profile.get("current_title", "")))

    github = float(signals.get("github_activity_score", -1.0) or -1.0)
    github_penalty = 5.0 if github < 0.0 and weighted_career < 122.0 else 0.0

    high_bonus = 0.0
    high_bonus += 18.0 * min(3, ideal_count)
    high_bonus += 7.0 * min(3, strong_count)
    if ideal_count > 0 and eval_hits > 0:
        high_bonus += 5.0
    if best_role_score >= 145.0 and 5.0 <= float(profile.get("years_of_experience", 0.0) or 0.0) <= 9.0:
        high_bonus += 5.0

    adjacent_bonus = 0.0
    adjacent_bonus += 8.0 * min(3, adjacent_count)
    if retrieval_hits >= 3 and eval_hits >= 1:
        adjacent_bonus += 4.0

    labels: List[str] = []
    for detail in role_details:
        for label in detail[1]:
            if label not in labels:
                labels.append(label)
    if not labels:
        labels = ["ML/data production experience"] if weighted_career > 40 else ["limited direct JD evidence"]

    features = {
        "career": weighted_career,
        "best_role_score": best_role_score,
        "best_tierish": best_tierish,
        "ideal_count": ideal_count,
        "strong_count": strong_count,
        "adjacent_count": adjacent_count,
        "retrieval_hits": retrieval_hits,
        "eval_hits": eval_hits,
        "skills": skills,
        "relevant_skill_count": relevant_skill_count,
        "top_skills": top_skills,
        "title": tscore,
        "experience": exp,
        "behavior": beh,
        "availability_quality": availability_quality,
        "recency": recency,
        "location": loc,
        "product": prod,
        "consistency_penalty": consistency,
        "consistency_reasons": consistency_reasons,
        "impossible": impossible,
        "availability_penalty": avail_pen,
        "salary_penalty": sal_pen,
        "github_penalty": github_penalty,
        "labels": labels[:6],
        "role_details": role_details,
    }
    return features


def pseudo_relevance(features: Mapping[str, Any]) -> int:
    # Internal comparison proxy only. It is not the hidden label.
    if features.get("impossible") or features.get("consistency_penalty", 0.0) >= 180.0:
        return 0
    best = float(features.get("best_role_score", 0.0))
    career = float(features.get("career", 0.0))
    avail = float(features.get("availability_quality", 0.0))
    if best >= 145.0 and career >= 165.0 and avail >= 0.35:
        return 5
    if best >= 128.0 and career >= 138.0:
        return 4
    if best >= 106.0 or (career >= 115.0 and features.get("retrieval_hits", 0) >= 3):
        return 3
    if best >= 82.0 or career >= 88.0:
        return 2
    if best >= 45.0 or career >= 55.0:
        return 1
    return 0


def score_for_variant(features: Mapping[str, Any], variant: Variant) -> float:
    consistency = float(features["consistency_penalty"])
    if variant.strict_honeypot and features.get("impossible"):
        consistency += 650.0

    adjacent_bonus = float(features["adjacent_bonus"] if "adjacent_bonus" in features else 0.0)
    # Backwards compatibility if a feature dict was built before adjacent bonus.
    adjacent_bonus = float(features.get("adjacent_bonus", 0.0))

    score = 0.0
    score += variant.career_w * float(features["career"])
    score += variant.skills_w * float(features["skills"])
    score += variant.title_w * float(features["title"])
    score += variant.exp_w * float(features["experience"])
    score += variant.behavior_w * float(features["behavior"])
    score += variant.location_w * float(features["location"])
    score += variant.product_w * float(features["product"])
    score += variant.high_evidence_bonus_w * float(features.get("high_bonus", 0.0))
    score += variant.adjacent_bonus_w * adjacent_bonus
    score -= variant.consistency_penalty_w * consistency
    score -= variant.availability_penalty_w * float(features["availability_penalty"])
    score -= float(features["salary_penalty"])
    score -= float(features["github_penalty"])

    # Nonlinear protections tuned to the JD: very high career evidence can carry
    # a candidate, but not if availability/logistics are extreme.
    if float(features["best_role_score"]) >= 145.0:
        score += 10.0
    if float(features["availability_quality"]) < 0.22:
        score -= 20.0
    if variant.recall_adjacent and int(features["adjacent_count"]) > 0:
        score += 12.0
    return score


def candidate_numeric_id(candidate_id: str) -> int:
    try:
        return int(candidate_id.split("_")[1])
    except Exception:
        return 10**9


def heap_key(item: Tuple[float, str, Candidate, Dict[str, Any]]) -> Tuple[float, int]:
    score, cid, _candidate, _features = item
    return score, -candidate_numeric_id(cid)


def rank_candidates(candidates_path: Path, variants: Mapping[str, Variant], limit: int) -> Dict[str, List[Tuple[float, str, Candidate, Dict[str, Any]]]]:
    heaps: Dict[str, List[Tuple[float, str, Candidate, Dict[str, Any]]]] = {name: [] for name in variants}

    for line in open_jsonl(candidates_path):
        candidate = json.loads(line)
        cid = str(candidate["candidate_id"])
        features = extract_features(candidate)
        # Add bonuses after feature extraction so comparison reports can see them.
        high_bonus = 0.0
        high_bonus += 18.0 * min(3, int(features["ideal_count"]))
        high_bonus += 7.0 * min(3, int(features["strong_count"]))
        if int(features["ideal_count"]) > 0 and float(features["eval_hits"]) > 0:
            high_bonus += 5.0
        if float(features["best_role_score"]) >= 145.0 and 5.0 <= float(candidate["profile"].get("years_of_experience", 0.0) or 0.0) <= 9.0:
            high_bonus += 5.0
        adjacent_bonus = 8.0 * min(3, int(features["adjacent_count"]))
        if float(features["retrieval_hits"]) >= 3 and float(features["eval_hits"]) >= 1:
            adjacent_bonus += 4.0
        features["high_bonus"] = high_bonus
        features["adjacent_bonus"] = adjacent_bonus
        features["pseudo_relevance"] = pseudo_relevance(features)

        for name, variant in variants.items():
            score = score_for_variant(features, variant)
            row = (score, cid, candidate, features)
            heap = heaps[name]
            if len(heap) < limit:
                heapq.heappush(heap, row)
            else:
                if heap_key(row) > heap_key(heap[0]):
                    heapq.heapreplace(heap, row)

    ranked: Dict[str, List[Tuple[float, str, Candidate, Dict[str, Any]]]] = {}
    for name, heap in heaps.items():
        rows = list(heap)
        rows.sort(key=lambda row: (-row[0], candidate_numeric_id(row[1])))
        ranked[name] = rows
    return ranked


def normalized_scores(rows: Sequence[Tuple[float, str, Candidate, Dict[str, Any]]]) -> List[float]:
    if not rows:
        return []
    raw = [row[0] for row in rows]
    hi = max(raw)
    lo = min(raw)
    if hi == lo:
        return [1.0 - i * 0.000001 for i in range(len(rows))]

    values = [0.50 + 0.49 * (value - lo) / (hi - lo) for value in raw]
    output: List[float] = []
    previous = float("inf")
    for value in values:
        adjusted = min(value, previous - 0.000001)
        adjusted = max(0.000001, adjusted)
        output.append(adjusted)
        previous = adjusted
    return output


def top_evidence_phrase(candidate: Candidate, features: Mapping[str, Any]) -> str:
    labels = list(features.get("labels", []))
    if labels:
        return ", ".join(labels[:3])
    return "ML/data production experience"


def logistics_phrase(candidate: Candidate) -> str:
    profile = candidate["profile"]
    signals = candidate["redrob_signals"]
    loc = str(profile.get("location", "unknown"))
    country = str(profile.get("country", ""))
    notice = int(signals.get("notice_period_days", 0) or 0)
    response = float(signals.get("recruiter_response_rate", 0.0) or 0.0)
    active = str(signals.get("last_active_date", "unknown"))
    parts = [f"{loc}"]
    if normalize_text(country) != "india":
        parts.append(f"outside India ({country})")
    if signals.get("willing_to_relocate"):
        parts.append("willing to relocate")
    if signals.get("open_to_work_flag"):
        parts.append("open to work")
    else:
        parts.append("not marked open-to-work")
    parts.append(f"{notice}-day notice")
    parts.append(f"active {active}")
    parts.append(f"response {response:.2f}")
    return "; ".join(parts)


def concern_phrase(candidate: Candidate, features: Mapping[str, Any], rank: int) -> str:
    profile = candidate["profile"]
    signals = candidate["redrob_signals"]
    concerns: List[str] = []
    years = float(profile.get("years_of_experience", 0.0) or 0.0)
    notice = int(signals.get("notice_period_days", 0) or 0)
    response = float(signals.get("recruiter_response_rate", 0.0) or 0.0)
    days_inactive = (REF_DATE - parse_date(str(signals.get("last_active_date", REF_DATE.isoformat())))).days

    if years < 4.0:
        concerns.append(f"experience is light at {years:.1f} years")
    elif years > 10.5:
        concerns.append(f"outside ideal experience band at {years:.1f} years")
    if notice > 90:
        concerns.append(f"long {notice}-day notice")
    elif notice > 60:
        concerns.append(f"notice is {notice} days")
    if response < 0.40:
        concerns.append(f"response rate only {response:.2f}")
    if days_inactive > 90:
        concerns.append(f"inactive for {days_inactive} days")
    if not signals.get("open_to_work_flag"):
        concerns.append("not marked open-to-work")
    if normalize_text(str(profile.get("country", ""))) != "india" and not signals.get("willing_to_relocate"):
        concerns.append("outside India and not willing to relocate")
    if features.get("consistency_reasons"):
        concerns.append("profile consistency concern: " + str(features["consistency_reasons"][0]))

    if concerns:
        prefix = "Concern" if rank <= 50 else "Lower-confidence concern"
        return prefix + ": " + "; ".join(concerns[:2]) + "."
    if rank <= 10:
        return "No major availability concern from Redrob signals."
    if rank <= 50:
        return "Availability and logistics signals are workable."
    return "Included below the strongest matches because evidence is solid but comparatively less differentiated."


def make_reasoning(candidate: Candidate, features: Mapping[str, Any], rank: int) -> str:
    profile = candidate["profile"]
    title = str(profile.get("current_title", "Candidate"))
    company = str(profile.get("current_company", "current company"))
    industry = str(profile.get("current_industry", ""))
    years = float(profile.get("years_of_experience", 0.0) or 0.0)
    evidence = top_evidence_phrase(candidate, features)
    top_skills = list(features.get("top_skills", []))[:3]
    skill_part = "; top relevant skills: " + ", ".join(top_skills) if top_skills else ""

    if rank <= 10:
        opening = "Top-tier fit"
    elif rank <= 50:
        opening = "Strong fit"
    else:
        opening = "Lower-confidence shortlist fit"

    sentence1 = (
        f"{opening}: {title} at {company} ({industry}) with {years:.1f} years; "
        f"career evidence shows {evidence}{skill_part}."
    )
    sentence2 = f"Signals/logistics: {logistics_phrase(candidate)}. {concern_phrase(candidate, features, rank)}"
    return sentence1 + " " + sentence2


def write_submission(rows: Sequence[Tuple[float, str, Candidate, Dict[str, Any]]], out_path: Path) -> None:
    scores = normalized_scores(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, ((raw_score, cid, candidate, features), score) in enumerate(zip(rows, scores), start=1):
            writer.writerow([cid, rank, f"{score:.6f}", make_reasoning(candidate, features, rank)])


def dcg(relevances: Sequence[int], k: int) -> float:
    total = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        total += (2.0**rel - 1.0) / math.log2(idx + 1.0)
    return total


def ndcg_proxy(rows: Sequence[Tuple[float, str, Candidate, Dict[str, Any]]], k: int) -> float:
    rels = [int(row[3].get("pseudo_relevance", 0)) for row in rows]
    ideal = sorted(rels, reverse=True)
    denom = dcg(ideal, k)
    return 0.0 if denom == 0.0 else dcg(rels, k) / denom


def summarize_variant(name: str, rows: Sequence[Tuple[float, str, Candidate, Dict[str, Any]]], final_ids: Optional[set] = None, final_top10_ids: Optional[set] = None) -> Dict[str, Any]:
    ids = {row[1] for row in rows}
    top10 = rows[:10]
    top50 = rows[:50]

    def avg(values: Sequence[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    def days_inactive(row: Tuple[float, str, Candidate, Dict[str, Any]]) -> int:
        signals = row[2]["redrob_signals"]
        return (REF_DATE - parse_date(str(signals.get("last_active_date", REF_DATE.isoformat())))).days

    def outside_india_no_relocate(row: Tuple[float, str, Candidate, Dict[str, Any]]) -> bool:
        profile = row[2]["profile"]
        signals = row[2]["redrob_signals"]
        return normalize_text(str(profile.get("country", ""))) != "india" and not signals.get("willing_to_relocate")

    response_rates = [float(row[2]["redrob_signals"].get("recruiter_response_rate", 0.0) or 0.0) for row in rows]
    notices = [float(row[2]["redrob_signals"].get("notice_period_days", 0) or 0) for row in rows]

    result = {
        "variant": name,
        "rows": len(rows),
        "avg_raw_score": round(avg([row[0] for row in rows]), 2),
        "avg_top10_raw_score": round(avg([row[0] for row in top10]), 2),
        "avg_career_score": round(avg([float(row[3].get("career", 0.0)) for row in rows]), 2),
        "avg_best_role_score": round(avg([float(row[3].get("best_role_score", 0.0)) for row in rows]), 2),
        "avg_behavior_score": round(avg([float(row[3].get("behavior", 0.0)) for row in rows]), 2),
        "avg_availability_quality": round(avg([float(row[3].get("availability_quality", 0.0)) for row in rows]), 3),
        "proxy_ndcg10": round(ndcg_proxy(rows, 10), 4),
        "proxy_ndcg50": round(ndcg_proxy(rows, 50), 4),
        "proxy_p5plus_at10": round(sum(1 for row in top10 if int(row[3].get("pseudo_relevance", 0)) >= 5) / 10.0, 3),
        "proxy_p4plus_at50": round(sum(1 for row in top50 if int(row[3].get("pseudo_relevance", 0)) >= 4) / 50.0, 3),
        "proxy_p3plus_at100": round(sum(1 for row in rows if int(row[3].get("pseudo_relevance", 0)) >= 3) / max(1, len(rows)), 3),
        "ideal_evidence_count": sum(1 for row in rows if int(row[3].get("ideal_count", 0)) > 0),
        "strong_evidence_count": sum(1 for row in rows if int(row[3].get("strong_count", 0)) > 0),
        "adjacent_evidence_count": sum(1 for row in rows if int(row[3].get("adjacent_count", 0)) > 0),
        "proxy_honeypot_flags": sum(1 for row in rows if row[3].get("impossible") or float(row[3].get("consistency_penalty", 0.0)) >= 180.0),
        "target_location_count": sum(1 for row in rows if normalize_text(str(row[2]["profile"].get("location", ""))) in TARGET_LOCATIONS),
        "india_count": sum(1 for row in rows if normalize_text(str(row[2]["profile"].get("country", ""))) == "india"),
        "outside_india_no_relocate_count": sum(1 for row in rows if outside_india_no_relocate(row)),
        "open_to_work_count": sum(1 for row in rows if row[2]["redrob_signals"].get("open_to_work_flag")),
        "low_response_lt_0_25_count": sum(1 for value in response_rates if value < 0.25),
        "inactive_gt_90d_count": sum(1 for row in rows if days_inactive(row) > 90),
        "avg_response_rate": round(avg(response_rates), 3),
        "avg_notice_days": round(avg(notices), 1),
        "top10_ids": " ".join(row[1] for row in top10),
    }
    if final_ids is not None:
        result["overlap_with_final_top100"] = len(ids & final_ids)
    if final_top10_ids is not None:
        result["top10_overlap_with_final_top10"] = len({row[1] for row in top10} & final_top10_ids)
    return result


def write_comparison(ranked: Mapping[str, Sequence[Tuple[float, str, Candidate, Dict[str, Any]]]], out_path: Path) -> None:
    final_rows = ranked.get("final", [])
    final_ids = {row[1] for row in final_rows}
    final_top10_ids = {row[1] for row in final_rows[:10]}
    rows = [summarize_variant(name, ranked[name], final_ids, final_top10_ids) for name in ranked]
    fieldnames = [
        "variant", "rows", "avg_raw_score", "avg_top10_raw_score", "avg_career_score",
        "avg_best_role_score", "avg_behavior_score", "avg_availability_quality",
        "proxy_ndcg10", "proxy_ndcg50", "proxy_p5plus_at10", "proxy_p4plus_at50",
        "proxy_p3plus_at100", "ideal_evidence_count", "strong_evidence_count",
        "adjacent_evidence_count", "proxy_honeypot_flags", "target_location_count",
        "india_count", "outside_india_no_relocate_count", "open_to_work_count",
        "low_response_lt_0_25_count", "inactive_gt_90d_count", "avg_response_rate",
        "avg_notice_days", "overlap_with_final_top100", "top10_overlap_with_final_top10", "top10_ids",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_top_audit(rows: Sequence[Tuple[float, str, Candidate, Dict[str, Any]]], out_path: Path, limit: int = 25) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "rank", "candidate_id", "raw_score", "current_title", "company", "years", "location",
            "best_role_score", "career_score", "pseudo_relevance", "labels", "response_rate",
            "notice_days", "open_to_work", "consistency_reasons",
        ])
        for rank, (score, cid, candidate, features) in enumerate(rows[:limit], start=1):
            profile = candidate["profile"]
            signals = candidate["redrob_signals"]
            writer.writerow([
                rank, cid, f"{score:.3f}", profile.get("current_title", ""), profile.get("current_company", ""),
                profile.get("years_of_experience", ""), profile.get("location", ""),
                f"{float(features.get('best_role_score', 0.0)):.1f}", f"{float(features.get('career', 0.0)):.1f}",
                features.get("pseudo_relevance", 0), "; ".join(features.get("labels", [])[:4]),
                signals.get("recruiter_response_rate", ""), signals.get("notice_period_days", ""),
                signals.get("open_to_work_flag", ""), "; ".join(features.get("consistency_reasons", [])),
            ])


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank Redrob candidates for the Senior AI Engineer JD.")
    parser.add_argument("--candidates", required=True, type=Path, help="Path to candidates.jsonl or candidates.jsonl.gz")
    parser.add_argument("--out", type=Path, help="Output CSV path for one variant")
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="final", help="Variant to generate when --generate-all is not used")
    parser.add_argument("--limit", type=int, default=100, help="Rows to write; competition requires 100")
    parser.add_argument("--generate-all", action="store_true", help="Generate five outputs and comparison_report.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"), help="Directory for --generate-all outputs")
    args = parser.parse_args()

    if args.limit <= 0:
        raise SystemExit("--limit must be positive")
    if not args.candidates.exists():
        raise SystemExit(f"Candidate file not found: {args.candidates}")

    start = time.time()
    selected_variants = VARIANTS if args.generate_all else {args.variant: VARIANTS[args.variant]}
    ranked = rank_candidates(args.candidates, selected_variants, args.limit)

    if args.generate_all:
        for name, variant in selected_variants.items():
            write_submission(ranked[name], args.out_dir / variant.filename)
        write_comparison(ranked, args.out_dir / "comparison_report.csv")
        write_top_audit(ranked["final"], args.out_dir / "top25_final_audit.csv")
        elapsed = time.time() - start
        print(f"Generated {len(selected_variants)} submissions in {elapsed:.2f}s under {args.out_dir}")
        for name, variant in selected_variants.items():
            print(f"- {name}: {args.out_dir / variant.filename}")
        print(f"- comparison: {args.out_dir / 'comparison_report.csv'}")
    else:
        if args.out is None:
            raise SystemExit("--out is required unless --generate-all is used")
        write_submission(ranked[args.variant], args.out)
        elapsed = time.time() - start
        print(f"Wrote {len(ranked[args.variant])} ranked candidates to {args.out} using variant '{args.variant}' in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
