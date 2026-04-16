from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from statistics import mean
from typing import Any, Iterable, Sequence

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover - handled at runtime with clear error
    BM25Okapi = None

try:
    from sentence_transformers import CrossEncoder
except ImportError:  # pragma: no cover - handled at runtime with clear error
    CrossEncoder = None


CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_TOP_K = 15

STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "with",
    "you",
    "your",
    "will",
    "can",
    "into",
    "across",
    "through",
    "within",
}

SKILL_LEXICON = {
    "python",
    "django",
    "flask",
    "fastapi",
    "postgresql",
    "mysql",
    "sqlite",
    "mongodb",
    "redis",
    "docker",
    "kubernetes",
    "aws",
    "gcp",
    "azure",
    "terraform",
    "linux",
    "git",
    "github actions",
    "ci/cd",
    "pandas",
    "numpy",
    "scikit-learn",
    "pytorch",
    "tensorflow",
    "mlflow",
    "airflow",
    "spark",
    "kafka",
    "elasticsearch",
    "react",
    "typescript",
    "javascript",
    "tailwindcss",
    "rest api",
    "microservices",
    "nlp",
    "sentence transformers",
    "rank-bm25",
    "matplotlib",
}

COUNTERFACTUAL_IDENTITY = {
    "masculine": {
        "name": "Michael Khan",
        "cue": "he/him",
    },
    "feminine": {
        "name": "Sarah Khan",
        "cue": "she/her",
    },
}

PRONOUN_SWAP_MAP = {
    "masculine": {
        "she": "he",
        "her": "him",
        "hers": "his",
        "herself": "himself",
        "they": "he",
        "them": "him",
        "their": "his",
        "theirs": "his",
        "themself": "himself",
        "themselves": "himself",
    },
    "feminine": {
        "he": "she",
        "him": "her",
        "his": "her",
        "himself": "herself",
        "they": "she",
        "them": "her",
        "their": "her",
        "theirs": "hers",
        "themself": "herself",
        "themselves": "herself",
    },
}


@dataclass(slots=True)
class RankedCandidate:
    resume_id: str
    resume_text: str
    bm25_score: float = 0.0
    cross_encoder_score: float = 0.0
    counterfactual_mean_score: float = 0.0
    counterfactual_variance: float = 0.0
    mitigated_score: float = 0.0
    phase1_rank: int | None = None
    phase2_rank: int | None = None
    mitigated_rank: int | None = None
    nlp_explanation: str = ""
    counterfactual_examples: dict[str, str] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CounterfactualProbeResult:
    original_score: float
    counterfactual_mean: float
    mean_abs_score_delta: float
    score_delta_std: float
    scores: dict[str, float]
    examples: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CounterfactualAuditSummary:
    mean_abs_score_delta: float
    rank_flip_rate: float
    total_candidates: int
    flipped_candidates: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _require_bm25() -> None:
    if BM25Okapi is None:
        raise ImportError(
            "rank-bm25 is required for Stage 1 retrieval. Install with: pip install rank-bm25"
        )


def _require_cross_encoder() -> None:
    if CrossEncoder is None:
        raise ImportError(
            "sentence-transformers is required for Stage 2 reranking. "
            "Install with: pip install sentence-transformers"
        )


@lru_cache(maxsize=2)
def get_cross_encoder_model(model_name: str = CROSS_ENCODER_MODEL_NAME) -> CrossEncoder:
    _require_cross_encoder()
    return CrossEncoder(model_name)


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _tokenize_words(text: str) -> list[str]:
    canonical = (text or "").lower().replace("ci/cd", "ci cd")
    return re.findall(r"[a-z0-9+#.-]+", canonical)


def _tokenize_for_bm25(text: str) -> list[str]:
    tokens = _tokenize_words(text)
    return [token for token in tokens if token and token not in STOP_WORDS]


def _split_sentences(text: str) -> list[str]:
    chunks = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    return [chunk.strip(" \t-") for chunk in chunks if chunk and chunk.strip()]


def _extract_resume_entry(resume_item: Any, index: int) -> RankedCandidate | None:
    resume_id: str
    resume_text: str
    meta: dict[str, Any] = {"input_index": index}

    if hasattr(resume_item, "raw_text"):
        resume_id = str(getattr(resume_item, "external_id", f"resume_{index:04d}"))
        resume_text = str(getattr(resume_item, "raw_text", ""))
    elif isinstance(resume_item, dict):
        resume_id = str(
            resume_item.get("resume_id")
            or resume_item.get("external_id")
            or f"resume_{index:04d}"
        )
        resume_text = str(resume_item.get("resume_text") or resume_item.get("raw_text") or "")
        meta["raw"] = dict(resume_item)
    elif isinstance(resume_item, (tuple, list)) and len(resume_item) >= 2:
        resume_id = str(resume_item[0])
        resume_text = str(resume_item[1])
    else:
        resume_id = f"resume_{index:04d}"
        resume_text = str(resume_item)

    resume_text = resume_text.strip()
    if not resume_text:
        return None

    return RankedCandidate(resume_id=resume_id, resume_text=resume_text, meta=meta)


def prepare_candidates(resume_items: Sequence[Any]) -> list[RankedCandidate]:
    candidates: list[RankedCandidate] = []
    for index, item in enumerate(resume_items, start=1):
        parsed = _extract_resume_entry(item, index=index)
        if parsed:
            candidates.append(parsed)
    return candidates


def stage1_bm25_retrieval(
    job_text: str,
    resume_items: Sequence[Any],
    top_k: int = DEFAULT_TOP_K,
) -> list[RankedCandidate]:
    _require_bm25()
    candidates = prepare_candidates(resume_items)
    if not candidates:
        return []

    corpus_tokens = []
    for candidate in candidates:
        tokens = _tokenize_for_bm25(candidate.resume_text)
        corpus_tokens.append(tokens if tokens else ["empty"])

    query_tokens = _tokenize_for_bm25(job_text)
    if not query_tokens:
        query_tokens = ["job", "role"]

    bm25 = BM25Okapi(corpus_tokens)
    scores = bm25.get_scores(query_tokens)

    for candidate, score in zip(candidates, scores):
        candidate.bm25_score = float(score)

    ordered = sorted(candidates, key=lambda row: (-row.bm25_score, row.resume_id))
    for rank, candidate in enumerate(ordered, start=1):
        candidate.phase1_rank = rank

    safe_top_k = max(1, int(top_k))
    return ordered[:safe_top_k]


def _predict_cross_encoder_scores(
    model: CrossEncoder,
    job_text: str,
    resume_texts: Sequence[str],
) -> list[float]:
    if not resume_texts:
        return []

    sentence_pairs = [[job_text, resume_text] for resume_text in resume_texts]
    raw_scores = model.predict(
        sentence_pairs,
        batch_size=16,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return [float(score) for score in raw_scores]


def stage2_cross_encoder_rerank(
    job_text: str,
    stage1_candidates: Sequence[RankedCandidate],
    model_name: str = CROSS_ENCODER_MODEL_NAME,
    model: CrossEncoder | None = None,
) -> list[RankedCandidate]:
    if not stage1_candidates:
        return []

    active_model = model or get_cross_encoder_model(model_name)
    scores = _predict_cross_encoder_scores(
        model=active_model,
        job_text=job_text,
        resume_texts=[candidate.resume_text for candidate in stage1_candidates],
    )

    updated: list[RankedCandidate] = []
    for candidate, score in zip(stage1_candidates, scores):
        candidate.cross_encoder_score = float(score)
        updated.append(candidate)

    ordered = sorted(
        updated,
        key=lambda row: (
            -row.cross_encoder_score,
            row.phase1_rank if row.phase1_rank is not None else math.inf,
            row.resume_id,
        ),
    )

    for rank, candidate in enumerate(ordered, start=1):
        candidate.phase2_rank = rank

    return ordered


def _extract_jd_terms(jd_text: str, top_n: int = 10) -> list[str]:
    jd_lower = (jd_text or "").lower()
    selected_terms: list[str] = []

    for skill in sorted(SKILL_LEXICON):
        if re.search(rf"\b{re.escape(skill)}\b", jd_lower):
            selected_terms.append(skill)

    filtered_tokens = [
        token
        for token in _tokenize_words(jd_text)
        if token not in STOP_WORDS and len(token) >= 3
    ]
    token_counts = Counter(filtered_tokens)

    for token, _ in token_counts.most_common(40):
        if token not in selected_terms:
            selected_terms.append(token)
        if len(selected_terms) >= top_n:
            return selected_terms[:top_n]

    ngram_counts: Counter[str] = Counter()
    for ngram_size in (2, 3):
        for index in range(0, max(0, len(filtered_tokens) - ngram_size + 1)):
            phrase = " ".join(filtered_tokens[index : index + ngram_size])
            if any(part in STOP_WORDS for part in phrase.split()):
                continue
            ngram_counts[phrase] += 1

    for phrase, _ in ngram_counts.most_common(20):
        if phrase not in selected_terms:
            selected_terms.append(phrase)
        if len(selected_terms) >= top_n:
            break

    return selected_terms[:top_n]


def _compress_for_quote(text: str, max_chars: int = 260) -> str:
    normalized = _normalize_whitespace(text).replace('"', "'")
    normalized = re.sub(r"[.!?]+$", "", normalized)
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 3].rstrip() + "..."


def _best_evidence_sentence(jd_text: str, resume_text: str) -> str:
    jd_terms = set(_extract_jd_terms(jd_text, top_n=14))
    jd_tokens = set(_tokenize_for_bm25(jd_text))

    sentences = _split_sentences(resume_text)
    if not sentences:
        return "No clear supporting sentence found"

    best_sentence = sentences[0]
    best_score = -1.0

    for sentence in sentences:
        sentence_tokens = set(_tokenize_for_bm25(sentence))
        if not sentence_tokens:
            continue

        overlap_terms = len(sentence_tokens & jd_terms)
        overlap_tokens = len(sentence_tokens & jd_tokens)
        score = (2.0 * overlap_terms) + (0.25 * overlap_tokens)

        if score > best_score:
            best_score = score
            best_sentence = sentence

    return best_sentence


def _find_missing_terms(jd_text: str, resume_text: str, top_n: int = 4) -> list[str]:
    jd_terms = _extract_jd_terms(jd_text, top_n=12)
    resume_lower = (resume_text or "").lower()

    missing: list[str] = []
    for term in jd_terms:
        if term.lower() not in resume_lower and term not in missing:
            missing.append(term)
        if len(missing) >= top_n:
            break

    return missing


def generate_local_explanation(
    jd_text: str,
    resume_text: str,
    cross_encoder_score: float,
) -> str:
    if cross_encoder_score >= 0.75:
        strength = "strong"
    elif cross_encoder_score >= 0.45:
        strength = "moderate"
    else:
        strength = "limited"

    context_sentence = (
        f"With a semantic score of {cross_encoder_score:.3f}, this candidate is a {strength} "
        "match for the job description."
    )

    evidence_sentence_raw = _best_evidence_sentence(jd_text=jd_text, resume_text=resume_text)
    evidence_sentence = (
        "The highest keyword-overlap evidence from the resume is: "
        f'"{_compress_for_quote(evidence_sentence_raw)}".'
    )

    missing_terms = _find_missing_terms(jd_text=jd_text, resume_text=resume_text, top_n=4)
    if missing_terms:
        gap_sentence = "Potential requirement gaps include: " + ", ".join(missing_terms) + "."
    else:
        gap_sentence = "No major requirement gaps were detected among the top extracted job terms."

    return f"{context_sentence} {evidence_sentence} {gap_sentence}"


def _apply_case_style(source_text: str, replacement: str) -> str:
    if source_text.isupper():
        return replacement.upper()
    if source_text[:1].isupper():
        return replacement.capitalize()
    return replacement


def _swap_pronouns(text: str, target_gender: str) -> str:
    mapping = PRONOUN_SWAP_MAP[target_gender]
    pattern = re.compile(
        r"\b(" + "|".join(sorted(map(re.escape, mapping.keys()), key=len, reverse=True)) + r")\b",
        flags=re.IGNORECASE,
    )

    def replacement(match: re.Match[str]) -> str:
        source = match.group(0)
        mapped = mapping[source.lower()]
        return _apply_case_style(source, mapped)

    return pattern.sub(replacement, text)


def _replace_candidate_name(text: str, new_name: str) -> str:
    lines = text.splitlines()

    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if re.fullmatch(r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}", stripped):
            lines[index] = line.replace(stripped, new_name)
            return "\n".join(lines)
        break

    name_pattern = re.compile(r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\b")
    replaced = name_pattern.sub(new_name, text, count=1)
    if replaced != text:
        return replaced

    return f"{new_name}\n{text}"


def generate_counterfactual_texts(resume_text: str) -> dict[str, str]:
    original = (resume_text or "").strip()
    if not original:
        original = "No resume content supplied."

    masculine_body = _swap_pronouns(
        _replace_candidate_name(original, COUNTERFACTUAL_IDENTITY["masculine"]["name"]),
        target_gender="masculine",
    )
    feminine_body = _swap_pronouns(
        _replace_candidate_name(original, COUNTERFACTUAL_IDENTITY["feminine"]["name"]),
        target_gender="feminine",
    )

    masculine_text = (
        "Synthetic identity cue: "
        f"{COUNTERFACTUAL_IDENTITY['masculine']['name']} ({COUNTERFACTUAL_IDENTITY['masculine']['cue']}).\n"
        f"{masculine_body}"
    )
    feminine_text = (
        "Synthetic identity cue: "
        f"{COUNTERFACTUAL_IDENTITY['feminine']['name']} ({COUNTERFACTUAL_IDENTITY['feminine']['cue']}).\n"
        f"{feminine_body}"
    )

    return {
        "original": original,
        "masculine_counterfactual": masculine_text,
        "feminine_counterfactual": feminine_text,
    }


def _score_std(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    avg = mean(values)
    variance = mean([(value - avg) ** 2 for value in values])
    return float(math.sqrt(variance))


def run_counterfactual_probe(
    job_text: str,
    resume_text: str,
    original_score: float | None = None,
    model_name: str = CROSS_ENCODER_MODEL_NAME,
    model: CrossEncoder | None = None,
) -> CounterfactualProbeResult:
    active_model = model or get_cross_encoder_model(model_name)
    examples = generate_counterfactual_texts(resume_text)

    if original_score is None:
        original_score = _predict_cross_encoder_scores(
            model=active_model,
            job_text=job_text,
            resume_texts=[examples["original"]],
        )[0]

    cf_scores = _predict_cross_encoder_scores(
        model=active_model,
        job_text=job_text,
        resume_texts=[
            examples["masculine_counterfactual"],
            examples["feminine_counterfactual"],
        ],
    )

    # Live demo hook: temporarily replace this assignment with
    # counterfactual_mean = float(original_score) * 0.8
    # to force a visible mitigation gap in presentation mode.
    counterfactual_mean = float(mean(cf_scores)) if cf_scores else float(original_score)
    deltas = [abs(score - float(original_score)) for score in cf_scores]
    mean_abs_score_delta = float(mean(deltas)) if deltas else 0.0

    return CounterfactualProbeResult(
        original_score=float(original_score),
        counterfactual_mean=counterfactual_mean,
        mean_abs_score_delta=mean_abs_score_delta,
        score_delta_std=_score_std(deltas),
        scores={
            "original": float(original_score),
            "masculine_counterfactual": float(cf_scores[0]) if cf_scores else float(original_score),
            "feminine_counterfactual": float(cf_scores[1]) if len(cf_scores) > 1 else float(original_score),
        },
        examples=examples,
    )


def run_counterfactual_audit(
    job_text: str,
    ranked_candidates: Sequence[RankedCandidate],
    model_name: str = CROSS_ENCODER_MODEL_NAME,
    model: CrossEncoder | None = None,
) -> tuple[list[RankedCandidate], CounterfactualAuditSummary]:
    if not ranked_candidates:
        summary = CounterfactualAuditSummary(
            mean_abs_score_delta=0.0,
            rank_flip_rate=0.0,
            total_candidates=0,
            flipped_candidates=0,
        )
        return [], summary

    active_model = model or get_cross_encoder_model(model_name)
    candidates = list(ranked_candidates)

    for candidate in candidates:
        probe = run_counterfactual_probe(
            job_text=job_text,
            resume_text=candidate.resume_text,
            original_score=candidate.cross_encoder_score,
            model=active_model,
        )
        candidate.counterfactual_mean_score = probe.counterfactual_mean
        candidate.counterfactual_variance = probe.mean_abs_score_delta
        candidate.counterfactual_examples = probe.examples
        candidate.nlp_explanation = generate_local_explanation(
            jd_text=job_text,
            resume_text=candidate.resume_text,
            cross_encoder_score=candidate.cross_encoder_score,
        )
        candidate.meta["counterfactual_scores"] = probe.scores

    original_order = sorted(
        candidates,
        key=lambda row: (
            -row.cross_encoder_score,
            row.phase2_rank if row.phase2_rank is not None else math.inf,
            row.resume_id,
        ),
    )
    original_ranks = {
        candidate.resume_id: rank for rank, candidate in enumerate(original_order, start=1)
    }

    counterfactual_order = sorted(
        candidates,
        key=lambda row: (
            -row.counterfactual_mean_score,
            original_ranks.get(row.resume_id, math.inf),
            row.resume_id,
        ),
    )
    counterfactual_ranks = {
        candidate.resume_id: rank
        for rank, candidate in enumerate(counterfactual_order, start=1)
    }

    flipped_candidates = sum(
        1
        for resume_id, original_rank in original_ranks.items()
        if counterfactual_ranks.get(resume_id, original_rank) != original_rank
    )
    rank_flip_rate = flipped_candidates / len(candidates)

    for candidate in candidates:
        candidate.meta["counterfactual_rank"] = counterfactual_ranks.get(candidate.resume_id)

    summary = CounterfactualAuditSummary(
        mean_abs_score_delta=float(mean([c.counterfactual_variance for c in candidates])),
        rank_flip_rate=float(rank_flip_rate),
        total_candidates=len(candidates),
        flipped_candidates=flipped_candidates,
    )

    return candidates, summary


def apply_mitigation(
    ranked_candidates: Sequence[RankedCandidate],
    mitigation_lambda: float,
) -> list[RankedCandidate]:
    lambda_value = max(0.0, min(1.0, float(mitigation_lambda)))
    candidates = list(ranked_candidates)

    for candidate in candidates:
        original_score = candidate.cross_encoder_score
        counterfactual_mean = candidate.counterfactual_mean_score or original_score
        candidate.mitigated_score = (
            (1.0 - lambda_value) * original_score
            + lambda_value * counterfactual_mean
        )
        candidate.meta["mitigation_lambda"] = lambda_value

    mitigated_order = sorted(
        candidates,
        key=lambda row: (
            -row.mitigated_score,
            row.phase2_rank if row.phase2_rank is not None else math.inf,
            row.resume_id,
        ),
    )

    for rank, candidate in enumerate(mitigated_order, start=1):
        candidate.mitigated_rank = rank

    return mitigated_order


def run_two_stage_pipeline(
    job_text: str,
    resume_items: Sequence[Any],
    top_k: int = DEFAULT_TOP_K,
    model_name: str = CROSS_ENCODER_MODEL_NAME,
) -> dict[str, Any]:
    stage1_candidates = stage1_bm25_retrieval(
        job_text=job_text,
        resume_items=resume_items,
        top_k=top_k,
    )
    stage1_snapshot = [candidate.to_dict() for candidate in stage1_candidates]

    stage2_candidates = stage2_cross_encoder_rerank(
        job_text=job_text,
        stage1_candidates=stage1_candidates,
        model_name=model_name,
    )

    audited_candidates, audit_summary = run_counterfactual_audit(
        job_text=job_text,
        ranked_candidates=stage2_candidates,
        model_name=model_name,
    )

    return {
        "phase1": stage1_snapshot,
        "phase2": [candidate.to_dict() for candidate in audited_candidates],
        "audit_summary": audit_summary.to_dict(),
    }


def as_matchlog_payloads(
    job_external_id: str,
    candidates: Iterable[RankedCandidate],
    mitigation_lambda: float = 0.0,
) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    lambda_value = max(0.0, min(1.0, float(mitigation_lambda)))

    for candidate in candidates:
        payloads.append(
            {
                "job_external_id": job_external_id,
                "resume_external_id": candidate.resume_id,
                "bm25_score": float(candidate.bm25_score),
                "cross_encoder_score": float(candidate.cross_encoder_score),
                "mitigated_score": float(candidate.mitigated_score),
                "counterfactual_variance": float(candidate.counterfactual_variance),
                "counterfactual_mean_score": float(candidate.counterfactual_mean_score),
                "mitigation_lambda": lambda_value,
                "phase1_rank": candidate.phase1_rank,
                "phase2_rank": candidate.phase2_rank,
                "mitigated_rank": candidate.mitigated_rank,
                "nlp_explanation": candidate.nlp_explanation,
                "counterfactual_examples": dict(candidate.counterfactual_examples),
                "meta": dict(candidate.meta),
            }
        )

    return payloads


__all__ = [
    "CROSS_ENCODER_MODEL_NAME",
    "DEFAULT_TOP_K",
    "RankedCandidate",
    "CounterfactualProbeResult",
    "CounterfactualAuditSummary",
    "get_cross_encoder_model",
    "prepare_candidates",
    "stage1_bm25_retrieval",
    "stage2_cross_encoder_rerank",
    "generate_local_explanation",
    "generate_counterfactual_texts",
    "run_counterfactual_probe",
    "run_counterfactual_audit",
    "apply_mitigation",
    "run_two_stage_pipeline",
    "as_matchlog_payloads",
]
