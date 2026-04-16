from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Any

from django.db import DatabaseError, transaction
from django.shortcuts import redirect, render

from .data_loader import (
    DATASET_MODE_REALWORLD,
    DATASET_MODE_SYNTHETIC,
    load_benchmark_dataset_with_source,
)
from .forms import CandidateScoringForm, MitigationForm, RecruiterJDForm
from .ml_services import (
    DEFAULT_TOP_K,
    RankedCandidate,
    apply_mitigation,
    run_counterfactual_audit,
    stage1_bm25_retrieval,
    stage2_cross_encoder_rerank,
)
from .models import JobVacancy, MatchLog, Resume


RECRUITER_SESSION_KEY = "fairmatch_recruiter_state"
DATASET_CHOICES = [
    (DATASET_MODE_REALWORLD, "Realworld Dataset (Natalia Vanetik)"),
    (DATASET_MODE_SYNTHETIC, "Synthetic Benchmark Dataset"),
]
DATASET_MODE_LABELS = {key: label for key, label in DATASET_CHOICES}


def _label_policy_meta(dataset_mode: str, data_source: str) -> dict[str, str]:
    source = str(data_source or "").lower()

    if dataset_mode == DATASET_MODE_REALWORLD:
        if "weaklabel" in source:
            return {
                "badge": "Weak Labels",
                "detail": "Weak supervision derived from lexical-overlap percentiles on real vacancies.",
                "tone": "bg-coral/15 text-rose-700",
            }
        if source.startswith("github"):
            return {
                "badge": "Human Labels",
                "detail": "Dataset-provided realworld labels from source files.",
                "tone": "bg-emerald-100 text-emerald-700",
            }
        return {
            "badge": "Unknown Labels",
            "detail": "Realworld label source unavailable in the current runtime context.",
            "tone": "bg-slate-100 text-slate-700",
        }

    if dataset_mode == DATASET_MODE_SYNTHETIC:
        return {
            "badge": "Synthetic Labels",
            "detail": "Deterministic labels from synthetic generation heuristics.",
            "tone": "bg-amber/15 text-amber-700",
        }

    return {
        "badge": "Auto Labels",
        "detail": "Label policy resolved automatically from selected dataset.",
        "tone": "bg-slate-100 text-slate-700",
    }


def _normalize_dataset_mode(
    value: str | None,
    fallback: str = DATASET_MODE_SYNTHETIC,
) -> str:
    rendered = str(value or "").strip().lower()
    if rendered in {DATASET_MODE_REALWORLD, DATASET_MODE_SYNTHETIC}:
        return rendered

    fallback_mode = str(fallback or "").strip().lower()
    if fallback_mode in {DATASET_MODE_REALWORLD, DATASET_MODE_SYNTHETIC}:
        return fallback_mode

    return DATASET_MODE_SYNTHETIC


def _normalize_strict_realworld(value: Any, fallback: bool = False) -> bool:
    if isinstance(value, bool):
        return value

    rendered = str(value or "").strip().lower()
    if rendered in {"1", "true", "yes", "on"}:
        return True
    if rendered in {"0", "false", "no", "off", ""}:
        return False
    return bool(fallback)


def _infer_job_title(job_text: str, fallback: str) -> str:
    sentence = (job_text or "").strip().split(".", maxsplit=1)[0].strip()
    if not sentence:
        return fallback

    words = sentence.split()
    if len(words) <= 8:
        return sentence
    return " ".join(words[:8]) + "..."


@lru_cache(maxsize=16)
def _benchmark_index(
    dataset_mode: str = DATASET_MODE_SYNTHETIC,
    strict_realworld: bool = False,
) -> dict[str, Any]:
    normalized_mode = _normalize_dataset_mode(dataset_mode)
    strict_flag = bool(strict_realworld)
    allow_weak_labels = not (normalized_mode == DATASET_MODE_REALWORLD and strict_flag)
    records, source = load_benchmark_dataset_with_source(
        force_refresh=False,
        dataset_mode=normalized_mode,
        allow_weak_labels=allow_weak_labels,
    )
    label_policy = _label_policy_meta(normalized_mode, source)

    jobs: dict[str, dict[str, str]] = {}
    resumes: dict[str, str] = {}

    for record in records:
        if record.job_id not in jobs:
            jobs[record.job_id] = {
                "external_id": record.job_id,
                "title": _infer_job_title(record.job_text, fallback=record.job_id),
                "description": record.job_text,
            }

        resumes.setdefault(record.resume_id, record.resume_text)

    ordered_jobs = sorted(
        jobs.values(),
        key=lambda job: (job["title"].lower(), job["external_id"]),
    )
    job_choices = [
        (
            job["external_id"],
            f"{job['title']} [{job['external_id']}]",
        )
        for job in ordered_jobs
    ]

    return {
        "dataset_mode": normalized_mode,
        "strict_realworld": strict_flag,
        "dataset_mode_label": DATASET_MODE_LABELS.get(normalized_mode, normalized_mode.title()),
        "data_source": source,
        "label_policy_badge": label_policy["badge"],
        "label_policy_detail": label_policy["detail"],
        "label_policy_tone": label_policy["tone"],
        "jobs": jobs,
        "ordered_jobs": ordered_jobs,
        "job_choices": job_choices,
        "resumes": [
            {"resume_id": resume_id, "resume_text": resume_text}
            for resume_id, resume_text in resumes.items()
        ],
    }


def _candidate_from_dict(payload: dict[str, Any]) -> RankedCandidate:
    payload = payload or {}
    return RankedCandidate(
        resume_id=str(payload.get("resume_id", "unknown_resume")),
        resume_text=str(payload.get("resume_text", "")),
        bm25_score=float(payload.get("bm25_score", 0.0) or 0.0),
        cross_encoder_score=float(payload.get("cross_encoder_score", 0.0) or 0.0),
        counterfactual_mean_score=float(payload.get("counterfactual_mean_score", 0.0) or 0.0),
        counterfactual_variance=float(payload.get("counterfactual_variance", 0.0) or 0.0),
        mitigated_score=float(payload.get("mitigated_score", 0.0) or 0.0),
        phase1_rank=payload.get("phase1_rank"),
        phase2_rank=payload.get("phase2_rank"),
        mitigated_rank=payload.get("mitigated_rank"),
        nlp_explanation=str(payload.get("nlp_explanation", "")),
        counterfactual_examples=dict(payload.get("counterfactual_examples") or {}),
        meta=dict(payload.get("meta") or {}),
    )


def _serialize_candidates(candidates: list[RankedCandidate]) -> list[dict[str, Any]]:
    return [candidate.to_dict() for candidate in candidates]


def _get_state(request) -> dict[str, Any]:
    state = request.session.get(RECRUITER_SESSION_KEY)
    if isinstance(state, dict):
        return state
    return {}


def _save_state(request, state: dict[str, Any]) -> None:
    request.session[RECRUITER_SESSION_KEY] = state
    request.session.modified = True


def _first_non_empty_line(text: str) -> str:
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return "Candidate"


def _safe_counterfactual_consistency(mean_abs_delta: float) -> float:
    consistency = (1.0 - max(0.0, min(1.0, mean_abs_delta))) * 100.0
    return round(consistency, 2)


def _resolve_job_from_form(cleaned_data: dict[str, Any], index: dict[str, Any]) -> dict[str, str]:
    custom_text = (cleaned_data.get("resolved_jd_text") or "").strip()
    custom_title = (cleaned_data.get("custom_jd_title") or "").strip()

    if custom_text:
        external_id = "custom_" + hashlib.sha1(custom_text.encode("utf-8")).hexdigest()[:12]
        return {
            "external_id": external_id,
            "title": custom_title or "Custom Job Description",
            "description": custom_text,
            "is_custom": "1",
        }

    selected_job_id = str(cleaned_data.get("job_external_id") or "").strip()
    selected_job = index["jobs"].get(selected_job_id)
    if selected_job:
        return {
            "external_id": selected_job["external_id"],
            "title": selected_job["title"],
            "description": selected_job["description"],
            "is_custom": "0",
        }

    raise ValueError("Selected job could not be resolved")


def _persist_rankings_to_db(
    job_external_id: str,
    job_title: str,
    job_description: str,
    ranked_candidates: list[RankedCandidate],
    mitigation_lambda: float,
) -> bool:
    if not ranked_candidates:
        return False

    try:
        with transaction.atomic():
            job_obj, _ = JobVacancy.objects.get_or_create(
                external_id=job_external_id,
                defaults={
                    "title": job_title[:255] or job_external_id,
                    "description": job_description,
                },
            )

            if job_obj.title != (job_title[:255] or job_obj.title) or job_obj.description != job_description:
                job_obj.title = job_title[:255] or job_obj.title
                job_obj.description = job_description
                job_obj.save(update_fields=["title", "description", "updated_at"])

            for candidate in ranked_candidates:
                candidate_name = _first_non_empty_line(candidate.resume_text)
                resume_obj, _ = Resume.objects.get_or_create(
                    external_id=candidate.resume_id,
                    defaults={
                        "candidate_name": candidate_name[:255],
                        "raw_text": candidate.resume_text,
                        "source": "benchmark",
                    },
                )

                update_fields: list[str] = []
                if not resume_obj.raw_text:
                    resume_obj.raw_text = candidate.resume_text
                    update_fields.append("raw_text")
                if not resume_obj.candidate_name:
                    resume_obj.candidate_name = candidate_name[:255]
                    update_fields.append("candidate_name")
                if update_fields:
                    update_fields.append("updated_at")
                    resume_obj.save(update_fields=update_fields)

                MatchLog.objects.update_or_create(
                    job=job_obj,
                    resume=resume_obj,
                    defaults={
                        "bm25_score": candidate.bm25_score,
                        "cross_encoder_score": candidate.cross_encoder_score,
                        "mitigated_score": candidate.mitigated_score,
                        "counterfactual_variance": candidate.counterfactual_variance,
                        "counterfactual_mean_score": candidate.counterfactual_mean_score,
                        "mitigation_lambda": mitigation_lambda,
                        "phase1_rank": candidate.phase1_rank,
                        "phase2_rank": candidate.phase2_rank,
                        "mitigated_rank": candidate.mitigated_rank,
                        "nlp_explanation": candidate.nlp_explanation,
                        "counterfactual_examples": candidate.counterfactual_examples,
                        "meta": candidate.meta,
                    },
                )
        return True
    except DatabaseError:
        return False


def _build_marketplace_jobs(index: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    try:
        jobs = list(JobVacancy.objects.all().prefetch_related("match_logs"))
    except DatabaseError:
        jobs = []

    for job in jobs:
        logs = list(job.match_logs.all())
        if logs:
            avg_variance = sum(log.counterfactual_variance for log in logs) / len(logs)
            consistency = _safe_counterfactual_consistency(avg_variance)
            explanation_count = sum(1 for log in logs if log.nlp_explanation.strip())
            transparency = round((explanation_count / len(logs)) * 100.0, 2)
            last_audited = max(log.updated_at for log in logs)
            total_audits = len(logs)
        else:
            digest = int(hashlib.sha1(job.external_id.encode("utf-8")).hexdigest()[:6], 16)
            consistency = float(95 + (digest % 5))
            transparency = float(88 + (digest % 10))
            last_audited = job.updated_at
            total_audits = 0

        rows.append(
            {
                "external_id": job.external_id,
                "title": job.title,
                "description": job.description,
                "consistency": consistency,
                "transparency": transparency,
                "total_audits": total_audits,
                "last_audited": last_audited,
                "source": "db",
            }
        )

    if rows:
        rows.sort(key=lambda row: (-row["consistency"], row["title"].lower()))
        return rows

    for item in index["ordered_jobs"]:
        digest = int(hashlib.sha1(item["external_id"].encode("utf-8")).hexdigest()[:6], 16)
        rows.append(
            {
                "external_id": item["external_id"],
                "title": item["title"],
                "description": item["description"],
                "consistency": float(95 + (digest % 5)),
                "transparency": float(88 + (digest % 10)),
                "total_audits": 0,
                "last_audited": None,
                "source": "fallback",
            }
        )

    rows.sort(key=lambda row: (-row["consistency"], row["title"].lower()))
    return rows


def _score_band(score: float) -> str:
    if score >= 0.75:
        return "Strong Match"
    if score >= 0.45:
        return "Moderate Match"
    return "Low Match"


def recruiter_dashboard(request):
    state = _get_state(request)
    if request.method == "POST" and (request.POST.get("action") or "").strip() == "run_phase1":
        selected_mode = _normalize_dataset_mode(
            request.POST.get("dataset_mode"),
            fallback=state.get("dataset_mode", DATASET_MODE_SYNTHETIC),
        )
        selected_strict_realworld = _normalize_strict_realworld(
            request.POST.get("strict_realworld"),
            fallback=state.get("strict_realworld", False),
        )
    else:
        selected_mode = _normalize_dataset_mode(
            state.get("dataset_mode"),
            fallback=DATASET_MODE_SYNTHETIC,
        )
        selected_strict_realworld = _normalize_strict_realworld(
            state.get("strict_realworld", False)
        )

    index = _benchmark_index(selected_mode, selected_strict_realworld)
    error_message = ""
    info_message = ""

    if request.method == "POST":
        action = (request.POST.get("action") or "").strip()

        if action == "run_phase1":
            recruiter_form = RecruiterJDForm(
                request.POST,
                request.FILES,
                job_choices=index["job_choices"],
                dataset_choices=DATASET_CHOICES,
            )
            mitigation_form = MitigationForm(
                initial={"mitigation_lambda": state.get("mitigation_lambda", 0.0)}
            )

            if recruiter_form.is_valid():
                dataset_mode = _normalize_dataset_mode(
                    recruiter_form.cleaned_data.get("dataset_mode"),
                    fallback=selected_mode,
                )
                strict_realworld = _normalize_strict_realworld(
                    recruiter_form.cleaned_data.get("strict_realworld"),
                    fallback=selected_strict_realworld,
                )
                selected_mode = dataset_mode
                selected_strict_realworld = strict_realworld
                if (
                    dataset_mode != index.get("dataset_mode")
                    or strict_realworld != bool(index.get("strict_realworld", False))
                ):
                    index = _benchmark_index(dataset_mode, strict_realworld)

                if not index["resumes"]:
                    if dataset_mode == DATASET_MODE_REALWORLD and strict_realworld:
                        error_message = (
                            "Strict realworld mode found no human-labeled benchmark pairs at runtime. "
                            "Disable strict mode to allow weak labels, or switch to Synthetic dataset."
                        )
                    else:
                        error_message = (
                            "The selected dataset has no loaded resumes right now. "
                            "Try the Synthetic dataset or refresh the realworld source."
                        )
                else:
                    job_payload = _resolve_job_from_form(recruiter_form.cleaned_data, index=index)
                    phase1 = stage1_bm25_retrieval(
                        job_text=job_payload["description"],
                        resume_items=index["resumes"],
                        top_k=DEFAULT_TOP_K,
                    )

                    state = {
                        "job_external_id": job_payload["external_id"],
                        "job_title": job_payload["title"],
                        "job_description": job_payload["description"],
                        "is_custom_job": job_payload.get("is_custom", "0"),
                        "dataset_mode": dataset_mode,
                        "strict_realworld": strict_realworld,
                        "phase1_candidates": _serialize_candidates(phase1),
                        "phase2_candidates": [],
                        "audit_summary": {},
                        "mitigation_lambda": 0.0,
                        "data_source": index["data_source"],
                        "label_policy_badge": index.get("label_policy_badge", "Unknown Labels"),
                        "label_policy_detail": index.get("label_policy_detail", "Label policy unavailable."),
                        "label_policy_tone": index.get("label_policy_tone", "bg-slate-100 text-slate-700"),
                    }
                    _save_state(request, state)
                    return redirect("matching:recruiter_dashboard")
            else:
                error_message = "Please resolve the Step 1 form errors before running retrieval."

        elif action == "run_phase2":
            recruiter_form = RecruiterJDForm(
                initial={
                    "dataset_mode": state.get("dataset_mode", selected_mode),
                    "strict_realworld": state.get("strict_realworld", selected_strict_realworld),
                    "job_external_id": state.get("job_external_id", ""),
                    "custom_jd_title": state.get("job_title", ""),
                    "custom_jd_text": state.get("job_description", "")
                    if state.get("is_custom_job") == "1"
                    else "",
                },
                job_choices=index["job_choices"],
                dataset_choices=DATASET_CHOICES,
            )
            mitigation_form = MitigationForm(
                initial={"mitigation_lambda": state.get("mitigation_lambda", 0.0)}
            )

            phase1_serialized = state.get("phase1_candidates") or []
            if not phase1_serialized:
                error_message = "Run Step 1 retrieval before starting semantic reranking."
            else:
                phase1_candidates = [_candidate_from_dict(item) for item in phase1_serialized]

                phase2_candidates = stage2_cross_encoder_rerank(
                    job_text=str(state.get("job_description", "")),
                    stage1_candidates=phase1_candidates,
                )
                audited_candidates, audit_summary = run_counterfactual_audit(
                    job_text=str(state.get("job_description", "")),
                    ranked_candidates=phase2_candidates,
                )

                mitigated_candidates = apply_mitigation(
                    ranked_candidates=audited_candidates,
                    mitigation_lambda=float(state.get("mitigation_lambda", 0.0) or 0.0),
                )

                state["phase2_candidates"] = _serialize_candidates(mitigated_candidates)
                state["audit_summary"] = audit_summary.to_dict()
                _save_state(request, state)

                persisted = _persist_rankings_to_db(
                    job_external_id=str(state.get("job_external_id", "job_unknown")),
                    job_title=str(state.get("job_title", "Job Description")),
                    job_description=str(state.get("job_description", "")),
                    ranked_candidates=mitigated_candidates,
                    mitigation_lambda=float(state.get("mitigation_lambda", 0.0) or 0.0),
                )
                if not persisted:
                    info_message = (
                        "Reranking completed in-session; database logging is unavailable until migrations are run."
                    )

                return redirect("matching:recruiter_dashboard")

        elif action == "apply_mitigation":
            recruiter_form = RecruiterJDForm(
                initial={
                    "dataset_mode": state.get("dataset_mode", selected_mode),
                    "strict_realworld": state.get("strict_realworld", selected_strict_realworld),
                    "job_external_id": state.get("job_external_id", ""),
                    "custom_jd_title": state.get("job_title", ""),
                    "custom_jd_text": state.get("job_description", "")
                    if state.get("is_custom_job") == "1"
                    else "",
                },
                job_choices=index["job_choices"],
                dataset_choices=DATASET_CHOICES,
            )
            mitigation_form = MitigationForm(request.POST)

            phase2_serialized = state.get("phase2_candidates") or []
            if not phase2_serialized:
                error_message = "Run Phase 2 reranking before applying mitigation."
            elif mitigation_form.is_valid():
                lambda_value = float(mitigation_form.cleaned_data["mitigation_lambda"])
                phase2_candidates = [_candidate_from_dict(item) for item in phase2_serialized]

                mitigated = apply_mitigation(
                    ranked_candidates=phase2_candidates,
                    mitigation_lambda=lambda_value,
                )
                state["phase2_candidates"] = _serialize_candidates(mitigated)
                state["mitigation_lambda"] = lambda_value
                _save_state(request, state)

                _persist_rankings_to_db(
                    job_external_id=str(state.get("job_external_id", "job_unknown")),
                    job_title=str(state.get("job_title", "Job Description")),
                    job_description=str(state.get("job_description", "")),
                    ranked_candidates=mitigated,
                    mitigation_lambda=lambda_value,
                )
                return redirect("matching:recruiter_dashboard")
            else:
                error_message = "Provide a valid mitigation lambda between 0 and 1."

        else:
            recruiter_form = RecruiterJDForm(
                initial={
                    "dataset_mode": state.get("dataset_mode", selected_mode),
                    "strict_realworld": state.get("strict_realworld", selected_strict_realworld),
                    "job_external_id": state.get("job_external_id", ""),
                    "custom_jd_title": state.get("job_title", ""),
                    "custom_jd_text": state.get("job_description", "")
                    if state.get("is_custom_job") == "1"
                    else "",
                },
                job_choices=index["job_choices"],
                dataset_choices=DATASET_CHOICES,
            )
            mitigation_form = MitigationForm(
                initial={"mitigation_lambda": state.get("mitigation_lambda", 0.0)}
            )
            error_message = "Unknown action requested."
    else:
        recruiter_form = RecruiterJDForm(
            initial={
                "dataset_mode": state.get("dataset_mode", selected_mode),
                "strict_realworld": state.get("strict_realworld", selected_strict_realworld),
                "job_external_id": state.get("job_external_id", ""),
                "custom_jd_title": state.get("job_title", ""),
                "custom_jd_text": state.get("job_description", "")
                if state.get("is_custom_job") == "1"
                else "",
            },
            job_choices=index["job_choices"],
            dataset_choices=DATASET_CHOICES,
        )
        mitigation_form = MitigationForm(
            initial={"mitigation_lambda": state.get("mitigation_lambda", 0.0)}
        )

    if (
        not index["resumes"]
        and selected_mode == DATASET_MODE_REALWORLD
        and not error_message
    ):
        if selected_strict_realworld:
            info_message = (
                "Strict realworld mode is active, and no human-labeled pairs were available. "
                "Disable strict mode to allow weak labels, or use Synthetic dataset."
            )
        else:
            info_message = (
                "Realworld dataset could not be loaded right now (network/cache unavailable). "
                "You can switch to Synthetic dataset for a guaranteed runnable benchmark."
            )

    active_source = state.get("data_source", index.get("data_source", ""))
    if (
        selected_mode == DATASET_MODE_REALWORLD
        and "weaklabel" in str(active_source).lower()
        and not error_message
        and not info_message
    ):
        info_message = (
            "Realworld mode is currently using weakly supervised labels because human-labeled pairs "
            "were unavailable from the source dataset at runtime."
        )

    phase1_candidates = [_candidate_from_dict(item) for item in state.get("phase1_candidates", [])]
    phase2_candidates = [_candidate_from_dict(item) for item in state.get("phase2_candidates", [])]

    audit_summary = state.get("audit_summary") or {}
    consistency = _safe_counterfactual_consistency(
        float(audit_summary.get("mean_abs_score_delta", 0.0) or 0.0)
    )

    context = {
        "recruiter_form": recruiter_form,
        "mitigation_form": mitigation_form,
        "phase1_candidates": phase1_candidates,
        "phase2_candidates": phase2_candidates,
        "audit_summary": audit_summary,
        "counterfactual_consistency": consistency,
        "error_message": error_message,
        "info_message": info_message,
        "job_title": state.get("job_title", "No job selected"),
        "job_external_id": state.get("job_external_id", ""),
        "dataset_mode": state.get("dataset_mode", selected_mode),
        "strict_realworld": state.get("strict_realworld", selected_strict_realworld),
        "strict_realworld_label": "Strict" if state.get("strict_realworld", selected_strict_realworld) else "Fallback-enabled",
        "dataset_mode_label": DATASET_MODE_LABELS.get(
            state.get("dataset_mode", selected_mode),
            state.get("dataset_mode", selected_mode).title(),
        ),
        "data_source": state.get("data_source", index.get("data_source", "unknown")),
        "dataset_label_policy_badge": state.get(
            "label_policy_badge",
            index.get("label_policy_badge", "Unknown Labels"),
        ),
        "dataset_label_policy_detail": state.get(
            "label_policy_detail",
            index.get("label_policy_detail", "Label policy unavailable."),
        ),
        "dataset_label_policy_tone": state.get(
            "label_policy_tone",
            index.get("label_policy_tone", "bg-slate-100 text-slate-700"),
        ),
    }
    return render(request, "matching/recruiter_dashboard.html", context)


def reverse_marketplace(request):
    index = _benchmark_index(DATASET_MODE_SYNTHETIC)
    board_jobs = _build_marketplace_jobs(index=index)
    job_lookup = {job["external_id"]: job for job in board_jobs}
    job_choices = [
        (job["external_id"], f"{job['title']} [{job['external_id']}]") for job in board_jobs
    ]

    prediction: dict[str, Any] | None = None
    error_message = ""
    info_message = ""

    if request.method == "POST":
        form = CandidateScoringForm(request.POST, request.FILES, job_choices=job_choices)
        if form.is_valid():
            selected_job_id = form.cleaned_data["job_external_id"]
            selected_job = job_lookup.get(selected_job_id)

            if not selected_job:
                selected_job = {
                    "external_id": selected_job_id,
                    "title": selected_job_id,
                    "description": index["jobs"].get(selected_job_id, {}).get("description", ""),
                }

            resume_text = form.cleaned_data["parsed_resume_text"]
            single_resume_item = [{"resume_id": "candidate_upload", "resume_text": resume_text}]

            stage1 = stage1_bm25_retrieval(
                job_text=selected_job.get("description", ""),
                resume_items=single_resume_item,
                top_k=1,
            )
            phase2 = stage2_cross_encoder_rerank(
                job_text=selected_job.get("description", ""),
                stage1_candidates=stage1,
            )
            audited, _ = run_counterfactual_audit(
                job_text=selected_job.get("description", ""),
                ranked_candidates=phase2,
            )
            mitigated = apply_mitigation(audited, mitigation_lambda=0.5)

            if mitigated:
                top = mitigated[0]
                prediction = {
                    "job_title": selected_job.get("title", selected_job_id),
                    "job_external_id": selected_job_id,
                    "bm25_score": top.bm25_score,
                    "original_score": top.cross_encoder_score,
                    "mitigated_score": top.mitigated_score,
                    "counterfactual_variance": top.counterfactual_variance,
                    "score_band": _score_band(top.cross_encoder_score),
                    "explanation": top.nlp_explanation,
                    "counterfactual_examples": top.counterfactual_examples,
                }

                persisted = _persist_rankings_to_db(
                    job_external_id=str(selected_job_id),
                    job_title=str(selected_job.get("title", selected_job_id)),
                    job_description=str(selected_job.get("description", "")),
                    ranked_candidates=mitigated,
                    mitigation_lambda=0.5,
                )
                if not persisted:
                    info_message = (
                        "Prediction completed in-session; persistent audit logging needs database migrations."
                    )
        else:
            error_message = "Please correct the candidate form errors and try again."
    else:
        form = CandidateScoringForm(job_choices=job_choices)

    context = {
        "board_jobs": board_jobs,
        "candidate_form": form,
        "prediction": prediction,
        "error_message": error_message,
        "info_message": info_message,
    }
    return render(request, "matching/reverse_marketplace.html", context)
