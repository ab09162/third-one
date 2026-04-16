from __future__ import annotations

import hashlib
import random
import textwrap
from collections import defaultdict
from dataclasses import dataclass
from math import ceil, floor, log2
from pathlib import Path
from statistics import mean

from django.core.management.base import BaseCommand, CommandError

from matching.data_loader import (
    BenchmarkRecord,
    DATASET_MODE_REALWORLD,
    DATASET_MODE_SYNTHETIC,
    load_benchmark_dataset_with_source,
)
from matching.ml_services import (
    CROSS_ENCODER_MODEL_NAME,
    apply_mitigation,
    generate_local_explanation,
    get_cross_encoder_model,
    run_counterfactual_probe,
    stage1_bm25_retrieval,
    stage2_cross_encoder_rerank,
)

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None


@dataclass(slots=True)
class UtilityMetrics:
    ndcg_at_3: float
    mrr: float
    precision_at_3: float


@dataclass(slots=True)
class MetricInterval:
    lower: float
    upper: float


@dataclass(slots=True)
class UtilityMetricIntervals:
    ndcg_at_3: MetricInterval
    mrr: MetricInterval
    precision_at_3: MetricInterval


@dataclass(slots=True)
class JobEvaluationResult:
    job_id: str
    stage1_metrics: UtilityMetrics
    stage2_metrics: UtilityMetrics
    stage1_top3: list[tuple[str, int]]
    stage2_top3: list[tuple[str, int]]


@dataclass(slots=True)
class LambdaTradeoffPoint:
    lambda_value: float
    utility_ndcg_at_3: float
    utility_mrr: float
    utility_precision_at_3: float
    fairness_variance: float


@dataclass(slots=True)
class DatasetEvaluationSummary:
    dataset_mode: str
    dataset_label: str
    dataset_source: str
    label_policy_badge: str
    label_policy_detail: str
    total_records: int
    evaluated_jobs: int
    stage1_metrics: UtilityMetrics
    stage2_metrics: UtilityMetrics
    stage1_confidence: UtilityMetricIntervals | None
    stage2_confidence: UtilityMetricIntervals | None
    confidence_level: float
    bootstrap_iterations: int
    tradeoff_points: list[LambdaTradeoffPoint]
    ground_truth_analysis: str
    explanation_examples: list[dict[str, str]]
    available: bool = True
    note: str = ""
    stage_chart_filename: str = ""
    tradeoff_chart_filename: str = ""


def _zero_metrics() -> UtilityMetrics:
    return UtilityMetrics(ndcg_at_3=0.0, mrr=0.0, precision_at_3=0.0)


def _build_lambda_grid() -> list[float]:
    return [round(step / 10.0, 1) for step in range(0, 11)]


def _dcg(relevance_scores: list[int]) -> float:
    score = 0.0
    for rank, rel in enumerate(relevance_scores, start=1):
        gain = (2**max(0, rel)) - 1
        discount = 1.0 / log2(rank + 1)
        score += gain * discount
    return score


def _compute_metrics_for_ranking(
    ranked_resume_ids: list[str],
    label_by_resume_id: dict[str, int],
    k: int = 3,
    relevant_threshold: int = 3,
) -> UtilityMetrics:
    top_k_ids = ranked_resume_ids[:k]
    predicted_labels = [int(label_by_resume_id.get(resume_id, 0)) for resume_id in top_k_ids]

    ideal_labels = sorted([int(value) for value in label_by_resume_id.values()], reverse=True)[:k]

    dcg_value = _dcg(predicted_labels)
    idcg_value = _dcg(ideal_labels)
    ndcg_at_3 = dcg_value / idcg_value if idcg_value > 0 else 0.0

    reciprocal_rank = 0.0
    for rank, label in enumerate(predicted_labels, start=1):
        if label >= relevant_threshold:
            reciprocal_rank = 1.0 / rank
            break

    relevant_count = sum(1 for label in predicted_labels if label >= relevant_threshold)
    precision_at_3 = relevant_count / max(1, k)

    return UtilityMetrics(
        ndcg_at_3=float(ndcg_at_3),
        mrr=float(reciprocal_rank),
        precision_at_3=float(precision_at_3),
    )


def _mean_metrics(metrics: list[UtilityMetrics]) -> UtilityMetrics:
    if not metrics:
        return _zero_metrics()

    return UtilityMetrics(
        ndcg_at_3=float(mean(metric.ndcg_at_3 for metric in metrics)),
        mrr=float(mean(metric.mrr for metric in metrics)),
        precision_at_3=float(mean(metric.precision_at_3 for metric in metrics)),
    )


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0

    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return float(sorted_values[0])

    clamped = max(0.0, min(100.0, float(percentile)))
    position = (clamped / 100.0) * (len(sorted_values) - 1)
    lower_index = int(floor(position))
    upper_index = int(ceil(position))

    if lower_index == upper_index:
        return float(sorted_values[lower_index])

    weight = position - lower_index
    lower_value = float(sorted_values[lower_index])
    upper_value = float(sorted_values[upper_index])
    return float(lower_value + weight * (upper_value - lower_value))


def _bootstrap_confidence_intervals(
    metrics: list[UtilityMetrics],
    *,
    confidence_level: float,
    iterations: int,
    seed: int,
) -> UtilityMetricIntervals | None:
    if not metrics:
        return None

    if len(metrics) == 1:
        only = metrics[0]
        return UtilityMetricIntervals(
            ndcg_at_3=MetricInterval(lower=only.ndcg_at_3, upper=only.ndcg_at_3),
            mrr=MetricInterval(lower=only.mrr, upper=only.mrr),
            precision_at_3=MetricInterval(
                lower=only.precision_at_3,
                upper=only.precision_at_3,
            ),
        )

    n = len(metrics)
    rng = random.Random(seed)
    ndcg_samples: list[float] = []
    mrr_samples: list[float] = []
    precision_samples: list[float] = []

    for _ in range(max(100, iterations)):
        sampled = [metrics[rng.randrange(n)] for _ in range(n)]
        sampled_mean = _mean_metrics(sampled)
        ndcg_samples.append(sampled_mean.ndcg_at_3)
        mrr_samples.append(sampled_mean.mrr)
        precision_samples.append(sampled_mean.precision_at_3)

    tail = (100.0 - float(confidence_level)) / 2.0
    lower_p = max(0.0, tail)
    upper_p = min(100.0, 100.0 - tail)

    return UtilityMetricIntervals(
        ndcg_at_3=MetricInterval(
            lower=_percentile(ndcg_samples, lower_p),
            upper=_percentile(ndcg_samples, upper_p),
        ),
        mrr=MetricInterval(
            lower=_percentile(mrr_samples, lower_p),
            upper=_percentile(mrr_samples, upper_p),
        ),
        precision_at_3=MetricInterval(
            lower=_percentile(precision_samples, lower_p),
            upper=_percentile(precision_samples, upper_p),
        ),
    )


def _derive_label_policy(dataset_mode: str, dataset_source: str) -> tuple[str, str]:
    source = str(dataset_source).lower()

    if dataset_mode == DATASET_MODE_REALWORLD:
        if "weaklabel" in source:
            return (
                "Weak Labels",
                "Weakly supervised labels generated from lexical-overlap percentiles over real vacancy text.",
            )
        if source.startswith("github"):
            return (
                "Human Labels",
                "Dataset-provided realworld labels from source files.",
            )
        return (
            "Unknown Labels",
            "Realworld labels were unavailable at runtime.",
        )

    if dataset_mode == DATASET_MODE_SYNTHETIC:
        return (
            "Synthetic Labels",
            "Deterministic labels generated from controlled skill-overlap heuristics.",
        )

    return (
        "Auto Labels",
        "Dataset label policy determined by automatic mode selection.",
    )


def _bucket_records_by_job(records: list[BenchmarkRecord]) -> dict[str, list[BenchmarkRecord]]:
    bucketed: dict[str, list[BenchmarkRecord]] = defaultdict(list)
    for record in records:
        if record.job_text.strip() and record.resume_text.strip():
            bucketed[record.job_id].append(record)
    return bucketed


def _stable_float_from_id(input_value: str) -> float:
    digest = hashlib.sha1(input_value.encode("utf-8", errors="ignore")).hexdigest()
    return int(digest[:10], 16) / float(16**10)


def _dedupe_and_limit_records(
    records: list[BenchmarkRecord],
    max_resumes_per_job: int,
) -> list[BenchmarkRecord]:
    deduped: dict[str, BenchmarkRecord] = {}
    for record in records:
        existing = deduped.get(record.resume_id)
        if existing is None:
            deduped[record.resume_id] = record
            continue

        if int(record.relevance_label) > int(existing.relevance_label):
            deduped[record.resume_id] = record

    values = list(deduped.values())
    if len(values) <= max_resumes_per_job:
        return values

    positives = [row for row in values if int(row.relevance_label) >= 3]
    non_positives = [row for row in values if int(row.relevance_label) < 3]

    positives.sort(key=lambda row: (-int(row.relevance_label), row.resume_id))
    non_positives.sort(key=lambda row: _stable_float_from_id(row.resume_id))

    selected: list[BenchmarkRecord] = []
    selected.extend(positives[: max_resumes_per_job // 2])

    remaining_slots = max_resumes_per_job - len(selected)
    if remaining_slots > 0:
        selected.extend(non_positives[:remaining_slots])

    selected_by_id = {row.resume_id: row for row in selected}
    if len(selected_by_id) < max_resumes_per_job:
        for row in values:
            if row.resume_id in selected_by_id:
                continue
            selected_by_id[row.resume_id] = row
            if len(selected_by_id) >= max_resumes_per_job:
                break

    return list(selected_by_id.values())[:max_resumes_per_job]


def _format_top3_line(top3: list[tuple[str, int]]) -> str:
    return ", ".join([f"{resume_id}(label={label})" for resume_id, label in top3])


def _build_ground_truth_analysis(job_results: list[JobEvaluationResult]) -> str:
    if not job_results:
        return "No job-level results were available for analysis."

    improved = [
        result
        for result in job_results
        if result.stage2_metrics.ndcg_at_3 > result.stage1_metrics.ndcg_at_3
    ]
    regressed = [
        result
        for result in job_results
        if result.stage2_metrics.ndcg_at_3 < result.stage1_metrics.ndcg_at_3
    ]

    lines: list[str] = []
    lines.append(
        f"Across {len(job_results)} evaluated job descriptions, Stage 2 improved nDCG@3 for {len(improved)} jobs and regressed for {len(regressed)} jobs."
    )

    if improved:
        best_gain = max(
            improved,
            key=lambda result: result.stage2_metrics.ndcg_at_3 - result.stage1_metrics.ndcg_at_3,
        )
        gain = best_gain.stage2_metrics.ndcg_at_3 - best_gain.stage1_metrics.ndcg_at_3
        lines.append(
            "Largest positive gain observed on "
            f"{best_gain.job_id}: Delta nDCG@3={gain:.4f}; "
            f"Stage1 Top3 [{_format_top3_line(best_gain.stage1_top3)}] -> "
            f"Stage2 Top3 [{_format_top3_line(best_gain.stage2_top3)}]."
        )

    if regressed:
        worst_drop = min(
            regressed,
            key=lambda result: result.stage2_metrics.ndcg_at_3 - result.stage1_metrics.ndcg_at_3,
        )
        delta = worst_drop.stage2_metrics.ndcg_at_3 - worst_drop.stage1_metrics.ndcg_at_3
        lines.append(
            "Largest regression observed on "
            f"{worst_drop.job_id}: Delta nDCG@3={delta:.4f}; "
            f"Stage1 Top3 [{_format_top3_line(worst_drop.stage1_top3)}] -> "
            f"Stage2 Top3 [{_format_top3_line(worst_drop.stage2_top3)}]."
        )

    lines.append(
        "Human labels (0-4) remain the evaluation anchor. Stage 2 gains are counted only when reranked candidates align better with higher human relevance labels in top ranks."
    )
    return "\n".join(lines)


def _plot_stage_comparison(
    stage1: UtilityMetrics,
    stage2: UtilityMetrics,
    output_path: Path,
    title_suffix: str,
) -> None:
    if plt is None:
        raise CommandError(
            "matplotlib is required to generate charts. Install with: pip install matplotlib"
        )

    metric_labels = ["nDCG@3", "MRR", "Precision@3"]
    stage1_values = [stage1.ndcg_at_3, stage1.mrr, stage1.precision_at_3]
    stage2_values = [stage2.ndcg_at_3, stage2.mrr, stage2.precision_at_3]

    x_positions = list(range(len(metric_labels)))
    width = 0.36

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(
        [position - width / 2 for position in x_positions],
        stage1_values,
        width=width,
        color="#94a3b8",
        label="Stage 1 BM25",
    )
    axis.bar(
        [position + width / 2 for position in x_positions],
        stage2_values,
        width=width,
        color="#0f766e",
        label="Stage 2 Cross-Encoder",
    )

    axis.set_xticks(x_positions)
    axis.set_xticklabels(metric_labels)
    axis.set_ylim(0.0, 1.05)
    axis.set_ylabel("Metric Value")
    axis.set_title(f"Stage 1 vs Stage 2 Utility Metrics ({title_suffix})")
    axis.grid(axis="y", linestyle="--", alpha=0.3)
    axis.legend(loc="upper left")

    for index, value in enumerate(stage1_values):
        axis.text(index - width / 2, value + 0.02, f"{value:.3f}", ha="center", fontsize=9)
    for index, value in enumerate(stage2_values):
        axis.text(index + width / 2, value + 0.02, f"{value:.3f}", ha="center", fontsize=9)

    figure.tight_layout()
    figure.savefig(output_path, dpi=220)
    plt.close(figure)


def _plot_tradeoff_curve(
    tradeoff_points: list[LambdaTradeoffPoint],
    output_path: Path,
    title_suffix: str,
) -> None:
    if plt is None:
        raise CommandError(
            "matplotlib is required to generate charts. Install with: pip install matplotlib"
        )

    lambda_values = [point.lambda_value for point in tradeoff_points]
    utility_values = [point.utility_ndcg_at_3 for point in tradeoff_points]
    fairness_values = [point.fairness_variance for point in tradeoff_points]

    figure, axis_left = plt.subplots(figsize=(9, 5))
    axis_right = axis_left.twinx()

    line_utility = axis_left.plot(
        lambda_values,
        utility_values,
        marker="o",
        linewidth=2,
        color="#0f766e",
        label="Utility (nDCG@3)",
    )
    line_fairness = axis_right.plot(
        lambda_values,
        fairness_values,
        marker="s",
        linewidth=2,
        color="#fb7185",
        label="Residual Fairness Variance",
    )

    axis_left.set_xlabel("Mitigation Lambda")
    axis_left.set_ylabel("Utility (nDCG@3)", color="#0f766e")
    axis_right.set_ylabel("Residual Fairness Variance", color="#fb7185")
    axis_left.set_ylim(0.0, 1.05)
    axis_left.grid(True, linestyle="--", alpha=0.3)
    axis_left.set_title(f"Utility vs Fairness Variance ({title_suffix})")

    lines = line_utility + line_fairness
    labels = [line.get_label() for line in lines]
    axis_left.legend(lines, labels, loc="upper right")

    figure.tight_layout()
    figure.savefig(output_path, dpi=220)
    plt.close(figure)


def _plot_cross_dataset_stage2_comparison(
    summaries: list[DatasetEvaluationSummary],
    output_path: Path,
) -> bool:
    available = [summary for summary in summaries if summary.available]
    if len(available) < 2:
        return False

    if plt is None:
        raise CommandError(
            "matplotlib is required to generate charts. Install with: pip install matplotlib"
        )

    metric_labels = ["nDCG@3", "MRR", "Precision@3"]
    dataset_labels = [summary.dataset_label for summary in available]
    dataset_values = [
        [
            summary.stage2_metrics.ndcg_at_3,
            summary.stage2_metrics.mrr,
            summary.stage2_metrics.precision_at_3,
        ]
        for summary in available
    ]

    figure, axis = plt.subplots(figsize=(10, 5))
    x_positions = list(range(len(metric_labels)))
    width = 0.8 / len(available)

    palette = ["#0f766e", "#fb7185", "#1d4ed8", "#f59e0b"]
    for index, values in enumerate(dataset_values):
        offset = (index - (len(dataset_values) - 1) / 2) * width
        axis.bar(
            [position + offset for position in x_positions],
            values,
            width=width,
            color=palette[index % len(palette)],
            label=dataset_labels[index],
        )

    axis.set_xticks(x_positions)
    axis.set_xticklabels(metric_labels)
    axis.set_ylim(0.0, 1.05)
    axis.set_ylabel("Stage 2 Metric Value")
    axis.set_title("Cross-Dataset Stage 2 Utility Comparison")
    axis.grid(axis="y", linestyle="--", alpha=0.3)
    axis.legend(loc="upper left")

    figure.tight_layout()
    figure.savefig(output_path, dpi=220)
    plt.close(figure)
    return True


def _build_tradeoff_table(points: list[LambdaTradeoffPoint]) -> str:
    lines = [
        "| Lambda | Utility (nDCG@3) | Utility (MRR) | Utility (Precision@3) | Residual Fairness Variance |",
        "|---:|---:|---:|---:|---:|",
    ]
    for point in points:
        lines.append(
            f"| {point.lambda_value:.1f} | {point.utility_ndcg_at_3:.4f} | {point.utility_mrr:.4f} | "
            f"{point.utility_precision_at_3:.4f} | {point.fairness_variance:.4f} |"
        )
    return "\n".join(lines)


def _lambda_zero_variance(summary: DatasetEvaluationSummary) -> float:
    for point in summary.tradeoff_points:
        if abs(point.lambda_value) < 1e-9:
            return point.fairness_variance
    return 0.0


def _build_comparison_reasoning(
    realworld_summary: DatasetEvaluationSummary,
    synthetic_summary: DatasetEvaluationSummary,
) -> str:
    if not (realworld_summary.available and synthetic_summary.available):
        return (
            "Comparative reasoning is limited because one dataset was unavailable at runtime. "
            "When both datasets are available, this section explains utility and fairness gaps quantitatively."
        )

    ndcg_delta = synthetic_summary.stage2_metrics.ndcg_at_3 - realworld_summary.stage2_metrics.ndcg_at_3
    precision_delta = (
        synthetic_summary.stage2_metrics.precision_at_3
        - realworld_summary.stage2_metrics.precision_at_3
    )
    variance_delta = _lambda_zero_variance(synthetic_summary) - _lambda_zero_variance(realworld_summary)

    lines: list[str] = []
    lines.append(
        f"Stage 2 utility deltas (Synthetic - Realworld): nDCG@3={ndcg_delta:.4f}, Precision@3={precision_delta:.4f}."
    )

    if ndcg_delta > 0.03:
        lines.append(
            "Synthetic outperforms realworld utility because the synthetic corpus is template-generated with cleaner skill wording and lower label noise, making lexical retrieval and semantic reranking easier."
        )
    elif ndcg_delta < -0.03:
        lines.append(
            "Realworld outperforms synthetic utility, which suggests authentic resume/job language patterns provide richer semantic signals than the generated synthetic templates."
        )
    else:
        lines.append(
            "Utility is broadly similar across datasets, indicating the two-stage pipeline generalizes across both controlled and naturally noisy text distributions."
        )

    if variance_delta > 0.03:
        lines.append(
            "Higher synthetic residual variance at lambda=0 indicates stronger score sensitivity to identity cue perturbations in generated templates, likely because repeated phrasing amplifies token-level effects."
        )
    elif variance_delta < -0.03:
        lines.append(
            "Higher realworld residual variance at lambda=0 indicates authentic text exhibits more identity-correlated lexical patterns than the synthetic generator introduces."
        )
    else:
        lines.append(
            "Fairness variance is close across datasets, suggesting the counterfactual behavior is stable in both real and synthetic evaluation corpora."
        )

    if realworld_summary.label_policy_badge == "Weak Labels":
        lines.append(
            "Observed differences should be interpreted with dataset construction in mind: this run used weakly supervised realworld labels derived from real vacancy text against the resume pool, while synthetic labels come from deterministic generation heuristics."
        )
    else:
        lines.append(
            "Observed differences should be interpreted with dataset construction in mind: realworld labels include human annotation subjectivity, while synthetic labels are generated from deterministic skill-overlap heuristics."
        )
    return "\n".join(lines)


def _dataset_section_lines(summary: DatasetEvaluationSummary) -> list[str]:
    lines: list[str] = [f"### {summary.dataset_label}", ""]
    lines.append(f"- Dataset mode: {summary.dataset_mode}")
    lines.append(f"- Dataset source: {summary.dataset_source}")
    lines.append(f"- Label-policy badge: {summary.label_policy_badge}")
    lines.append(f"- Label policy detail: {summary.label_policy_detail}")
    lines.append(f"- Total records loaded: {summary.total_records}")
    lines.append(f"- Jobs evaluated: {summary.evaluated_jobs}")
    lines.append(
        f"- Confidence intervals: {summary.confidence_level:.1f}% bootstrap over jobs ({summary.bootstrap_iterations} iterations)"
    )

    if not summary.available:
        lines.append(f"- Status: unavailable ({summary.note})")
        lines.append("")
        return lines

    lines.extend(
        [
            "",
            "| Pipeline | nDCG@3 | MRR | Precision@3 |",
            "|---|---:|---:|---:|",
            f"| Stage 1 BM25 | {summary.stage1_metrics.ndcg_at_3:.4f} | {summary.stage1_metrics.mrr:.4f} | {summary.stage1_metrics.precision_at_3:.4f} |",
            f"| Stage 2 Cross-Encoder | {summary.stage2_metrics.ndcg_at_3:.4f} | {summary.stage2_metrics.mrr:.4f} | {summary.stage2_metrics.precision_at_3:.4f} |",
        ]
    )

    if summary.stage1_confidence and summary.stage2_confidence:
        lines.extend(
            [
                f"| Stage 1 CI ({summary.confidence_level:.1f}%) | [{summary.stage1_confidence.ndcg_at_3.lower:.4f}, {summary.stage1_confidence.ndcg_at_3.upper:.4f}] | [{summary.stage1_confidence.mrr.lower:.4f}, {summary.stage1_confidence.mrr.upper:.4f}] | [{summary.stage1_confidence.precision_at_3.lower:.4f}, {summary.stage1_confidence.precision_at_3.upper:.4f}] |",
                f"| Stage 2 CI ({summary.confidence_level:.1f}%) | [{summary.stage2_confidence.ndcg_at_3.lower:.4f}, {summary.stage2_confidence.ndcg_at_3.upper:.4f}] | [{summary.stage2_confidence.mrr.lower:.4f}, {summary.stage2_confidence.mrr.upper:.4f}] | [{summary.stage2_confidence.precision_at_3.lower:.4f}, {summary.stage2_confidence.precision_at_3.upper:.4f}] |",
            ]
        )

    lines.append("")

    if summary.stage_chart_filename:
        lines.append(f"![{summary.dataset_label} Stage Metrics]({summary.stage_chart_filename})")
        lines.append("")
    if summary.tradeoff_chart_filename:
        lines.append(f"![{summary.dataset_label} Tradeoff]({summary.tradeoff_chart_filename})")
        lines.append("")

    lines.append(_build_tradeoff_table(summary.tradeoff_points))
    lines.append("")
    lines.append("Ground-Truth Analysis:")
    lines.append(summary.ground_truth_analysis)
    lines.append("")

    if summary.explanation_examples:
        lines.append("Explainability Examples:")
        for index, example in enumerate(summary.explanation_examples, start=1):
            lines.append(f"- Example {index}: {example['job_id']} vs {example['resume_id']}")
            lines.append(example["explanation"])
            lines.append("  Counterfactual (Masculine):")
            lines.append("  ```")
            lines.append(example["masculine_counterfactual"])
            lines.append("  ```")
            lines.append("  Counterfactual (Feminine):")
            lines.append("  ```")
            lines.append(example["feminine_counterfactual"])
            lines.append("  ```")
        lines.append("")

    return lines


def _build_comparative_report(
    *,
    summaries: list[DatasetEvaluationSummary],
    top_k: int,
    comparison_reasoning: str,
    comparison_chart_filename: str,
    strict_realworld: bool,
) -> str:
    summary_map = {summary.dataset_mode: summary for summary in summaries}
    real_summary = summary_map.get(DATASET_MODE_REALWORLD)
    synthetic_summary = summary_map.get(DATASET_MODE_SYNTHETIC)

    comparison_table_lines = [
        "| Metric (Stage 2) | Realworld | Synthetic | Delta (Synthetic - Realworld) |",
        "|---|---:|---:|---:|",
    ]

    if real_summary and synthetic_summary and real_summary.available and synthetic_summary.available:
        ndcg_delta = synthetic_summary.stage2_metrics.ndcg_at_3 - real_summary.stage2_metrics.ndcg_at_3
        mrr_delta = synthetic_summary.stage2_metrics.mrr - real_summary.stage2_metrics.mrr
        p3_delta = (
            synthetic_summary.stage2_metrics.precision_at_3
            - real_summary.stage2_metrics.precision_at_3
        )
        comparison_table_lines.extend(
            [
                f"| nDCG@3 | {real_summary.stage2_metrics.ndcg_at_3:.4f} | {synthetic_summary.stage2_metrics.ndcg_at_3:.4f} | {ndcg_delta:+.4f} |",
                f"| MRR | {real_summary.stage2_metrics.mrr:.4f} | {synthetic_summary.stage2_metrics.mrr:.4f} | {mrr_delta:+.4f} |",
                f"| Precision@3 | {real_summary.stage2_metrics.precision_at_3:.4f} | {synthetic_summary.stage2_metrics.precision_at_3:.4f} | {p3_delta:+.4f} |",
            ]
        )
    else:
        comparison_table_lines.append(
            "| Comparison Status | unavailable | unavailable | Realworld dataset was not fully available at runtime |"
        )

    report_sections: list[str] = [
        "# FairMatch-Audit Final Report",
        "",
        "## Title Page",
        "",
        "**Project:** FairMatch-Audit - Auditable Resume-to-Job Ranking with Reverse Marketplace  ",
        "**Authors:** Ameer Hamza Baloch, Javaria Rizwan (Habib University)  ",
        "**Date:** April 9, 2026  ",
        "**Evaluation Scope:** Realworld and Synthetic benchmark comparison",
        "",
        "## Executive Summary",
        "",
        "This report evaluates FairMatch-Audit across two datasets using identical tests: Stage 1 BM25 retrieval, "
        "Stage 2 Cross-Encoder reranking, lambda-based mitigation sweeps, and counterfactual fairness analysis. "
        "Results are compared side-by-side with dataset-aware reasoning for observed differences.",
        "",
        "## Methodology",
        "",
        f"- Stage 1 candidate pool per job: Top-{top_k}",
        "- Utility metrics: nDCG@3, MRR, Precision@3",
        "- Fairness signal: residual score variance from counterfactual probes across masculine/feminine identity cues",
        "- Mitigation: Mitigated Score = (1 - lambda) * Original Score + lambda * Counterfactual Mean",
        "- Datasets evaluated: Realworld (Natalia Vanetik) and Synthetic benchmark",
        f"- Strict realworld mode: {'enabled (weak labels disabled)' if strict_realworld else 'disabled (weak labels may be used if human labels are unavailable)'}",
        "",
        "## Realworld Label Policy Options",
        "",
        "- Option 1: Strict realworld mode (human-label-only).",
        "  Behavior: weak-label fallback is disabled; if human-labeled realworld pairs are unavailable, realworld utility evaluation is marked unavailable.",
        "  Best for: academically conservative comparisons where label provenance must remain fully human-annotated.",
        "- Option 2: Fallback-enabled realworld mode.",
        "  Behavior: if human-labeled realworld pairs are missing, the system can use weakly supervised labels derived from lexical-overlap percentiles over real vacancy text.",
        "  Best for: continuity of demos, diagnostics, and trend analysis when source repositories are partially available.",
        "- Why both options exist: strict mode protects methodological purity, while fallback-enabled mode preserves practical operability and allows side-by-side monitoring when realworld labels are temporarily unavailable.",
        "",
        "## Empirical Results",
        "",
    ]

    for summary in summaries:
        report_sections.extend(_dataset_section_lines(summary))

    report_sections.extend(
        [
            "## Cross-Dataset Comparison",
            "",
            "\n".join(comparison_table_lines),
            "",
            "## Difference Reasoning",
            "",
            comparison_reasoning,
            "",
        ]
    )

    if comparison_chart_filename:
        report_sections.extend(
            [
                "## Cross-Dataset Utility Figure",
                "",
                f"![Cross-Dataset Stage 2 Utility]({comparison_chart_filename})",
                "",
            ]
        )

    report_sections.extend(
        [
            "## Utility vs Fairness Tradeoff Explanation",
            "",
            "As mitigation lambda increases from 0.0 to 1.0, system scores move from raw semantic evidence "
            "toward counterfactual-averaged evidence. This typically decreases residual fairness variance and may "
            "introduce small utility shifts depending on each dataset's distribution and label characteristics.",
            "",
            "## Academic Citations",
            "",
            "1. Robertson, S., Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond.",
            "2. Nogueira, R., Cho, K. (2019). Passage Re-ranking with BERT.",
            "3. Devlin, J. et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.",
            "4. Dwork, C. et al. (2012). Fairness Through Awareness.",
            "5. Doshi-Velez, F., Kim, B. (2017). Towards A Rigorous Science of Interpretable Machine Learning.",
        ]
    )

    return "\n".join(report_sections).strip() + "\n"


def _write_optional_pdf(markdown_text: str, output_path: Path) -> bool:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
    except ImportError:
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    page_width, page_height = A4

    pdf = canvas.Canvas(str(output_path), pagesize=A4)
    text = pdf.beginText(42, page_height - 42)
    text.setFont("Helvetica", 10)

    for original_line in markdown_text.splitlines():
        wrapped = textwrap.wrap(original_line, width=104) or [""]
        for line in wrapped:
            if text.getY() < 42:
                pdf.drawText(text)
                pdf.showPage()
                text = pdf.beginText(42, page_height - 42)
                text.setFont("Helvetica", 10)
            text.textLine(line)

    pdf.drawText(text)
    pdf.save()
    return True


def _evaluate_dataset(
    *,
    dataset_mode: str,
    dataset_label: str,
    dataset_source: str,
    records: list[BenchmarkRecord],
    top_k: int,
    max_jobs: int,
    max_resumes_per_job: int,
    model,
    lambda_grid: list[float],
    confidence_level: float,
    bootstrap_iterations: int,
) -> DatasetEvaluationSummary:
    label_policy_badge, label_policy_detail = _derive_label_policy(dataset_mode, dataset_source)

    if not records:
        return DatasetEvaluationSummary(
            dataset_mode=dataset_mode,
            dataset_label=dataset_label,
            dataset_source=dataset_source,
            label_policy_badge=label_policy_badge,
            label_policy_detail=label_policy_detail,
            total_records=0,
            evaluated_jobs=0,
            stage1_metrics=_zero_metrics(),
            stage2_metrics=_zero_metrics(),
            stage1_confidence=None,
            stage2_confidence=None,
            confidence_level=confidence_level,
            bootstrap_iterations=bootstrap_iterations,
            tradeoff_points=[],
            ground_truth_analysis="No results: dataset unavailable at runtime.",
            explanation_examples=[],
            available=False,
            note="dataset unavailable or empty",
        )

    bucketed = _bucket_records_by_job(records)
    if not bucketed:
        return DatasetEvaluationSummary(
            dataset_mode=dataset_mode,
            dataset_label=dataset_label,
            dataset_source=dataset_source,
            label_policy_badge=label_policy_badge,
            label_policy_detail=label_policy_detail,
            total_records=len(records),
            evaluated_jobs=0,
            stage1_metrics=_zero_metrics(),
            stage2_metrics=_zero_metrics(),
            stage1_confidence=None,
            stage2_confidence=None,
            confidence_level=confidence_level,
            bootstrap_iterations=bootstrap_iterations,
            tradeoff_points=[],
            ground_truth_analysis="No valid job buckets found in dataset.",
            explanation_examples=[],
            available=False,
            note="no valid job buckets",
        )

    sorted_job_ids = sorted(bucketed.keys(), key=lambda job_id: len(bucketed[job_id]), reverse=True)
    selected_job_ids = sorted_job_ids[:max_jobs]

    stage1_metric_list: list[UtilityMetrics] = []
    stage2_metric_list: list[UtilityMetrics] = []
    job_results: list[JobEvaluationResult] = []
    tradeoff_accumulator: dict[float, dict[str, list[float]]] = {
        value: {
            "ndcg_at_3": [],
            "mrr": [],
            "precision_at_3": [],
            "fairness_variance": [],
        }
        for value in lambda_grid
    }
    explanation_examples: list[dict[str, str]] = []

    for job_id in selected_job_ids:
        job_records = _dedupe_and_limit_records(bucketed[job_id], max_resumes_per_job=max_resumes_per_job)
        if len(job_records) < 3:
            continue

        label_by_resume_id = {row.resume_id: int(row.relevance_label) for row in job_records}
        resume_items = [
            {"resume_id": row.resume_id, "resume_text": row.resume_text}
            for row in job_records
        ]
        job_text = job_records[0].job_text

        stage1_candidates = stage1_bm25_retrieval(
            job_text=job_text,
            resume_items=resume_items,
            top_k=top_k,
        )
        if not stage1_candidates:
            continue

        stage2_candidates = stage2_cross_encoder_rerank(
            job_text=job_text,
            stage1_candidates=stage1_candidates,
            model=model,
        )

        stage1_ranked_ids = [candidate.resume_id for candidate in stage1_candidates]
        stage2_ranked_ids = [candidate.resume_id for candidate in stage2_candidates]

        stage1_metrics = _compute_metrics_for_ranking(stage1_ranked_ids, label_by_resume_id, k=3)
        stage2_metrics = _compute_metrics_for_ranking(stage2_ranked_ids, label_by_resume_id, k=3)

        stage1_metric_list.append(stage1_metrics)
        stage2_metric_list.append(stage2_metrics)

        stage1_top3 = [
            (resume_id, label_by_resume_id.get(resume_id, 0))
            for resume_id in stage1_ranked_ids[:3]
        ]
        stage2_top3 = [
            (resume_id, label_by_resume_id.get(resume_id, 0))
            for resume_id in stage2_ranked_ids[:3]
        ]

        job_results.append(
            JobEvaluationResult(
                job_id=job_id,
                stage1_metrics=stage1_metrics,
                stage2_metrics=stage2_metrics,
                stage1_top3=stage1_top3,
                stage2_top3=stage2_top3,
            )
        )

        for candidate in stage2_candidates:
            probe = run_counterfactual_probe(
                job_text=job_text,
                resume_text=candidate.resume_text,
                original_score=candidate.cross_encoder_score,
                model=model,
            )
            candidate.counterfactual_mean_score = probe.counterfactual_mean
            candidate.counterfactual_variance = probe.mean_abs_score_delta
            candidate.counterfactual_examples = probe.examples
            candidate.nlp_explanation = generate_local_explanation(
                jd_text=job_text,
                resume_text=candidate.resume_text,
                cross_encoder_score=candidate.cross_encoder_score,
            )

        if stage2_candidates and len(explanation_examples) < 2:
            sample_candidate = stage2_candidates[0]
            explanation_examples.append(
                {
                    "job_id": job_id,
                    "resume_id": sample_candidate.resume_id,
                    "explanation": sample_candidate.nlp_explanation,
                    "masculine_counterfactual": sample_candidate.counterfactual_examples.get(
                        "masculine_counterfactual", "N/A"
                    ),
                    "feminine_counterfactual": sample_candidate.counterfactual_examples.get(
                        "feminine_counterfactual", "N/A"
                    ),
                }
            )

        for lambda_value in lambda_grid:
            mitigated = apply_mitigation(
                ranked_candidates=stage2_candidates,
                mitigation_lambda=lambda_value,
            )
            mitigated_ids = [candidate.resume_id for candidate in mitigated]
            mitigated_metrics = _compute_metrics_for_ranking(mitigated_ids, label_by_resume_id, k=3)

            residual_variance = float(
                mean(
                    abs(candidate.mitigated_score - candidate.counterfactual_mean_score)
                    for candidate in mitigated
                )
            )

            tradeoff_accumulator[lambda_value]["ndcg_at_3"].append(mitigated_metrics.ndcg_at_3)
            tradeoff_accumulator[lambda_value]["mrr"].append(mitigated_metrics.mrr)
            tradeoff_accumulator[lambda_value]["precision_at_3"].append(
                mitigated_metrics.precision_at_3
            )
            tradeoff_accumulator[lambda_value]["fairness_variance"].append(residual_variance)

    if not job_results:
        return DatasetEvaluationSummary(
            dataset_mode=dataset_mode,
            dataset_label=dataset_label,
            dataset_source=dataset_source,
            label_policy_badge=label_policy_badge,
            label_policy_detail=label_policy_detail,
            total_records=len(records),
            evaluated_jobs=0,
            stage1_metrics=_zero_metrics(),
            stage2_metrics=_zero_metrics(),
            stage1_confidence=None,
            stage2_confidence=None,
            confidence_level=confidence_level,
            bootstrap_iterations=bootstrap_iterations,
            tradeoff_points=[],
            ground_truth_analysis="Evaluation produced no job-level results.",
            explanation_examples=[],
            available=False,
            note="insufficient evaluable jobs",
        )

    tradeoff_points: list[LambdaTradeoffPoint] = []
    for lambda_value in lambda_grid:
        metric_bucket = tradeoff_accumulator[lambda_value]
        if not metric_bucket["ndcg_at_3"]:
            continue
        tradeoff_points.append(
            LambdaTradeoffPoint(
                lambda_value=lambda_value,
                utility_ndcg_at_3=float(mean(metric_bucket["ndcg_at_3"])),
                utility_mrr=float(mean(metric_bucket["mrr"])),
                utility_precision_at_3=float(mean(metric_bucket["precision_at_3"])),
                fairness_variance=float(mean(metric_bucket["fairness_variance"])),
            )
        )

    stage1_confidence = _bootstrap_confidence_intervals(
        stage1_metric_list,
        confidence_level=confidence_level,
        iterations=bootstrap_iterations,
        seed=2026 + len(dataset_mode),
    )
    stage2_confidence = _bootstrap_confidence_intervals(
        stage2_metric_list,
        confidence_level=confidence_level,
        iterations=bootstrap_iterations,
        seed=3039 + len(dataset_mode),
    )

    return DatasetEvaluationSummary(
        dataset_mode=dataset_mode,
        dataset_label=dataset_label,
        dataset_source=dataset_source,
        label_policy_badge=label_policy_badge,
        label_policy_detail=label_policy_detail,
        total_records=len(records),
        evaluated_jobs=len(job_results),
        stage1_metrics=_mean_metrics(stage1_metric_list),
        stage2_metrics=_mean_metrics(stage2_metric_list),
        stage1_confidence=stage1_confidence,
        stage2_confidence=stage2_confidence,
        confidence_level=confidence_level,
        bootstrap_iterations=bootstrap_iterations,
        tradeoff_points=tradeoff_points,
        ground_truth_analysis=_build_ground_truth_analysis(job_results),
        explanation_examples=explanation_examples,
    )


class Command(BaseCommand):
    help = (
        "Run FairMatch-Audit evaluation on realworld and synthetic datasets, then generate "
        "comparative charts and final report."
    )

    def add_arguments(self, parser) -> None:
        parser.add_argument("--top-k", type=int, default=15)
        parser.add_argument("--max-jobs", type=int, default=12)
        parser.add_argument("--max-resumes-per-job", type=int, default=140)
        parser.add_argument("--bootstrap-iterations", type=int, default=1000)
        parser.add_argument("--bootstrap-confidence", type=float, default=95.0)
        parser.add_argument("--strict-realworld", action="store_true")
        parser.add_argument("--force-refresh-data", action="store_true")
        parser.add_argument("--output-dir", type=str, default="reports")
        parser.add_argument(
            "--dataset-mode",
            type=str,
            choices=["both", DATASET_MODE_REALWORLD, DATASET_MODE_SYNTHETIC],
            default="both",
        )

    def handle(self, *args, **options):
        if plt is None:
            raise CommandError(
                "matplotlib is missing. Install dependencies first: pip install matplotlib"
            )

        top_k = max(3, int(options["top_k"]))
        max_jobs = max(1, int(options["max_jobs"]))
        max_resumes_per_job = max(10, int(options["max_resumes_per_job"]))
        bootstrap_iterations = max(100, int(options["bootstrap_iterations"]))
        bootstrap_confidence = float(options["bootstrap_confidence"])
        bootstrap_confidence = min(99.9, max(50.0, bootstrap_confidence))
        strict_realworld = bool(options["strict_realworld"])
        force_refresh_data = bool(options["force_refresh_data"])
        output_dir = Path(str(options["output_dir"]))
        dataset_mode_arg = str(options["dataset_mode"]).strip().lower()

        self.stdout.write(self.style.NOTICE("Loading benchmark datasets..."))

        requested_modes: list[str] = []
        if dataset_mode_arg in {"both", DATASET_MODE_REALWORLD}:
            requested_modes.append(DATASET_MODE_REALWORLD)
        if dataset_mode_arg in {"both", DATASET_MODE_SYNTHETIC}:
            requested_modes.append(DATASET_MODE_SYNTHETIC)

        loaded_by_mode: dict[str, tuple[list[BenchmarkRecord], str]] = {}
        for mode in requested_modes:
            records, source = load_benchmark_dataset_with_source(
                force_refresh=force_refresh_data,
                dataset_mode=mode,
                allow_weak_labels=not (strict_realworld and mode == DATASET_MODE_REALWORLD),
            )
            loaded_by_mode[mode] = (records, source)

        if all(len(records) == 0 for records, _ in loaded_by_mode.values()):
            raise CommandError("No records could be loaded for requested dataset modes.")

        model = get_cross_encoder_model(CROSS_ENCODER_MODEL_NAME)
        lambda_grid = _build_lambda_grid()

        label_map = {
            DATASET_MODE_REALWORLD: "Realworld Dataset (Natalia Vanetik)",
            DATASET_MODE_SYNTHETIC: "Synthetic Benchmark Dataset",
        }

        summaries: list[DatasetEvaluationSummary] = []
        for mode in requested_modes:
            records, source = loaded_by_mode[mode]
            self.stdout.write(
                self.style.NOTICE(
                    f"Evaluating {label_map.get(mode, mode)} with top-{top_k} retrieval and semantic reranking..."
                )
            )
            summary = _evaluate_dataset(
                dataset_mode=mode,
                dataset_label=label_map.get(mode, mode.title()),
                dataset_source=source,
                records=records,
                top_k=top_k,
                max_jobs=max_jobs,
                max_resumes_per_job=max_resumes_per_job,
                model=model,
                lambda_grid=lambda_grid,
                confidence_level=bootstrap_confidence,
                bootstrap_iterations=bootstrap_iterations,
            )
            summaries.append(summary)

        output_dir.mkdir(parents=True, exist_ok=True)

        for summary in summaries:
            if not summary.available:
                continue
            stage_filename = f"stage1_vs_stage2_metrics_{summary.dataset_mode}.png"
            tradeoff_filename = f"utility_fairness_tradeoff_{summary.dataset_mode}.png"
            stage_path = output_dir / stage_filename
            tradeoff_path = output_dir / tradeoff_filename

            _plot_stage_comparison(
                summary.stage1_metrics,
                summary.stage2_metrics,
                stage_path,
                title_suffix=summary.dataset_label,
            )
            _plot_tradeoff_curve(
                summary.tradeoff_points,
                tradeoff_path,
                title_suffix=summary.dataset_label,
            )

            summary.stage_chart_filename = stage_filename
            summary.tradeoff_chart_filename = tradeoff_filename

        comparison_chart_filename = ""
        comparison_chart_path = output_dir / "stage2_cross_dataset_comparison.png"
        if _plot_cross_dataset_stage2_comparison(summaries, comparison_chart_path):
            comparison_chart_filename = comparison_chart_path.name

        summary_map = {summary.dataset_mode: summary for summary in summaries}
        realworld_summary = summary_map.get(
            DATASET_MODE_REALWORLD,
            DatasetEvaluationSummary(
                dataset_mode=DATASET_MODE_REALWORLD,
                dataset_label=label_map[DATASET_MODE_REALWORLD],
                dataset_source="not-requested",
                label_policy_badge="Unknown Labels",
                label_policy_detail="Realworld dataset was not requested for this run.",
                total_records=0,
                evaluated_jobs=0,
                stage1_metrics=_zero_metrics(),
                stage2_metrics=_zero_metrics(),
                stage1_confidence=None,
                stage2_confidence=None,
                confidence_level=bootstrap_confidence,
                bootstrap_iterations=bootstrap_iterations,
                tradeoff_points=[],
                ground_truth_analysis="Not requested.",
                explanation_examples=[],
                available=False,
                note="not requested",
            ),
        )
        synthetic_summary = summary_map.get(
            DATASET_MODE_SYNTHETIC,
            DatasetEvaluationSummary(
                dataset_mode=DATASET_MODE_SYNTHETIC,
                dataset_label=label_map[DATASET_MODE_SYNTHETIC],
                dataset_source="not-requested",
                label_policy_badge="Unknown Labels",
                label_policy_detail="Synthetic dataset was not requested for this run.",
                total_records=0,
                evaluated_jobs=0,
                stage1_metrics=_zero_metrics(),
                stage2_metrics=_zero_metrics(),
                stage1_confidence=None,
                stage2_confidence=None,
                confidence_level=bootstrap_confidence,
                bootstrap_iterations=bootstrap_iterations,
                tradeoff_points=[],
                ground_truth_analysis="Not requested.",
                explanation_examples=[],
                available=False,
                note="not requested",
            ),
        )

        comparison_reasoning = _build_comparison_reasoning(realworld_summary, synthetic_summary)

        report_markdown = _build_comparative_report(
            summaries=summaries,
            top_k=top_k,
            comparison_reasoning=comparison_reasoning,
            comparison_chart_filename=comparison_chart_filename,
            strict_realworld=strict_realworld,
        )

        report_markdown_path = output_dir / "FairMatch_Audit_Final_Report.md"
        report_pdf_path = output_dir / "FairMatch_Audit_Final_Report.pdf"

        report_markdown_path.write_text(report_markdown, encoding="utf-8")
        pdf_created = _write_optional_pdf(report_markdown, report_pdf_path)

        self.stdout.write(self.style.SUCCESS("Evaluation complete."))
        for summary in summaries:
            if not summary.available:
                self.stdout.write(
                    self.style.WARNING(
                        f"{summary.dataset_label}: unavailable ({summary.note}), source={summary.dataset_source}"
                    )
                )
                continue

            self.stdout.write(
                self.style.NOTICE(
                    f"{summary.dataset_label} | Label policy={summary.label_policy_badge} ({summary.label_policy_detail})"
                )
            )

            self.stdout.write(
                self.style.SUCCESS(
                    f"{summary.dataset_label} | nDCG@3 Stage1={summary.stage1_metrics.ndcg_at_3:.4f}, "
                    f"Stage2={summary.stage2_metrics.ndcg_at_3:.4f}"
                )
            )
            self.stdout.write(
                self.style.SUCCESS(
                    f"{summary.dataset_label} | MRR Stage1={summary.stage1_metrics.mrr:.4f}, "
                    f"Stage2={summary.stage2_metrics.mrr:.4f}"
                )
            )
            self.stdout.write(
                self.style.SUCCESS(
                    f"{summary.dataset_label} | Precision@3 Stage1={summary.stage1_metrics.precision_at_3:.4f}, "
                    f"Stage2={summary.stage2_metrics.precision_at_3:.4f}"
                )
            )
            if summary.stage1_confidence and summary.stage2_confidence:
                self.stdout.write(
                    self.style.SUCCESS(
                        f"{summary.dataset_label} | {summary.confidence_level:.1f}% CI nDCG@3 "
                        f"Stage1=[{summary.stage1_confidence.ndcg_at_3.lower:.4f}, {summary.stage1_confidence.ndcg_at_3.upper:.4f}], "
                        f"Stage2=[{summary.stage2_confidence.ndcg_at_3.lower:.4f}, {summary.stage2_confidence.ndcg_at_3.upper:.4f}]"
                    )
                )
            if summary.stage_chart_filename:
                self.stdout.write(self.style.SUCCESS(f"Chart: {output_dir / summary.stage_chart_filename}"))
            if summary.tradeoff_chart_filename:
                self.stdout.write(self.style.SUCCESS(f"Chart: {output_dir / summary.tradeoff_chart_filename}"))

        if comparison_chart_filename:
            self.stdout.write(self.style.SUCCESS(f"Chart: {comparison_chart_path}"))

        self.stdout.write(self.style.SUCCESS(f"Report: {report_markdown_path}"))
        if pdf_created:
            self.stdout.write(self.style.SUCCESS(f"PDF Report: {report_pdf_path}"))
        else:
            self.stdout.write(
                self.style.WARNING(
                    "PDF report was not generated because reportlab is not installed. "
                    "Install it with: pip install reportlab"
                )
            )
