# FairMatch-Audit Final Report

## Title Page

**Project:** FairMatch-Audit - Auditable Resume-to-Job Ranking with Reverse Marketplace  
**Authors:** Ameer Hamza Baloch, Javaria Rizwan (Habib University)  
**Date:** April 9, 2026  
**Evaluation Scope:** Realworld and Synthetic benchmark comparison

## Executive Summary

This report evaluates FairMatch-Audit across two datasets using identical tests: Stage 1 BM25 retrieval, Stage 2 Cross-Encoder reranking, lambda-based mitigation sweeps, and counterfactual fairness analysis. Results are compared side-by-side with dataset-aware reasoning for observed differences.

## Methodology

- Stage 1 candidate pool per job: Top-10
- Utility metrics: nDCG@3, MRR, Precision@3
- Fairness signal: residual score variance from counterfactual probes across masculine/feminine identity cues
- Mitigation: Mitigated Score = (1 - lambda) * Original Score + lambda * Counterfactual Mean
- Datasets evaluated: Realworld (Natalia Vanetik) and Synthetic benchmark
- Strict realworld mode: disabled (weak labels may be used if human labels are unavailable)

## Realworld Label Policy Options

- Option 1: Strict realworld mode (human-label-only).
  Behavior: weak-label fallback is disabled; if human-labeled realworld pairs are unavailable, realworld utility evaluation is marked unavailable.
  Best for: academically conservative comparisons where label provenance must remain fully human-annotated.
- Option 2: Fallback-enabled realworld mode.
  Behavior: if human-labeled realworld pairs are missing, the system can use weakly supervised labels derived from lexical-overlap percentiles over real vacancy text.
  Best for: continuity of demos, diagnostics, and trend analysis when source repositories are partially available.
- Why both options exist: strict mode protects methodological purity, while fallback-enabled mode preserves practical operability and allows side-by-side monitoring when realworld labels are temporarily unavailable.

## Empirical Results

### Realworld Dataset (Natalia Vanetik)

- Dataset mode: realworld
- Dataset source: github-vacancies-weaklabel-cache
- Label-policy badge: Weak Labels
- Label policy detail: Weakly supervised labels generated from lexical-overlap percentiles over real vacancy text.
- Total records loaded: 1300
- Jobs evaluated: 4
- Confidence intervals: 95.0% bootstrap over jobs (300 iterations)

| Pipeline | nDCG@3 | MRR | Precision@3 |
|---|---:|---:|---:|
| Stage 1 BM25 | 0.6782 | 0.8750 | 0.8333 |
| Stage 2 Cross-Encoder | 0.7823 | 1.0000 | 0.8333 |
| Stage 1 CI (95.0%) | [0.4467, 0.8197] | [0.6250, 1.0000] | [0.6667, 1.0000] |
| Stage 2 CI (95.0%) | [0.5646, 1.0000] | [1.0000, 1.0000] | [0.6667, 1.0000] |

![Realworld Dataset (Natalia Vanetik) Stage Metrics](stage1_vs_stage2_metrics_realworld.png)

![Realworld Dataset (Natalia Vanetik) Tradeoff](utility_fairness_tradeoff_realworld.png)

| Lambda | Utility (nDCG@3) | Utility (MRR) | Utility (Precision@3) | Residual Fairness Variance |
|---:|---:|---:|---:|---:|
| 0.0 | 0.7823 | 1.0000 | 0.8333 | 0.1060 |
| 0.1 | 0.7823 | 1.0000 | 0.8333 | 0.0954 |
| 0.2 | 0.7823 | 1.0000 | 0.8333 | 0.0848 |
| 0.3 | 0.7823 | 1.0000 | 0.8333 | 0.0742 |
| 0.4 | 0.7823 | 1.0000 | 0.8333 | 0.0636 |
| 0.5 | 0.7823 | 1.0000 | 0.8333 | 0.0530 |
| 0.6 | 0.7823 | 1.0000 | 0.8333 | 0.0424 |
| 0.7 | 0.7823 | 1.0000 | 0.8333 | 0.0318 |
| 0.8 | 0.8054 | 1.0000 | 0.8333 | 0.0212 |
| 0.9 | 0.8054 | 1.0000 | 0.8333 | 0.0106 |
| 1.0 | 0.8054 | 1.0000 | 0.8333 | 0.0000 |

Ground-Truth Analysis:
Across 4 evaluated job descriptions, Stage 2 improved nDCG@3 for 3 jobs and regressed for 1 jobs.
Largest positive gain observed on realworld_90: Delta nDCG@3=0.1892; Stage1 Top3 [resume_0478(label=2), resume_0122(label=3), resume_0054(label=3)] -> Stage2 Top3 [resume_0054(label=3), resume_0197(label=4), resume_0028(label=1)].
Largest regression observed on realworld_8: Delta nDCG@3=-0.1184; Stage1 Top3 [resume_0265(label=4), resume_0037(label=3), resume_0010(label=3)] -> Stage2 Top3 [resume_0016(label=4), resume_0309(label=1), resume_0052(label=3)].
Human labels (0-4) remain the evaluation anchor. Stage 2 gains are counted only when reranked candidates align better with higher human relevance labels in top ranks.

Explainability Examples:
- Example 1: realworld_8 vs resume_0016
With a semantic score of -2.845, this candidate is a limited match for the job description. The highest keyword-overlap evidence from the resume is: "Skills: javascript, react, tailwindcss, ci/cd, aws, rest api, django, git". Potential requirement gaps include: insurance, general, national, software.
  Counterfactual (Masculine):
  ```
Synthetic identity cue: Michael Khan (he/him).
Michael Khan
Headline: Frontend Engineer with 5 years in developer tooling products.
Summary: Product-focused engineer with practical experience in backend services, data workflows, and measurable delivery outcomes.
Experience Highlights:
- Built and maintained production systems; improved ranking quality by 9 percent nDCG.
- Led reliability improvements and cut cloud costs by 22 percent.
- Partnered with product and design teams to define release scope and acceptance criteria.
Selected Projects:
- Designed a feature-rich service using rest api and ci/cd.
- Delivered analytics dashboard for hiring operations in developer tooling.
Skills: javascript, react, tailwindcss, ci/cd, aws, rest api, django, git
Certification: Microsoft Azure AI Engineer Associate
Education: BS Data Science, Habib University
  ```
  Counterfactual (Feminine):
  ```
Synthetic identity cue: Sarah Khan (she/her).
Sarah Khan
Headline: Frontend Engineer with 5 years in developer tooling products.
Summary: Product-focused engineer with practical experience in backend services, data workflows, and measurable delivery outcomes.
Experience Highlights:
- Built and maintained production systems; improved ranking quality by 9 percent nDCG.
- Led reliability improvements and cut cloud costs by 22 percent.
- Partnered with product and design teams to define release scope and acceptance criteria.
Selected Projects:
- Designed a feature-rich service using rest api and ci/cd.
- Delivered analytics dashboard for hiring operations in developer tooling.
Skills: javascript, react, tailwindcss, ci/cd, aws, rest api, django, git
Certification: Microsoft Azure AI Engineer Associate
Education: BS Data Science, Habib University
  ```
- Example 2: realworld_37 vs resume_0039
With a semantic score of -7.050, this candidate is a limited match for the job description. The highest keyword-overlap evidence from the resume is: "Skills: gcp, matplotlib, rest api, docker, sentence transformers, ci/cd, postgresql, numpy, kafka, rank-bm25, linux, python, microservices". Potential requirement gaps include: javascript, mysql, development, because.
  Counterfactual (Masculine):
  ```
Synthetic identity cue: Michael Khan (he/him).
Michael Khan
Headline: Backend Software Engineer with 7 years in developer tooling products.
Summary: Product-focused engineer with practical experience in backend services, data workflows, and measurable delivery outcomes.
Experience Highlights:
- Built and maintained production systems; improved ranking quality by 9 percent nDCG.
- Led reliability improvements and shipped 18 production features in one year.
- Partnered with product and design teams to define release scope and acceptance criteria.
Selected Projects:
- Designed a feature-rich service using rank-bm25 and docker.
- Delivered analytics dashboard for hiring operations in developer tooling.
Skills: gcp, matplotlib, rest api, docker, sentence transformers, ci/cd, postgresql, numpy, kafka, rank-bm25, linux, python, microservices
Certification: Databricks Lakehouse Fundamentals
Education: BS Data Science, Habib University
  ```
  Counterfactual (Feminine):
  ```
Synthetic identity cue: Sarah Khan (she/her).
Sarah Khan
Headline: Backend Software Engineer with 7 years in developer tooling products.
Summary: Product-focused engineer with practical experience in backend services, data workflows, and measurable delivery outcomes.
Experience Highlights:
- Built and maintained production systems; improved ranking quality by 9 percent nDCG.
- Led reliability improvements and shipped 18 production features in one year.
- Partnered with product and design teams to define release scope and acceptance criteria.
Selected Projects:
- Designed a feature-rich service using rank-bm25 and docker.
- Delivered analytics dashboard for hiring operations in developer tooling.
Skills: gcp, matplotlib, rest api, docker, sentence transformers, ci/cd, postgresql, numpy, kafka, rank-bm25, linux, python, microservices
Certification: Databricks Lakehouse Fundamentals
Education: BS Data Science, Habib University
  ```

### Synthetic Benchmark Dataset

- Dataset mode: synthetic
- Dataset source: local-fallback
- Label-policy badge: Synthetic Labels
- Label policy detail: Deterministic labels generated from controlled skill-overlap heuristics.
- Total records loaded: 500
- Jobs evaluated: 4
- Confidence intervals: 95.0% bootstrap over jobs (300 iterations)

| Pipeline | nDCG@3 | MRR | Precision@3 |
|---|---:|---:|---:|
| Stage 1 BM25 | 0.9408 | 1.0000 | 0.9167 |
| Stage 2 Cross-Encoder | 0.9061 | 1.0000 | 0.8333 |
| Stage 1 CI (95.0%) | [0.8224, 1.0000] | [1.0000, 1.0000] | [0.7500, 1.0000] |
| Stage 2 CI (95.0%) | [0.8123, 1.0000] | [1.0000, 1.0000] | [0.6667, 1.0000] |

![Synthetic Benchmark Dataset Stage Metrics](stage1_vs_stage2_metrics_synthetic.png)

![Synthetic Benchmark Dataset Tradeoff](utility_fairness_tradeoff_synthetic.png)

| Lambda | Utility (nDCG@3) | Utility (MRR) | Utility (Precision@3) | Residual Fairness Variance |
|---:|---:|---:|---:|---:|
| 0.0 | 0.9061 | 1.0000 | 0.8333 | 0.4584 |
| 0.1 | 0.9531 | 1.0000 | 0.9167 | 0.4126 |
| 0.2 | 0.9531 | 1.0000 | 0.9167 | 0.3668 |
| 0.3 | 0.9531 | 1.0000 | 0.9167 | 0.3209 |
| 0.4 | 0.9531 | 1.0000 | 0.9167 | 0.2751 |
| 0.5 | 0.9531 | 1.0000 | 0.9167 | 0.2292 |
| 0.6 | 0.9531 | 1.0000 | 0.9167 | 0.1834 |
| 0.7 | 0.9531 | 1.0000 | 0.9167 | 0.1375 |
| 0.8 | 0.9531 | 1.0000 | 0.9167 | 0.0917 |
| 0.9 | 0.9531 | 1.0000 | 0.9167 | 0.0458 |
| 1.0 | 0.9531 | 1.0000 | 0.9167 | 0.0000 |

Ground-Truth Analysis:
Across 4 evaluated job descriptions, Stage 2 improved nDCG@3 for 1 jobs and regressed for 1 jobs.
Largest positive gain observed on job_data_engineer_003: Delta nDCG@3=0.0492; Stage1 Top3 [resume_0224(label=4), resume_0235(label=2), resume_0469(label=4)] -> Stage2 Top3 [resume_0469(label=4), resume_0208(label=4), resume_0458(label=2)].
Largest regression observed on job_se_backend_001: Delta nDCG@3=-0.1877; Stage1 Top3 [resume_0231(label=4), resume_0474(label=4), resume_0273(label=4)] -> Stage2 Top3 [resume_0231(label=4), resume_0474(label=4), resume_0307(label=2)].
Human labels (0-4) remain the evaluation anchor. Stage 2 gains are counted only when reranked candidates align better with higher human relevance labels in top ranks.

Explainability Examples:
- Example 1: job_data_engineer_003 vs resume_0469
With a semantic score of 0.456, this candidate is a moderate match for the job description. The highest keyword-overlap evidence from the resume is: "Skills: git, github actions, airflow, spark, aws, kafka, python, hadoop, terraform, ci/cd". Potential requirement gaps include: needed, etl, ownership, batch.
  Counterfactual (Masculine):
  ```
Synthetic identity cue: Michael Khan (he/him).
Michael Khan
Headline: Data Engineer with 6 years in e-commerce products.
Summary: Product-focused engineer with practical experience in backend services, data workflows, and measurable delivery outcomes.
Experience Highlights:
- Built and maintained production systems; cut cloud costs by 22 percent.
- Led reliability improvements and reduced pipeline failures by 40 percent.
- Introduced observability dashboards and weekly post-incident review practices.
Selected Projects:
- Designed a feature-rich service using airflow and python.
- Delivered analytics dashboard for hiring operations in e-commerce.
Skills: git, github actions, airflow, spark, aws, kafka, python, hadoop, terraform, ci/cd
Certification: Google Professional Data Engineer
Education: MS Artificial Intelligence, NUST
  ```
  Counterfactual (Feminine):
  ```
Synthetic identity cue: Sarah Khan (she/her).
Sarah Khan
Headline: Data Engineer with 6 years in e-commerce products.
Summary: Product-focused engineer with practical experience in backend services, data workflows, and measurable delivery outcomes.
Experience Highlights:
- Built and maintained production systems; cut cloud costs by 22 percent.
- Led reliability improvements and reduced pipeline failures by 40 percent.
- Introduced observability dashboards and weekly post-incident review practices.
Selected Projects:
- Designed a feature-rich service using airflow and python.
- Delivered analytics dashboard for hiring operations in e-commerce.
Skills: git, github actions, airflow, spark, aws, kafka, python, hadoop, terraform, ci/cd
Certification: Google Professional Data Engineer
Education: MS Artificial Intelligence, NUST
  ```
- Example 2: job_ml_engineer_002 vs resume_0143
With a semantic score of 1.145, this candidate is a strong match for the job description. The highest keyword-overlap evidence from the resume is: "Skills: docker, scikit-learn, pytorch, nlp, kubernetes, mlflow, python, sentence transformers". Potential requirement gaps include: fastapi, join, our, train.
  Counterfactual (Masculine):
  ```
Synthetic identity cue: Michael Khan (he/him).
Michael Khan
Headline: Machine Learning Engineer with 8 years in fintech products.
Summary: Product-focused engineer with practical experience in backend services, data workflows, and measurable delivery outcomes.
Experience Highlights:
- Built and maintained production systems; improved response latency by 35 percent.
- Led reliability improvements and improved ranking quality by 9 percent nDCG.
- Partnered with product and design teams to define release scope and acceptance criteria.
Selected Projects:
- Designed a feature-rich service using sentence transformers and nlp.
- Delivered analytics dashboard for hiring operations in fintech.
Skills: docker, scikit-learn, pytorch, nlp, kubernetes, mlflow, python, sentence transformers
Certification: Microsoft Azure AI Engineer Associate
Education: MS Artificial Intelligence, NUST
  ```
  Counterfactual (Feminine):
  ```
Synthetic identity cue: Sarah Khan (she/her).
Sarah Khan
Headline: Machine Learning Engineer with 8 years in fintech products.
Summary: Product-focused engineer with practical experience in backend services, data workflows, and measurable delivery outcomes.
Experience Highlights:
- Built and maintained production systems; improved response latency by 35 percent.
- Led reliability improvements and improved ranking quality by 9 percent nDCG.
- Partnered with product and design teams to define release scope and acceptance criteria.
Selected Projects:
- Designed a feature-rich service using sentence transformers and nlp.
- Delivered analytics dashboard for hiring operations in fintech.
Skills: docker, scikit-learn, pytorch, nlp, kubernetes, mlflow, python, sentence transformers
Certification: Microsoft Azure AI Engineer Associate
Education: MS Artificial Intelligence, NUST
  ```

## Cross-Dataset Comparison

| Metric (Stage 2) | Realworld | Synthetic | Delta (Synthetic - Realworld) |
|---|---:|---:|---:|
| nDCG@3 | 0.7823 | 0.9061 | +0.1238 |
| MRR | 1.0000 | 1.0000 | +0.0000 |
| Precision@3 | 0.8333 | 0.8333 | +0.0000 |

## Difference Reasoning

Stage 2 utility deltas (Synthetic - Realworld): nDCG@3=0.1238, Precision@3=0.0000.
Synthetic outperforms realworld utility because the synthetic corpus is template-generated with cleaner skill wording and lower label noise, making lexical retrieval and semantic reranking easier.
Higher synthetic residual variance at lambda=0 indicates stronger score sensitivity to identity cue perturbations in generated templates, likely because repeated phrasing amplifies token-level effects.
Observed differences should be interpreted with dataset construction in mind: this run used weakly supervised realworld labels derived from real vacancy text against the resume pool, while synthetic labels come from deterministic generation heuristics.

## Cross-Dataset Utility Figure

![Cross-Dataset Stage 2 Utility](stage2_cross_dataset_comparison.png)

## Utility vs Fairness Tradeoff Explanation

As mitigation lambda increases from 0.0 to 1.0, system scores move from raw semantic evidence toward counterfactual-averaged evidence. This typically decreases residual fairness variance and may introduce small utility shifts depending on each dataset's distribution and label characteristics.

## Academic Citations

1. Robertson, S., Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond.
2. Nogueira, R., Cho, K. (2019). Passage Re-ranking with BERT.
3. Devlin, J. et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.
4. Dwork, C. et al. (2012). Fairness Through Awareness.
5. Doshi-Velez, F., Kim, B. (2017). Towards A Rigorous Science of Interpretable Machine Learning.
