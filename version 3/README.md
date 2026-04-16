# FairMatch-Audit

**Authors:** Ameer Hamza Baloch, Javaria Rizwan (Habib University)  
**Program Context:** High-stakes CS capstone with Responsible AI and empirical evaluation focus.

## 1-Line Description
FairMatch-Audit is an auditable, two-stage AI hiring pipeline with fairness probing, mitigation controls, and a reverse marketplace where candidates can inspect employer-level audit behavior.

## Abstract
FairMatch-Audit implements a transparent resume-to-job matching system designed for practical hiring use and academic-grade auditing. The ranking pipeline uses **Stage 1 BM25 retrieval** to shortlist candidates and **Stage 2 Cross-Encoder reranking** for semantic precision. Every semantic decision is paired with deterministic local explainability and synthetic counterfactual fairness probes (identity cue perturbations), followed by optional score mitigation:

$Mitigated\ Score = (1 - \lambda) \cdot Original\ Score + \lambda \cdot Counterfactual\ Mean$

The system includes two user-facing portals:
- Recruiter Portal: stepwise transparency, deep evidence, fairness controls
- Candidate Portal (Reverse Marketplace): employer audit visibility and predictive resume scoring

---

## Architecture Overview

### Phase 1: Data Infrastructure
- Data loader in [matching/data_loader.py](matching/data_loader.py)
  - Supports explicit dataset modes: realworld (`NataliaVanetik/vacancy-resume-matching-dataset`) and synthetic benchmark
  - Realworld mode fetches/parses Natalia Vanetik data with cache support
  - Synthetic mode uses local benchmark generation in [data/sample_benchmark.csv](data/sample_benchmark.csv)
  - Provides raw user test resumes in [data/sample_resumes.txt](data/sample_resumes.txt)
- Core models in [matching/models.py](matching/models.py)
  - `JobVacancy`
  - `Resume`
  - `MatchLog` with full audit fields:
    - `bm25_score`
    - `cross_encoder_score`
    - `mitigated_score`
    - `counterfactual_variance`
    - `nlp_explanation`

### Phase 2: Two-Stage Ranking
- Service layer in [matching/ml_services.py](matching/ml_services.py)
  - Stage 1 BM25 top-15 retrieval
  - Stage 2 Cross-Encoder reranking using `cross-encoder/ms-marco-MiniLM-L-6-v2`

### Phase 3: Explainability + Fairness
- Local deterministic explanation engine in [matching/ml_services.py](matching/ml_services.py)
  - Context sentence from semantic score
  - Evidence sentence extraction via keyword overlap
  - Gap analysis via missing JD terms/skills
- Counterfactual probe in [matching/ml_services.py](matching/ml_services.py)
  - Generates masculine/feminine counterfactual text variants
  - Computes mean absolute score delta and rank sensitivity
- Mitigation layer in [matching/ml_services.py](matching/ml_services.py)
  - Lambda-controlled post-processing formula

### Phase 4: Web UI (Django + Tailwind)
- Views in [matching/views.py](matching/views.py)
- Forms in [matching/forms.py](matching/forms.py)
- URLs in [matching/urls.py](matching/urls.py)
- Templates:
  - [matching/templates/matching/recruiter_dashboard.html](matching/templates/matching/recruiter_dashboard.html)
  - [matching/templates/matching/reverse_marketplace.html](matching/templates/matching/reverse_marketplace.html)
  - [matching/templates/matching/base.html](matching/templates/matching/base.html)

### Phase 5: Evaluation + Reporting
- Management command in [matching/management/commands/run_evaluation.py](matching/management/commands/run_evaluation.py)
  - Computes `nDCG@3`, `MRR`, `Precision@3`
  - Compares Stage 1 vs Stage 2 utility
  - Produces utility/fairness tradeoff across lambda values
  - Generates chart artifacts and final report markdown/PDF (optional if `reportlab` installed)

---

## Tech Stack
- Python 3.11+
- Django 5.x
- SQLite (development)
- TailwindCSS (CDN in templates)
- sentence-transformers
- rank-bm25
- matplotlib
- Optional PDF export: reportlab

---

## Setup and Installation

### 1. Create and activate environment
```bash
python -m venv .venv
.venv\Scripts\activate
```

### 2. Install dependencies
```bash
pip install "Django>=5,<6" sentence-transformers rank-bm25 matplotlib reportlab
```

### 3. Ensure app is registered
Add `matching` to `INSTALLED_APPS` in your Django settings file.

### 4. Ensure routing is included
Include `matching.urls` in your project `urls.py`, for example:
```python
from django.urls import include, path

urlpatterns = [
    path("", include("matching.urls")),
]
```

### 5. Create migrations and migrate
```bash
python manage.py makemigrations matching
python manage.py migrate
```

---

## Execution Instructions

### Run the web app
```bash
python manage.py runserver
```

### Recruiter Portal
Open `/recruiter/`:
- Step 1: Choose dataset mode (**Realworld** or **Synthetic**), then select/upload/paste JD and run BM25 top-15 retrieval
- Optional: enable **Strict realworld mode (human labels only)** to disable weak-label fallback while in realworld mode
- Step 2: Click **Run Semantic Reranking (Phase 2)**
- Apply mitigation with lambda slider and **Apply Mitigation**
- Expand candidates to view explanation + generated counterfactual text

### Reverse Marketplace
Open `/marketplace/`:
- Browse public audit board (counterfactual consistency/transparency)
- Upload/paste resume for predictive score and explanation

### Run empirical evaluation
```bash
python manage.py run_evaluation --dataset-mode both --top-k 15 --max-jobs 12 --max-resumes-per-job 140 --output-dir reports
```

Strict realworld example (disables weak labels):
```bash
python manage.py run_evaluation --dataset-mode both --strict-realworld --bootstrap-iterations 1000 --bootstrap-confidence 95 --output-dir reports
```

Dataset mode options:
- `both` (default): evaluates both realworld and synthetic, then generates comparative report
- `realworld`: evaluates only the realworld dataset
- `synthetic`: evaluates only the synthetic dataset

Additional options:
- `--strict-realworld`: disables weak-label fallback for realworld mode; if human-labeled records are unavailable, realworld is reported as unavailable.
- `--bootstrap-iterations`: bootstrap resample count for confidence intervals (default `1000`).
- `--bootstrap-confidence`: confidence level for CIs in percent (default `95`).

Realworld label note:
- If fully paired resume-job labels are unavailable from the target repository at runtime, the system transparently builds a weakly labeled realworld benchmark using authentic vacancy text and deterministic lexical-coverage percentile labeling over the resume pool.
- The report explicitly records this label policy so evaluators can distinguish weak supervision from dataset-provided labels.
- In strict mode, this fallback is disabled to prevent weak supervision from entering utility comparisons.

Expected outputs in `reports/`:
- `stage1_vs_stage2_metrics_realworld.png` (when available)
- `stage1_vs_stage2_metrics_synthetic.png`
- `utility_fairness_tradeoff_realworld.png` (when available)
- `utility_fairness_tradeoff_synthetic.png`
- `stage2_cross_dataset_comparison.png` (generated when both datasets are available)
- `FairMatch_Audit_Final_Report.md`
- `FairMatch_Audit_Final_Report.pdf` (if `reportlab` is installed)

---

## Presentation Guide (Live Demo Simulation)

### Why this is needed
The Cross-Encoder model is often robust to shallow identity cue swaps, so original and counterfactual scores may be very close. This is good for fairness, but it can make mitigation slider impact visually subtle during a live demo.

### Exact temporary edit for demonstration
Modify this exact line in [matching/ml_services.py](matching/ml_services.py#L583):
- Current line computes the real counterfactual mean from probe scores.
- For demo-only exaggeration, temporarily replace it with:

```python
counterfactual_mean = float(original_score) * 0.8
```

After presentation, revert to the original implementation.

---

## Responsible AI Notes
- Explanations are deterministic and local (no external LLM APIs).
- Counterfactual probes are synthetic tests, not causal proof.
- Audit outputs should support human-in-the-loop decisions, not autonomous hiring decisions.

---

## Academic Evaluation Notes
- Utility is measured against human labels (`0..4`) via:
  - nDCG@3
  - MRR
  - Precision@3
- Baseline-vs-reranker comparison is explicit and visualized.
- Utility-fairness tradeoff across lambda values is documented in both figure and table form in final report.

---

## Citation Starters
- Robertson & Zaragoza (2009), BM25 and probabilistic relevance
- Nogueira & Cho (2019), BERT reranking
- Devlin et al. (2019), BERT
- Doshi-Velez & Kim (2017), interpretability foundations
- Dwork et al. (2012), fairness in ML

---

## Current Repository Layout
- [matching/models.py](matching/models.py)
- [matching/data_loader.py](matching/data_loader.py)
- [matching/ml_services.py](matching/ml_services.py)
- [matching/forms.py](matching/forms.py)
- [matching/views.py](matching/views.py)
- [matching/urls.py](matching/urls.py)
- [matching/management/commands/run_evaluation.py](matching/management/commands/run_evaluation.py)
- [matching/templates/matching/recruiter_dashboard.html](matching/templates/matching/recruiter_dashboard.html)
- [matching/templates/matching/reverse_marketplace.html](matching/templates/matching/reverse_marketplace.html)
- [data/sample_resumes.txt](data/sample_resumes.txt)
