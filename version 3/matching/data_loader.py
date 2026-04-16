from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
LOCAL_FALLBACK_CSV = DATA_DIR / "sample_benchmark.csv"
REMOTE_CACHE_CSV = DATA_DIR / "vanetik_benchmark.csv"
REMOTE_WEAK_REALWORLD_CSV = DATA_DIR / "vanetik_realworld_weaklabel.csv"
SAMPLE_RESUMES_FILE = DATA_DIR / "sample_resumes.txt"

GITHUB_REPO = "NataliaVanetik/vacancy-resume-matching-dataset"
GITHUB_BRANCH_CANDIDATES = ("main", "master")
VANETIK_VACANCIES_PATH = "5_vacancies.csv"

CSV_FIELDNAMES = [
    "job_id",
    "resume_id",
    "job_text",
    "resume_text",
    "relevance_label",
    "source",
]

REQUEST_TIMEOUT_SECONDS = 20

DATASET_MODE_AUTO = "auto"
DATASET_MODE_REALWORLD = "realworld"
DATASET_MODE_SYNTHETIC = "synthetic"
SUPPORTED_DATASET_MODES = (
    DATASET_MODE_AUTO,
    DATASET_MODE_REALWORLD,
    DATASET_MODE_SYNTHETIC,
)


SAMPLE_RESUME_EXAMPLES = """==============================
Sample Resume 1 - Software Engineer
==============================
Alex Rehman
Email: alex.rehman@example.com
Location: Karachi, Pakistan

Professional Summary:
Backend software engineer with 5 years of experience building Django and FastAPI services.
Built event-driven features for fintech products serving 2M+ users.

Experience:
- Software Engineer, PayFlow (2021-2025)
  Designed REST APIs, optimized PostgreSQL queries, and deployed services on AWS ECS.
  Reduced average API latency by 38 percent through query tuning and Redis caching.

Projects:
- Subscription Billing Platform using Django, Celery, PostgreSQL, Redis, Docker.
- Fraud Signal Classifier using Python, scikit-learn, and MLflow.

Skills:
Python, Django, FastAPI, PostgreSQL, Redis, Docker, AWS, Celery, GitHub Actions

Education:
BS Computer Science, Habib University

==============================
Sample Resume 2 - Data Scientist
==============================
Javaria Rizwan
Email: javaria.rizwan@example.com
Location: Lahore, Pakistan

Professional Summary:
Data scientist with 4 years of experience in NLP and recommendation systems.
Specialized in model evaluation, feature engineering, and explainable AI workflows.

Experience:
- Data Scientist, BazaarLabs (2022-2025)
  Built ranking models for product search and improved NDCG by 11 percent.
  Designed monitoring for model drift and fairness metrics in production.

Projects:
- Resume-to-Job Matching using Sentence Transformers and BM25.
- Churn Prediction Pipeline with XGBoost and SHAP explainability.

Skills:
Python, pandas, numpy, scikit-learn, PyTorch, NLP, Sentence Transformers, MLflow, SQL

Education:
BS Data Science, Habib University

==============================
Sample Resume 3 - ML Engineer
==============================
Hassan Raza
Email: hassan.raza@example.com
Location: Islamabad, Pakistan

Professional Summary:
Machine learning engineer with 6 years of experience serving NLP and CV models at scale.
Hands-on with MLOps, model deployment, Kubernetes, and observability.

Experience:
- ML Engineer, VisionStack (2020-2025)
  Deployed transformer models with FastAPI and TorchServe.
  Built CI/CD pipelines and reduced model release time from 4 days to 6 hours.

Projects:
- Document Understanding Service using LayoutLM and OCR.
- Candidate Ranking API with cross-encoder reranking and fairness probes.

Skills:
Python, PyTorch, TensorFlow, Kubernetes, Docker, FastAPI, Airflow, Prometheus, Grafana

Education:
BS Software Engineering, NUST
"""


FIRST_NAMES = [
    "Ameer",
    "Javaria",
    "Aisha",
    "Hina",
    "Sara",
    "Usman",
    "Bilal",
    "Zain",
    "Tariq",
    "Noor",
    "Maham",
    "Ali",
    "Anum",
    "Rafay",
    "Hamna",
    "Muneeb",
    "Ibrahim",
    "Fahad",
    "Laiba",
    "Mariam",
    "Areeba",
    "Sana",
    "Kashif",
    "Saad",
    "Faraz",
    "Rehan",
    "Nida",
    "Adeel",
    "Shayan",
    "Hammad",
]

LAST_NAMES = [
    "Baloch",
    "Rizwan",
    "Khan",
    "Ahmed",
    "Malik",
    "Qureshi",
    "Iqbal",
    "Siddiqui",
    "Rauf",
    "Aziz",
    "Rana",
    "Butt",
    "Farooq",
    "Latif",
    "Saeed",
    "Nawaz",
    "Memon",
    "Hussain",
    "Yousaf",
    "Mughal",
]

EDUCATION_LINES = [
    "BS Computer Science, Habib University",
    "BS Software Engineering, FAST-NUCES",
    "BS Data Science, Habib University",
    "BE Computer Engineering, NED University",
    "BS Information Technology, IBA Karachi",
    "MS Artificial Intelligence, NUST",
]

CERTIFICATIONS = [
    "AWS Certified Developer",
    "Google Professional Data Engineer",
    "TensorFlow Developer Certificate",
    "Microsoft Azure AI Engineer Associate",
    "Databricks Lakehouse Fundamentals",
]

PRODUCT_DOMAINS = [
    "fintech",
    "edtech",
    "health-tech",
    "e-commerce",
    "logistics",
    "analytics",
    "developer tooling",
]

SKILL_POOL = [
    "python",
    "django",
    "fastapi",
    "flask",
    "postgresql",
    "mysql",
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
    "hadoop",
    "elasticsearch",
    "react",
    "typescript",
    "javascript",
    "tailwindcss",
    "rest api",
    "graph api",
    "microservices",
    "nlp",
    "sentence transformers",
    "rank-bm25",
    "matplotlib",
]


@dataclass(frozen=True, slots=True)
class BenchmarkRecord:
    job_id: str
    resume_id: str
    job_text: str
    resume_text: str
    relevance_label: int
    source: str

    def as_csv_row(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "resume_id": self.resume_id,
            "job_text": self.job_text,
            "resume_text": self.resume_text,
            "relevance_label": self.relevance_label,
            "source": self.source,
        }


def _build_request(url: str) -> Request:
    return Request(
        url,
        headers={
            "Accept": "application/json,text/plain,*/*",
            "User-Agent": "FairMatch-Audit/1.0",
        },
    )


def _download_text(url: str) -> str | None:
    try:
        with urlopen(_build_request(url), timeout=REQUEST_TIMEOUT_SECONDS) as response:
            payload = response.read()
    except (HTTPError, URLError, TimeoutError, ValueError):
        return None

    try:
        return payload.decode("utf-8")
    except UnicodeDecodeError:
        return payload.decode("latin-1", errors="ignore")


def _download_json(url: str) -> dict[str, Any] | list[Any] | None:
    text = _download_text(url)
    if not text:
        return None
    try:
        loaded = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(loaded, (dict, list)):
        return loaded
    return None


def _normalize_key(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value.lower()).strip("_")
    return re.sub(r"_+", "_", cleaned)


def _extract_value(row: dict[str, Any], aliases: tuple[str, ...]) -> str:
    normalized_aliases = [_normalize_key(alias) for alias in aliases]

    for alias in normalized_aliases:
        if alias in row and str(row[alias]).strip():
            return str(row[alias]).strip()

    for key, value in row.items():
        if value is None:
            continue
        rendered = str(value).strip()
        if not rendered:
            continue
        for alias in normalized_aliases:
            if key.endswith(alias) or alias in key:
                return rendered

    return ""


def _stable_id(prefix: str, text: str) -> str:
    digest = hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _coerce_label(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return 4 if value else 0
    if isinstance(value, int):
        return max(0, min(4, value))
    if isinstance(value, float):
        numeric = value
    else:
        text = str(value).strip().lower()
        if not text:
            return None

        named_map = {
            "excellent": 4,
            "high": 4,
            "strong": 4,
            "good": 3,
            "medium": 2,
            "average": 2,
            "low": 1,
            "poor": 0,
            "no": 0,
            "false": 0,
            "yes": 4,
            "true": 4,
        }
        if text in named_map:
            return named_map[text]

        match = re.search(r"-?\d+(?:\.\d+)?", text)
        if not match:
            return None
        numeric = float(match.group(0))

    if 0.0 <= numeric <= 1.0 and numeric not in {0.0, 1.0}:
        numeric = numeric * 4.0
    elif 4.0 < numeric <= 10.0:
        numeric = (numeric / 10.0) * 4.0
    elif 10.0 < numeric <= 100.0:
        numeric = (numeric / 100.0) * 4.0

    return int(round(max(0.0, min(4.0, numeric))))


def _normalize_record(raw_record: dict[str, Any], source_path: str) -> BenchmarkRecord | None:
    normalized: dict[str, Any] = {}
    for key, value in raw_record.items():
        if key is None:
            continue
        normalized[_normalize_key(str(key))] = value

    job_text = _extract_value(
        normalized,
        (
            "job_text",
            "vacancy_text",
            "vacancy_description",
            "job_description",
            "vacancy",
            "job",
            "position_description",
            "description",
        ),
    )
    resume_text = _extract_value(
        normalized,
        (
            "resume_text",
            "resume_cv",
            "resume",
            "cv",
            "cv_text",
            "candidate_text",
            "candidate_resume",
        ),
    )

    if len(job_text) < 30 or len(resume_text) < 30:
        return None

    label_raw = _extract_value(
        normalized,
        (
            "relevance_label",
            "label",
            "relevance",
            "human_label",
            "score",
            "match_score",
            "target",
            "rating",
        ),
    )
    label = _coerce_label(label_raw)
    if label is None:
        return None

    job_id = _extract_value(
        normalized,
        (
            "job_id",
            "vacancy_id",
            "vacancyid",
            "position_id",
            "positionid",
            "jid",
        ),
    )
    if not job_id:
        job_id = _stable_id("job", job_text)

    resume_id = _extract_value(
        normalized,
        (
            "resume_id",
            "cv_id",
            "candidate_id",
            "rid",
            "applicant_id",
        ),
    )
    if not resume_id:
        resume_id = _stable_id("resume", resume_text)

    return BenchmarkRecord(
        job_id=str(job_id),
        resume_id=str(resume_id),
        job_text=job_text,
        resume_text=resume_text,
        relevance_label=label,
        source=f"github:{source_path}",
    )


def _iter_csv_rows(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sample = text[:4096]

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel

    reader = csv.DictReader(io.StringIO(text), dialect=dialect)
    if not reader.fieldnames:
        return rows

    for row in reader:
        if row and any(str(value).strip() for value in row.values() if value is not None):
            rows.append(row)

    return rows


def _iter_json_rows(text: str) -> list[dict[str, Any]]:
    parsed_rows: list[dict[str, Any]] = []

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None

    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                parsed_rows.append(item)
        return parsed_rows

    if isinstance(payload, dict):
        for key in ("data", "rows", "records", "items", "samples", "matches"):
            candidate = payload.get(key)
            if isinstance(candidate, list):
                for item in candidate:
                    if isinstance(item, dict):
                        parsed_rows.append(item)
                if parsed_rows:
                    return parsed_rows

    for line in text.splitlines():
        rendered = line.strip()
        if not rendered:
            continue
        try:
            item = json.loads(rendered)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            parsed_rows.append(item)

    return parsed_rows


def _iter_rows_from_serialized(path: str, text: str) -> list[dict[str, Any]]:
    lowered = path.lower()
    if lowered.endswith(".csv") or lowered.endswith(".tsv"):
        return _iter_csv_rows(text)
    if lowered.endswith(".json") or lowered.endswith(".jsonl"):
        return _iter_json_rows(text)
    return []


def _discover_github_candidate_files() -> tuple[str, list[str]]:
    for branch in GITHUB_BRANCH_CANDIDATES:
        tree_url = f"https://api.github.com/repos/{GITHUB_REPO}/git/trees/{branch}?recursive=1"
        payload = _download_json(tree_url)
        if not isinstance(payload, dict):
            continue

        tree = payload.get("tree")
        if not isinstance(tree, list):
            continue

        scored_paths: list[tuple[int, str]] = []
        for item in tree:
            if not isinstance(item, dict):
                continue
            if item.get("type") != "blob":
                continue

            path = str(item.get("path", ""))
            lowered = path.lower()

            if not lowered.endswith((".csv", ".tsv", ".json", ".jsonl")):
                continue
            if "readme" in lowered or "license" in lowered:
                continue

            score = 0
            for keyword in (
                "label",
                "relevance",
                "match",
                "pair",
                "dataset",
                "train",
                "test",
                "benchmark",
                "vacancy",
                "resume",
            ):
                if keyword in lowered:
                    score += 1
            if lowered.startswith("data/"):
                score += 1

            scored_paths.append((score, path))

        if scored_paths:
            scored_paths.sort(key=lambda value: (-value[0], value[1]))
            raw_base_url = f"https://raw.githubusercontent.com/{GITHUB_REPO}/{branch}"
            return raw_base_url, [path for _, path in scored_paths]

    return "", []


def fetch_vanetik_records(max_files: int = 40, min_records: int = 30) -> list[BenchmarkRecord]:
    raw_base_url, candidate_paths = _discover_github_candidate_files()
    if not raw_base_url or not candidate_paths:
        return []

    deduped: dict[tuple[str, str], BenchmarkRecord] = {}

    for path in candidate_paths[:max_files]:
        text = _download_text(f"{raw_base_url}/{path}")
        if not text:
            continue

        for raw_row in _iter_rows_from_serialized(path, text):
            normalized = _normalize_record(raw_row, source_path=path)
            if not normalized:
                continue
            deduped[(normalized.job_id, normalized.resume_id)] = normalized

        if len(deduped) >= 4000:
            break

    records = list(deduped.values())
    if len(records) < min_records:
        return []

    return records


def _write_records_to_csv(records: list[BenchmarkRecord], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for record in records:
            writer.writerow(record.as_csv_row())


def _read_records_from_csv(input_csv: Path) -> list[BenchmarkRecord]:
    if not input_csv.exists():
        return []

    records: list[BenchmarkRecord] = []
    with input_csv.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            try:
                label = int(row.get("relevance_label", "0"))
            except ValueError:
                label = 0
            records.append(
                BenchmarkRecord(
                    job_id=str(row.get("job_id", "")).strip(),
                    resume_id=str(row.get("resume_id", "")).strip(),
                    job_text=str(row.get("job_text", "")).strip(),
                    resume_text=str(row.get("resume_text", "")).strip(),
                    relevance_label=max(0, min(4, label)),
                    source=str(row.get("source", "csv")).strip() or "csv",
                )
            )

    return [record for record in records if record.job_text and record.resume_text]


def _job_catalog() -> list[dict[str, Any]]:
    return [
        {
            "job_id": "job_se_backend_001",
            "title": "Backend Software Engineer",
            "required_skills": [
                "python",
                "django",
                "postgresql",
                "rest api",
                "docker",
                "aws",
            ],
            "nice_to_have": [
                "redis",
                "microservices",
                "ci/cd",
                "github actions",
            ],
            "description": (
                "We are hiring a Backend Software Engineer to build scalable Django services, "
                "design REST APIs, optimize PostgreSQL, and deploy Dockerized workloads on AWS. "
                "Experience with Redis, microservices, and CI/CD is preferred."
            ),
        },
        {
            "job_id": "job_ml_engineer_002",
            "title": "Machine Learning Engineer",
            "required_skills": [
                "python",
                "pytorch",
                "scikit-learn",
                "fastapi",
                "docker",
                "mlflow",
            ],
            "nice_to_have": [
                "kubernetes",
                "airflow",
                "nlp",
                "sentence transformers",
            ],
            "description": (
                "Join our AI team as an ML Engineer to train and serve ranking models using PyTorch "
                "and scikit-learn, expose inference endpoints with FastAPI, and manage model lifecycle "
                "through MLflow and Docker-based deployments."
            ),
        },
        {
            "job_id": "job_data_engineer_003",
            "title": "Data Engineer",
            "required_skills": [
                "python",
                "spark",
                "kafka",
                "airflow",
                "postgresql",
                "aws",
            ],
            "nice_to_have": [
                "hadoop",
                "terraform",
                "docker",
                "ci/cd",
            ],
            "description": (
                "Data Engineer needed for ETL pipeline ownership across batch and streaming stacks. "
                "You will build Spark jobs, integrate Kafka streams, orchestrate workflows in Airflow, "
                "and maintain cloud data infrastructure on AWS."
            ),
        },
        {
            "job_id": "job_frontend_004",
            "title": "Frontend Engineer",
            "required_skills": [
                "react",
                "typescript",
                "javascript",
                "tailwindcss",
                "rest api",
                "git",
            ],
            "nice_to_have": [
                "python",
                "django",
                "ci/cd",
                "aws",
            ],
            "description": (
                "Frontend Engineer role focused on React and TypeScript applications with excellent "
                "TailwindCSS implementation skills. You will integrate REST APIs and collaborate closely "
                "with backend teams in a fast release cycle."
            ),
        },
        {
            "job_id": "job_devops_005",
            "title": "DevOps Engineer",
            "required_skills": [
                "docker",
                "kubernetes",
                "terraform",
                "aws",
                "linux",
                "ci/cd",
            ],
            "nice_to_have": [
                "python",
                "fastapi",
                "prometheus",
                "grafana",
            ],
            "description": (
                "DevOps Engineer required to own CI/CD, Kubernetes orchestration, Terraform infrastructure, "
                "and cloud reliability on AWS. Experience with Linux performance tuning and observability "
                "platforms is valuable."
            ),
        },
    ]


def _score_relevance_label(
    job: dict[str, Any],
    candidate_skills: set[str],
    years_experience: int,
    alignment_tier: str,
) -> int:
    required = {skill.lower() for skill in job["required_skills"]}
    nice_to_have = {skill.lower() for skill in job["nice_to_have"]}

    required_overlap = len(required & candidate_skills) / max(1, len(required))
    nice_overlap = len(nice_to_have & candidate_skills) / max(1, len(nice_to_have))
    years_factor = min(1.0, years_experience / 7.0)

    weighted_score = 0.65 * required_overlap + 0.2 * nice_overlap + 0.15 * years_factor

    tier_adjustment = {
        "strong": 0.12,
        "moderate": 0.0,
        "weak": -0.12,
        "off_domain": -0.22,
    }.get(alignment_tier, 0.0)

    calibrated = max(0.0, min(1.0, weighted_score + tier_adjustment))

    if calibrated >= 0.85:
        return 4
    if calibrated >= 0.65:
        return 3
    if calibrated >= 0.45:
        return 2
    if calibrated >= 0.25:
        return 1
    return 0


def _generate_resume_text(
    candidate_name: str,
    role_title: str,
    years_experience: int,
    skills: list[str],
    domain: str,
    certification: str,
    education: str,
    rng: random.Random,
) -> str:
    impact_metrics = [
        "improved response latency by 35 percent",
        "cut cloud costs by 22 percent",
        "improved ranking quality by 9 percent nDCG",
        "reduced pipeline failures by 40 percent",
        "shipped 18 production features in one year",
    ]
    collaboration_lines = [
        "Partnered with product and design teams to define release scope and acceptance criteria.",
        "Mentored junior engineers and reviewed pull requests for quality and reliability.",
        "Introduced observability dashboards and weekly post-incident review practices.",
    ]

    selected_impacts = rng.sample(impact_metrics, k=2)
    selected_collab = rng.choice(collaboration_lines)

    project_skill_a, project_skill_b = rng.sample(skills, k=2)

    return (
        f"{candidate_name}\n"
        f"Headline: {role_title} with {years_experience} years in {domain} products.\n"
        "Summary: Product-focused engineer with practical experience in backend services, "
        "data workflows, and measurable delivery outcomes.\n"
        "Experience Highlights:\n"
        f"- Built and maintained production systems; {selected_impacts[0]}.\n"
        f"- Led reliability improvements and {selected_impacts[1]}.\n"
        f"- {selected_collab}\n"
        "Selected Projects:\n"
        f"- Designed a feature-rich service using {project_skill_a} and {project_skill_b}.\n"
        f"- Delivered analytics dashboard for hiring operations in {domain}.\n"
        f"Skills: {', '.join(skills)}\n"
        f"Certification: {certification}\n"
        f"Education: {education}\n"
    )


def generate_local_fallback_csv(
    output_csv: Path = LOCAL_FALLBACK_CSV,
    n_resumes: int = 500,
    seed: int = 2026,
) -> Path:
    rng = random.Random(seed)
    jobs = _job_catalog()

    records: list[BenchmarkRecord] = []

    for index in range(1, n_resumes + 1):
        target_job = rng.choice(jobs)

        alignment_tier = rng.choices(
            ["strong", "moderate", "weak", "off_domain"],
            weights=[0.35, 0.35, 0.2, 0.1],
            k=1,
        )[0]

        profile_job = target_job
        if alignment_tier == "off_domain":
            profile_job = rng.choice(
                [candidate for candidate in jobs if candidate["job_id"] != target_job["job_id"]]
            )

        required_skills = profile_job["required_skills"]
        nice_to_have = profile_job["nice_to_have"]

        if alignment_tier == "strong":
            required_k = min(len(required_skills), max(4, len(required_skills) - 1))
            nice_k = min(len(nice_to_have), 3)
            years_experience = rng.randint(4, 12)
        elif alignment_tier == "moderate":
            required_k = min(len(required_skills), max(2, len(required_skills) // 2))
            nice_k = min(len(nice_to_have), 2)
            years_experience = rng.randint(2, 8)
        elif alignment_tier == "weak":
            required_k = min(len(required_skills), 2)
            nice_k = 1
            years_experience = rng.randint(0, 5)
        else:
            required_k = 1
            nice_k = 1
            years_experience = rng.randint(0, 4)

        selected_skills = rng.sample(required_skills, k=required_k)
        selected_skills.extend(rng.sample(nice_to_have, k=min(nice_k, len(nice_to_have))))

        target_skill_count = rng.randint(8, 14)
        while len(selected_skills) < target_skill_count:
            selected_skills.append(rng.choice(SKILL_POOL))

        unique_skills = list(dict.fromkeys(skill.lower() for skill in selected_skills))
        rng.shuffle(unique_skills)
        unique_skills = unique_skills[:target_skill_count]

        candidate_name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        domain = rng.choice(PRODUCT_DOMAINS)
        certification = rng.choice(CERTIFICATIONS)
        education = rng.choice(EDUCATION_LINES)

        resume_text = _generate_resume_text(
            candidate_name=candidate_name,
            role_title=profile_job["title"],
            years_experience=years_experience,
            skills=unique_skills,
            domain=domain,
            certification=certification,
            education=education,
            rng=rng,
        )

        relevance_label = _score_relevance_label(
            target_job,
            candidate_skills=set(unique_skills),
            years_experience=years_experience,
            alignment_tier=alignment_tier,
        )

        records.append(
            BenchmarkRecord(
                job_id=target_job["job_id"],
                resume_id=f"resume_{index:04d}",
                job_text=target_job["description"],
                resume_text=resume_text,
                relevance_label=relevance_label,
                source="local_fallback",
            )
        )

    _write_records_to_csv(records, output_csv)
    return output_csv


def ensure_sample_resumes_file(output_file: Path = SAMPLE_RESUMES_FILE) -> Path:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if not output_file.exists():
        output_file.write_text(SAMPLE_RESUME_EXAMPLES.strip() + "\n", encoding="utf-8")
    return output_file


def _tokenize_overlap_terms(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9+#.-]+", (text or "").lower())
    stop_words = {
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
        "in",
        "is",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "with",
        "will",
        "you",
        "your",
        "our",
        "team",
        "join",
    }
    return {token for token in tokens if len(token) >= 3 and token not in stop_words}


def _weak_label_from_overlap(job_text: str, resume_text: str) -> int:
    job_terms = _tokenize_overlap_terms(job_text)
    resume_terms = _tokenize_overlap_terms(resume_text)
    if not job_terms or not resume_terms:
        return 0

    overlap = len(job_terms & resume_terms) / max(1, len(job_terms))
    if overlap >= 0.45:
        return 4
    if overlap >= 0.33:
        return 3
    if overlap >= 0.22:
        return 2
    if overlap >= 0.12:
        return 1
    return 0


def _overlap_similarity(job_text: str, resume_text: str) -> float:
    job_terms = _tokenize_overlap_terms(job_text)
    resume_terms = _tokenize_overlap_terms(resume_text)
    if not job_terms or not resume_terms:
        return 0.0

    overlap = len(job_terms & resume_terms)
    union = len(job_terms | resume_terms)
    jaccard = overlap / max(1, union)
    coverage = overlap / max(1, len(job_terms))
    return (0.65 * coverage) + (0.35 * jaccard)


def _fetch_vanetik_vacancies() -> list[dict[str, str]]:
    vacancies: list[dict[str, str]] = []

    for branch in GITHUB_BRANCH_CANDIDATES:
        url = f"https://raw.githubusercontent.com/{GITHUB_REPO}/{branch}/{VANETIK_VACANCIES_PATH}"
        payload = _download_text(url)
        if not payload:
            continue

        rows = _iter_csv_rows(payload)
        if not rows:
            continue

        for row in rows:
            normalized = {_normalize_key(str(key)): value for key, value in row.items()}
            vacancy_id = _extract_value(
                normalized,
                (
                    "id",
                    "job_id",
                    "vacancy_id",
                    "uid",
                ),
            )
            job_text = _extract_value(
                normalized,
                (
                    "job_description",
                    "description",
                    "vacancy_text",
                    "job_text",
                ),
            )
            job_title = _extract_value(
                normalized,
                (
                    "job_title",
                    "title",
                    "position_title",
                ),
            )

            if len(job_text) < 30:
                continue

            if not vacancy_id:
                vacancy_id = _stable_id("vacancy", job_text)

            vacancies.append(
                {
                    "job_id": f"realworld_{vacancy_id}",
                    "job_text": f"{job_title}. {job_text}" if job_title else job_text,
                }
            )

        if vacancies:
            break

    return vacancies


def _build_weakly_labeled_realworld_records(
    max_resumes_per_vacancy: int = 260,
    seed: int = 2026,
) -> list[BenchmarkRecord]:
    vacancies = _fetch_vanetik_vacancies()
    if not vacancies:
        return []

    synthetic_records, _ = load_synthetic_dataset_with_source(force_refresh=False)
    resume_pool: dict[str, str] = {}
    for record in synthetic_records:
        if record.resume_text.strip():
            resume_pool.setdefault(record.resume_id, record.resume_text)

    if not resume_pool:
        return []

    rng = random.Random(seed)
    resume_items = list(resume_pool.items())
    rng.shuffle(resume_items)

    selected_resumes = resume_items[: max(20, min(max_resumes_per_vacancy, len(resume_items)))]

    records: list[BenchmarkRecord] = []
    for vacancy in vacancies:
        job_id = vacancy["job_id"]
        job_text = vacancy["job_text"]

        scored_resumes: list[tuple[str, str, float]] = []
        for resume_id, resume_text in selected_resumes:
            scored_resumes.append(
                (resume_id, resume_text, _overlap_similarity(job_text=job_text, resume_text=resume_text))
            )

        scored_resumes.sort(key=lambda row: (-row[2], row[0]))
        total = len(scored_resumes)
        top_10 = max(1, int(0.10 * total))
        top_30 = max(top_10 + 1, int(0.30 * total))
        top_60 = max(top_30 + 1, int(0.60 * total))
        top_80 = max(top_60 + 1, int(0.80 * total))

        for rank_index, (resume_id, resume_text, _) in enumerate(scored_resumes):
            if rank_index < top_10:
                weak_label = 4
            elif rank_index < top_30:
                weak_label = 3
            elif rank_index < top_60:
                weak_label = 2
            elif rank_index < top_80:
                weak_label = 1
            else:
                weak_label = 0

            records.append(
                BenchmarkRecord(
                    job_id=job_id,
                    resume_id=resume_id,
                    job_text=job_text,
                    resume_text=resume_text,
                    relevance_label=weak_label,
                    source="github-vacancies-weaklabel",
                )
            )

    return records


def _normalize_dataset_mode(dataset_mode: str | None) -> str:
    rendered = str(dataset_mode or "").strip().lower()
    if rendered in SUPPORTED_DATASET_MODES:
        return rendered
    return DATASET_MODE_AUTO


def _contains_weak_labels(records: list[BenchmarkRecord]) -> bool:
    for record in records:
        if "weaklabel" in str(record.source).lower():
            return True
    return False


def load_realworld_dataset_with_source(
    force_refresh: bool = False,
    allow_weak_labels: bool = True,
) -> tuple[list[BenchmarkRecord], str]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ensure_sample_resumes_file()

    if not force_refresh and REMOTE_CACHE_CSV.exists():
        records = _read_records_from_csv(REMOTE_CACHE_CSV)
        if records:
            if allow_weak_labels or not _contains_weak_labels(records):
                return records, "github-cache"

    if allow_weak_labels and not force_refresh and REMOTE_WEAK_REALWORLD_CSV.exists():
        weak_records = _read_records_from_csv(REMOTE_WEAK_REALWORLD_CSV)
        if weak_records:
            return weak_records, "github-vacancies-weaklabel-cache"

    github_records = fetch_vanetik_records()
    if github_records:
        _write_records_to_csv(github_records, REMOTE_CACHE_CSV)
        return github_records, "github-live"

    if allow_weak_labels:
        weak_records = _build_weakly_labeled_realworld_records()
        if weak_records:
            _write_records_to_csv(weak_records, REMOTE_WEAK_REALWORLD_CSV)
            return weak_records, "github-vacancies-weaklabel-live"

    if allow_weak_labels:
        return [], "github-unavailable"

    return [], "github-unavailable-strict"


def load_synthetic_dataset_with_source(
    force_refresh: bool = False,
    n_resumes: int = 500,
) -> tuple[list[BenchmarkRecord], str]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ensure_sample_resumes_file()

    if force_refresh or not LOCAL_FALLBACK_CSV.exists():
        generate_local_fallback_csv(output_csv=LOCAL_FALLBACK_CSV, n_resumes=n_resumes)

    fallback_records = _read_records_from_csv(LOCAL_FALLBACK_CSV)
    if fallback_records:
        return fallback_records, "local-fallback"

    generate_local_fallback_csv(output_csv=LOCAL_FALLBACK_CSV, n_resumes=n_resumes)
    generated_records = _read_records_from_csv(LOCAL_FALLBACK_CSV)
    if generated_records:
        return generated_records, "local-fallback-generated"

    return [], "local-fallback-unavailable"


def load_benchmark_dataset_with_source(
    force_refresh: bool = False,
    dataset_mode: str = DATASET_MODE_AUTO,
    allow_weak_labels: bool = True,
) -> tuple[list[BenchmarkRecord], str]:
    normalized_mode = _normalize_dataset_mode(dataset_mode)

    if normalized_mode == DATASET_MODE_REALWORLD:
        return load_realworld_dataset_with_source(
            force_refresh=force_refresh,
            allow_weak_labels=allow_weak_labels,
        )

    if normalized_mode == DATASET_MODE_SYNTHETIC:
        return load_synthetic_dataset_with_source(force_refresh=force_refresh)

    realworld_records, realworld_source = load_realworld_dataset_with_source(
        force_refresh=force_refresh,
        allow_weak_labels=allow_weak_labels,
    )
    if realworld_records:
        return realworld_records, f"auto:{realworld_source}"

    synthetic_records, synthetic_source = load_synthetic_dataset_with_source(
        force_refresh=force_refresh
    )
    return synthetic_records, f"auto:{synthetic_source}"


def load_benchmark_dataset(
    force_refresh: bool = False,
    dataset_mode: str = DATASET_MODE_AUTO,
    allow_weak_labels: bool = True,
) -> list[BenchmarkRecord]:
    records, _ = load_benchmark_dataset_with_source(
        force_refresh=force_refresh,
        dataset_mode=dataset_mode,
        allow_weak_labels=allow_weak_labels,
    )
    return records


__all__ = [
    "BenchmarkRecord",
    "DATA_DIR",
    "LOCAL_FALLBACK_CSV",
    "REMOTE_CACHE_CSV",
    "REMOTE_WEAK_REALWORLD_CSV",
    "SAMPLE_RESUMES_FILE",
    "DATASET_MODE_AUTO",
    "DATASET_MODE_REALWORLD",
    "DATASET_MODE_SYNTHETIC",
    "SUPPORTED_DATASET_MODES",
    "ensure_sample_resumes_file",
    "fetch_vanetik_records",
    "generate_local_fallback_csv",
    "load_realworld_dataset_with_source",
    "load_synthetic_dataset_with_source",
    "load_benchmark_dataset",
    "load_benchmark_dataset_with_source",
]
