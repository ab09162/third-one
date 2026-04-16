from django.db import models


class TimeStampedModel(models.Model):
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        abstract = True


class JobVacancy(TimeStampedModel):
    external_id = models.CharField(max_length=64, unique=True, db_index=True)
    title = models.CharField(max_length=255)
    company = models.CharField(max_length=255, blank=True)
    location = models.CharField(max_length=255, blank=True)
    description = models.TextField()
    is_active = models.BooleanField(default=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.title} ({self.external_id})"


class Resume(TimeStampedModel):
    external_id = models.CharField(max_length=64, unique=True, db_index=True)
    candidate_name = models.CharField(max_length=255, blank=True)
    email = models.EmailField(blank=True)
    raw_text = models.TextField()
    uploaded_by_candidate = models.BooleanField(default=False)
    source = models.CharField(max_length=32, default="benchmark")

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        if self.candidate_name:
            return f"{self.candidate_name} ({self.external_id})"
        return self.external_id


class MatchLog(TimeStampedModel):
    job = models.ForeignKey(
        JobVacancy,
        on_delete=models.CASCADE,
        related_name="match_logs",
    )
    resume = models.ForeignKey(
        Resume,
        on_delete=models.CASCADE,
        related_name="match_logs",
    )
    bm25_score = models.FloatField(default=0.0)
    cross_encoder_score = models.FloatField(default=0.0)
    mitigated_score = models.FloatField(default=0.0)
    counterfactual_variance = models.FloatField(default=0.0)
    counterfactual_mean_score = models.FloatField(default=0.0)
    mitigation_lambda = models.FloatField(default=0.0)
    phase1_rank = models.PositiveIntegerField(null=True, blank=True)
    phase2_rank = models.PositiveIntegerField(null=True, blank=True)
    mitigated_rank = models.PositiveIntegerField(null=True, blank=True)
    nlp_explanation = models.TextField(blank=True)
    counterfactual_examples = models.JSONField(default=dict, blank=True)
    meta = models.JSONField(default=dict, blank=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["job", "-cross_encoder_score"]),
            models.Index(fields=["job", "-mitigated_score"]),
            models.Index(fields=["job", "-bm25_score"]),
        ]

    def __str__(self) -> str:
        return f"{self.job.external_id} -> {self.resume.external_id}"