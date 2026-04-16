from __future__ import annotations

from django import forms


class RecruiterJDForm(forms.Form):
    dataset_mode = forms.ChoiceField(required=True)
    strict_realworld = forms.BooleanField(required=False, initial=False)
    job_external_id = forms.ChoiceField(required=False)
    custom_jd_title = forms.CharField(max_length=255, required=False)
    custom_jd_text = forms.CharField(required=False, widget=forms.Textarea)
    jd_file = forms.FileField(required=False)

    def __init__(
        self,
        *args,
        job_choices: list[tuple[str, str]] | None = None,
        dataset_choices: list[tuple[str, str]] | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.fields["dataset_mode"].choices = dataset_choices or [
            ("realworld", "Realworld Dataset (Natalia Vanetik)"),
            ("synthetic", "Synthetic Benchmark Dataset"),
        ]
        self.fields["job_external_id"].choices = [
            ("", "Select a benchmark job description"),
            *(job_choices or []),
        ]

        self.fields["dataset_mode"].widget.attrs.update(
            {
                "class": "w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm",
            }
        )
        self.fields["strict_realworld"].widget.attrs.update(
            {
                "class": "h-4 w-4 rounded border-slate-300 text-tide focus:ring-tide",
            }
        )

        self.fields["job_external_id"].widget.attrs.update(
            {
                "class": "w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm",
            }
        )
        self.fields["custom_jd_title"].widget.attrs.update(
            {
                "placeholder": "Custom JD title (optional)",
                "class": "w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm",
            }
        )
        self.fields["custom_jd_text"].widget.attrs.update(
            {
                "rows": 6,
                "placeholder": "Paste a custom job description, or select from the benchmark list above.",
                "class": "w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm leading-relaxed",
            }
        )
        self.fields["jd_file"].widget.attrs.update(
            {
                "class": "block w-full text-sm text-slate-700",
                "accept": ".txt,.md",
            }
        )

    @staticmethod
    def _decode_file(uploaded_file) -> str:
        if not uploaded_file:
            return ""

        raw_bytes = uploaded_file.read()
        uploaded_file.seek(0)

        for encoding in ("utf-8", "latin-1"):
            try:
                return raw_bytes.decode(encoding)
            except UnicodeDecodeError:
                continue

        return raw_bytes.decode("utf-8", errors="ignore")

    def clean(self):
        cleaned = super().clean()
        selected_job = (cleaned.get("job_external_id") or "").strip()
        custom_text = (cleaned.get("custom_jd_text") or "").strip()
        uploaded_file = cleaned.get("jd_file")
        decoded_file_text = self._decode_file(uploaded_file).strip() if uploaded_file else ""

        if custom_text and decoded_file_text:
            resolved_custom_text = custom_text + "\n\n" + decoded_file_text
        else:
            resolved_custom_text = custom_text or decoded_file_text

        if not selected_job and not resolved_custom_text:
            raise forms.ValidationError(
                "Select a benchmark job or provide a custom job description to continue."
            )

        if resolved_custom_text and len(resolved_custom_text) < 40:
            self.add_error(
                "custom_jd_text",
                "Custom job description should be at least 40 characters for reliable ranking.",
            )

        cleaned["resolved_jd_text"] = resolved_custom_text

        return cleaned


class MitigationForm(forms.Form):
    mitigation_lambda = forms.FloatField(min_value=0.0, max_value=1.0, initial=0.0)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["mitigation_lambda"].widget.attrs.update(
            {
                "type": "range",
                "step": "0.01",
                "min": "0",
                "max": "1",
                "class": "h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200",
            }
        )


class CandidateScoringForm(forms.Form):
    job_external_id = forms.ChoiceField(required=True)
    resume_text = forms.CharField(required=False, widget=forms.Textarea)
    resume_file = forms.FileField(required=False)

    def __init__(self, *args, job_choices: list[tuple[str, str]] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["job_external_id"].choices = job_choices or []

        self.fields["job_external_id"].widget.attrs.update(
            {
                "class": "w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm",
            }
        )
        self.fields["resume_text"].widget.attrs.update(
            {
                "rows": 10,
                "placeholder": "Paste your resume text here, or upload a text file below.",
                "class": "w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm leading-relaxed",
            }
        )
        self.fields["resume_file"].widget.attrs.update(
            {
                "class": "block w-full text-sm text-slate-700",
                "accept": ".txt,.md",
            }
        )

    @staticmethod
    def _decode_file(uploaded_file) -> str:
        if not uploaded_file:
            return ""

        raw_bytes = uploaded_file.read()
        uploaded_file.seek(0)

        for encoding in ("utf-8", "latin-1"):
            try:
                return raw_bytes.decode(encoding)
            except UnicodeDecodeError:
                continue

        return raw_bytes.decode("utf-8", errors="ignore")

    def clean(self):
        cleaned = super().clean()
        raw_text = (cleaned.get("resume_text") or "").strip()
        uploaded_file = cleaned.get("resume_file")
        decoded = self._decode_file(uploaded_file).strip() if uploaded_file else ""

        if decoded and raw_text:
            combined = raw_text + "\n\n" + decoded
        else:
            combined = raw_text or decoded

        if not combined:
            raise forms.ValidationError(
                "Provide resume text directly or upload a plain-text resume file."
            )

        cleaned["parsed_resume_text"] = combined
        return cleaned
