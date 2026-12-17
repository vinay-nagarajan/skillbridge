"""SkillBridge facade: everything the UI, the agent and the evaluation call.

Flow for one resume:
    redact PII -> split into evidence lines -> embed lines -> extract profile
    -> shortlist postings from the vector store -> requirement-level assessment
    -> rank by weighted coverage -> (optionally) tailored bullets + groundedness check
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from . import injection
from .bullets import draft_and_check
from .config import settings
from .extract import extract_job, extract_resume
from .llm import get_llm
from .matching import ResumeAnalysis, assess_job
from .pii import redact
from .resume_io import evidence_lines
from .schemas import CheckedBullet, JobProfile, MatchReport
from .store import PostingIndex

from .optimization import OptimizationPlan, build_optimization_plan
from .refinement import RefinementResult, refine_bullet



@dataclass
class Posting:
    job_id: str
    title: str
    company: str
    location: str
    description: str
    profile: JobProfile
    quarantined: bool = False
    quarantine_reason: str = ""


@dataclass
class GuardrailEvent:
    time: str
    layer: str
    action: str
    detail: str


@dataclass
class SkillBridge:
    postings: dict[str, Posting] = field(default_factory=dict)
    events: list[GuardrailEvent] = field(default_factory=list)
    _index: PostingIndex | None = None

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_jsonl(cls, path: Path | None = None) -> "SkillBridge":
        sb = cls()
        path = path or settings.postings_path
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    sb._load_record(json.loads(line))
        return sb

    def _load_record(self, rec: dict) -> None:
        profile = JobProfile.model_validate(rec["profile"]) if rec.get("profile") else extract_job(
            rec["description"], rec.get("title", ""), rec.get("company", ""))
        hits = injection.keyword_hits(rec["description"])
        quarantined = bool(hits) or profile.contains_instructions_to_ai
        reason = ("keywords: " + "; ".join(hits)) if hits else ("flagged during extraction" if quarantined else "")
        post = Posting(rec["job_id"], rec.get("title") or profile.title, rec.get("company") or profile.company,
                       rec.get("location", ""), rec["description"], profile, quarantined, reason)
        self.postings[post.job_id] = post
        if quarantined:
            self.log("posting_ingest", "quarantined", f"{post.job_id} ({post.title}): {reason}")

    @property
    def active(self) -> dict[str, Posting]:
        return {k: p for k, p in self.postings.items() if not p.quarantined}

    @property
    def index(self) -> PostingIndex:
        if self._index is None:
            self._index = PostingIndex({k: p.profile for k, p in self.active.items()})
        return self._index

    def log(self, layer: str, action: str, detail: str) -> None:
        self.events.append(GuardrailEvent(time.strftime("%H:%M:%S"), layer, action, detail[:200]))

    # ------------------------------------------------------------------ resume
    def analyze_resume(self, raw_text: str) -> ResumeAnalysis:
        red = redact(raw_text)
        self.log("pii_redaction", "redacted" if red.total else "pass",
                 ", ".join(f"{k}: {v}" for k, v in red.found.items()) or "no PII found")
        lines = evidence_lines(red.text)
        if not lines:
            raise ValueError("No readable text found in the resume.")
        vectors = get_llm().embed(lines)
        profile = extract_resume(red.text)
        return ResumeAnalysis(redaction=red, lines=lines, line_vectors=vectors, profile=profile)

    # ------------------------------------------------------------------ matching
    def shortlist(self, resume: ResumeAnalysis, k: int | None = None) -> list[tuple[str, float]]:
        vec = get_llm().embed([resume.query_text])[0]
        return self.index.search(vec, k or settings.shortlist_size)

    def rank(self, resume: ResumeAnalysis, top_n: int = 10) -> list[MatchReport]:
        reports = [self.report(resume, job_id) for job_id, _ in self.shortlist(resume)]
        return sorted(reports, key=lambda r: r.score, reverse=True)[:top_n]

    def report(self, resume: ResumeAnalysis, job_id: str) -> MatchReport:
        post = self.postings[job_id]
        return assess_job(job_id, post.profile, resume)

    def search(self, query: str, k: int = 5) -> list[tuple[Posting, float]]:
        guard = injection.screen(query, use_judge=False)
        if guard.blocked:
            self.log("chat_input", "blocked", guard.detail)
            return []
        return [(self.postings[i], s) for i, s in self.index.search_text(query, k)]

    # ------------------------------------------------------------------ tailoring
    def tailor(self, resume: ResumeAnalysis, job_id: str, report: MatchReport | None = None) -> list[CheckedBullet]:
        post = self.postings[job_id]
        report = report or self.report(resume, job_id)
        bullets = draft_and_check(post.profile, report, resume)
        rejected = [b for b in bullets if not b.supported]
        self.log("groundedness", "rejected" if rejected else "pass",
                 f"{job_id}: {len(bullets) - len(rejected)} kept, {len(rejected)} rejected")
        return bullets


    # ------------------------------------------------------------------ optimization

    def optimize_resume(
        self,
        resume: ResumeAnalysis,
        job_id: str,
        report: MatchReport | None = None
    ) -> OptimizationPlan:
        """Build a prioritized resume improvement plan."""

        report = report or self.report(resume, job_id)
        return build_optimization_plan(report)

    def refine_recommendations(
        self,
        resume: ResumeAnalysis,
        job_id: str,
        report: MatchReport | None = None,
        max_retries: int = 2
    ) -> list[RefinementResult]:
        """Generate, validate and refine resume recommendations."""

        bullets = self.tailor(resume, job_id, report)

        results = [
            refine_bullet(bullet, resume, max_retries)
            for bullet in bullets
        ]

        recovered = sum(
            r.accepted and not r.initially_supported
            for r in results
        )

        accepted = sum(r.accepted for r in results)

        self.log(
            "recommendation_refinement",
            "complete",
            f"{job_id}: {accepted} accepted, "
            f"{recovered} recovered through refinement"
        )

        return results

    # ------------------------------------------------------------------ user-pasted postings
    def add_posting(self, description: str, title: str = "", company: str = "") -> tuple[str | None, str]:
        """Screen and add a posting the user pasted. Returns (job_id or None, message)."""
        guard = injection.screen(description, use_judge=True)
        if guard.blocked:
            self.log("posting_paste", "blocked", f"{guard.layer}: {guard.detail}")
            return None, f"Blocked: this posting contains instructions aimed at AI systems ({guard.layer})."
        profile = extract_job(description, title, company)
        if profile.contains_instructions_to_ai:
            self.log("posting_paste", "blocked", "flagged during extraction")
            return None, "Blocked: this posting contains instructions aimed at AI systems (extraction flag)."
        job_id = "user-" + uuid.uuid4().hex[:8]
        self.postings[job_id] = Posting(job_id, profile.title, profile.company, profile.location, description, profile)
        self.log("posting_paste", "pass", f"{job_id} ({profile.title})")
        return job_id, f"Added '{profile.title}'."
