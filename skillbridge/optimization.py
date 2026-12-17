
"""Personalized resume optimization and recommendation prioritization."""

from typing import Literal
from pydantic import BaseModel
from .schemas import MatchReport


class OptimizationRecommendation(BaseModel):
    """An actionable recommendation based on a job requirement."""

    requirement: str
    requirement_kind: str
    match_status: str

    action: Literal[
        "highlight",
        "clarify",
        "skill_gap"
    ]

    priority: int
    evidence: str
    recommendation: str


class OptimizationPlan(BaseModel):
    """Prioritized resume improvement plan for a selected role."""

    job_title: str
    company: str
    match_score: float
    recommendations: list[OptimizationRecommendation]


def build_optimization_plan(
    report: MatchReport
) -> OptimizationPlan:

    recommendations = []

    for match in report.matches:

        requirement = match.requirement
        required = requirement.kind == "required"

        if match.status == "partial" and match.evidence:
            action = "clarify"
            priority = 3 if required else 2

            recommendation = (
                f"Clarify existing experience related to "
                f"{requirement.text}, using the supporting "
                f"resume evidence."
            )

        elif match.status == "met" and match.evidence:
            action = "highlight"
            priority = 2 if required else 1

            recommendation = (
                f"Emphasize existing experience related to "
                f"{requirement.text}."
            )

        else:
            action = "skill_gap"
            priority = 3 if required else 1

            recommendation = (
                f"Review the qualification gap for "
                f"{requirement.text}. Do not add unsupported "
                f"experience to the resume."
            )

        recommendations.append(
            OptimizationRecommendation(
                requirement=requirement.text,
                requirement_kind=requirement.kind,
                match_status=match.status,
                action=action,
                priority=priority,
                evidence=match.evidence,
                recommendation=recommendation
            )
        )

    recommendations.sort(
        key=lambda item: (
            item.requirement_kind == "required",
            item.priority,
            item.action == "clarify"
        ),
        reverse=True
    )

    return OptimizationPlan(
        job_title=report.title,
        company=report.company,
        match_score=report.score,
        recommendations=recommendations
    )
