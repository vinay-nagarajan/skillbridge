
"""Tests for resume optimization and iterative refinement."""

from types import SimpleNamespace
from unittest.mock import patch

from skillbridge.schemas import (
    MatchReport,
    Requirement,
    RequirementMatch,
    CheckedBullet
)
from skillbridge.optimization import build_optimization_plan
from skillbridge.refinement import refine_bullet, RevisionOutput


# Sample job matching results

def sample_report():
    return MatchReport(
        job_id="test-001",
        title="Data Analyst",
        company="Sample Company",
        score=0.65,
        matches=[
            RequirementMatch(
                requirement=Requirement(
                    text="SQL",
                    kind="required",
                    category="technical"
                ),
                status="met",
                evidence="Used SQL to analyze datasets."
            ),
            RequirementMatch(
                requirement=Requirement(
                    text="Python",
                    kind="required",
                    category="technical"
                ),
                status="partial",
                evidence="Completed Python coursework."
            ),
            RequirementMatch(
                requirement=Requirement(
                    text="Tableau",
                    kind="required",
                    category="technical"
                ),
                status="missing"
            ),
            RequirementMatch(
                requirement=Requirement(
                    text="Communication",
                    kind="preferred",
                    category="soft_skill"
                ),
                status="met",
                evidence="Presented findings to stakeholders."
            )
        ]
    )


# Recommendation prioritization tests

def test_recommendation_classification():

    plan = build_optimization_plan(sample_report())

    actions = {
        r.requirement: r.action
        for r in plan.recommendations
    }

    assert actions["SQL"] == "highlight"
    assert actions["Python"] == "clarify"
    assert actions["Tableau"] == "skill_gap"


def test_required_requirements_prioritized():

    plan = build_optimization_plan(sample_report())

    assert plan.recommendations[-1].requirement_kind == "preferred"


def test_missing_skill_not_invented():

    plan = build_optimization_plan(sample_report())

    gap = next(
        r for r in plan.recommendations
        if r.requirement == "Tableau"
    )

    assert gap.action == "skill_gap"
    assert gap.evidence == ""
    assert "Do not add unsupported" in gap.recommendation


def test_resume_evidence_preserved():

    plan = build_optimization_plan(sample_report())

    sql = next(
        r for r in plan.recommendations
        if r.requirement == "SQL"
    )

    assert sql.evidence == "Used SQL to analyze datasets."


# Sample resume and bullet

def sample_resume():
    return SimpleNamespace(
        lines=["Used SQL to analyze datasets."]
    )


def rejected_bullet():
    return CheckedBullet(
        text="Used SQL to improve revenue by 40%.",
        target_requirement="SQL",
        evidence=["Used SQL to analyze datasets."],
        supported=False,
        reason="The 40% revenue improvement is unsupported."
    )


# Iterative refinement tests

def test_supported_bullet_skips_refinement():

    bullet = CheckedBullet(
        text="Used SQL to analyze datasets.",
        target_requirement="SQL",
        evidence=["Used SQL to analyze datasets."],
        supported=True,
        reason="Supported by resume evidence."
    )

    with patch("skillbridge.refinement.get_llm") as model:

        result = refine_bullet(bullet, sample_resume())

        assert result.accepted
        assert result.final_text == bullet.text
        assert len(result.attempts) == 0
        model.assert_not_called()


def test_successful_refinement():

    revision = RevisionOutput(
        revised_text="Analyzed datasets using SQL.",
        evidence_ids=[0],
        explanation="Removed unsupported revenue claim."
    )

    validated = CheckedBullet(
        text=revision.revised_text,
        target_requirement="SQL",
        evidence=["Used SQL to analyze datasets."],
        supported=True,
        reason="Supported by resume evidence."
    )

    with patch("skillbridge.refinement.get_llm") as model:
        model.return_value.parse.return_value = revision

        with patch(
            "skillbridge.refinement.check_bullet",
            return_value=validated
        ):
            result = refine_bullet(
                rejected_bullet(),
                sample_resume()
            )

    assert result.accepted
    assert len(result.attempts) == 1
    assert result.final_text == revision.revised_text


def test_invalid_evidence_rejected():

    revision = RevisionOutput(
        revised_text="Analyzed datasets using SQL.",
        evidence_ids=[999],
        explanation="Revised recommendation."
    )

    with patch("skillbridge.refinement.get_llm") as model:
        model.return_value.parse.return_value = revision

        with patch(
            "skillbridge.refinement.check_bullet"
        ) as judge:

            result = refine_bullet(
                rejected_bullet(),
                sample_resume(),
                max_retries=1
            )

            judge.assert_not_called()

    assert not result.accepted
    assert result.final_text is None


def test_retry_limit():

    revision = RevisionOutput(
        revised_text="Improved revenue by 40% using SQL.",
        evidence_ids=[0],
        explanation="Attempted revision."
    )

    with patch("skillbridge.refinement.get_llm") as model:
        model.return_value.parse.return_value = revision

        with patch(
            "skillbridge.refinement.check_bullet",
            return_value=rejected_bullet()
        ):
            result = refine_bullet(
                rejected_bullet(),
                sample_resume(),
                max_retries=2
            )

    assert len(result.attempts) == 2
    assert not result.accepted
    assert result.final_text is None
