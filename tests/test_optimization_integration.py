
"""End-to-end tests for the resume optimization engine."""

import pytest

from skillbridge.config import settings
from skillbridge.pipeline import SkillBridge


@pytest.fixture(scope="module")
def sb():
    return SkillBridge.from_jsonl(
        settings.data_dir / "sample" / "postings_sample.jsonl"
    )


@pytest.fixture(scope="module")
def resume(sb):
    return sb.analyze_resume(
        (settings.data_dir / "sample" /
         "resume_jordan_lee.txt").read_text()
    )


def test_optimization_plan_generated(sb, resume):

    plan = sb.optimize_resume(resume, "s-001")

    assert plan.job_title
    assert plan.recommendations
    assert 0 <= plan.match_score <= 1


def test_optimization_preserves_matching_results(sb, resume):

    report = sb.report(resume, "s-001")
    plan = sb.optimize_resume(resume, "s-001", report)

    assert plan.match_score == report.score
    assert len(plan.recommendations) == len(report.matches)

    original = {
        m.requirement.text: m.evidence
        for m in report.matches
    }

    for recommendation in plan.recommendations:
        assert recommendation.evidence == original[
            recommendation.requirement
        ]


def test_required_recommendations_ranked_first(sb, resume):

    plan = sb.optimize_resume(resume, "s-001")

    priorities = [
        r.requirement_kind == "required"
        for r in plan.recommendations
    ]

    assert priorities == sorted(priorities, reverse=True)


def test_missing_requirements_identified(sb, resume):

    plan = sb.optimize_resume(resume, "s-001")

    for recommendation in plan.recommendations:

        if recommendation.match_status == "missing":
            assert recommendation.action == "skill_gap"


def test_refinement_pipeline(sb, resume):

    results = sb.refine_recommendations(
        resume,
        "s-001",
        max_retries=0
    )

    assert results

    for result in results:

        if result.accepted:
            assert result.final_text
            assert result.evidence
        else:
            assert result.final_text is None

        assert len(result.attempts) == 0
