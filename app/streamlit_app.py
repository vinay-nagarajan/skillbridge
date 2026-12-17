"""SkillBridge Streamlit app.

Run with:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from skillbridge.agent import AppContext, ask, build_agent  # noqa: E402
from skillbridge.config import settings  # noqa: E402
from skillbridge.llm import get_llm  # noqa: E402
from skillbridge.pipeline import SkillBridge  # noqa: E402
from skillbridge.resume_io import read_resume  # noqa: E402

STATUS_ICON = {"met": "✅ met", "partial": "🟡 partial", "missing": "❌ missing"}
SAMPLE_DIR = settings.data_dir / "sample"

st.set_page_config(page_title="SkillBridge", page_icon="🧭", layout="wide")


@st.cache_resource(show_spinner="Loading postings and building the vector index...")
def load_pipeline() -> SkillBridge:
    sb = SkillBridge.from_jsonl()
    _ = sb.index  # build or load the Chroma index once per server process
    return sb


def require_key() -> None:
    if not settings.offline and not os.getenv("OPENAI_API_KEY"):
        st.error("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key, then restart the app.")
        st.stop()


def reset_results() -> None:
    for key in ("reports", "chat_history", "chat_items", "bullets", "optimization_results"):
        st.session_state.pop(key, None)


# ----------------------------------------------------------------------------- sidebar
require_key()
sb = load_pipeline()

with st.sidebar:
    st.title("🧭 SkillBridge")
    st.caption("Explainable job matching: which roles fit, why, and what is missing.")
    if settings.offline:
        st.warning("Offline smoke-test mode: keyword heuristics, not real AI.")
    st.markdown(f"**Postings:** {len(sb.active):,} active, {len(sb.postings) - len(sb.active)} quarantined  \n"
                f"**Source:** {'prepared Kaggle sample' if 'processed' in str(settings.postings_path) else 'bundled demo sample'}")

    st.subheader("Your resume")
    upload = st.file_uploader("Upload a PDF or text resume", type=["pdf", "txt"])
    samples = sorted(p.name for p in SAMPLE_DIR.glob("resume_*.txt"))
    sample = st.selectbox("...or try a sample resume", ["(none)"] + samples)

    if st.button("Analyze resume", type="primary", width="stretch"):
        if upload is not None:
            raw, name = read_resume(upload.getvalue(), upload.name), upload.name
        elif sample != "(none)":
            raw, name = (SAMPLE_DIR / sample).read_text(encoding="utf-8"), sample
        else:
            st.warning("Upload a resume or pick a sample first.")
            st.stop()
        with st.spinner("Redacting personal details, extracting skills, embedding evidence lines..."):
            try:
                st.session_state.resume = sb.analyze_resume(raw)
                st.session_state.resume_name = name
                reset_results()
            except ValueError as exc:
                st.error(str(exc))

    resume = st.session_state.get("resume")
    if resume:
        found = resume.redaction.found
        st.success(f"Analyzed **{st.session_state.resume_name}**: {len(resume.lines)} evidence lines.")
        st.caption("Removed before any AI call: " + (", ".join(f"{k} ({v})" for k, v in found.items()) or "nothing found"))
        with st.expander("What the model sees (redacted)"):
            st.text(resume.redaction.text[:3000])

# ----------------------------------------------------------------------------- main tabs
tab_match, tab_tailor, tab_optimize, tab_chat, tab_guard = st.tabs(["Matches", "Tailor my resume", "Resume Optimization", "Ask SkillBridge", "Guardrails"])

if not resume:
    with tab_match:
        st.header("Find roles that actually fit")
        st.info("Start by uploading a resume (or choosing a sample) in the sidebar, then click **Analyze resume**.")

else:
    if "reports" not in st.session_state:
        with st.spinner("Shortlisting postings and checking every requirement against your resume..."):
            st.session_state.reports = {r.job_id: r for r in sb.rank(resume, top_n=10)}
    reports = st.session_state.reports

    # ------------------------------------------------------------------ matches
    with tab_match:
        st.header("Your top matches")
        table = pd.DataFrame([{
            "Rank": i + 1, "Job ID": r.job_id, "Title": r.title, "Company": r.company,
            "Score": round(r.score * 100),
            "Met": sum(m.status == "met" for m in r.matches),
            "Partial": sum(m.status == "partial" for m in r.matches),
            "Missing": sum(m.status == "missing" for m in r.matches),
        } for i, r in enumerate(reports.values())])
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={"Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d")})

        choice = st.selectbox("Open a match", list(reports), format_func=lambda j: f"{reports[j].title} at {reports[j].company} ({j})")
        r = reports[choice]
        c1, c2, c3 = st.columns(3)
        c1.metric("Fit score", f"{round(r.score * 100)} / 100")
        c2.metric("Requirements met", f"{sum(m.status == 'met' for m in r.matches)} of {len(r.matches)}")
        c3.metric("Required gaps", sum(m.status != "met" and m.requirement.kind == "required" for m in r.matches))
        if r.experience_note:
            st.caption(r.experience_note)

        st.subheader("Requirement by requirement")
        st.dataframe(pd.DataFrame([{
            "Status": STATUS_ICON[m.status], "Requirement": m.requirement.text, "Type": m.requirement.kind,
            "Evidence from your resume": m.evidence or "-", "Why": m.explanation,
        } for m in r.matches]), hide_index=True, width="stretch")

        if r.gaps:
            st.subheader("What to work on")
            for g in r.gaps[:5]:
                st.markdown(f"- **{g.requirement.text}** ({g.requirement.kind}, {g.status})")
        with st.expander("Original posting"):
            st.write(sb.postings[choice].description)

    # ------------------------------------------------------------------ tailor
    with tab_tailor:
        st.header("Tailor your resume to one posting")
        st.caption("Bullets reuse only what your resume already says. A second model checks every claim; "
                   "anything it can't trace to a resume line is rejected.")
        with st.expander("Paste a posting that isn't in the list"):
            pasted = st.text_area("Job posting text", height=180)
            if st.button("Add posting"):
                with st.spinner("Screening for prompt injection and extracting requirements..."):
                    job_id, msg = sb.add_posting(pasted)
                (st.success if job_id else st.error)(msg)
                if job_id:
                    reports[job_id] = sb.report(resume, job_id)

        target = st.selectbox("Posting", list(reports), key="tailor_target",
                              format_func=lambda j: f"{reports[j].title} at {reports[j].company} ({j})")
        if st.button("Draft tailored bullets", type="primary"):
            with st.spinner("Drafting bullets and verifying each one against your resume..."):
                st.session_state.bullets = (target, sb.tailor(resume, target, reports[target]))

        if st.session_state.get("bullets") and st.session_state.bullets[0] == target:
            bullets = st.session_state.bullets[1]
            kept = [b for b in bullets if b.supported]
            st.subheader(f"Suggested bullets ({len(kept)} of {len(bullets)} passed the check)")
            for b in kept:
                st.markdown(f"- {b.text}")
                st.caption(f"Targets: {b.target_requirement}  |  Based on: " + " / ".join(b.evidence))
            rejected = [b for b in bullets if not b.supported]
            if rejected:
                with st.expander(f"Rejected by the groundedness check ({len(rejected)})"):
                    for b in rejected:
                        st.markdown(f"- ~~{b.text}~~  \n  *{b.reason}*")
            if not bullets:
                st.info("No requirements are met or partially met for this posting, so there is nothing truthful to reframe.")


    # ------------------------------------------------------------------ optimization
    with tab_optimize:
        st.header("Resume Optimization")

        st.caption(
            "Identify the most useful resume improvements "
            "and refine recommendations using verified evidence."
        )

        if not reports:
            st.info("No matching job postings available.")
        else:
            optimization_target = st.selectbox(
                "Select a target role",
                list(reports),
                key="optimization_target",
                format_func=lambda j: (
                    f"{reports[j].title} at {reports[j].company}"
                )
            )

            plan = sb.optimize_resume(
                resume,
                optimization_target,
                reports[optimization_target]
            )

            st.metric(
                "Job match score",
                f"{plan.match_score:.0%}"
            )

            st.subheader("Prioritized improvement plan")

            recommendations = pd.DataFrame([
                {
                    "Requirement": item.requirement,
                    "Type": item.requirement_kind,
                    "Status": item.match_status,
                    "Priority": {
                        3: "High",
                        2: "Medium",
                        1: "Low"
                    }[item.priority],
                    "Recommended action": item.action,
                    "Recommendation": item.recommendation,
                    "Resume evidence": item.evidence or "None"
                }
                for item in plan.recommendations
            ])

            st.dataframe(
                recommendations,
                hide_index=True,
                width="stretch"
            )

            st.subheader("Iterative recommendation refinement")

            retry_limit = st.slider(
                "Maximum revision attempts",
                min_value=1,
                max_value=3,
                value=2
            )

            if st.button(
                "Generate optimized resume bullets",
                type="primary"
            ):
                with st.spinner(
                    "Generating, validating and refining recommendations..."
                ):
                    results = sb.refine_recommendations(
                        resume,
                        optimization_target,
                        reports[optimization_target],
                        max_retries=retry_limit
                    )

                    st.session_state.optimization_results = (
                        optimization_target,
                        results
                    )

            saved = st.session_state.get(
                "optimization_results"
            )

            if saved and saved[0] == optimization_target:

                results = saved[1]

                initial = sum(
                    r.initially_supported for r in results
                )

                final = sum(
                    r.accepted for r in results
                )

                recovered = sum(
                    r.accepted and not r.initially_supported
                    for r in results
                )

                c1, c2, c3 = st.columns(3)

                c1.metric("Initially accepted", initial)
                c2.metric("Finally accepted", final)
                c3.metric("Recovered bullets", recovered)

                if not results:
                    st.info(
                        "No evidence-supported recommendations "
                        "were generated for this role."
                    )

                for result in results:

                    st.divider()

                    st.markdown(
                        f"**Target requirement:** "
                        f"{result.target_requirement}"
                    )

                    if result.accepted:
                        st.success(result.final_text)

                        if result.evidence:
                            st.caption("Supporting resume evidence")
                            for evidence in result.evidence:
                                st.write(evidence)

                    else:
                        st.warning(
                            "Recommendation withheld because "
                            "validation was unsuccessful."
                        )

                    with st.expander(
                        "View original draft and validation history"
                    ):

                        st.caption(
                            "Diagnostic drafts may contain "
                            "unsupported claims. Do not use them."
                        )

                        st.markdown("**Original draft**")
                        st.text(result.original_text)

                        for attempt in result.attempts:

                            st.markdown(
                                f"**Attempt {attempt.attempt}**"
                            )

                            st.write(
                                "Validation feedback:",
                                attempt.validation_feedback
                            )

                            st.text(attempt.revised_text)

                            st.write(
                                "Revision explanation:",
                                attempt.revision_explanation
                            )

                            st.write(
                                "Validation result:",
                                attempt.validation_result
                            )

                            if attempt.accepted:
                                st.success("Passed validation")
                            else:
                                st.error("Failed validation")

    # ------------------------------------------------------------------ chat
    with tab_chat:
        st.header("Ask SkillBridge")
        st.caption("Try: *Which of my matches is the best fit and why?*  or  *Write bullets for job "
                   f"{next(iter(reports), 's-001')}*  or  *Find remote roles that use dbt*.")
        st.session_state.setdefault("chat_history", [])
        st.session_state.setdefault("chat_items", [])
        for role, text in st.session_state.chat_history:
            st.chat_message(role).markdown(text)
        if prompt := st.chat_input("Ask about your matches"):
            st.chat_message("user").markdown(prompt)
            ctx = AppContext(sb=sb, resume=resume, reports=dict(reports))
            with st.spinner("Thinking..."):
                reply, items = ask(build_agent(), st.session_state.chat_items, prompt, ctx)
            st.session_state.chat_items = items
            st.session_state.chat_history += [("user", prompt), ("assistant", reply)]
            st.chat_message("assistant").markdown(reply)

# ----------------------------------------------------------------------------- guardrails
with tab_guard:
    st.header("Guardrail activity")
    st.caption("Every guardrail decision this session: PII redaction, injection screening and groundedness checks.")
    if sb.events:
        st.dataframe(pd.DataFrame([e.__dict__ for e in reversed(sb.events)]), hide_index=True, width="stretch")
    quarantined = [p for p in sb.postings.values() if p.quarantined]
    if quarantined:
        st.subheader("Quarantined postings")
        for p in quarantined:
            st.markdown(f"- **{p.title}** ({p.job_id}): {p.quarantine_reason}")
    usage = get_llm().usage.as_dict()
    st.subheader("Model usage (this server process)")
    st.json({k: v for k, v in usage.items() if k != "seconds"} | {"api_seconds": round(usage["seconds"], 1)})
