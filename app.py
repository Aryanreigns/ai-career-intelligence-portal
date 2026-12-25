import difflib
import json
import os
import re
import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="AI Career Intelligence Portal",
    page_icon="🎯",
    layout="wide",
)


@st.cache_resource
def _load_core_modules():
    from src.ingestion.resume_parser import parse_resume
    from src.ingestion.skill_normalizer import SKILL_ALIASES
    from src.ingestion.resume_auditor import audit_resume_sections
    from src.ml.matcher import match_resume_to_jd
    from src.rag.rag_engine import retrieve_career_guidance
    from src.rag.llm_coach import generate_tailored_coaching

    return (
        parse_resume,
        SKILL_ALIASES,
        audit_resume_sections,
        match_resume_to_jd,
        retrieve_career_guidance,
        generate_tailored_coaching,
    )


(
    parse_resume,
    SKILL_ALIASES,
    audit_resume_sections,
    match_resume_to_jd,
    retrieve_career_guidance,
    generate_tailored_coaching,
) = _load_core_modules()


def _clean_plain_bullets(text: str) -> str:
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", text or "")
    cleaned = re.sub(r"(?m)^\s*[\*\-]\s+", "• ", cleaned)
    return cleaned.strip()


st.title("🎯 AI Career Intelligence Portal")
st.caption(
    f"3-Layer Hybrid AI Resume Matcher + Local RAG Career Coach powered by "
    f"**{len(SKILL_ALIASES)} canonical skills** "
    "(50% Skill Normalization + 35% Semantic AI Embeddings + 15% TF-IDF Similarity)"
)

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Upload Resume")
    uploaded_file = st.file_uploader(
        "Upload PDF, DOCX, or TXT resume",
        type=["pdf", "docx", "txt"],
    )
    resume_text_input = st.text_area(
        "Or paste resume text directly",
        height=200,
        placeholder="Paste your resume content here...",
    )

with col2:
    st.subheader("2. Job Description (JD)")
    jd_text = st.text_area(
        "Paste the target Job Description",
        height=280,
        placeholder="Paste the job description here...",
    )

analyze_btn = st.button(
    "🚀 Analyze Match & Get RAG Roadmap",
    type="primary",
    use_container_width=True,
)

if analyze_btn:
    resume_text = ""

    if uploaded_file is not None:
        temp_path = f"temp_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        try:
            parsed = parse_resume(temp_path)
            resume_text = parsed["raw_text"]
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
    elif resume_text_input.strip():
        resume_text = resume_text_input.strip()

    if not resume_text:
        st.warning("Please upload a resume file or paste resume text.")
    elif not jd_text.strip():
        st.warning("Please paste a Job Description to compare against.")
    else:
        with st.spinner("Running 3-Layer Hybrid AI + RAG Retrieval..."):
            report = match_resume_to_jd(resume_text, jd_text)
            rag_guidance = retrieve_career_guidance(report["missing_skills"], top_k=4)
            report["rag_recommendations"] = rag_guidance
            report["resume_audit"] = audit_resume_sections(resume_text)

            llm_coaching = generate_tailored_coaching(
                report.get("missing_skills", []),
                rag_guidance,
                jd_text,
                resume_text=resume_text,
            )
            if llm_coaching:
                report["llm_coaching"] = llm_coaching

        st.session_state["latest_report"] = report
        st.session_state["latest_resume_text"] = resume_text
        st.session_state["latest_rag_guidance"] = rag_guidance
        st.session_state["latest_llm_coaching"] = llm_coaching

report = st.session_state.get("latest_report")
rag_guidance = st.session_state.get("latest_rag_guidance", [])
llm_coaching = st.session_state.get("latest_llm_coaching")

if report:
    st.divider()
    st.subheader("📊 Hybrid AI Match Report")

    score = report["final_match_score"]
    if score >= 70:
        st.success(f"🌟 Strong Alignment ({score}%) — Your profile matches this role very well.")
    elif score >= 45:
        st.info(f"⚡ Moderate Alignment ({score}%) — Good foundation, consider adding the missing skills below.")
    else:
        st.warning(f"🔧 Low Alignment ({score}%) — Significant skill or keyword gap detected.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Final Hybrid Score", f"{score}%")
    m2.metric("Skill Match (50% wt)", f"{report['skill_match_score']}%")
    m3.metric("Semantic AI (35% wt)", f"{report['semantic_similarity']}%")
    m4.metric("TF-IDF (15% wt)", f"{report['tfidf_similarity']}%")

    st.progress(min(max(score / 100, 0.0), 1.0))

    st.markdown("#### Score Breakdown Comparison")
    chart_df = pd.DataFrame(
        {
            "Component": ["Skill (50%)", "Semantic (35%)", "TF-IDF (15%)", "Final Hybrid"],
            "Score (%)": [
                report["skill_match_score"],
                report["semantic_similarity"],
                report["tfidf_similarity"],
                report["final_match_score"],
            ],
        }
    )
    bar_chart = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Score (%):Q", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("Component:N", sort=None, axis=alt.Axis(labelLimit=200)),
            tooltip=["Component", "Score (%)"],
        )
        .properties(height=180)
    )
    st.altair_chart(bar_chart, use_container_width=True)

    c_match, c_miss = st.columns(2)
    with c_match:
        st.success(f"✅ Matched Skills ({len(report['matched_skills'])})")
        if report["matched_skills"]:
            st.write(", ".join(f"`{s}`" for s in report["matched_skills"]))
        else:
            st.write("No matching skills detected.")

    with c_miss:
        st.error(f"❌ Missing Skills ({len(report['missing_skills'])})")
        if report["missing_skills"]:
            st.write(", ".join(f"`{s}`" for s in report["missing_skills"]))
        else:
            st.write("No missing skills! Great alignment.")

    st.divider()
    st.subheader("🧠 AI Career Coach — RAG-Powered Upskilling Roadmap")
    if rag_guidance:
        st.caption(
            "Retrieved semantically from your curated knowledge base (`career_guides.json`)."
        )
        for idx, item in enumerate(rag_guidance, start=1):
            with st.expander(
                f"{idx}. {item['skill'].upper()} — {item['category']} ({item['relevance_score']}% relevance)",
                expanded=(idx <= 2),
            ):
                st.markdown(f"**🗺️ Roadmap:** {item['roadmap']}")
                st.markdown(f"**🛠️ Project Idea:** {item['project_idea']}")
                st.markdown(f"**✍️ Resume Bullet Tip *(add after learning)*:** *{item['resume_tip']}*")
    else:
        st.success("🎉 No skill gaps found! You are well-prepared for this role.")

    st.divider()

    if report.get("resume_audit"):
        with st.expander("📋 Resume Audit", expanded=False):
            st.json(report["resume_audit"])

    with st.expander("🤖 AI Career Coach (Gemini)", expanded=True):
        if llm_coaching:
            st.warning(
                "⚠️ **Honesty Note:** Suggested resume bullets for *missing skills* should **only be added after you build a project or gain hands-on experience** with them."
            )
            st.markdown(llm_coaching)
        else:
            st.info("LLM coaching unavailable. Check `GEMINI_API_KEY` in `.env` or terminal logs.")

    with st.expander("🔍 Side-by-Side Resume Diff & Export", expanded=False):
        raw_resume = st.session_state.get("latest_resume_text", "")
        orig_lines = [
            line.strip()
            for line in raw_resume.splitlines()
            if line.strip().startswith(("-", "•", "*")) and len(line.strip()) > 15
        ]
        original_bullets = "\n".join(orig_lines[:10]) if orig_lines else raw_resume[:800]

        suggested_bullets = ""
        if isinstance(llm_coaching, str) and "Tailored Resume Bullet Points" in llm_coaching:
            suggested_bullets = llm_coaching.split("Tailored Resume Bullet Points")[-1].strip()
            suggested_bullets = "\n".join(
                line.strip()
                for line in suggested_bullets.splitlines()
                if line.strip().startswith(("-", "•", "*"))
            )
        elif isinstance(llm_coaching, dict):
            suggested_bullets = "\n".join(llm_coaching.get("resume_bullets", []))

        suggested_bullets = _clean_plain_bullets(suggested_bullets)

        d1, d2 = st.columns(2)
        with d1:
            st.markdown("**Original Bullets**")
            orig_edit = st.text_area(
                "orig",
                original_bullets,
                height=200,
                label_visibility="collapsed",
            )
        with d2:
            st.markdown("**Suggested Bullets *(add after you've learned these)***")
            sugg_edit = st.text_area(
                "sugg",
                suggested_bullets,
                height=200,
                label_visibility="collapsed",
            )

        diff_text = "\n".join(
            difflib.unified_diff(
                orig_edit.splitlines(),
                sugg_edit.splitlines(),
                fromfile="resume_before",
                tofile="resume_after",
                lineterm="",
            )
        )
        if diff_text:
            st.code(diff_text, language="diff")

    report_json = json.dumps(report, indent=2)
    st.download_button(
        label="📥 Download Full Hybrid + RAG Report (JSON)",
        data=report_json,
        file_name="ai_career_intelligence_report.json",
        mime="application/json",
        use_container_width=True,
    )