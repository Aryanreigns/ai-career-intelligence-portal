import json
import os
import streamlit as st
from src.ingestion.resume_parser import parse_resume
from src.ingestion.skill_normalizer import SKILL_ALIASES
from src.ml.matcher import match_resume_to_jd
from src.rag.rag_engine import retrieve_career_guidance

st.set_page_config(
    page_title="AI Career Intelligence Portal",
    page_icon="🎯",
    layout="wide",
)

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

analyze_btn = st.button("🚀 Analyze Match & Get RAG Roadmap", type="primary", use_container_width=True)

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

        st.divider()
        st.subheader("📊 Hybrid AI Match Report")

        # Overall alignment verdict
        score = report["final_match_score"]
        if score >= 70:
            st.success(f"🌟 Strong Alignment ({score}%) — Your profile matches this role very well.")
        elif score >= 45:
            st.info(f"⚡ Moderate Alignment ({score}%) — Good foundation, consider adding the missing skills below.")
        else:
            st.warning(f"🔧 Low Alignment ({score}%) — Significant skill or keyword gap detected.")

        # 4-Column KPI Metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Final Hybrid Score", f"{score}%")
        m2.metric("Skill Match (50% wt)", f"{report['skill_match_score']}%")
        m3.metric("Semantic AI (35% wt)", f"{report['semantic_similarity']}%")
        m4.metric("TF-IDF (15% wt)", f"{report['tfidf_similarity']}%")

        st.progress(min(max(score / 100, 0.0), 1.0))

        # Score Breakdown Bar Chart (short clean labels)
        st.markdown("#### Score Breakdown Comparison")
        chart_data = {
            "Component": ["Skill (50%)", "Semantic (35%)", "TF-IDF (15%)", "Final Hybrid"],
            "Score (%)": [
                report["skill_match_score"],
                report["semantic_similarity"],
                report["tfidf_similarity"],
                report["final_match_score"],
            ],
        }
        st.bar_chart(data=chart_data, x="Component", y="Score (%)")

        # Matched vs Missing Skills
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

        # RAG Career Coach Recommendations
        st.divider()
        st.subheader("🧠 AI Career Coach — RAG-Powered Upskilling Roadmap")
        if rag_guidance:
            st.caption(
                "Retrieved semantically from your curated 65-skill knowledge base (`career_guides.json`)."
            )
            for idx, item in enumerate(rag_guidance, start=1):
                with st.expander(
                    f"{idx}. {item['skill'].upper()} — {item['category']} ({item['relevance_score']}% relevance)",
                    expanded=(idx <= 2),
                ):
                    st.markdown(f"**🗺️ Roadmap:** {item['roadmap']}")
                    st.markdown(f"**🛠️ Project Idea:** {item['project_idea']}")
                    st.markdown(f"**✍️ Resume Bullet Tip:** *{item['resume_tip']}*")
        else:
            st.success("🎉 No skill gaps found! You are well-prepared for this role.")

        # Download Report Button
        st.divider()
        report_json = json.dumps(report, indent=2)
        st.download_button(
            label="📥 Download Full Hybrid + RAG Report (JSON)",
            data=report_json,
            file_name="ai_career_intelligence_report.json",
            mime="application/json",
            use_container_width=True,
        )