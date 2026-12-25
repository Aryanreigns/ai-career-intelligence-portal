# AI Career Intelligence Portal

An end-to-end resume-to-Job Description (JD) matcher and RAG-powered career coach built with **Python, Streamlit, Sentence Transformers, scikit-learn, and Gemini**.

> **Live Demo:** [AI Career Intelligence Portal](https://career-intelligence-ai123.streamlit.app)

## Features
- **3-Layer Hybrid Resume–JD Matcher:** Combines canonical skill normalization, semantic embeddings, and TF-IDF similarity.
- **Local RAG Upskilling Roadmap:** Retrieves tailored roadmaps, project ideas, and resume tips for missing skills from a custom knowledge base (`career_guides.json`).
- **Gemini AI Career Coach:** Generates grounded takeaways, a week-wise learning plan, and hands-on project ideas. *(Suggested resume bullets for missing skills are explicitly labeled to be added only after learning/building them.)*
- **Side-by-Side Resume Diff & Export:** Compares original resume bullets against suggested bullets (`difflib`) and exports the full report as JSON.

## Scoring Weights (50 / 35 / 15) — Why?
- **50% Skill Normalization:** Explicit required skills are the primary filter for recruiters and ATS systems.
- **35% Semantic Similarity (`sentence-transformers`):** Captures related experience and phrasing even when exact keywords differ.
- **15% TF-IDF Similarity (`scikit-learn`):** Rewards domain-specific keyword overlap without letting keyword stuffing dominate the score.

## Evaluation Results (`eval.py`)
Evaluated on **10 self-labelled resume–JD pairs** (`high >= 65%`, `medium 40–64%`, `low < 40%`):
- **Accuracy:** **8/10 (80.0%)**
- Low-match separation examples:
  - Graphic Designer vs Backend Dev JD: **12.2%** (`Skill: 0.0%`, `Semantic: 34.7%`, `TF-IDF: 0.0%`)
  - Sales Exec vs Data Scientist JD: **9.4%** (`Skill: 0.0%`, `Semantic: 26.9%`, `TF-IDF: 0.0%`)

## Quickstart
```bash
git clone <your-repo-url>
cd career-intelligence-portal
pip install -r requirements.txt
# Add GEMINI_API_KEY in a local .env file
streamlit run app.py
