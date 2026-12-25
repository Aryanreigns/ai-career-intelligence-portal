from __future__ import annotations
import re

SKILL_ALIASES: dict[str, str] = {
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "pd": "pandas",
    "np": "numpy",
    "vector db": "faiss",
    "vector database": "faiss",
    "rag": "retrieval-augmented generation",
    "llm": "large language models",
    "power bi": "powerbi",
    "tf-idf": "tfidf",
}

def normalize_skill(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", name.strip().lower())
    return SKILL_ALIASES.get(cleaned, cleaned)

def match_skills_with_aliases(resume_skills: list[str], jd_skills: list[str]) -> dict:
    norm_resume = {normalize_skill(s): s for s in resume_skills if s.strip()}
    norm_jd = {normalize_skill(s): s for s in jd_skills if s.strip()}

    matched = sorted(set(norm_resume) & set(norm_jd))
    missing = sorted(set(norm_jd) - set(norm_resume))
    coverage = (len(matched) / len(norm_jd) * 100.0) if norm_jd else 100.0

    return {
        "matched": [norm_jd[k] for k in matched],
        "missing": [norm_jd[k] for k in missing],
        "alias_skill_match_pct": round(coverage, 2),
    }