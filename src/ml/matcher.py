from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.ingestion.skill_normalizer import extract_normalized_skills, normalize_text
from src.ml.semantic_matcher import compute_semantic_similarity


def calculate_skill_match(resume_skills: list[str], jd_skills: list[str]) -> dict:
    resume_set = set(resume_skills)
    jd_set = set(jd_skills)

    matched = sorted(resume_set & jd_set)
    missing = sorted(jd_set - resume_set)

    score = (len(matched) / len(jd_set) * 100) if jd_set else 0.0
    return {
        "skill_match_score": round(score, 2),
        "matched_skills": matched,
        "missing_skills": missing,
    }


def calculate_tfidf_similarity(resume_text: str, jd_text: str) -> float:
    clean_resume = normalize_text(resume_text)
    clean_jd = normalize_text(jd_text)

    if not clean_resume or not clean_jd:
        return 0.0

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform([clean_resume, clean_jd])
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(float(similarity) * 100, 2)


def match_resume_to_jd(resume_text: str, jd_text: str) -> dict:
    resume_skills = extract_normalized_skills(resume_text)
    jd_skills = extract_normalized_skills(jd_text)

    skill_result = calculate_skill_match(resume_skills, jd_skills)
    tfidf_score = calculate_tfidf_similarity(resume_text, jd_text)
    semantic_score = compute_semantic_similarity(resume_text, jd_text)

    # True 3-Layer Hybrid Score:
    # 50% exact canonical skill match + 35% AI semantic meaning + 15% TF-IDF keyword overlap
    final_score = round(
        (0.50 * skill_result["skill_match_score"])
        + (0.35 * semantic_score)
        + (0.15 * tfidf_score),
        2,
    )

    return {
        "final_match_score": final_score,
        "semantic_similarity": semantic_score,
        "tfidf_similarity": tfidf_score,
        **skill_result,
    }


if __name__ == "__main__":
    sample_resume = "Experienced in Python 3, PostgreSQL, sklearn, and ML projects."
    sample_jd = "Looking for a Data Scientist skilled in Python, SQL, Machine Learning, and PowerBI."

    report = match_resume_to_jd(sample_resume, sample_jd)
    print("Hybrid AI Match Report:")
    for key, value in report.items():
        print(f"  {key}: {value}")