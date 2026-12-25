from src.ml.matcher import (
    calculate_skill_match,
    calculate_tfidf_similarity,
    match_resume_to_jd,
)


def test_calculate_skill_match_exact():
    resume_skills = ["python", "sql", "machine learning"]
    jd_skills = ["python", "sql", "machine learning", "power bi"]
    result = calculate_skill_match(resume_skills, jd_skills)
    assert result["skill_match_score"] == 75.0
    assert result["matched_skills"] == ["machine learning", "python", "sql"]
    assert result["missing_skills"] == ["power bi"]


def test_calculate_skill_match_empty_jd():
    result = calculate_skill_match(["python"], [])
    assert result["skill_match_score"] == 0.0
    assert result["matched_skills"] == []
    assert result["missing_skills"] == []


def test_tfidf_similarity_identical_text():
    text = "Python SQL Machine Learning Data Science"
    score = calculate_tfidf_similarity(text, text)
    assert score == 100.0


def test_match_resume_to_jd_structure():
    resume = "Experienced in Python 3, PostgreSQL, Docker, and FastAPI."
    jd = "Looking for Python, SQL, Docker, and AWS."
    report = match_resume_to_jd(resume, jd)
    assert "final_match_score" in report
    assert "tfidf_similarity" in report
    assert report["matched_skills"] == ["docker", "python", "sql"]
    assert report["missing_skills"] == ["aws"]